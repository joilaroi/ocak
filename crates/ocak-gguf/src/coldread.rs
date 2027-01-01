//! Reads weights that are not in memory yet with a few large parallel reads.
//!
//! Weights are copied to the GPU straight from the file mapping. When the file is not in the page cache, every such copy
//! faults the pages in through small read-ahead windows (about 0.8 GiB/s on an NVMe drive that delivers 2.4 GiB/s).
//! `copy` finds the file behind a source address and reads the missing parts itself. A file that would fill most of the
//! free RAM is read past the page cache (`O_DIRECT`, on Windows `FILE_FLAG_NO_BUFFERING`), so loading does not push out
//! the memory of other programs or the weights that stay mapped. Linux and Windows only; elsewhere, or with
//! `OCAK_COLD_READ=0`, `copy` does nothing.
//!
//! Windows has no `mincore`: `QueryWorkingSetEx` only knows the pages mapped into this process, not those in the system's
//! file cache. So there `copy` reads every large enough range from the file, also when it is cached, and only while a
//! `KeepReaders` lives; otherwise it does nothing. The list of mapped files also serves `release_mapped`.

/// What `copy` did, summed over the process since it started. Fields are read one by one: a snapshot taken while copies
/// run can fall between them, and two measurement windows that overlap both count a copy that falls in the overlap.
/// Copies it never looks at (small, not from a model file, switched off) are not counted. Compare two snapshots to
/// measure one load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Copies `copy` did itself, and their bytes.
    pub handled: u64,
    pub handled_bytes: u64,
    /// Linux only: copies left to the caller because nearly all of the range was in the page cache (warm).
    pub resident: u64,
    pub resident_bytes: u64,
    /// Copies given back to the caller after a reader or a read failed; it copies the whole range from the mapping.
    pub failed: u64,
    pub failed_bytes: u64,
    /// Bytes the OS returned for reads of the file, alignment included, also of copies that failed later. Not the bytes
    /// the drive transferred: a buffered read may come from the file cache.
    pub file_bytes: u64,
    /// Linux only: bytes of warm parts inside a cold copy, taken from the mapping.
    pub mapped_bytes: u64,
    /// Elapsed time of the handled and failed copies, and the summed time of their threads. Their ratio is the overlap.
    pub wall_ns: u64,
    pub thread_ns: u64,
}

#[cfg(any(target_os = "linux", windows))]
mod count {
    use super::Stats;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    pub static HANDLED: AtomicU64 = AtomicU64::new(0);
    pub static HANDLED_BYTES: AtomicU64 = AtomicU64::new(0);
    #[cfg(target_os = "linux")]
    pub static RESIDENT: AtomicU64 = AtomicU64::new(0);
    #[cfg(target_os = "linux")]
    pub static RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static FAILED: AtomicU64 = AtomicU64::new(0);
    pub static FAILED_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static FILE_BYTES: AtomicU64 = AtomicU64::new(0);
    #[cfg(target_os = "linux")]
    pub static MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static WALL_NS: AtomicU64 = AtomicU64::new(0);
    pub static THREAD_NS: AtomicU64 = AtomicU64::new(0);

    pub fn since(counter: &AtomicU64, t0: Instant) {
        counter.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    pub fn end(ok: bool, bytes: usize, t0: Instant) {
        since(&WALL_NS, t0);
        let (n, b) = if ok { (&HANDLED, &HANDLED_BYTES) } else { (&FAILED, &FAILED_BYTES) };
        n.fetch_add(1, Relaxed);
        b.fetch_add(bytes as u64, Relaxed);
    }

    pub fn snapshot() -> Stats {
        let get = |c: &AtomicU64| c.load(Relaxed);
        Stats {
            handled: get(&HANDLED),
            handled_bytes: get(&HANDLED_BYTES),
            #[cfg(target_os = "linux")]
            resident: get(&RESIDENT),
            #[cfg(target_os = "linux")]
            resident_bytes: get(&RESIDENT_BYTES),
            failed: get(&FAILED),
            failed_bytes: get(&FAILED_BYTES),
            file_bytes: get(&FILE_BYTES),
            #[cfg(target_os = "linux")]
            mapped_bytes: get(&MAPPED_BYTES),
            wall_ns: get(&WALL_NS),
            thread_ns: get(&THREAD_NS),
            ..Stats::default()
        }
    }
}

/// The builder of the extra reader threads; the tests can make every spawn fail.
#[cfg(any(target_os = "linux", windows))]
fn reader_thread() -> std::thread::Builder {
    let builder = std::thread::Builder::new();
    // A stack no system can reserve.
    #[cfg(test)]
    if NO_THREADS.load(std::sync::atomic::Ordering::Relaxed) {
        return builder.stack_size(1 << (usize::BITS - 2));
    }
    builder
}
#[cfg(test)]
static NO_THREADS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The counters of `copy` so far; all zero where it does nothing.
#[allow(clippy::needless_update)]
pub fn stats() -> Stats {
    #[cfg(any(target_os = "linux", windows))]
    return count::snapshot();
    #[cfg(not(any(target_os = "linux", windows)))]
    Stats::default()
}

/// Bytes per read.
#[cfg(any(target_os = "linux", windows))]
const CHUNK: usize = 2 << 20;

#[cfg(target_os = "linux")]
mod imp {
    use super::{count, CHUNK};
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock, RwLock};
    use std::time::Instant;

    const PAGE: usize = 4096;
    const THREADS: usize = 4;

    struct Map {
        start: usize,
        len: usize,
        file: File,
        /// The same file opened past the page cache; `None` when it fits in RAM or the file system cannot do it.
        direct: OnceLock<Option<File>>,
    }

    static MAPS: RwLock<Vec<Arc<Map>>> = RwLock::new(Vec::new());

    fn enabled() -> bool {
        static V: OnceLock<bool> = OnceLock::new();
        *V.get_or_init(|| std::env::var("OCAK_COLD_READ").as_deref() != Ok("0"))
    }

    fn available_ram() -> Option<u64> {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = t.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
        Some(kb.trim().trim_end_matches("kB").trim().parse::<u64>().ok()? * 1024)
    }

    impl Map {
        /// Whether the file is too large to be worth keeping in the page cache: more than 60 % of the free RAM.
        fn direct(&self) -> Option<&File> {
            self.direct
                .get_or_init(|| {
                    if available_ram().is_none_or(|a| self.len as u64 <= a / 10 * 6) {
                        return None;
                    }
                    // Through /proc, so it is the same file even when the path was replaced meanwhile.
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(format!("/proc/self/fd/{}", self.file.as_raw_fd()))
                        .ok()
                })
                .as_ref()
        }

        /// True when nearly all pages of the range are in the page cache.
        fn resident(&self, off: usize, n: usize) -> bool {
            let first = off / PAGE * PAGE;
            let pages = (off + n - first).div_ceil(PAGE);
            let mut v = vec![0u8; pages];
            // SAFETY: a page-aligned range inside the live mapping, one result byte per page.
            let r = unsafe { libc::mincore((self.start + first) as *mut libc::c_void, off + n - first, v.as_mut_ptr().cast()) };
            r != 0 || v.iter().filter(|&&b| b & 1 != 0).count() * 8 >= pages * 7
        }
    }

    /// Keeps a mapping known to `copy`; forgets it on drop.
    pub struct Registration(Arc<Map>);

    impl Registration {
        pub fn new(map: &[u8], file: File) -> Option<Self> {
            // The page size `resident` and `O_DIRECT` count with.
            // SAFETY: sysconf has no preconditions.
            if !enabled() || unsafe { libc::sysconf(libc::_SC_PAGESIZE) } != PAGE as libc::c_long {
                return None;
            }
            let m = Arc::new(Map {
                start: map.as_ptr() as usize,
                len: map.len(),
                file,
                direct: OnceLock::new(),
            });
            MAPS.write().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&m));
            Some(Self(m))
        }

        /// See `Map::direct`.
        pub fn past_page_cache(&self) -> bool {
            self.0.direct().is_some()
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            MAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|m| !Arc::ptr_eq(m, &self.0));
        }
    }

    /// Page-aligned scratch memory for `O_DIRECT`.
    struct Bounce(*mut u8, std::alloc::Layout);
    impl Bounce {
        fn new() -> Option<Self> {
            let l = std::alloc::Layout::from_size_align(CHUNK + 2 * PAGE, PAGE).ok()?;
            // SAFETY: the size is not zero.
            let p = unsafe { std::alloc::alloc_zeroed(l) };
            (!p.is_null()).then_some(Self(p, l))
        }
    }
    impl Drop for Bounce {
        fn drop(&mut self) {
            // SAFETY: allocated in `new` with this layout.
            unsafe { std::alloc::dealloc(self.0, self.1) }
        }
    }

    /// One part of the file into `dst`; false when it could not be read.
    ///
    /// # Safety
    /// `dst` must be valid for `n` bytes.
    unsafe fn read_part(m: &Map, off: usize, dst: *mut u8, n: usize, bounce: &mut Option<Bounce>) -> bool {
        let Some(d) = m.direct() else {
            let ok = m.file.read_exact_at(std::slice::from_raw_parts_mut(dst, n), off as u64).is_ok();
            if ok {
                count::FILE_BYTES.fetch_add(n as u64, Ordering::Relaxed);
            }
            return ok;
        };
        if bounce.is_none() {
            *bounce = Bounce::new();
        }
        let Some(b) = bounce.as_ref() else { return false };
        let first = off / PAGE * PAGE;
        let want = off + n - first;
        let buf = std::slice::from_raw_parts_mut(b.0, want.next_multiple_of(PAGE));
        let mut got = 0;
        while got < want {
            match d.read_at(&mut buf[got..], (first + got) as u64) {
                Ok(0) | Err(_) => return false,
                Ok(r) => {
                    got += r;
                    count::FILE_BYTES.fetch_add(r as u64, Ordering::Relaxed);
                }
            }
            // A short read that is not at the end of the file and not aligned cannot be continued.
            if got < want && got % PAGE != 0 {
                return false;
            }
        }
        std::ptr::copy_nonoverlapping(b.0.add(off - first), dst, n);
        true
    }

    /// See `super::copy`. Synchronous and not cancellable: it returns only once every reader has stopped.
    pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) -> bool {
        if n < CHUNK / 2 {
            return false;
        }
        let s = src as usize;
        let map = {
            let maps = MAPS.read().unwrap_or_else(|e| e.into_inner());
            maps.iter().find(|m| s >= m.start && s + n <= m.start + m.len).cloned()
        };
        let Some(m) = map else { return false };
        let base = s - m.start;
        // Reads end on multiples of the chunk size in the file, which keeps them aligned.
        let first_end = (base / CHUNK + 1) * CHUNK;
        let mut parts = vec![(base, first_end.min(base + n))];
        while let Some(&(_, e)) = parts.last().filter(|p| p.1 < base + n) {
            parts.push((e, (e + CHUNK).min(base + n)));
        }
        if parts.iter().all(|&(a, b)| m.resident(a, b - a)) {
            count::RESIDENT.fetch_add(1, Ordering::Relaxed);
            count::RESIDENT_BYTES.fetch_add(n as u64, Ordering::Relaxed);
            return false; // in memory: the caller's plain copy is faster
        }
        let t0 = Instant::now();
        let (next, ok) = (AtomicUsize::new(0), AtomicBool::new(true));
        let dst = dst as usize;
        let work = || {
            let w0 = Instant::now();
            let mut bounce = None;
            // After a failure the caller copies the whole range again, so the other threads stop too.
            while ok.load(Ordering::Relaxed) {
                let Some(&(a, b)) = parts.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    break;
                };
                let to = (dst + a - base) as *mut u8;
                // SAFETY: disjoint parts of the caller's buffers.
                unsafe {
                    if m.resident(a, b - a) {
                        std::ptr::copy_nonoverlapping((m.start + a) as *const u8, to, b - a);
                        count::MAPPED_BYTES.fetch_add((b - a) as u64, Ordering::Relaxed);
                    } else if !read_part(&m, a, to, b - a, &mut bounce) {
                        ok.store(false, Ordering::Relaxed);
                    }
                }
            }
            count::since(&count::THREAD_NS, w0);
        };
        std::thread::scope(|sc| {
            for _ in 1..THREADS.min(parts.len()) {
                // Without another thread those that run take all the parts.
                if super::reader_thread().spawn_scoped(sc, work).is_err() {
                    break;
                }
            }
            work();
        });
        let ok = ok.into_inner();
        count::end(ok, n, t0);
        ok
    }
}

#[cfg(windows)]
mod imp {
    use super::{count, CHUNK};
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::fs::FileExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
    use std::time::{Duration, Instant};

    const PAGE: usize = 4096;
    /// Largest sector size handled; a drive that reports more is read through the file cache.
    const MAX_SECTOR: usize = 64 << 10;
    const THREADS: usize = 4;
    /// Bytes per read past the file cache. Windows runs such reads of a file that is also mapped one after another, whatever
    /// the number of handles, so they are larger (4.2 GB/s with 2 MiB, 5.7 with 8 MiB on a 7.4 GB/s drive).
    const DIRECT_CHUNK: usize = 8 << 20;

    struct Map {
        start: usize,
        len: usize,
        file: File,
        /// The drive's sector size when the file is read past the file cache; `None` when it fits in RAM or the file
        /// system does not tell the size.
        direct: OnceLock<Option<usize>>,
        /// Idle readers, only while a `KeepReaders` lives. Each thread takes its own: Windows runs the reads of one
        /// synchronous handle one after another.
        readers: Mutex<Vec<Reader>>,
    }

    static MAPS: RwLock<Vec<Arc<Map>>> = RwLock::new(Vec::new());

    /// How many `KeepReaders` live.
    static KEEP: AtomicUsize = AtomicUsize::new(0);

    /// End of the last `release_mapped`, and how long it took.
    static RELEASED: Mutex<Option<(Instant, Duration)>> = Mutex::new(None);

    /// `OCAK_COLD_READ`: `0` is off, `direct` reads past the file cache whatever the free RAM.
    fn setting() -> &'static str {
        static V: OnceLock<String> = OnceLock::new();
        V.get_or_init(|| std::env::var("OCAK_COLD_READ").unwrap_or_default())
    }

    fn available_ram() -> Option<u64> {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            rest: [u64; 5],
        }
        extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            rest: [0; 5],
        };
        // SAFETY: `st` is a correctly sized, initialised MEMORYSTATUSEX with `length` set.
        (unsafe { GlobalMemoryStatusEx(&mut st) } != 0).then_some(st.avail_phys)
    }

    /// The sector size that reads past the file cache must be aligned to (the physical one, a multiple of the logical one).
    pub(super) fn sector_size(file: &File) -> Option<usize> {
        const FILE_STORAGE_INFO: i32 = 16;
        #[repr(C)]
        #[derive(Default)]
        struct FileStorageInfo {
            logical: u32,
            physical_for_atomicity: u32,
            physical_for_performance: u32,
            effective_physical_for_atomicity: u32,
            flags: u32,
            offset_for_sector_alignment: u32,
            offset_for_partition_alignment: u32,
        }
        extern "system" {
            fn GetFileInformationByHandleEx(file: *mut c_void, class: i32, info: *mut c_void, size: u32) -> i32;
        }
        let mut i = FileStorageInfo::default();
        let size = std::mem::size_of::<FileStorageInfo>() as u32;
        // SAFETY: an open handle and a FILE_STORAGE_INFO of the given size.
        if unsafe { GetFileInformationByHandleEx(file.as_raw_handle(), FILE_STORAGE_INFO, (&raw mut i).cast(), size) } == 0 {
            return None;
        }
        let s = i.logical.max(i.physical_for_performance) as usize;
        (i.logical != 0 && s.is_power_of_two() && s <= MAX_SECTOR).then_some(s)
    }

    /// A handle of its own on the same file, even when the path was replaced meanwhile.
    fn reopen(file: &File, direct: bool) -> Option<File> {
        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_SHARE_ALL: u32 = 7;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        extern "system" {
            fn ReOpenFile(file: *mut c_void, access: u32, share: u32, flags: u32) -> *mut c_void;
        }
        let flags = if direct { FILE_FLAG_NO_BUFFERING } else { 0 };
        // SAFETY: an open handle; the result is checked, then owned by the `File`.
        unsafe {
            let h = ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_ALL, flags);
            (h as isize != -1 && !h.is_null()).then(|| File::from_raw_handle(h))
        }
    }

    /// A handle and an aligned buffer, for one thread at a time.
    struct Reader {
        file: File,
        align: usize,
        buf: *mut u8,
        layout: std::alloc::Layout,
    }
    // SAFETY: `buf` is owned by the reader and only used through `&mut self`.
    unsafe impl Send for Reader {}

    impl Reader {
        fn new(m: &Map) -> Option<Self> {
            let sector = m.direct();
            let align = sector.unwrap_or(PAGE);
            let file = reopen(&m.file, sector.is_some())?;
            let layout = std::alloc::Layout::from_size_align(m.chunk() + 2 * align, align).ok()?;
            // SAFETY: the size is not zero.
            let buf = unsafe { std::alloc::alloc_zeroed(layout) };
            (!buf.is_null()).then_some(Self { file, align, buf, layout })
        }

        /// Part of the file (`Map::chunk` bytes at most) into `dst`; false when it could not be read. Always through the buffer:
        /// `dst` may be memory of the GPU, which is not aligned and which the system might refuse to read into.
        ///
        /// # Safety
        /// `dst` must be valid for `n` bytes.
        unsafe fn read(&mut self, off: usize, dst: *mut u8, n: usize) -> bool {
            let first = off / self.align * self.align;
            let want = off + n - first;
            let size = want.next_multiple_of(self.align);
            debug_assert!(size <= self.layout.size());
            let buf = std::slice::from_raw_parts_mut(self.buf, size);
            let mut got = 0;
            while got < want {
                match self.file.seek_read(&mut buf[got..], (first + got) as u64) {
                    Ok(0) | Err(_) => return false,
                    Ok(r) => {
                        got += r;
                        count::FILE_BYTES.fetch_add(r as u64, Ordering::Relaxed);
                    }
                }
                // A short read that is not at the end of the file and not aligned cannot be continued.
                if got < want && got % self.align != 0 {
                    return false;
                }
            }
            std::ptr::copy_nonoverlapping(self.buf.add(off - first), dst, n);
            true
        }
    }
    impl Drop for Reader {
        fn drop(&mut self) {
            // SAFETY: allocated in `new` with this layout.
            unsafe { std::alloc::dealloc(self.buf, self.layout) }
        }
    }

    impl Map {
        /// Whether the file is too large to be worth keeping in the file cache: more than 60 % of the free RAM.
        fn direct(&self) -> Option<usize> {
            *self.direct.get_or_init(|| {
                if setting() == "0" {
                    return None;
                }
                if setting() != "direct" && available_ram().is_none_or(|a| self.len as u64 <= a / 10 * 6) {
                    return None;
                }
                sector_size(&self.file)
            })
        }

        fn idle(&self) -> MutexGuard<'_, Vec<Reader>> {
            self.readers.lock().unwrap_or_else(|e| e.into_inner())
        }

        /// Bytes per read.
        fn chunk(&self) -> usize {
            if self.direct().is_some() {
                DIRECT_CHUNK
            } else {
                CHUNK
            }
        }
    }

    /// Keeps a mapping known to `copy`; forgets it on drop.
    pub struct Registration(Arc<Map>);

    impl Registration {
        pub fn new(map: &[u8], file: File) -> Option<Self> {
            // Also with `OCAK_COLD_READ=0`, which only turns `copy` off: the list says which files are mapped.
            Some(Self::with(map, file, OnceLock::new()))
        }

        pub(super) fn with(map: &[u8], file: File, direct: OnceLock<Option<usize>>) -> Self {
            let m = Arc::new(Map {
                start: map.as_ptr() as usize,
                len: map.len(),
                file,
                direct,
                readers: Mutex::new(Vec::new()),
            });
            MAPS.write().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&m));
            Self(m)
        }

        /// See `Map::direct`. False when `copy` is off.
        pub fn past_page_cache(&self) -> bool {
            KEEP.load(Ordering::SeqCst) > 0 && self.0.direct().is_some()
        }

        #[cfg(test)]
        pub(super) fn idle_readers(&self) -> usize {
            self.0.idle().len()
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            MAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|m| !Arc::ptr_eq(m, &self.0));
        }
    }

    /// See `super::copy`. Synchronous and not cancellable: it returns only once every reader has stopped.
    pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) -> bool {
        if n < CHUNK / 2 || KEEP.load(Ordering::SeqCst) == 0 || setting() == "0" {
            return false;
        }
        let s = src as usize;
        let map = {
            let maps = MAPS.read().unwrap_or_else(|e| e.into_inner());
            maps.iter().find(|m| s >= m.start && s + n <= m.start + m.len).cloned()
        };
        let Some(m) = map else { return false };
        let (base, chunk) = (s - m.start, m.chunk());
        // Reads end on multiples of the chunk size in the file, which keeps them aligned.
        let first_end = (base / chunk + 1) * chunk;
        let mut parts = vec![(base, first_end.min(base + n))];
        while let Some(&(_, e)) = parts.last().filter(|p| p.1 < base + n) {
            parts.push((e, (e + chunk).min(base + n)));
        }
        let (next, ok) = (AtomicUsize::new(0), AtomicBool::new(true));
        let dst = dst as usize;
        let t0 = Instant::now();
        let work = || {
            let w0 = Instant::now();
            let idle = m.idle().pop();
            let Some(mut r) = idle.or_else(|| Reader::new(&m)) else {
                ok.store(false, Ordering::Relaxed);
                return;
            };
            // After a failure the caller copies the whole range again, so the other threads stop too.
            while ok.load(Ordering::Relaxed) {
                let Some(&(a, b)) = parts.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    break;
                };
                // SAFETY: disjoint parts of the caller's buffers.
                if !unsafe { r.read(a, (dst + a - base) as *mut u8, b - a) } {
                    ok.store(false, Ordering::Relaxed);
                    // A reader whose read failed is not kept.
                    count::since(&count::THREAD_NS, w0);
                    return;
                }
            }
            count::since(&count::THREAD_NS, w0);
            // Checked under the lock, so that the end of the last `KeepReaders` also frees this one.
            let mut idle = m.idle();
            if KEEP.load(Ordering::SeqCst) > 0 {
                idle.push(r);
            }
        };
        std::thread::scope(|sc| {
            for _ in 1..THREADS.min(parts.len()) {
                // Without another thread those that run take all the parts.
                if super::reader_thread().spawn_scoped(sc, work).is_err() {
                    break;
                }
            }
            work();
        });
        let ok = ok.into_inner();
        count::end(ok, n, t0);
        ok
    }

    /// See `super::keep_readers`.
    pub fn keep_readers(on: bool) {
        if on {
            KEEP.fetch_add(1, Ordering::SeqCst);
        } else if KEEP.fetch_sub(1, Ordering::SeqCst) == 1 {
            for m in MAPS.read().unwrap_or_else(|e| e.into_inner()).iter() {
                m.idle().clear();
            }
        }
    }

    /// See `super::release_mapped`.
    pub fn release_mapped() -> bool {
        extern "system" {
            fn VirtualUnlock(address: *const c_void, size: usize) -> i32;
        }
        /// A call may stop at a page that is not in memory, so a large range goes in pieces.
        const PIECE: usize = 1 << 20;
        let mut last = RELEASED.lock().unwrap_or_else(|e| e.into_inner());
        // Held to the end: a file cannot be unmapped meanwhile.
        let maps = MAPS.read().unwrap_or_else(|e| e.into_inner());
        // Pages still in use have to be mapped again one by one, so not often; and at most 5 % of the time on a slow PC.
        let pause = |took: Duration| (took * 20).max(Duration::from_secs(60));
        if maps.is_empty() || last.is_some_and(|(at, took)| at.elapsed() < pause(took)) {
            return false;
        }
        let t0 = Instant::now();
        for m in maps.iter() {
            for at in (0..m.len).step_by(PIECE) {
                // SAFETY: a range inside a live read-only mapping. Nothing locks it, so the call fails with
                // ERROR_NOT_LOCKED, and as documented takes the pages out of the working set.
                unsafe { VirtualUnlock((m.start + at) as *const _, PIECE.min(m.len - at)) };
            }
        }
        *last = Some((Instant::now(), t0.elapsed()));
        true
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod imp {
    pub struct Registration(());
    impl Registration {
        pub fn new(_: &[u8], _: std::fs::File) -> Option<Self> {
            None
        }
        pub fn past_page_cache(&self) -> bool {
            let () = self.0;
            false
        }
    }
    pub unsafe fn copy(_: *const u8, _: *mut u8, _: usize) -> bool {
        false
    }
}

pub(crate) use imp::Registration;

/// Copies `n` bytes from a mapped model file to `dst`, reading the parts that are not in memory directly from the file.
/// False when it did not do the whole copy (not a model file, already in memory, a read error): the caller then copies
/// from the mapping as usual.
///
/// # Safety
/// As for `std::ptr::copy_nonoverlapping`.
pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) -> bool {
    imp::copy(src, dst, n)
}

/// See `keep_readers`.
#[must_use]
pub struct KeepReaders(());

/// Windows: `copy` only works until the result is dropped, and keeps its file handles and read buffers (8 MiB each past the
/// file cache) from one call to the next. Held while a model loads on Vulkan. Elsewhere it does nothing.
pub fn keep_readers() -> KeepReaders {
    #[cfg(windows)]
    imp::keep_readers(true);
    KeepReaders(())
}

impl Drop for KeepReaders {
    fn drop(&mut self) {
        #[cfg(windows)]
        imp::keep_readers(false);
        if std::env::var("OCAK_LOAD_STATS").is_ok_and(|v| v != "0") {
            eprintln!("ocak: cold read (cumulative): {:?}", stats());
        }
    }
}

/// Windows: takes the pages of all mapped model files out of this process's working set, where they do not count as
/// available memory. They stay cached and come back on the next access without a read, unless something else needed the
/// RAM. True when it did so; elsewhere, where cached file pages count as available anyway, it does nothing.
pub fn release_mapped() -> bool {
    #[cfg(windows)]
    return imp::release_mapped();
    #[cfg(not(windows))]
    false
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn cold_reads_give_the_mapped_bytes() {
        let path = std::env::temp_dir().join(format!("ocak-coldread-{}", std::process::id()));
        let data: Vec<u8> = (0..(9 << 20) + 1234u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let fd = file.as_raw_fd();
        let reg = Registration::new(&map, file);
        for (off, n) in [
            (0, data.len()),
            (77, 5 << 20),
            (4096, 4 << 20),
            ((3 << 20) + 5, data.len() - (3 << 20) - 5),
        ] {
            unsafe {
                libc::fsync(fd);
                libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
            }
            let mut out = vec![0u8; n];
            // SAFETY: both ranges are valid for `n` bytes.
            if unsafe { copy(map.as_ptr().add(off), out.as_mut_ptr(), n) } {
                assert!(out == data[off..off + n], "{off} {n}");
            }
        }
        // Not a registered file, and a small piece: left to the caller.
        let mut out = vec![0u8; 4 << 20];
        assert!(!unsafe { copy(data.as_ptr(), out.as_mut_ptr(), out.len()) });
        assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), 1000) });
        drop(reg);
        assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) });
        std::fs::remove_file(&path).unwrap();
    }

    /// The registered file ends before the mapped range does: the parts past its end cannot be read, `copy` gives the
    /// whole range back and counts it as failed.
    #[test]
    fn a_read_past_the_end_is_given_back_to_the_caller() {
        let dir = std::env::temp_dir();
        let (long, short) = (
            dir.join(format!("ocak-coldread-long-{}", std::process::id())),
            dir.join(format!("ocak-coldread-short-{}", std::process::id())),
        );
        let data = vec![3u8; 9 << 20];
        std::fs::write(&long, &data).unwrap();
        std::fs::write(&short, &data[..(3 << 20) + 100]).unwrap();
        let file = std::fs::File::open(&long).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        // SAFETY: an open descriptor.
        unsafe {
            libc::fsync(file.as_raw_fd());
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        let reg = Registration::new(&map, std::fs::File::open(&short).unwrap());
        let before = stats();
        let mut out = vec![0u8; data.len()];
        // SAFETY: both ranges are valid for this length.
        let done = unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) };
        let after = stats();
        assert!(!done);
        // Failed, unless the system kept the long file's pages (then nothing was read at all). Other tests may count
        // copies of their own in between.
        assert!(
            after.failed > before.failed || after.resident > before.resident,
            "{before:?} {after:?}"
        );
        eprintln!(
            "short file: failed {} resident {}",
            after.failed - before.failed,
            after.resident - before.resident
        );
        drop(reg);
        std::fs::remove_file(&long).unwrap();
        std::fs::remove_file(&short).unwrap();
    }

    /// With no thread to spare the calling one reads every part: same bytes, nothing left behind.
    #[test]
    fn cold_read_without_extra_threads_reads_everything() {
        assert!(reader_thread().spawn(|| ()).is_ok());
        let path = std::env::temp_dir().join(format!("ocak-coldread-alone-{}", std::process::id()));
        let data: Vec<u8> = (0..(9u32 << 20)).map(|i| (i.wrapping_mul(2654435761) >> 11) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        // SAFETY: an open descriptor.
        unsafe {
            libc::fsync(file.as_raw_fd());
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        let reg = Registration::new(&map, std::fs::File::open(&path).unwrap());
        NO_THREADS.store(true, std::sync::atomic::Ordering::Relaxed);
        let refused = reader_thread().spawn(|| ()).is_err();
        let mut out = vec![0u8; data.len()];
        // SAFETY: both ranges are valid for this length.
        let done = unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) };
        NO_THREADS.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(refused);
        assert!(!done || out == data);
        eprintln!("without extra threads: read from the file = {done}");
        drop(reg);
        std::fs::remove_file(&path).unwrap();
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;
    use std::fs::File;
    use std::os::windows::fs::OpenOptionsExt;
    use std::path::PathBuf;
    use std::sync::OnceLock;

    /// Deleted on drop, also when the test fails.
    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            Self(std::env::temp_dir().join(format!("ocak-coldread-{name}-{}", std::process::id())))
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn bytes(n: u32) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect()
    }

    /// Held by every test here, as they change what is in this process's working set, which one of them measures.
    static WORKING_SET: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A test that failed while it held the lock must not fail the others.
    fn exclusive() -> std::sync::MutexGuard<'static, ()> {
        WORKING_SET.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mode(sector: Option<usize>) -> OnceLock<Option<usize>> {
        OnceLock::from(sector)
    }

    #[test]
    fn cold_reads_give_the_mapped_bytes() {
        let _alone = exclusive();
        let t = Temp::new("bytes");
        let data = bytes((17 << 20) + 1234);
        std::fs::write(&t.0, &data).unwrap();
        let sector = imp::sector_size(&File::open(&t.0).unwrap()).expect("sector size of the temporary directory's drive");
        for direct in [Some(sector), None] {
            let file = File::open(&t.0).unwrap();
            let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
            let reg = Registration::with(&map, file, mode(direct));
            let _load = keep_readers();
            assert_eq!(reg.past_page_cache(), direct.is_some());
            for (off, n) in [
                (0, data.len()),
                (77, 5 << 20),
                (4096, 4 << 20),
                ((8 << 20) - 1, (8 << 20) + 2),
                ((3 << 20) + 5, data.len() - (3 << 20) - 5),
                (data.len() - (1 << 20), 1 << 20),
            ] {
                let mut out = vec![0u8; n + 2];
                // SAFETY: both ranges are valid for `n` bytes.
                assert!(unsafe { copy(map.as_ptr().add(off), out.as_mut_ptr().add(1), n) }, "{off} {n}");
                assert!(out[1..=n] == map[off..off + n] && out[1..=n] == data[off..off + n], "{off} {n}");
                assert!(out[0] == 0 && out[n + 1] == 0, "wrote outside: {off} {n}");
            }
            // Not a registered file, and a small piece: left to the caller.
            let mut out = vec![0u8; 4 << 20];
            assert!(!unsafe { copy(data.as_ptr(), out.as_mut_ptr(), out.len()) });
            assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), 1000) });
            drop(reg);
            assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) });
        }
    }

    /// Outside a load `copy` leaves the work to the caller and makes no reader. During one, handles and buffers stay from
    /// one copy to the next; none is left after it.
    #[test]
    fn readers_live_only_during_a_load() {
        let _alone = exclusive();
        let t = Temp::new("readers");
        let data = bytes(17 << 20);
        std::fs::write(&t.0, &data).unwrap();
        for direct in [imp::sector_size(&File::open(&t.0).unwrap()), None] {
            let file = File::open(&t.0).unwrap();
            let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
            let reg = Registration::with(&map, file, mode(direct));
            let read = || {
                let mut out = vec![0u8; data.len()];
                // SAFETY: both ranges are valid for this length.
                assert!(unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) });
                assert!(out == data);
                reg.idle_readers()
            };
            let left_to_the_caller = || {
                let mut out = vec![0u8; data.len()];
                // SAFETY: as above.
                assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) });
                assert!(out.iter().all(|&b| b == 0));
                assert!(!reg.past_page_cache());
                assert_eq!(reg.idle_readers(), 0);
            };
            left_to_the_caller();
            let load = keep_readers();
            assert!((1..=4).contains(&read()));
            // A second load at the same time, such as a draft model: the last one to end frees them.
            let draft = keep_readers();
            assert!((1..=4).contains(&read()));
            drop(draft);
            assert!((1..=4).contains(&reg.idle_readers()));
            drop(load);
            left_to_the_caller();
        }
    }

    #[test]
    fn read_errors_are_left_to_the_caller() {
        let _alone = exclusive();
        let (long, short) = (Temp::new("long"), Temp::new("short"));
        let data = bytes(6 << 20);
        std::fs::write(&long.0, &data).unwrap();
        std::fs::write(&short.0, &data[..(3 << 20) + 100]).unwrap();
        let map = unsafe { memmap2::Mmap::map(&File::open(&long.0).unwrap()).unwrap() };
        let mut out = vec![0u8; data.len()];
        let _load = keep_readers();
        for direct in [imp::sector_size(&File::open(&long.0).unwrap()), None] {
            // The file ends before the range does.
            let reg = Registration::with(&map, File::open(&short.0).unwrap(), mode(direct));
            assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) });
            drop(reg);
            // A file that cannot be opened a second time.
            let alone = std::fs::OpenOptions::new().read(true).share_mode(0).open(&short.0).unwrap();
            let reg = Registration::with(&map, alone, mode(direct));
            assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), 2 << 20) });
            drop(reg);
        }
    }

    fn working_set() -> usize {
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            size: u32,
            page_faults: u32,
            // Peak working set, working set, four pool figures, page file use and its peak.
            v: [usize; 8],
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut std::ffi::c_void, out: *mut Counters, size: u32) -> i32;
        }
        let size = std::mem::size_of::<Counters>() as u32;
        let mut c = Counters {
            size,
            ..Default::default()
        };
        // SAFETY: `c` is a PROCESS_MEMORY_COUNTERS of `size` bytes.
        assert!(unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size) } != 0);
        c.v[1]
    }

    /// The pages leave the working set, also around parts of the file that were never read, and can be read again.
    #[test]
    fn mapped_pages_leave_the_working_set() {
        const MB: usize = 1 << 20;
        let _alone = exclusive();
        let t = Temp::new("release");
        std::fs::write(&t.0, vec![7u8; 256 * MB]).unwrap();
        let file = File::open(&t.0).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let reg = Registration::new(&map, file);
        let read = || -> usize {
            let parts = (0..256).filter(|mb| mb % 3 != 1);
            parts
                .flat_map(|mb| (0..MB).step_by(4096).map(move |i| mb * MB + i))
                .map(|i| map[i] as usize)
                .sum()
        };
        let sum = read();
        let before = working_set();
        assert!(release_mapped());
        let after = working_set();
        assert!(before > after + 150 * MB, "working set {} MiB -> {} MiB", before / MB, after / MB);
        assert_eq!(read(), sum);
        drop(reg);
        drop(map);
    }
}
