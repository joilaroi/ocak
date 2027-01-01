//! Allocates the next buffers on a thread of its own while the caller fills the current ones. Windows takes about as long
//! to allocate host memory for the GPU as to read the weights that go into it from an NVMe drive.
//! `OCAK_ALLOC_AHEAD=0` turns it off (the caller then allocates every buffer itself).
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

struct State<T> {
    /// Allocated and not taken yet, with their sizes.
    ready: VecDeque<(u64, T)>,
    /// Bytes in `ready`, the allocation in progress included.
    ahead: u64,
    /// Every size is allocated, an allocation failed, or nobody wants more.
    done: bool,
    /// The thread has ended and freed everything it will not hand out: no allocation or release of its is in progress.
    exited: bool,
}

struct Shared<T> {
    state: Mutex<State<T>>,
    changed: Condvar,
}

impl<T> Shared<T> {
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Ends the allocations and frees what was not taken. Under the lock, although freeing a buffer may wait for the
    /// GPU: a taker that finds the queue empty must find these gone, whoever is freeing them, and would wait anyway.
    fn stop(&self) {
        let mut s = self.lock();
        s.done = true;
        s.ready.clear();
        drop(s);
        self.changed.notify_all();
    }

    /// Waits for the thread to end, so that a caller that goes on to allocate itself does not do so while the thread
    /// still holds, allocates or frees buffers. Only after `done`.
    fn settle(&self) {
        let mut s = self.lock();
        while !s.exited {
            s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Marks the thread's end, also when `alloc` panics: `take` must not wait for a thread that is gone.
struct Exit<T>(Arc<Shared<T>>);

impl<T> Drop for Exit<T> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop();
        }
        let mut s = self.0.lock();
        s.done = true;
        s.exited = true;
        drop(s);
        self.0.changed.notify_all();
    }
}

pub(crate) struct AllocAhead<T> {
    shared: Arc<Shared<T>>,
    thread: Option<JoinHandle<()>>,
    /// For `OCAK_LOAD_STATS`: what `take` handed out, and how long it waited for it.
    taken: AtomicU64,
    taken_bytes: AtomicU64,
    wait_ns: AtomicU64,
}

fn switched_off(setting: Option<&str>) -> bool {
    setting == Some("0")
}

impl<T: Send + 'static> AllocAhead<T> {
    /// Starts allocating `sizes` in this order, at most `limit` bytes ahead of `take` (one buffer when it is larger).
    /// `None` when it is switched off or the thread cannot be started.
    pub(crate) fn start(sizes: Vec<u64>, limit: u64, alloc: impl Fn(u64) -> Option<T> + Send + 'static) -> Option<Self> {
        if switched_off(std::env::var("OCAK_ALLOC_AHEAD").ok().as_deref()) {
            return None;
        }
        Self::start_on(std::thread::Builder::new(), sizes, limit, alloc)
    }

    /// `start` on a given thread builder (the tests make the spawn fail).
    fn start_on(
        builder: std::thread::Builder,
        sizes: Vec<u64>,
        limit: u64,
        alloc: impl Fn(u64) -> Option<T> + Send + 'static,
    ) -> Option<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                ready: VecDeque::new(),
                ahead: 0,
                done: false,
                exited: false,
            }),
            changed: Condvar::new(),
        });
        let sh = Arc::clone(&shared);
        let work = move || {
            // First local, so dropped after every buffer this thread still owns.
            let _exit = Exit(Arc::clone(&sh));
            for size in sizes {
                {
                    let mut s = sh.lock();
                    while !s.done && s.ahead > 0 && s.ahead.checked_add(size).is_none_or(|n| n > limit) {
                        s = sh.changed.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                    if s.done {
                        return;
                    }
                    s.ahead += size;
                }
                let Some(b) = alloc(size) else {
                    // The allocator has logged its own cause; this says who asked and what follows.
                    eprintln!("ocak: alloc-ahead: allocation of {size} bytes failed; the caller allocates from here on");
                    return sh.stop();
                };
                let mut s = sh.lock();
                if s.done {
                    drop(s);
                    return; // frees `b`
                }
                s.ready.push_back((size, b));
                drop(s);
                sh.changed.notify_all();
            }
        };
        let thread = builder.name("alloc-ahead".into()).spawn(work).ok()?;
        Some(Self {
            shared,
            thread: Some(thread),
            taken: AtomicU64::new(0),
            taken_bytes: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
        })
    }

    /// The next buffer, which must be of `size` bytes; waits for it. `None` when the caller has to allocate it: all were
    /// taken, or an allocation failed (then the buffers allocated ahead are freed and every later call gives `None`).
    /// A `None` comes only after the thread has ended, with nothing of its still allocated.
    pub(crate) fn take(&self, size: u64) -> Option<T> {
        let t0 = std::time::Instant::now();
        let mut s = self.shared.lock();
        while s.ready.is_empty() && !s.done {
            s = self.shared.changed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        self.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        if s.ready.front().is_none_or(|b| b.0 != size) {
            drop(s);
            self.shared.stop();
            self.shared.settle();
            return None;
        }
        let (_, b) = s.ready.pop_front()?;
        s.ahead -= size;
        self.taken.fetch_add(1, Relaxed);
        self.taken_bytes.fetch_add(size, Relaxed);
        drop(s);
        self.shared.changed.notify_all();
        Some(b)
    }
}

impl<T> Drop for AllocAhead<T> {
    fn drop(&mut self) {
        self.shared.stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if std::env::var("OCAK_LOAD_STATS").is_ok_and(|v| v != "0") {
            eprintln!(
                "ocak: alloc-ahead: {} buffers, {} bytes handed out, waited {} ms",
                self.taken.load(Relaxed),
                self.taken_bytes.load(Relaxed),
                self.wait_ns.load(Relaxed) / 1_000_000
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::SeqCst;
    use std::time::{Duration, Instant};

    /// Counts the bytes allocated and not freed, and the most there ever were.
    #[derive(Default)]
    struct Count {
        live: AtomicU64,
        most: AtomicU64,
    }
    struct Buf(u64, Arc<Count>);
    impl Drop for Buf {
        fn drop(&mut self) {
            self.1.live.fetch_sub(self.0, SeqCst);
        }
    }
    fn alloc(c: &Arc<Count>, size: u64) -> Buf {
        let live = c.live.fetch_add(size, SeqCst) + size;
        c.most.fetch_max(live, SeqCst);
        Buf(size, Arc::clone(c))
    }
    fn wait_for(what: impl Fn() -> bool) {
        let t = Instant::now();
        while !what() {
            assert!(t.elapsed() < Duration::from_secs(10), "timed out");
            std::thread::yield_now();
        }
    }

    #[test]
    fn alloc_ahead_keeps_the_order_and_the_limit() {
        let c = Arc::new(Count::default());
        let sizes: Vec<u64> = (0..50).map(|i| 60 + i % 3 * 20).chain([500, 70]).collect();
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(sizes.clone(), 256, move |n| Some(alloc(&c2, n))).unwrap();
        for &n in &sizes {
            let b = a.take(n).expect("allocated ahead");
            assert_eq!(b.0, n);
        }
        // One taken and at most 256 ahead, or a single one that is larger.
        assert!(c.most.load(SeqCst) <= 500 + 256, "{}", c.most.load(SeqCst));
        assert!(a.take(70).is_none());
        drop(a);
        assert_eq!(c.live.load(SeqCst), 0);
    }

    #[test]
    fn alloc_ahead_does_not_run_past_the_limit() {
        let c = Arc::new(Count::default());
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(vec![100; 10], 256, move |n| Some(alloc(&c2, n))).unwrap();
        wait_for(|| c.live.load(SeqCst) == 200);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(c.live.load(SeqCst), 200);
        // Dropped early, as when the load fails: the thread ends and nothing stays allocated.
        drop(a);
        assert_eq!(c.live.load(SeqCst), 0);
        assert_eq!(c.most.load(SeqCst), 200);
    }

    #[test]
    fn alloc_ahead_frees_everything_after_a_failure() {
        let c = Arc::new(Count::default());
        let (c2, calls) = (Arc::clone(&c), Arc::new(AtomicU64::new(0)));
        let calls2 = Arc::clone(&calls);
        let fail_third = move |n| (calls2.fetch_add(1, SeqCst) != 2).then(|| alloc(&c2, n));
        let a = AllocAhead::start(vec![100; 10], 1000, fail_third).unwrap();
        wait_for(|| calls.load(SeqCst) == 3 && c.live.load(SeqCst) == 0);
        assert!(a.take(100).is_none() && a.take(100).is_none());
        assert_eq!(calls.load(SeqCst), 3);
    }

    #[test]
    fn alloc_ahead_gives_up_on_another_size() {
        let c = Arc::new(Count::default());
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(vec![100; 4], 256, move |n| Some(alloc(&c2, n))).unwrap();
        assert!(a.take(90).is_none());
        assert!(a.take(100).is_none());
        drop(a);
        assert_eq!(c.live.load(SeqCst), 0);
    }

    #[test]
    fn alloc_ahead_off_setting() {
        assert!(switched_off(Some("0")));
        assert!(!switched_off(Some("1")) && !switched_off(Some("")) && !switched_off(None));
    }

    /// A `None` means nothing of the thread's is allocated, also while it was in the middle of an allocation.
    #[test]
    fn alloc_ahead_gives_none_only_once_nothing_is_in_flight() {
        let c = Arc::new(Count::default());
        let c2 = Arc::clone(&c);
        let slow = move |n| {
            let b = alloc(&c2, n);
            std::thread::sleep(Duration::from_millis(100));
            Some(b)
        };
        let a = AllocAhead::start(vec![100; 4], 1000, slow).unwrap();
        wait_for(|| c.live.load(SeqCst) == 100);
        // Another size while the first allocation is still running.
        assert!(a.take(90).is_none());
        assert_eq!(c.live.load(SeqCst), 0);
    }

    #[test]
    fn alloc_ahead_late_failure_frees_the_rest_before_none() {
        let c = Arc::new(Count::default());
        let (c2, calls) = (Arc::clone(&c), AtomicU64::new(0));
        let fail_last = move |n| (calls.fetch_add(1, SeqCst) != 3).then(|| alloc(&c2, n));
        let a = AllocAhead::start(vec![100; 4], 1000, fail_last).unwrap();
        let first = a.take(100);
        wait_for(|| a.shared.lock().exited);
        assert!(a.take(100).is_none());
        // Only what was handed out before the failure may still live.
        assert_eq!(c.live.load(SeqCst), first.map_or(0, |b| b.0));
    }

    #[test]
    fn alloc_ahead_does_not_hang_when_the_allocation_panics() {
        let c = Arc::new(Count::default());
        let (c2, calls) = (Arc::clone(&c), AtomicU64::new(0));
        let panic_second = move |n| {
            assert!(calls.fetch_add(1, SeqCst) == 0, "injected panic");
            Some(alloc(&c2, n))
        };
        let a = AllocAhead::start(vec![100; 3], 1000, panic_second).unwrap();
        wait_for(|| a.shared.lock().exited);
        assert!(a.take(100).is_none());
        assert_eq!(c.live.load(SeqCst), 0);
    }

    #[test]
    fn alloc_ahead_sizes_that_overflow_wait_instead_of_wrapping() {
        let a = AllocAhead::start(vec![u64::MAX - 1, 5, 7], u64::MAX, Some).unwrap();
        wait_for(|| a.shared.lock().ahead == u64::MAX - 1);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(a.shared.lock().ready.len(), 1);
        for n in [u64::MAX - 1, 5, 7] {
            assert_eq!(a.take(n), Some(n));
        }
        assert!(a.take(1).is_none());
    }

    #[test]
    fn alloc_ahead_survives_concurrent_takes_and_drop() {
        for round in 0..50 {
            let c = Arc::new(Count::default());
            let c2 = Arc::clone(&c);
            let a = AllocAhead::start(vec![8; 64], 24, move |n| Some(alloc(&c2, n))).unwrap();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    sc.spawn(|| (0..round % 20).for_each(|_| drop(a.take(8))));
                }
            });
            drop(a);
            assert_eq!(c.live.load(SeqCst), 0);
        }
    }

    /// Weights as a load sees them: mapped from a GGUF file that the page cache does not hold (where the system obliges).
    fn model_file(sizes: &[usize]) -> (std::path::PathBuf, Vec<Vec<u8>>) {
        fn name(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        let data: Vec<Vec<u8>> = (0u32..)
            .zip(sizes)
            .map(|(t, &n)| {
                (0..n as u32)
                    .map(|i| (i.wrapping_add(t << 24).wrapping_mul(2654435761) >> 13) as u8)
                    .collect()
            })
            .collect();
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(sizes.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let mut offset = 0u64;
        for (i, &n) in sizes.iter().enumerate() {
            name(&mut b, &format!("w{i}"));
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(n as u64 / 4).to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&offset.to_le_bytes());
            offset = (offset + n as u64).next_multiple_of(32);
        }
        b.resize(b.len().next_multiple_of(32), 0);
        for d in &data {
            b.extend_from_slice(d);
            b.resize(b.len().next_multiple_of(32), 0);
        }
        let path = std::env::temp_dir().join(format!("ocak-load-matrix-{}.gguf", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let f = std::fs::File::open(&path).unwrap();
            // SAFETY: an open descriptor.
            unsafe {
                libc::fsync(f.as_raw_fd());
                libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
        (path, data)
    }

    /// One cell of the 2x2 matrix: the process's `OCAK_COLD_READ` and `OCAK_ALLOC_AHEAD` choose it, as in a real load, so
    /// run it once per combination. Every cell must give the file's bytes and leave nothing allocated, also when the load
    /// ends early or an allocation ahead fails late.
    #[test]
    fn alloc_ahead_and_cold_read_load_matrix() {
        let off = |name| std::env::var(name).as_deref() == Ok("0");
        let (cold_off, ahead_off) = (off("OCAK_COLD_READ"), off("OCAK_ALLOC_AHEAD"));
        let sizes = [3 << 20, 5 << 20, 1 << 20, 4096, 2 << 20, 6 << 20];
        let (path, data) = model_file(&sizes);
        let g = ocak_gguf::GgufFile::open(&path).unwrap();
        let _readers = ocak_gguf::coldread::keep_readers();
        let before = ocak_gguf::coldread::stats();
        // (tensors to load before the load is given up, allocation ahead that fails)
        for (stop_after, fail_at) in [(sizes.len(), None), (2, None), (sizes.len(), Some(4))] {
            let count = Arc::new(Count::default());
            let (c2, calls) = (Arc::clone(&count), AtomicU64::new(0));
            let ahead = AllocAhead::start(sizes.iter().map(|&n| n as u64).collect(), 8 << 20, move |n| {
                (Some(calls.fetch_add(1, SeqCst)) != fail_at).then(|| alloc(&c2, n))
            });
            assert_eq!(ahead.is_none(), ahead_off);
            let mut held = Vec::new();
            for (i, want) in data.iter().enumerate().take(stop_after) {
                let ready = ahead.as_ref().and_then(|a| a.take(want.len() as u64));
                // The caller's own allocation, as when the load has no thread or it gave up.
                held.push(ready.unwrap_or_else(|| alloc(&count, want.len() as u64)));
                let raw = g.checked_tensor_data(g.tensor(&format!("w{i}")).unwrap()).unwrap();
                let mut out = vec![0u8; raw.len()];
                // SAFETY: both ranges are valid for this length.
                if !unsafe { ocak_gguf::coldread::copy(raw.as_ptr(), out.as_mut_ptr(), out.len()) } {
                    out.copy_from_slice(raw);
                }
                assert!(out == *want, "tensor {i}");
            }
            drop(ahead);
            drop(held);
            assert_eq!(count.live.load(SeqCst), 0);
        }
        let after = ocak_gguf::coldread::stats();
        eprintln!(
            "matrix cold_read={} alloc_ahead={}: {} copies read from the file, {} warm, {} failed, {} file bytes",
            if cold_off { "off" } else { "on" },
            if ahead_off { "off" } else { "on" },
            after.handled - before.handled,
            after.resident - before.resident,
            after.failed - before.failed,
            after.file_bytes - before.file_bytes
        );
        if cold_off {
            assert_eq!(after.handled, before.handled);
        }
        drop(g);
        std::fs::remove_file(path).unwrap();
    }

    /// A buffer that takes a while to free.
    struct Slow(Arc<Count>);
    impl Drop for Slow {
        fn drop(&mut self) {
            std::thread::sleep(Duration::from_millis(150));
            self.0.live.fetch_sub(1, SeqCst);
        }
    }

    /// One taker gives up and is freeing what was ready: another must not be told `None` before that is done.
    #[test]
    fn alloc_ahead_none_waits_for_another_takers_frees() {
        let c = Arc::new(Count::default());
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(vec![8; 2], 64, move |_| {
            c2.live.fetch_add(1, SeqCst);
            Some(Slow(Arc::clone(&c2)))
        })
        .unwrap();
        wait_for(|| a.shared.lock().exited);
        std::thread::scope(|sc| {
            sc.spawn(|| assert!(a.take(9).is_none()));
            wait_for(|| a.shared.lock().done && a.shared.lock().ready.is_empty());
            assert!(a.take(8).is_none());
            assert_eq!(c.live.load(SeqCst), 0, "None while buffers were still being freed");
        });
    }

    #[test]
    fn alloc_ahead_without_a_thread_allocates_nothing() {
        let (c, calls) = (Arc::new(Count::default()), Arc::new(AtomicU64::new(0)));
        let (c2, calls2) = (Arc::clone(&c), Arc::clone(&calls));
        // A stack no system can reserve.
        let builder = std::thread::Builder::new().stack_size(1 << (usize::BITS - 2));
        let count = move |n| {
            calls2.fetch_add(1, SeqCst);
            Some(alloc(&c2, n))
        };
        assert!(AllocAhead::start_on(builder, vec![8; 4], 64, count).is_none());
        assert_eq!((c.live.load(SeqCst), calls.load(SeqCst)), (0, 0));
    }

    /// Dropping is the only cancellation: an allocation in progress is waited for and freed, none is started after.
    #[test]
    fn alloc_ahead_drop_waits_for_the_allocation_in_flight() {
        let (c, calls) = (Arc::new(Count::default()), Arc::new(AtomicU64::new(0)));
        let (c2, calls2) = (Arc::clone(&c), Arc::clone(&calls));
        let a = AllocAhead::start(vec![8; 4], 64, move |n| {
            calls2.fetch_add(1, SeqCst);
            std::thread::sleep(Duration::from_millis(100));
            Some(alloc(&c2, n))
        })
        .unwrap();
        wait_for(|| calls.load(SeqCst) == 1);
        drop(a);
        assert_eq!((c.live.load(SeqCst), calls.load(SeqCst)), (0, 1));
    }
}
