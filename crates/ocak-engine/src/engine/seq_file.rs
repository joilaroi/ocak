//! The last conversation of a linear-state model (Qwen4 on Vulkan) or a sliding-window model (Muse Glimmer on Vulkan) on
//! disk, written when the model is unloaded.
//!
//! Little endian: magic, u32 version, u32 kind, u64 end of the ring (`Kind`), u32 id length, id
//! (`NativeEngine::sequence_id`: model file and KV layout), u64 tokens, u64 snapshot tokens, u64 snapshot bytes, the tokens
//! (in clear), the turn-start snapshot, the executor's state (`Executor::save_sequence` or `save_ring_sequence`); then u64
//! bytes before this field and the CRC-32 of those bytes.

use super::*;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const MAGIC: &[u8; 8] = b"OCAKSEQ\0";
/// To be raised whenever the bytes, or what the executor's part of them means, change: an older file is then ignored.
const VERSION: u32 = 1;
/// Length and CRC-32 at the end of the file.
const TRAILER: u64 = 12;
/// How often, and how long apart, the finished file is put in the place of the old one.
const RENAME_TRIES: usize = 5;
const RENAME_PAUSE: Duration = Duration::from_millis(200);

/// What the executor's state in a file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The working state of a linear-state model.
    Linear,
    /// The global KV pages of all tokens (whole pages) and a sliding-window ring written up to position `written`.
    Ring { written: usize },
}

/// Counts and sums what goes through it.
struct Summed<T> {
    io: T,
    crc: crc32fast::Hasher,
    n: u64,
}

impl<T> Summed<T> {
    fn new(io: T) -> Self {
        Self {
            io,
            crc: crc32fast::Hasher::new(),
            n: 0,
        }
    }

    fn add(&mut self, b: &[u8]) {
        self.crc.update(b);
        self.n += b.len() as u64;
    }
}

impl<W: Write> Write for Summed<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.io.write(b)?;
        self.add(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.io.flush()
    }
}

impl<R: Read> Read for Summed<R> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let n = self.io.read(b)?;
        self.add(&b[..n]);
        Ok(n)
    }
}

/// Writes a conversation to `path` (temporary file, then rename) and returns the file's size. `snap` is the number of
/// tokens the turn-start snapshot covers and its state; `state` writes the executor's part. When that fails or returns
/// false (then `None`), the file at `path` stays as it was.
pub(super) fn write(
    path: &Path,
    id: &str,
    kind: Kind,
    tokens: &[u32],
    snap: Option<(usize, &[u8])>,
    state: impl FnOnce(&mut dyn Write) -> Result<bool, EngineError>,
) -> Result<Option<u64>, EngineError> {
    static N: AtomicUsize = AtomicUsize::new(0);
    remove_abandoned(path);
    // A name of its own for every write: another Ocak may be writing to the same path.
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    if let Some(dir) = path.parent() { std::fs::create_dir_all(dir).map_err(io_err)?; }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
    let file = opts.open(&tmp).map_err(io_err)?;
    let r = write_tmp(file, id, kind, tokens, snap, state).and_then(|n| {
        if n.is_some() {
            rename(Path::new(&tmp), path).map_err(io_err)?;
        }
        Ok(n)
    });
    if !matches!(r, Ok(Some(_))) {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// Puts `tmp` in the place of `path`, trying again for a moment: on Windows this fails while another program (a virus
/// scanner, a backup) holds the old file.
fn rename(tmp: &Path, path: &Path) -> io::Result<()> {
    for _ in 1..RENAME_TRIES {
        if std::fs::rename(tmp, path).is_ok() {
            return Ok(());
        }
        std::thread::sleep(RENAME_PAUSE);
    }
    std::fs::rename(tmp, path)
}

/// Deletes the temporary files next to `path` that a killed Ocak left (each as large as the conversation), but none of a
/// process that still runs.
fn remove_abandoned(path: &Path) {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else {
        return;
    };
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let file = e.file_name();
        if tmp_owner(file.to_str().unwrap_or(""), name).is_some_and(|pid| !is_running(pid)) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// The process that wrote `file`, if that is the name of a temporary file of `name`.
fn tmp_owner(file: &str, name: &str) -> Option<u32> {
    let (pid, n) = file.strip_prefix(name)?.strip_prefix('.')?.strip_suffix(".tmp")?.split_once('-')?;
    n.parse::<usize>().ok()?;
    pid.parse().ok()
}

/// Whether process `pid` exists; true when that is unknown.
#[cfg(windows)]
fn is_running(pid: u32) -> bool {
    use std::ffi::c_void;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const ERROR_INVALID_PARAMETER: i32 = 87;
    const WAIT_OBJECT_0: u32 = 0;
    extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    // SAFETY: plain calls; the handle is checked, used and closed here.
    unsafe {
        let h = OpenProcess(SYNCHRONIZE, 0, pid);
        if h.is_null() {
            // Any other error (access denied) means that there is such a process.
            return io::Error::last_os_error().raw_os_error() != Some(ERROR_INVALID_PARAMETER);
        }
        let ended = WaitForSingleObject(h, 0) == WAIT_OBJECT_0;
        CloseHandle(h);
        !ended
    }
}

#[cfg(unix)]
fn is_running(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else { return false };
    // SAFETY: signal 0 only checks that the process exists.
    unsafe { libc::kill(pid, 0) == 0 || io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) }
}

#[cfg(not(any(windows, unix)))]
fn is_running(_pid: u32) -> bool {
    true
}

fn io_err(e: io::Error) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn write_tmp(
    file: File,
    id: &str,
    kind: Kind,
    tokens: &[u32],
    snap: Option<(usize, &[u8])>,
    state: impl FnOnce(&mut dyn Write) -> Result<bool, EngineError>,
) -> Result<Option<u64>, EngineError> {
    let mut w = Summed::new(BufWriter::new(file));
    let (snap_len, blob) = snap.unwrap_or((0, &[]));
    let mut head = MAGIC.to_vec();
    head.extend(VERSION.to_le_bytes());
    let (code, written) = match kind {
        Kind::Linear => (1u32, 0),
        Kind::Ring { written } => (2, written as u64),
    };
    head.extend(code.to_le_bytes());
    head.extend(written.to_le_bytes());
    head.extend((id.len() as u32).to_le_bytes());
    head.extend(id.as_bytes());
    for n in [tokens.len(), snap_len, blob.len()] {
        head.extend((n as u64).to_le_bytes());
    }
    w.write_all(&head).map_err(io_err)?;
    w.write_all(bytemuck::cast_slice(tokens)).map_err(io_err)?;
    w.write_all(blob).map_err(io_err)?;
    if !state(&mut w)? {
        return Ok(None);
    }
    let Summed { mut io, crc, n } = w;
    io.write_all(&n.to_le_bytes()).map_err(io_err)?;
    io.write_all(&crc.finalize().to_le_bytes()).map_err(io_err)?;
    // On disk before the rename, so a power cut leaves the old file or the complete new one.
    let f = io.into_inner().map_err(|e| io_err(e.into_error()))?;
    f.sync_all().map_err(io_err)?;
    Ok(Some(n + TRAILER))
}

/// Why the state of a conversation file was not loaded.
#[derive(Debug)]
pub(super) enum LoadError {
    /// The file is no good.
    Damaged(String),
    /// The executor failed, for want of VRAM for example; the file may be good.
    State(EngineError),
}

impl From<String> for LoadError {
    fn from(why: String) -> Self {
        Self::Damaged(why)
    }
}

/// A conversation file whose header and tokens were read; `load` reads the rest.
pub(super) struct SeqFile {
    r: Summed<BufReader<File>>,
    /// Bytes before the trailer.
    total: u64,
    pub(super) kind: Kind,
    pub(super) tokens: Vec<u32>,
    /// Tokens the turn-start snapshot covers (0: there is none).
    pub(super) snap_len: usize,
    snap_bytes: usize,
}

impl SeqFile {
    /// Opens the conversation at `path`: `None` without a file, `Err` with the reason when it cannot be used.
    pub(super) fn open(path: &Path, id: &str) -> Result<Option<Self>, String> {
        let mut f = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
        let size = f.metadata().map_err(|e| e.to_string())?.len();
        let total = size.checked_sub(TRAILER).ok_or("it is cut off")?;
        let mut magic = [0; 8];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != MAGIC {
            return Err("it is no saved conversation".into());
        }
        f.seek(SeekFrom::Start(total)).map_err(|e| e.to_string())?;
        if read_u64(&mut f)? != total {
            return Err("it is cut off".into());
        }
        f.rewind().map_err(|e| e.to_string())?;
        let mut r = Summed::new(BufReader::new(f));
        read_vec(&mut r, 8, total)?;
        if read_u32(&mut r)? != VERSION {
            return Err("it has another format version".into());
        }
        let (code, written) = (read_u32(&mut r)?, read_u64(&mut r)?);
        let kind = match code {
            1 => Kind::Linear,
            2 => Kind::Ring { written: written as usize },
            _ => return Err("it holds another kind of conversation".into()),
        };
        let id_len = read_u32(&mut r)? as u64;
        if read_vec(&mut r, id_len, total)? != id.as_bytes() {
            return Err("it belongs to another model or KV layout".into());
        }
        let (n_tokens, snap_len, snap_bytes) = (read_u64(&mut r)?, read_u64(&mut r)?, read_u64(&mut r)?);
        let short_ring = matches!(kind, Kind::Ring { .. }) && written < n_tokens;
        let half_snap = (snap_len == 0) != (snap_bytes == 0);
        if snap_len > n_tokens || snap_bytes > total || half_snap || short_ring {
            return Err("its header is damaged".into());
        }
        let bytes = read_vec(&mut r, n_tokens.saturating_mul(4), total)?;
        let tokens = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(Some(Self {
            r,
            total,
            kind,
            tokens,
            snap_len: snap_len as usize,
            snap_bytes: snap_bytes as usize,
        }))
    }

    /// Reads the snapshot's state, which it returns, and hands the executor's part to `state`. The checksum is only known
    /// at the end: after an `Err`, `state` may have loaded damaged data.
    pub(super) fn load(mut self, state: impl FnOnce(&mut dyn Read) -> Result<bool, EngineError>) -> Result<Vec<u8>, LoadError> {
        let snap = read_vec(&mut self.r, self.snap_bytes as u64, self.total)?;
        let mut rest = self.total.checked_sub(self.r.n).ok_or("its header is damaged".to_string())?;
        // A bad state must not reach an executor before the trailer is checked.
        // Stream through the same handle. Retain the second check to detect a concurrent change.
        let mut crc = self.r.crc.clone();
        let pos = self.r.n;
        let mut left = rest;
        let mut buf = [0u8; 8192];
        while left > 0 {
            let n = left.min(buf.len() as u64) as usize;
            self.r.io.read_exact(&mut buf[..n]).map_err(|e| e.to_string())?;
            crc.update(&buf[..n]);
            left -= n as u64;
        }
        if read_u64(&mut self.r.io)? != self.total || read_u32(&mut self.r.io)? != crc.finalize() {
            return Err("its checksum is wrong".to_string().into());
        }
        self.r.io.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut part = (&mut self.r).take(rest);
        if !state(&mut part).map_err(LoadError::State)? {
            return Err("its state does not fit this model".to_string().into());
        }
        rest = part.limit();
        if rest != 0 {
            return Err("its state has another size".to_string().into());
        }
        let Summed { mut io, crc, .. } = self.r;
        read_u64(&mut io)?;
        if read_u32(&mut io)? != crc.finalize() {
            return Err("its checksum is wrong".to_string().into());
        }
        Ok(snap)
    }
}

/// `n` bytes, refused before allocating when a file of `total` bytes cannot hold them.
fn read_vec(r: &mut impl Read, n: u64, total: u64) -> Result<Vec<u8>, String> {
    if n > total {
        return Err("its header is damaged".into());
    }
    let mut v = vec![0; n as usize];
    r.read_exact(&mut v).map_err(|e| e.to_string())?;
    Ok(v)
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::super::prefix::resume_len;
    use super::*;

    const ID: &str = "model.gguf|123|qwen4exp|f16|40|512|K8V4";

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let d = std::env::temp_dir().join(format!("ocak-seqfile-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            Self(d)
        }
        fn file(&self) -> PathBuf {
            self.0.join("conversation.bin")
        }
        fn names(&self) -> Vec<String> {
            let it = std::fs::read_dir(&self.0).unwrap();
            it.map(|e| e.unwrap().file_name().into_string().unwrap()).collect()
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn state() -> Vec<u8> {
        (0..100_003u32).map(|i| ((i * 31) >> 3) as u8).collect()
    }

    fn save(path: &Path) -> u64 {
        let tokens: Vec<u32> = (0..1000).collect();
        let r = write(path, ID, Kind::Linear, &tokens, Some((900, b"snapshot")), |w| {
            // In pieces, as the executor does.
            for c in state().chunks(4097) {
                w.write_all(c).map_err(io_err)?;
            }
            Ok(true)
        });
        r.unwrap().unwrap()
    }

    fn read_all(path: &Path) -> Result<(Vec<u8>, Vec<u8>), String> {
        let mut got = vec![0; state().len()];
        let f = SeqFile::open(path, ID)?.expect("a file");
        let snap = f.load(|r| r.read_exact(&mut got).map(|()| true).map_err(io_err));
        Ok((snap.map_err(why)?, got))
    }

    fn why(e: LoadError) -> String {
        match e {
            LoadError::Damaged(why) => why,
            LoadError::State(e) => format!("state: {e}"),
        }
    }

    fn open_err(path: &Path, id: &str) -> String {
        SeqFile::open(path, id).err().expect("an unusable file")
    }

    #[test]
    fn seq_file_round_trip() {
        let d = Dir::new("roundtrip");
        assert!(SeqFile::open(&d.file(), ID).unwrap().is_none(), "no file is no error");
        save(&d.file());
        let size = save(&d.file()); // replaces the first one
        assert_eq!(size, std::fs::metadata(d.file()).unwrap().len());
        assert_eq!(d.names(), ["conversation.bin"]);
        let f = SeqFile::open(&d.file(), ID).unwrap().unwrap();
        assert_eq!(f.tokens, (0..1000).collect::<Vec<u32>>());
        assert_eq!((f.kind, f.snap_len), (Kind::Linear, 900));
        drop(f);
        assert_eq!(read_all(&d.file()).unwrap(), (b"snapshot".to_vec(), state()));
    }

    #[test]
    fn seq_file_tells_the_kinds_apart() {
        let d = Dir::new("kinds");
        let ring = |written| Kind::Ring { written };
        write(&d.file(), ID, ring(20), &[1, 2, 3], None, |_| Ok(true)).unwrap().unwrap();
        assert_eq!(SeqFile::open(&d.file(), ID).unwrap().unwrap().kind, ring(20));
        write(&d.file(), ID, ring(2), &[1, 2, 3], None, |_| Ok(true)).unwrap().unwrap();
        assert_eq!(
            open_err(&d.file(), ID),
            "its header is damaged",
            "a ring written less far than its tokens"
        );
        let whole = std::fs::read(d.file()).unwrap();
        let mut other = whole.clone();
        other[12] = 3;
        std::fs::write(d.file(), &other).unwrap();
        assert_eq!(open_err(&d.file(), ID), "it holds another kind of conversation");
        let mut old = whole;
        old[8] = 2;
        std::fs::write(d.file(), &old).unwrap();
        assert_eq!(open_err(&d.file(), ID), "it has another format version");
    }

    #[test]
    fn seq_file_failed_write_keeps_the_old_file() {
        let d = Dir::new("failed");
        save(&d.file());
        let before = std::fs::read(d.file()).unwrap();
        let lost = |w: &mut dyn Write| {
            w.write_all(b"half").map_err(io_err)?;
            Err(EngineError::Backend("ERROR_DEVICE_LOST".into()))
        };
        assert!(write(&d.file(), ID, Kind::Linear, &[1, 2], None, lost)
            .unwrap_err()
            .is_device_lost());
        assert!(write(&d.file(), ID, Kind::Linear, &[1, 2], None, |_| Ok(false)).unwrap().is_none());
        assert_eq!(std::fs::read(d.file()).unwrap(), before);
        assert_eq!(d.names(), ["conversation.bin"]);
    }

    #[test]
    fn seq_file_writers_do_not_mix() {
        let d = Dir::new("two");
        save(&d.file());
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    start.wait();
                    for _ in 0..20 {
                        save(&d.file());
                    }
                });
            }
            // A reader sees a whole file at any time.
            for _ in 0..20 {
                assert_eq!(read_all(&d.file()).unwrap().1, state());
            }
        });
        assert_eq!(read_all(&d.file()).unwrap(), (b"snapshot".to_vec(), state()));
        assert_eq!(d.names(), ["conversation.bin"]);
    }

    #[test]
    fn seq_file_abandoned_temporary_files_go() {
        let d = Dir::new("abandoned");
        // A process that has ended, one that runs (this one), and names that are not ours.
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--list", "no such test"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        child.wait().unwrap();
        let dead = child.id();
        drop(child);
        let me = std::process::id();
        // The other tests share the counter of `write`: a small number could be the next one it takes.
        let keep = [
            format!("conversation.bin.{me}-{}.tmp", usize::MAX),
            "conversation.bin.tmp".into(),
            format!("other.bin.{dead}-0.tmp"),
        ];
        for name in keep.iter().chain([&format!("conversation.bin.{dead}-0.tmp")]) {
            std::fs::write(d.0.join(name), b"x").unwrap();
        }
        save(&d.file());
        let (mut have, mut want) = (d.names(), keep.to_vec());
        want.push("conversation.bin".into());
        have.sort();
        want.sort();
        assert_eq!(have, want);
    }

    /// Another program holds the old file and lets nobody replace it.
    #[cfg(windows)]
    #[test]
    fn seq_file_held_by_another_program() {
        use std::os::windows::fs::OpenOptionsExt;
        let d = Dir::new("held");
        write(&d.file(), ID, Kind::Linear, &[1, 2], None, |_| Ok(true)).unwrap();
        let hold = || std::fs::OpenOptions::new().read(true).share_mode(1).open(d.file()).unwrap(); // readers only
        let held = hold();
        std::thread::scope(|s| {
            s.spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                drop(held);
            });
            save(&d.file());
        });
        assert_eq!(read_all(&d.file()).unwrap().1, state(), "let go in time");
        let held = hold();
        assert!(write(&d.file(), ID, Kind::Linear, &[1, 2], None, |_| Ok(true)).is_err());
        drop(held);
        assert_eq!(read_all(&d.file()).unwrap().1, state(), "the old file stays");
        assert_eq!(d.names(), ["conversation.bin"]);
    }

    /// `cargo test --release -p ocak-engine --lib seq_file_beyond_2_gib -- --ignored --nocapture`
    #[test]
    #[ignore = "writes 2.2 GB to the temporary directory"]
    fn seq_file_beyond_2_gib() {
        let d = Dir::new("large");
        const PIECES: u64 = 35; // of 64 MiB: 2.19 GiB
        let piece = |i: u64| -> Vec<u8> {
            let words = (0..8u64 << 20).map(|w| (w ^ i << 40).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            words.flat_map(u64::to_le_bytes).collect()
        };
        let tokens: Vec<u32> = (0..128_000).collect();
        let t0 = Instant::now();
        let mut written = t0;
        let size = write(&d.file(), ID, Kind::Linear, &tokens, None, |w| {
            for i in 0..PIECES {
                w.write_all(&piece(i)).map_err(io_err)?;
            }
            written = Instant::now();
            Ok(true)
        });
        let size = size.unwrap().unwrap();
        eprintln!(
            "{} MiB: written in {:?}, on disk after {:?}",
            size >> 20,
            written - t0,
            t0.elapsed()
        );
        assert!(size > 2 << 30 && size == std::fs::metadata(d.file()).unwrap().len());
        let f = SeqFile::open(&d.file(), ID).unwrap().unwrap();
        assert_eq!(f.tokens, tokens);
        let mut got = vec![0; 64 << 20];
        let r = f.load(|r| {
            for i in 0..PIECES {
                r.read_exact(&mut got).map_err(io_err)?;
                assert!(got == piece(i), "piece {i}");
            }
            Ok(true)
        });
        assert!(r.unwrap().is_empty());
    }

    #[test]
    fn seq_file_cut_off_is_refused() {
        let d = Dir::new("cut");
        save(&d.file());
        let whole = std::fs::read(d.file()).unwrap();
        for n in [0, 5, 11, 12, 30, 2000, whole.len() - 12, whole.len() - 1] {
            std::fs::write(d.file(), &whole[..n]).unwrap();
            open_err(&d.file(), ID);
        }
    }

    #[test]
    fn seq_file_damage_is_refused() {
        let d = Dir::new("damage");
        save(&d.file());
        let whole = std::fs::read(d.file()).unwrap();
        // Header, sizes, tokens, snapshot, state, length, checksum: never a panic, never taken for good.
        for at in (0..200).chain([4150, 4170, 50_000, whole.len() - 13, whole.len() - 12, whole.len() - 1]) {
            let mut bad = whole.clone();
            bad[at] ^= 0x80;
            std::fs::write(d.file(), &bad).unwrap();
            assert!(read_all(&d.file()).is_err(), "byte {at}");
        }
        let mut bad = whole.clone();
        bad[50_000] ^= 1;
        std::fs::write(d.file(), &bad).unwrap();
        assert_eq!(read_all(&d.file()).unwrap_err(), "its checksum is wrong");
        let bad = SeqFile::open(&d.file(), ID).unwrap().unwrap();
        assert!(bad.load(|_| panic!("damaged bytes reached executor")).is_err());
    }

    /// The largest block of memory that each thread has asked for.
    struct Largest;

    thread_local! {
        static LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[global_allocator]
    static ALLOCATOR: Largest = Largest;

    fn asked_for(l: std::alloc::Layout) -> std::alloc::Layout {
        let _ = LARGEST.try_with(|m| m.set(m.get().max(l.size())));
        l
    }

    // SAFETY: every call goes to the system allocator as it came.
    unsafe impl std::alloc::GlobalAlloc for Largest {
        unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
            unsafe { std::alloc::System.alloc(asked_for(l)) }
        }
        unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
            unsafe { std::alloc::System.alloc_zeroed(asked_for(l)) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
            let _ = LARGEST.try_with(|m| m.set(m.get().max(n)));
            unsafe { std::alloc::System.realloc(p, l, n) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
            unsafe { std::alloc::System.dealloc(p, l) }
        }
    }

    const SMALL_STATE: usize = 64;

    /// A file of under 1 KB: 100 tokens, a snapshot of the first 90 and a state of `SMALL_STATE` bytes.
    fn small_file(path: &Path) -> Vec<u8> {
        let tokens: Vec<u32> = (1000..1100).collect();
        let r = write(path, ID, Kind::Linear, &tokens, Some((90, b"snapshot")), |w| {
            w.write_all(&[5; SMALL_STATE]).map(|()| true).map_err(io_err)
        });
        r.unwrap().unwrap();
        std::fs::read(path).unwrap()
    }

    /// Makes the checksum right again.
    fn sum(b: &mut [u8]) {
        let n = b.len() - TRAILER as usize;
        let crc = crc32fast::hash(&b[..n]);
        b[n + 8..].copy_from_slice(&crc.to_le_bytes());
    }

    /// Whether `b` loads as a conversation, by an executor that knows the size of its state. It never takes more memory at a
    /// time than the file has bytes, or than a file reader's buffer.
    fn loads(path: &Path, b: &[u8]) -> bool {
        std::fs::write(path, b).unwrap();
        LARGEST.set(0);
        let r = SeqFile::open(path, ID).map(|f| {
            let mut got = [0; SMALL_STATE];
            f.expect("a file")
                .load(|r| r.read_exact(&mut got).map(|()| true).map_err(io_err))
                .is_ok()
        });
        let most = LARGEST.get();
        assert!(most <= b.len().max(8 << 10), "{most} bytes for a file of {}", b.len());
        r.unwrap_or(false)
    }

    /// Where the counts are in `small_file`: length of the id, tokens, tokens of the snapshot, its bytes; and the first token.
    const COUNTS: [usize; 5] = [24, 28 + ID.len(), 36 + ID.len(), 44 + ID.len(), 52 + ID.len()];

    /// The checksum does not help against these: it is right.
    #[test]
    fn seq_file_with_a_right_checksum_and_wrong_sizes_is_refused() {
        let d = Dir::new("sizes");
        let good = small_file(&d.file());
        let size = good.len() as u64;
        assert!(loads(&d.file(), &good));
        let [id, tokens, snap_len, snap_bytes, _] = COUNTS;
        for (at, bytes, n) in [
            (id, 4, ID.len() as u64),
            (tokens, 8, 100),
            (snap_len, 8, 90),
            (snap_bytes, 8, 8),
            (good.len() - 12, 8, size - TRAILER),
        ] {
            assert_eq!(good[at..at + bytes], n.to_le_bytes()[..bytes]);
            for wrong in [
                0,
                1,
                n - 1,
                n + 1,
                size,
                size + 1,
                u32::MAX as u64,
                1 << 62,
                (1 << 62) + n,
                u64::MAX,
            ] {
                let mut bad = good.clone();
                bad[at..at + bytes].copy_from_slice(&wrong.to_le_bytes()[..bytes]);
                if bad == good {
                    continue; // cut to 4 bytes
                }
                sum(&mut bad);
                // The tokens of a snapshot are only known to the executor (`Executor::linear_state_fits`).
                let unknown = at == snap_len && (1..=100).contains(&wrong);
                assert_eq!(loads(&d.file(), &bad), unknown, "{wrong} at byte {at}");
            }
        }
    }

    #[test]
    fn seq_file_cut_or_changed_at_every_byte() {
        let d = Dir::new("every-byte");
        let good = small_file(&d.file());
        let end = good.len() - TRAILER as usize;
        let [id, _, snap_len, snap_bytes, data] = COUNTS;
        for at in 0..good.len() {
            assert!(!loads(&d.file(), &good[..at]), "cut at {at}");
            let mut bad = good.clone();
            bad[at] ^= 1 << (at % 8);
            assert!(!loads(&d.file(), &bad), "byte {at}");
            if at >= end {
                continue;
            }
            // The same with a right trailer.
            let mut cut = [&good[..at], &(at as u64).to_le_bytes()[..], &[0; 4][..]].concat();
            sum(&mut cut);
            assert!(!loads(&d.file(), &cut), "cut at {at}, with a right checksum");
            sum(&mut bad);
            let ok = loads(&d.file(), &bad);
            // What such a change leaves whole: the end of a ring (this is none), the tokens of the snapshot, the data.
            let harmless = (16..id).contains(&at) || (snap_len..snap_bytes).contains(&at) || at >= data;
            assert!(!ok || harmless, "byte {at}, with a right checksum");
        }
    }

    #[test]
    fn seq_file_of_another_model_is_refused() {
        let d = Dir::new("identity");
        save(&d.file());
        for id in [
            "other.gguf|123|qwen4exp|f16|40|512|K8V4",
            "model.gguf|123|qwen4exp|f16|40|512|HK8V4",
        ] {
            assert_eq!(open_err(&d.file(), id), "it belongs to another model or KV layout");
        }
        std::fs::write(d.file(), b"OCAKKV02 and the pages of another model").unwrap();
        assert_eq!(open_err(&d.file(), ID), "it is no saved conversation");
    }

    #[test]
    fn seq_file_state_that_does_not_fit_is_refused() {
        let d = Dir::new("fit");
        save(&d.file());
        let load = |f: fn(&mut dyn Read) -> Result<bool, EngineError>| SeqFile::open(&d.file(), ID).unwrap().unwrap().load(f);
        assert_eq!(why(load(|_| Ok(false)).unwrap_err()), "its state does not fit this model");
        assert_eq!(why(load(|_| Ok(true)).unwrap_err()), "its state has another size");
        // An executor that wants more than there is must not run into the trailer.
        assert!(load(|r| r.read_exact(&mut vec![0; 100_004]).map(|()| true).map_err(io_err)).is_err());
    }

    #[test]
    fn seq_file_resume_rule() {
        let live: Vec<u32> = (0..1000).collect();
        let snap = (live[..900].to_vec(), Vec::new());
        let n = |prompt: &[u32]| resume_len(&live, Some(&snap), prompt, prompt.len().saturating_sub(1));
        let with = |keep: usize, more: &[u32]| [&live[..keep], more].concat();
        assert_eq!(n(&with(1000, &[7])), 1000, "continues the whole conversation");
        assert_eq!(n(&with(950, &[7, 8])), 900, "renders the last reply differently");
        assert_eq!(n(&live), 900, "one token is left to evaluate");
        assert_eq!(n(&with(899, &[7, 8])), 0, "differs before the snapshot");
        assert_eq!(n(&live[..500]), 0, "shorter than the snapshot");
        assert_eq!(n(&[]), 0);
    }
}
