//! Host-side accounting of the scratch regions the recorder hands out and of the copies into GPU-visible memory, printed
//! when a context is dropped with `OCAK_LOAD_STATS=1`. It only counts: sizes and reuse are decided by the callers.
//! Scratch figures are what was recorded, not what ran (a step recorded ahead may be discarded). GPU time per kernel comes
//! from `OCAK_GPU_PROFILE`.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Who asked for a scratch region. The `Q8*` users share the q8 buffer, the rest the attention scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScratchUser {
    Q8Quant,
    Q8Swiglu,
    Q8Prequant,
    Q8RmsNorm,
    Q8AddRmsNorm,
    Q8GateMix,
    TokenProb,
    Argmax,
    EmbedIds,
    QmmInt8Splits,
    QmmSplits,
    MlaAttention,
    MlaAttentionRows,
    InklingAttention,
    SparseAttention,
    SplitAttention,
    SplitAttentionPair,
    AttentionParts,
}
const USERS: usize = ScratchUser::AttentionParts as usize + 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScratchRow {
    pub user: Option<ScratchUser>,
    pub requests: u64,
    /// Bytes asked for, padding between regions excluded.
    pub bytes: u64,
    pub max_bytes: u64,
    /// The caller's shape of the largest request (for example k, m, batch).
    pub max_shape: [u32; 3],
    /// Furthest end of a region in its buffer, and that buffer's size.
    pub high_water: u64,
    pub capacity: u64,
    /// Requests that would end past the buffer. Anything but 0 is a bug in the caller.
    pub over_capacity: u64,
}

impl ScratchRow {
    fn add(&mut self, user: ScratchUser, at: u64, bytes: u64, capacity: u64, shape: [u32; 3]) {
        let end = at.saturating_add(bytes);
        self.user = Some(user);
        self.requests += 1;
        self.bytes = self.bytes.saturating_add(bytes);
        if bytes > self.max_bytes {
            (self.max_bytes, self.max_shape) = (bytes, shape);
        }
        self.high_water = self.high_water.max(end);
        self.capacity = capacity;
        self.over_capacity += u64::from(end > capacity);
    }
}

static SCRATCH: Mutex<[ScratchRow; USERS]> = Mutex::new(
    [ScratchRow {
        user: None,
        requests: 0,
        bytes: 0,
        max_bytes: 0,
        max_shape: [0; 3],
        high_water: 0,
        capacity: 0,
        over_capacity: 0,
    }; USERS],
);

/// Host copies into staging or mapped GTT memory (cold reads included), and `upload` calls from start to completion.
/// The difference between the two times of an upload-only phase is mostly waiting for the GPU; uploads of more than half
/// the staging buffer overlap both.
pub(crate) static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static COPY_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOADS: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("OCAK_LOAD_STATS").is_ok_and(|v| v != "0"))
}

pub(crate) fn scratch(user: ScratchUser, at: u64, bytes: u64, capacity: u64, shape: [u32; 3]) {
    if enabled() {
        SCRATCH.lock().unwrap_or_else(|e| e.into_inner())[user as usize].add(user, at, bytes, capacity, shape);
    }
}

pub(crate) fn report() {
    if !enabled() {
        return;
    }
    eprintln!(
        "ocak: host copies (cumulative): {} bytes in {} ms; uploads: {} calls, {} bytes in {} ms",
        COPY_BYTES.load(Relaxed),
        COPY_NS.load(Relaxed) / 1_000_000,
        UPLOADS.load(Relaxed),
        UPLOAD_BYTES.load(Relaxed),
        UPLOAD_NS.load(Relaxed) / 1_000_000
    );
    for row in *SCRATCH.lock().unwrap_or_else(|e| e.into_inner()) {
        if row.user.is_some() {
            eprintln!("ocak: scratch {row:?}");
        }
    }
}

/// Cuts `sizes` into consecutive runs that each fit `capacity`, in order, and gives the run lengths. `None` when one item
/// alone does not fit.
pub(crate) fn runs_within(sizes: &[u64], capacity: u64) -> Option<Vec<usize>> {
    let (mut runs, mut used, mut n) = (Vec::new(), 0u64, 0usize);
    for &size in sizes {
        if size > capacity {
            return None;
        }
        if n > 0 && used.checked_add(size).is_none_or(|u| u > capacity) {
            runs.push(n);
            (used, n) = (0, 0);
        }
        used += size;
        n += 1;
    }
    if n > 0 {
        runs.push(n);
    }
    Some(runs)
}

#[cfg(test)]
mod pe_host_stats {
    use super::*;

    #[test]
    fn pe_scratch_runs_keep_order_and_fit() {
        assert_eq!(runs_within(&[], 10), Some(vec![]));
        assert_eq!(runs_within(&[10], 10), Some(vec![1]));
        assert_eq!(runs_within(&[4, 4, 4, 4], 8), Some(vec![2, 2]));
        // Tail.
        assert_eq!(runs_within(&[4, 4, 1], 8), Some(vec![2, 1]));
        assert_eq!(runs_within(&[3, 8, 3], 8), Some(vec![1, 1, 1]));
        assert_eq!(runs_within(&[9], 8), None);
        assert_eq!(runs_within(&[1, 9], 8), None);
        // A sum past u64 starts a new run instead of wrapping.
        assert_eq!(runs_within(&[u64::MAX, 1], u64::MAX), Some(vec![1, 1]));
    }

    #[test]
    fn pe_scratch_row_keeps_the_largest_shape_and_flags_overruns() {
        let mut row = ScratchRow::default();
        row.add(ScratchUser::Argmax, 0, 64, 1024, [1, 2, 3]);
        row.add(ScratchUser::Argmax, 256, 32, 1024, [4, 5, 6]);
        assert_eq!((row.requests, row.bytes, row.max_bytes, row.max_shape), (2, 96, 64, [1, 2, 3]));
        assert_eq!((row.high_water, row.over_capacity), (288, 0));
        row.add(ScratchUser::Argmax, 1000, 25, 1024, [0; 3]);
        row.add(ScratchUser::Argmax, u64::MAX, 2, 1024, [0; 3]);
        assert_eq!(row.over_capacity, 2);
    }
}
