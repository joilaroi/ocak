//! Optional host evidence for one synchronous generate call. No readback or transport ACK.
use super::{EngineError, FinishReason, GenRequest, GenResult, NativeEngine, Timings};
use crate::placement_cost::Admission;
use std::sync::mpsc::SyncSender;
use std::time::Instant;

#[derive(Debug, Clone, serde::Serialize)]
pub struct RunKey {
    pub run: String,
    pub model_sha256: String,
    pub build: String,
    pub session: u64,
    pub epoch: u64,
    pub request: u64,
}

#[derive(Debug, serde::Serialize)]
pub struct HostTerminal {
    pub key: RunKey,
    pub backend: String,
    pub polaris: bool,
    pub outcome: &'static str,
    pub host_elapsed_ns: u128,
    pub first_callback_ns: Option<u128>,
    pub callbacks: u64,
    pub offered_utf8_bytes: u64,
    pub returned_tokens: Option<usize>,
    pub timings: Option<Timings>,
    pub load_plan: Option<Admission>,
    pub kv_capacity_before: Option<usize>,
    pub kv_capacity_after: Option<usize>,
    pub prior_drops: u64,
}

impl RunKey {
    fn valid(&self) -> bool {
        fn label(s: &str) -> bool {
            (1..=128).contains(&s.len()) && s.as_bytes()[0].is_ascii_alphanumeric()
                && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._+-".contains(&c))
        }
        label(&self.run) && label(&self.build) && self.model_sha256.len() == 64
            && self.model_sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            && self.model_sha256.bytes().any(|c| c != b'0')
    }
}

pub struct HostObserver {
    tx: SyncSender<HostTerminal>,
    dropped: u64,
    attempted: u64,
    rejected_keys: u64,
    last: Option<(RunKey, std::sync::Weak<()>)>,
    closed: bool,
    replacement_required: bool,
    requests: std::collections::BTreeSet<u64>,
}

impl HostObserver {
    pub fn new(tx: SyncSender<HostTerminal>) -> Self { Self { tx, dropped: 0, attempted: 0, rejected_keys: 0,
        last: None, closed: false, replacement_required: false, requests: Default::default() } }
    pub fn replacement_required(&self) -> bool { self.replacement_required }
    pub fn dropped(&self) -> u64 { self.dropped }
    pub fn attempted(&self) -> u64 { self.attempted }
    pub fn rejected_keys(&self) -> u64 { self.rejected_keys }

    /// The coordinator owns the key. Never silently rewrite a signed identity.
    /// None means either the first key or epoch exhaustion (inspect attempted).
    pub fn expected_epoch(&self) -> Option<u64> {
        self.last.as_ref()?.0.epoch.checked_add(u64::from(self.closed))
    }

    fn admit(&mut self, k: &RunKey, owner: &std::sync::Arc<()>) -> Result<(), EngineError> {
        let local = std::sync::Arc::downgrade(owner);
        let coherent = self.last.as_ref().is_none_or(|(prev, instance)| {
            k.run == prev.run && k.build == prev.build && k.model_sha256 == prev.model_sha256
                && k.session == prev.session && self.expected_epoch() == Some(k.epoch)
                && (!self.replacement_required || !instance.ptr_eq(&local))
                && (self.closed || (instance.ptr_eq(&local) && !self.requests.contains(&k.request)))
        });
        if !k.valid() || !coherent || self.attempted >= 100_000 {
            self.rejected_keys = self.rejected_keys.saturating_add(1);
            return Err(EngineError::Admission("invalid observer scope, epoch or request".into()));
        }
        if self.closed { self.requests.clear(); }
        self.requests.insert(k.request);
        self.attempted += 1;
        self.last = Some((k.clone(), local));
        // Fail closed on unwinding before terminal publication.
        self.closed = true;
        self.replacement_required = true;
        Ok(())
    }

    fn publish(&mut self, mut record: HostTerminal) {
        self.closed = matches!(record.outcome, "cancelled" | "reload" | "device_lost");
        self.replacement_required = matches!(record.outcome, "reload" | "device_lost");
        record.prior_drops = self.dropped;
        if self.tx.try_send(record).is_err() {
            self.dropped = self.dropped.saturating_add(1);
        }
    }
}

fn outcome(result: &Result<GenResult, EngineError>) -> &'static str {
    match result {
        Ok(r) => match r.finish_reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        },
        Err(e) if e.is_device_lost() => "device_lost",
        Err(e) if e.requires_reload() => "reload",
        Err(EngineError::Admission(_)) => "rejected",
        Err(_) => "error",
    }
}

impl NativeEngine {
    /// Capture one request. Preserve the tail count even for a rejected or failed generation.
    /// No elapsed time in this diagnostic mode is eligible for performance comparison.
    pub fn generate_with_routes<F: FnMut(u32, &str) -> bool>(
        &mut self, req: &GenRequest, capture: crate::residency::Capture, observer: &mut HostObserver, callback: F,
    ) -> (Result<GenResult, EngineError>, Option<crate::residency::Closure>) {
        let key = capture.key.clone();
        self.observed_call(req, key, observer, callback, Some(capture))
    }

    /// Caller supplies provenance. Times include callback time, exclude publication to the observer.
    pub fn generate_observed<F: FnMut(u32, &str) -> bool>(
        &mut self, req: &GenRequest, key: RunKey, observer: &mut HostObserver, callback: F,
    ) -> Result<GenResult, EngineError> {
        self.observed_call(req, key, observer, callback, None).0
    }

    fn observed_call<F: FnMut(u32, &str) -> bool>(
        &mut self, req: &GenRequest, key: RunKey, observer: &mut HostObserver, mut callback: F,
        capture: Option<crate::residency::Capture>,
    ) -> (Result<GenResult, EngineError>, Option<crate::residency::Closure>) {
        if let Err(e) = observer.admit(&key, &self.slot_owner) { return (Err(e), None); }
        let requested = capture.is_some();
        let load_plan = self.admission().cloned();
        let before = self.exec.kv_capacity();
        let (mut calls, mut bytes, mut first) = (0u64, 0u64, None);
        let mut started = false;
        let mut start = Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.check_session()?;
            if let Some(cfg) = capture {
                self.exec.begin_capture(cfg)?;
                started = true;
            }
            start = Instant::now();
            self.generate(req, |id, text| {
                first.get_or_insert_with(|| start.elapsed().as_nanos());
                calls = calls.saturating_add(1);
                bytes = bytes.saturating_add(text.len() as u64);
                callback(id, text)
            })
        }));
        let elapsed = start.elapsed().as_nanos();
        if result.is_err() { self.retired = true; }
        let closure = if started || (requested && result.is_err()) {
            self.exec.end_capture()
        } else { None };
        let result = result.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
        if result.as_ref().is_err_and(|e| e.requires_reload()) { self.retired = true; }
        let ok = result.as_ref().ok();
        observer.publish(HostTerminal {
            key, backend: self.backend_name().to_owned(), polaris: cfg!(feature="polaris-fp32"),
            outcome: outcome(&result), host_elapsed_ns: elapsed, first_callback_ns: first,
            callbacks: calls, offered_utf8_bytes: bytes, returned_tokens: ok.map(|r| r.tokens.len()),
            timings: ok.map(|r| r.timings), load_plan, kv_capacity_before: before,
            kv_capacity_after: ok.and_then(|_| self.exec.kv_capacity()), prior_drops: 0,
        });
        // Unsupported cancellation cleanup still has one cancelled
        // terminal. Epoch closure does not certify reuse of this instance.
        if self.retired { observer.replacement_required = true; }
        (result, closure)
    }
}

#[test]
fn pe_observer() {
    assert_eq!(outcome(&Err(EngineError::Admission("range".into()))), "rejected");
    assert_eq!(outcome(&Err(EngineError::Rebuild("fault".into()))), "reload");
    assert_eq!(outcome(&Err(EngineError::Backend("ERROR_DEVICE_LOST".into()))), "device_lost");
    let (tx,rx) = std::sync::mpsc::sync_channel(1);
    let mut observer = HostObserver::new(tx);
    let emit = |request| HostTerminal {
        key: RunKey { run:"r".into(), model_sha256:"test".into(), build:"test".into(), session:1, epoch:2, request },
        backend:"test".into(), polaris:false, outcome:"rejected", host_elapsed_ns:1,
        first_callback_ns:None, callbacks:0, offered_utf8_bytes:0, returned_tokens:None, timings:None,
        load_plan:None, kv_capacity_before:None, kv_capacity_after:None, prior_drops:0,
    };
    observer.publish(emit(1));
    observer.publish(emit(2));
    assert_eq!(rx.try_recv().unwrap().key.request, 1);
    observer.publish(emit(3));
    assert_eq!(rx.try_recv().unwrap().prior_drops, 1);
    drop(rx);
    observer.publish(emit(4));
    assert_eq!(observer.dropped(), 2);
}

/// One layer, one cache generation, no eviction within the observation.
/// Derived from the pre-dispatch resident set. A miss is not evidence of upload completion.
#[derive(Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct CacheDemand {
    pub prior_hits: u64,
    pub distinct_misses: u64,
    pub repeated_misses: u64,
    pub requested_fill_bytes: u64,
}

pub fn cache_demand(resident: &[u32], ids: &[u32], sizes: &[u64]) -> Option<CacheDemand> {
    use std::collections::HashSet;
    let before: HashSet<_> = resident.iter().copied().collect();
    if before.len() != resident.len() || before.iter().any(|&i| i as usize >= sizes.len()) { return None; }
    let mut pending = HashSet::new();
    let mut demand = CacheDemand::default();
    for &id in ids {
        let bytes = *sizes.get(id as usize)?;
        if bytes == 0 { return None; }
        if before.contains(&id) { demand.prior_hits += 1; }
        else if pending.insert(id) {
            demand.distinct_misses += 1;
            demand.requested_fill_bytes = demand.requested_fill_bytes.checked_add(bytes)?;
        } else { demand.repeated_misses += 1; }
    }
    Some(demand)
}

#[test]
fn pe_cache_events() {
    let ids = [5,7,5,7];
    let mut sizes = [4;8];
    sizes[7] = 9;
    assert_eq!(cache_demand(&[],&ids,&sizes),Some(CacheDemand {
        prior_hits:0, distinct_misses:2, repeated_misses:2, requested_fill_bytes:13,
    }));
    assert_eq!(cache_demand(&[7],&ids,&sizes).unwrap().prior_hits,2);
    assert!(cache_demand(&[7,7],&ids,&sizes).is_none());
    assert!(cache_demand(&[],&[8],&sizes).is_none());
    sizes[7] = u64::MAX;
    assert!(cache_demand(&[],&ids,&sizes).is_none());
}

#[test]
fn pe_epoch_closes_even_if_the_terminal_drops() {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let mut observer = HostObserver::new(tx);
    let owner = std::sync::Arc::new(());
    let other = std::sync::Arc::new(());
    let mut key = RunKey { run:"r".into(), model_sha256:"a".repeat(64), build:"b".into(),
        session:1, epoch:8, request:0 };
    observer.admit(&key, &owner).unwrap();
    let send = |o: &mut HostObserver, k: &RunKey, status: &'static str| o.publish(HostTerminal {
        key:k.clone(), backend:"test".into(), polaris:false, outcome:status, host_elapsed_ns:1,
        first_callback_ns:None, callbacks:0, offered_utf8_bytes:0, returned_tokens:None, timings:None,
        load_plan:None, kv_capacity_before:None, kv_capacity_after:None, prior_drops:0,
    });
    send(&mut observer, &key, "rejected");
    assert!(observer.admit(&key, &owner).is_err());
    key.request += 1;
    assert!(observer.admit(&key, &other).is_err());
    observer.admit(&key, &owner).unwrap();
    send(&mut observer, &key, "cancelled");
    assert_eq!(observer.dropped(), 1);
    assert_eq!(observer.expected_epoch(), Some(9));
    key.request += 1;
    assert!(observer.admit(&key, &owner).is_err());
    key.epoch = 9;
    observer.admit(&key, &owner).unwrap();
    rx.try_recv().unwrap();
    send(&mut observer, &key, "reload");
    assert_eq!(rx.try_recv().unwrap().prior_drops, 1);
    key.epoch = 10;
    assert!(observer.replacement_required());
    assert!(observer.admit(&key, &owner).is_err());
    observer.admit(&key, &other).unwrap();
    send(&mut observer, &key, "device_lost");
    assert_eq!(observer.rejected_keys(), 4);
}

#[test]
fn pe_bad_provenance_never_advances_epoch() {
    let (tx, _rx) = std::sync::mpsc::sync_channel(1);
    let mut observer = HostObserver::new(tx);
    let owner = std::sync::Arc::new(());
    let mut k = RunKey { run:"dev".into(), build:"a-1".into(), model_sha256:"0".repeat(64),
        session:0, request:0, epoch:0 };
    for bad in ["0".repeat(64), "A".repeat(64), "a".repeat(63), "g".repeat(64)] {
        k.model_sha256 = bad;
        assert!(observer.admit(&k, &owner).is_err());
    }
    k.model_sha256 = "a".repeat(64);
    for bad in [String::new(), "a".repeat(129), "-abc".into(), "abc/".into()] {
        k.build = bad;
        assert!(observer.admit(&k, &owner).is_err());
    }
    assert_eq!((observer.attempted(), observer.rejected_keys(), observer.expected_epoch()), (0,8,None));
    k.build = "a".repeat(128);
    observer.admit(&k, &owner).unwrap();
}
