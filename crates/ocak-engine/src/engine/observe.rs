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

pub struct HostObserver {
    tx: SyncSender<HostTerminal>,
    dropped: u64,
}

impl HostObserver {
    pub fn new(tx: SyncSender<HostTerminal>) -> Self { Self { tx, dropped: 0 } }
    pub fn dropped(&self) -> u64 { self.dropped }
    fn publish(&mut self, mut record: HostTerminal) {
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
        if let Err(e) = self.check_session() { return (Err(e), None); }
        let key = capture.key.clone();
        if let Err(e) = self.exec.begin_capture(capture) {
            return (Err(e), None);
        }
        let result = self.generate_observed(req, key, observer, callback);
        (result, self.exec.end_capture())
    }

    /// Caller supplies provenance. Times include callback time, exclude publication to the observer.
    pub fn generate_observed<F: FnMut(u32, &str) -> bool>(
        &mut self, req: &GenRequest, key: RunKey, observer: &mut HostObserver, mut callback: F,
    ) -> Result<GenResult, EngineError> {
        let load_plan = self.admission().cloned();
        let before = self.exec.kv_capacity();
        let (mut calls, mut bytes, mut first) = (0u64, 0u64, None);
        let start = Instant::now();
        let result = self.generate(req, |id, text| {
            first.get_or_insert_with(|| start.elapsed().as_nanos());
            calls = calls.saturating_add(1);
            bytes = bytes.saturating_add(text.len() as u64);
            callback(id, text)
        });
        let elapsed = start.elapsed().as_nanos();
        let ok = result.as_ref().ok();
        observer.publish(HostTerminal {
            key, backend: self.backend_name().to_owned(), polaris: cfg!(feature="polaris-fp32"),
            outcome: outcome(&result), host_elapsed_ns: elapsed, first_callback_ns: first,
            callbacks: calls, offered_utf8_bytes: bytes, returned_tokens: ok.map(|r| r.tokens.len()),
            timings: ok.map(|r| r.timings), load_plan, kv_capacity_before: before,
            kv_capacity_after: ok.and_then(|_| self.exec.kv_capacity()), prior_drops: 0,
        });
        result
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
