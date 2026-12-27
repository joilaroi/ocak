//! Development capture. Rows contain sensitive routing data. No transport or policy.
use crate::engine::observe::RunKey;
use std::sync::mpsc::SyncSender;

pub struct Capture {
    pub key: RunKey,
    pub generation: u64,
    pub max_device_bytes: u64,
    pub tx: SyncSender<Frame>,
}

#[derive(Debug, serde::Serialize)]
pub struct Frame {
    pub schema: &'static str,
    pub key: RunKey,
    pub generation: u64,
    pub uuid: [u8; 16],
    pub heap: Option<usize>,
    pub ordinal: u64,
    pub position: usize,
    pub rows: usize,
    pub fanout: usize,
    pub experts: usize,
    pub head: bool,
    pub layers: Vec<Layer>,
}

#[derive(Debug, serde::Serialize)]
pub struct Layer {
    pub layer: usize,
    pub path: &'static str,
    pub slots: u32,
    pub slices: [u64; 3],
    /// Logical timeline points (set, wait main, signal copy, release main).
    pub dependency: Option<[u64; 4]>,
    pub ids: Vec<u32>,
    pub mapped: Vec<u32>,
    pub fills: Vec<[u32; 2]>,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct Closure {
    pub attempted: u64,
    pub lost: u64,
    pub allocation: u64,
}

impl Closure {
    pub fn publish(&mut self, tx: &SyncSender<Frame>, item: Option<Frame>) {
        self.attempted = self.attempted.saturating_add(1);
        if item.is_none_or(|frame| tx.try_send(frame).is_err()) {
            self.lost = self.lost.saturating_add(1);
        }
    }
}

/// Three streams per layer: routed ids, slot ids, counted pairs of expert and slot.
/// Empty tails of GPU scratch are never included in the exported evidence.
pub fn stride(entries: usize) -> Option<usize> {
    entries.checked_mul(4)?.checked_add(1)
}

impl Layer {
    pub fn decode(&mut self, raw: &[u32], n: usize, experts: usize) -> Option<()> {
        if raw.len() != stride(n)? || n == 0 || raw[..n].iter().any(|&v| v as usize >= experts) {
            return None;
        }
        self.ids = raw[..n].to_vec();
        if self.path == "cache" {
            let count = raw[2*n] as usize;
            if count > n || n > self.slots as usize { return None; }
            self.mapped = raw[n..2*n].to_vec();
            if self.mapped.iter().any(|&s| s >= self.slots) { return None; }
            for pair in raw[2*n+1..2*n+1+2*count].chunks_exact(2) {
                if pair[1] >= self.slots || pair[0] as usize >= experts { return None; }
                self.fills.push([pair[0], pair[1]]);
            }
        }
        Some(())
    }
}

#[test]
fn bounded_residency() {
    let mut l = Layer { layer: 0, path: "cache", slots: 2, slices: [16; 3],
        dependency: None, ids: vec![], mapped: vec![], fills: vec![] };
    assert!(l.decode(&[3,3,1,1,3,3,1,0,0], 2, 4).is_none());
    l.decode(&[3,3,1,1,1,3,1,99,99], 2, 4).unwrap();
    assert_eq!(l.fills, vec![[3,1]]);
    assert_eq!(stride(usize::MAX), None);
    let mut end = Closure::default();
    end.publish(&std::sync::mpsc::sync_channel(1).0, None);
    assert_eq!((end.attempted, end.lost), (1,1));
}
