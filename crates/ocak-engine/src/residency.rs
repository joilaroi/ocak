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
        let ids = &raw[..n];
        let mut mapped = Vec::new();
        let mut fills = Vec::new();
        if self.path == "cache" {
            let count = raw[2*n] as usize;
            if count > n || n > 32 || n > self.slots as usize || self.slots > 128
                || self.slots as usize > experts { return None; }
            let slots = &raw[n..2*n];
            // Bounded by the 32-entry cache contract. No heap table indexed by a raw id.
            for (i, &slot) in slots.iter().enumerate() {
                if slot >= self.slots || (0..i).any(|j| (ids[j] == ids[i]) != (slots[j] == slot)) {
                    return None;
                }
            }
            let mut first = 0;
            for pair in raw[2*n+1..2*n+1+2*count].chunks_exact(2) {
                let pos = ids.iter().position(|&id| id == pair[0])?;
                if pos < first || slots[pos] != pair[1] { return None; }
                first = pos + 1;
                fills.push([pair[0], pair[1]]);
            }
            mapped.extend_from_slice(slots);
        }
        // Never mix an earlier decode with a partially validated observation.
        self.ids = ids.to_vec();
        self.mapped = mapped;
        self.fills = fills;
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

use crate::placement_cost::{Admission, Domain, Movement};
use std::collections::BTreeMap;

/// Policy-independent extra device allocations above a fixed placement.
/// All fences here are on one caller-owned completion timeline. A submitted
/// cancellation keeps both leases until the corresponding point is retired.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Expert(pub u32, pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    owner: u64,
    generation: u64,
    uuid: [u8; 16],
    serial: u64,
    expert: Expert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Reserved,
    Submitted(u64, bool),
    Resident(u64),
}

struct Lease {
    ticket: Ticket,
    bytes: u64,
    staging: u64,
    state: State,
}

/// Capability for one accepted point on this window's timeline.
/// Constructed by the submit path only. A point alone is not a completion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Point {
    owner: u64,
    value: u64,
}

pub struct Window {
    owner: u64,
    sealed: bool,
    uuid: [u8; 16],
    generation: u64,
    links: Vec<Domain>,
    room: u64,
    staging_room: u64,
    next: u64,
    leases: BTreeMap<Expert, Lease>,
    submitted: u64,
    done: u64,
}

impl Window {
    /// staging_room is a dedicated bank inside the already charged staging pool.
    /// The caller must not simultaneously lend that bank to the prefill ring.
    pub fn new(a: &Admission, generation: u64, links: Vec<Domain>, staging_room: u64) -> Option<Self> {
        if a.uuid == [0;16] || a.heap.is_none() || a.budget.is_none() || staging_room > a.staging {
            return None;
        }
        let room = a.room()?.min(a.expert_limit).checked_sub(a.planned_experts)?;
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1)).ok()?;
        Some(Self { owner, sealed:false, uuid:a.uuid, generation, links, room, staging_room, next:0,
            leases:BTreeMap::new(), submitted:0, done:0 })
    }

    /// Device loss or uncertain completion invalidates the entire timeline.
    /// No credit can be transferred from here to a replacement context.
    pub fn seal(&mut self) { self.sealed = true; }

    pub fn remaining(&self) -> (u64, u64) {
        if self.sealed { (0, 0) } else { (self.room, self.staging_room) }
    }

    pub fn reserve(&mut self, expert: Expert, m: &Movement, staging: u64) -> Option<Ticket> {
        if self.sealed || m.generation != self.generation || m.bytes == 0 || m.ready_after > self.done
            || m.destination != Domain::Device(self.uuid) || m.source == m.destination
            || !self.links.contains(&m.source) || self.leases.contains_key(&expert) {
            return None;
        }
        let room = self.room.checked_sub(m.bytes)?;
        let stage = self.staging_room.checked_sub(staging)?;
        let serial = self.next.checked_add(1)?;
        let ticket = Ticket { owner:self.owner, generation:self.generation, uuid:self.uuid, serial, expert };
        self.leases.insert(expert, Lease {ticket, bytes:m.bytes, staging, state:State::Reserved});
        self.next = serial;
        self.room = room;
        self.staging_room = stage;
        Some(ticket)
    }

    fn lease(&mut self, ticket: Ticket) -> Option<&mut Lease> {
        if self.sealed { return None; }
        self.leases.get_mut(&ticket.expert).filter(|l| l.ticket == ticket)
    }

    pub fn submitted(&mut self, ticket: Ticket, fence: u64) -> Option<Point> {
        if fence <= self.submitted.max(self.done) { return None; }
        let l = self.lease(ticket)?;
        if l.state != State::Reserved { return None; }
        l.state = State::Submitted(fence, false);
        self.submitted = fence;
        Some(Point { owner:self.owner, value:fence })
    }

    pub fn cancel(&mut self, ticket: Ticket) -> Option<()> {
        let l = self.lease(ticket)?;
        match l.state {
            State::Reserved => {
                let l = self.leases.remove(&ticket.expert)?;
                self.room += l.bytes;
                self.staging_room += l.staging;
            }
            State::Submitted(f, false) => l.state = State::Submitted(f, true),
            _ => return None,
        }
        Some(())
    }

    /// Advance only on a successful device receipt. Drop this entire window
    /// with the retired executor on device loss; never synthesize completion.
    pub fn retire(&mut self, point: Point, observed: u64) -> Option<()> {
        let through = point.value;
        if self.sealed || point.owner != self.owner || through <= self.done
            || observed < through || observed > self.submitted { return None; }
        self.done = through;
        let (room, staging) = (&mut self.room, &mut self.staging_room);
        self.leases.retain(|_, l| {
            if let State::Submitted(f, cancelled) = l.state {
                if f <= through {
                    *staging += std::mem::take(&mut l.staging);
                    if cancelled {
                        *room += l.bytes;
                        return false;
                    }
                    l.state = State::Resident(f);
                }
            }
            true
        });
        Some(())
    }

    /// Mark a successful consumer submission on the same timeline.
    pub fn use_until(&mut self, t: Ticket, fence: u64) -> Option<Point> {
        self.use_batch(&[t], fence)
    }

    /// The caller holds exclusive ownership from preflight through submit.
    /// Validate every ticket before extending even one lease.
    pub fn can_use(&self, tickets: &[Ticket], fence: u64) -> bool {
        !self.sealed && !tickets.is_empty() && fence > self.submitted
            && tickets.iter().all(|t| self.ready(t.expert) == Some(*t))
    }

    pub fn use_batch(&mut self, tickets: &[Ticket], fence: u64) -> Option<Point> {
        if !self.can_use(tickets, fence) { return None; }
        for t in tickets {
            self.leases.get_mut(&t.expert).expect("preflighted").state = State::Resident(fence);
        }
        self.submitted = fence;
        Some(Point { owner:self.owner, value:fence })
    }

    pub fn ready(&self, x: Expert) -> Option<Ticket> {
        if self.sealed { return None; }
        let l = self.leases.get(&x)?;
        matches!(l.state, State::Resident(_)).then_some(l.ticket)
    }

    pub fn evict(&mut self, t: Ticket) -> Option<()> {
        let done = self.done;
        if !matches!(self.lease(t)?.state, State::Resident(f) if f <= done) { return None; }
        self.room += self.leases.remove(&t.expert)?.bytes;
        Some(())
    }
}

#[test]
fn no_early_reuse() {
    let a = Admission { uuid:[2;16],heap:Some(0),total:1024,budget:Some(900),usage:Some(100),
        physical_free:None,margin:64,reserve:32,weights:200,scratch:100,staging:80,kv:64,
        other:0,transient:0,expert_limit:200,planned_experts:100,planned_host:256 };
    let m = Movement {generation:3, source:Domain::Host, destination:Domain::Device(a.uuid),
        bytes:100, ready_after:0, estimated_ns:None};
    let mut w = Window::new(&a,3,vec![Domain::Host],80).unwrap();
    let x = Expert(0,8);
    let y = Expert(1,8);
    assert!(w.reserve(x,&Movement {source:Domain::Storage,..m.clone()},0).is_none());
    assert!(w.reserve(x,&m,81).is_none());
    let t = w.reserve(x,&m,80).unwrap();
    let copy = w.submitted(t,4).unwrap();
    let mut other = Window::new(&a,3,vec![Domain::Host],80).unwrap();
    let twin = other.reserve(x,&m,80).unwrap();
    assert_ne!(t, twin);
    assert!(other.cancel(t).is_none());
    let alien = other.submitted(twin,4).unwrap();
    assert!(w.retire(alien,4).is_none());
    other.seal();
    assert!(other.cancel(twin).is_none());
    assert!(other.retire(alien,4).is_none());
    assert!(other.ready(x).is_none());
    assert_eq!(other.remaining(), (0,0));
    w.cancel(t).unwrap();
    assert!(w.reserve(y,&m,0).is_none());
    assert!(w.retire(copy,3).is_none());
    assert_eq!(w.remaining(),(0,0));
    w.retire(copy,4).unwrap();
    assert!(w.retire(copy,4).is_none());
    assert_eq!(w.remaining(),(100,80));
    let now = w.reserve(x,&m,40).unwrap();
    assert!(w.cancel(t).is_none());
    let refill = w.submitted(now,5).unwrap();
    assert!(w.ready(x).is_none());
    w.retire(refill,5).unwrap();
    assert_eq!(w.ready(x),Some(now));
    assert!(w.use_batch(&[now,twin],8).is_none());
    assert!(!w.can_use(&[],6));
    let use_point = w.use_until(now,7).unwrap();
    assert!(w.retire(use_point,8).is_none());
    assert!(w.evict(now).is_none());
    w.retire(use_point,7).unwrap();
    w.evict(now).unwrap();
    assert_eq!(w.remaining(),(100,80));
}

#[test]
fn pe_route_bijection_and_atomic_decode() {
    let mut layer = Layer { layer:0, path:"cache", slots:2, slices:[4;3], dependency:None,
        ids:vec![], mapped:vec![], fills:vec![] };
    layer.decode(&[3,3,1,1,1,3,1,0,0],2,4).unwrap();
    for bad in [
        [1,2,0,0,0,0,0,0,0], [1,1,0,1,0,0,0,0,0],
        [1,2,0,1,1,1,1,0,0], [1,2,0,1,1,3,1,0,0],
        [1,2,0,1,2,1,0,1,0], [1,2,0,1,2,2,1,1,0],
    ] {
        assert!(layer.decode(&bad,2,4).is_none());
        assert_eq!(layer.ids, [3,3]);
        assert_eq!(layer.mapped, [1,1]);
        assert_eq!(layer.fills, [[3,1]]);
    }
    layer.decode(&[2,1,1,0,1,1,0,0,0],2,4).unwrap();
    assert_eq!(layer.fills, [[1,0]]);
}
