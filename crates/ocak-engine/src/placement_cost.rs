//! Byte envelope for independent staging buffers, in allocator order.
pub(crate) fn stage_bytes<const N: usize>(maxima: [u64; N]) -> Option<u64> {
    maxima.into_iter().try_fold(0u64, |sum, n| sum.checked_add(n.max(16)))
}

/// Fixed-capacity admission. Zero expert budget is legal only if the base fits.
pub(crate) fn remaining(free: u64, costs: &[u64], pages: u64, page_bytes: u64) -> Option<u64> {
    let after_pages = free.checked_sub(pages.checked_mul(page_bytes)?)?;
    costs.iter().try_fold(after_pages, |left, &n| left.checked_sub(n))
}

#[test]
fn staging_and_admission() {
    // Layer totals 144 and 160, but the maxima live on different layers.
    let a = [96u64, 16, 32];
    let b = [16u64, 80, 64];
    let peaks: [u64; 3] = std::array::from_fn(|i| a[i].max(b[i]));
    assert_eq!(stage_bytes(peaks), Some(240));
    assert_eq!(stage_bytes([1, 2, 0]), Some(48));
    assert_eq!(stage_bytes([u64::MAX, 1]), None);
    assert_eq!(remaining(300, &[240, 24], 18, 2), Some(0));
    assert_eq!(remaining(299, &[240, 24], 18, 2), None);
    assert_eq!(remaining(301, &[240, 24], 18, 2), Some(1));
    assert_eq!(remaining(u64::MAX, &[], 2, u64::MAX), None);
}

/// Bytes only. None is unknown, not zero. No inference about physical residency.
#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Admission {
    pub uuid: [u8; 16],
    pub heap: Option<usize>,
    pub total: u64,
    pub budget: Option<u64>,
    pub usage: Option<u64>,
    pub physical_free: Option<u64>,
    pub margin: u64,
    pub reserve: u64,
    pub weights: u64,
    pub scratch: u64,
    pub staging: u64,
    pub kv: u64,
    pub other: u64,
    pub transient: u64,
    pub expert_limit: u64,
    pub planned_experts: u64,
    pub planned_host: u64,
}

impl Admission {
    pub fn available(&self) -> Option<u64> {
        let driver = match (self.budget, self.usage) {
            (Some(b), Some(u)) => b.min(self.total).saturating_sub(u),
            (None, None) => self.total,
            _ => return None,
        };
        Some(driver.min(self.physical_free.unwrap_or(self.total)))
    }

    pub fn room(&self) -> Option<u64> {
        remaining(self.available()?, &[self.margin, self.reserve, self.weights, self.scratch,
            self.staging, self.other, self.transient], 1, self.kv)
    }
}

/// A policy may propose movements, never routes. No implicit links or zero-copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Domain { Host, Storage, Device([u8; 16]) }

#[derive(Clone, Debug)]
pub struct Movement {
    pub generation: u64,
    pub source: Domain,
    pub destination: Domain,
    pub bytes: u64,
    pub ready_after: u64,
    pub estimated_ns: Option<u64>,
}

pub trait ResidencyPolicy {
    fn propose(&self, plan: &Admission, generation: u64, active: &[u32]) -> Vec<Movement>;
}

/// Reserve simultaneous destinations without counting an in-flight eviction as free.
pub fn admit_moves(plan: &Admission, generation: u64, fence: u64, links: &[(Domain,Domain)], moves: &[Movement]) -> Option<u64> {
    let mut room = plan.room()?.min(plan.expert_limit).checked_sub(plan.planned_experts)?;
    for m in moves {
        if m.generation != generation || m.ready_after > fence || m.bytes == 0 ||
            m.source == m.destination || !links.contains(&(m.source, m.destination)) ||
            m.destination != Domain::Device(plan.uuid) { return None; }
        room = room.checked_sub(m.bytes)?;
    }
    Some(room)
}

#[test]
fn pe_heap_contract() {
    let mut a = Admission { uuid:[1;16],heap:Some(0),total:8192,budget:Some(6000),usage:Some(3000),
        physical_free:Some(4096),margin:512,reserve:256,weights:1000,scratch:100,staging:500,
        kv:400,other:0,transient:32,expert_limit:200,planned_experts:100,planned_host:0 };
    assert_eq!(a.available(),Some(3000));
    assert_eq!(a.room(),Some(200));
    let link = (Domain::Host, Domain::Device(a.uuid));
    let m = Movement {generation:2,source:link.0,destination:link.1,bytes:100,ready_after:3,estimated_ns:None};
    let one = std::slice::from_ref(&m);
    assert_eq!(admit_moves(&a,2,3,&[link],one),Some(0));
    assert_eq!(admit_moves(&a,1,3,&[link],one),None);
    assert_eq!(admit_moves(&a,2,2,&[link],one),None);
    assert_eq!(admit_moves(&a,2,3,&[],one),None);
    assert_eq!(admit_moves(&a,2,3,&[link],&[m.clone(),m]),None);
    a.staging = u64::MAX;
    assert_eq!(a.room(),None);
}

/// Resolve state and payload share the same device budget. Physical allocation
/// granularity and driver overhead are separate from these logical bytes.
pub fn cache_bytes(experts: usize, slots: usize, payload: u64) -> Option<u64> {
    if experts == 0 || payload == 0 || slots > experts.min(128) {
        return None;
    }
    if slots == 0 {
        return Some(0);
    }
    let table = (experts as u64).checked_add(4 + 2 * slots as u64)?.checked_mul(4)?;
    payload.checked_mul(slots as u64)?.checked_add(table)
}

pub fn uniform_slots(room: u64, layers: usize, experts: usize, largest: u64) -> usize {
    if layers == 0 || largest == 0 {
        return 0;
    }
    let Some(stride) = largest.checked_add(8) else { return 0 };
    let fixed = cache_bytes(experts, 1, largest).and_then(|b| b.checked_sub(stride));
    let Some(left) = fixed.and_then(|f| (room / layers as u64).checked_sub(f)) else { return 0 };
    (left / stride).min(experts.min(128) as u64) as usize
}

/// Validate a complete gate/up/down transfer before recording its first tensor.
pub fn stage_triplet(strides: [u64; 3], count: u64, src: [u64; 3], dst: [u64; 3]) -> Option<[u64; 3]> {
    let mut bytes = [0; 3];
    for i in 0..3 {
        let n = strides[i].checked_mul(count)?;
        if n == 0 || n % 4 != 0 || n > src[i].min(dst[i]) {
            return None;
        }
        bytes[i] = n;
    }
    Some(bytes)
}

#[test]
fn placement_edges() {
    assert_eq!(cache_bytes(256, 8, 10), Some(1184));
    assert_eq!(uniform_slots(2367, 2, 256, 10), 7);
    assert_eq!(uniform_slots(2368, 2, 256, 10), 8);
    assert_eq!(uniform_slots(u64::MAX, 1, 16, u64::MAX), 0);
    assert_eq!(stage_triplet([8, 4, 12], 3, [24, 12, 36], [24, 12, 36]), Some([24, 12, 36]));
    assert_eq!(stage_triplet([8, 4, 12], 3, [24, 12, 36], [24, 12, 35]), None);
    assert_eq!(stage_triplet([4, 4, u64::MAX], 4, [u64::MAX; 3], [u64::MAX; 3]), None);
}

#[test]
fn pe_slot_stride_never_wraps() {
    assert_eq!(uniform_slots(u64::MAX, 1, 128, u64::MAX), 0);
    assert_eq!(uniform_slots(7344, 1, 128, 48), 121);
    assert_eq!(uniform_slots(1200, 1, 128, 48), 12);
    assert_eq!(uniform_slots(1199, 1, 128, 48), 11);
}
