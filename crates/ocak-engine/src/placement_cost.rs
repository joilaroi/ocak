//! Byte envelope for independent staging buffers, in allocator order.
pub fn stage_bytes<const N: usize>(maxima: [u64; N]) -> Option<u64> {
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

/// Slots per cached layer when each layer is charged its own expert size. The uniform plan (sized by the largest
/// expert) is the floor, so no layer ever gets fewer slots than it; only the bytes that plan leaves unused are handed
/// out, one slot per layer per round, cheapest layers first. No trace or benefit curve is assumed.
/// `payloads`: bytes of one expert (all tensors) of each cached layer. None: invalid geometry or overflow.
pub fn layered_slots(room: u64, experts: usize, payloads: &[u64]) -> Option<Vec<usize>> {
    let largest = *payloads.iter().max()?;
    if experts == 0 || payloads.contains(&0) {
        return None;
    }
    let base = uniform_slots(room, payloads.len(), experts, largest);
    let mut slots = vec![base; payloads.len()];
    if base == 0 {
        return Some(slots);
    }
    let used = payloads.iter().try_fold(0u64, |sum, &p| sum.checked_add(cache_bytes(experts, base, p)?))?;
    let mut left = room.checked_sub(used)?;
    let mut order: Vec<usize> = (0..payloads.len()).collect();
    order.sort_by_key(|&i| (payloads[i], i));
    let limit = experts.min(128);
    loop {
        let mut grew = false;
        for &i in &order {
            // A slot costs its payload and two words of the resolve state.
            let cost = payloads[i].checked_add(8)?;
            if slots[i] < limit && cost <= left {
                left -= cost;
                slots[i] += 1;
                grew = true;
            }
        }
        if !grew {
            return Some(slots);
        }
    }
}

/// Where one layer's routed experts live, for byte accounting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Residency {
    Device,
    /// Experts in host-visible memory with a device cache of this many slots (0: none).
    Host(usize),
    /// Device cache only; the backing store is not a GPU heap and is accounted by its owner.
    Disk(usize),
    Cpu,
}

/// Logical bytes a finished expert placement asks of each budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct HeapBytes {
    pub device: u64,
    pub host: u64,
}

/// `layers`: (bytes of all experts of the layer, placement). Staging, scratch and KV are charged by `Admission`;
/// driver allocation granularity is not modelled. None: invalid geometry or overflow.
pub fn heap_bytes(experts: usize, layers: impl IntoIterator<Item = (u64, Residency)>) -> Option<HeapBytes> {
    let n = u64::try_from(experts).ok().filter(|&n| n > 0)?;
    layers.into_iter().try_fold(HeapBytes::default(), |mut sum, (bytes, at)| {
        let (device, host) = match at {
            Residency::Device => (bytes, 0),
            Residency::Host(s) => (cache_bytes(experts, s, bytes / n)?, bytes),
            Residency::Disk(s) => (cache_bytes(experts, s, bytes / n)?, 0),
            Residency::Cpu => (0, 0),
        };
        sum.device = sum.device.checked_add(device)?;
        sum.host = sum.host.checked_add(host)?;
        Some(sum)
    })
}

/// Allocates `n` parts of one optional resource. An error that `optional` accepts means "do without it"; any other is
/// returned as it is. Either way the parts already made are dropped and nothing further is attempted.
pub fn all_or_none<T, E>(
    n: usize,
    mut alloc: impl FnMut(usize) -> Result<T, E>,
    optional: impl Fn(&E) -> bool,
) -> Result<Option<Vec<T>>, E> {
    let mut parts = Vec::with_capacity(n);
    for i in 0..n {
        match alloc(i) {
            Ok(part) => parts.push(part),
            Err(e) if optional(&e) => return Ok(None),
            Err(e) => return Err(e),
        }
    }
    Ok(Some(parts))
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

#[test]
fn layered_never_below_uniform_and_stays_within_room() {
    // Per-expert sizes of the five layer classes in the Ora 2.6bpw headers (PHM-R2 I02), 10/10/5/5/10 layers.
    let payloads: Vec<u64> = [(843_776u64, 10), (876_544, 10), (942_080, 5), (974_848, 5), (1_007_616, 10)]
        .into_iter().flat_map(|(p, n)| std::iter::repeat_n(p, n)).collect();
    for mib in [1u64, 64, 512, 1024, 2304, 4096, 8192, 65536] {
        let room = mib << 20;
        let u = uniform_slots(room, 40, 256, 1_007_616);
        let l = layered_slots(room, 256, &payloads).unwrap();
        assert!(l.iter().all(|&s| s >= u && s <= 128));
        let used: u64 = l.iter().zip(&payloads).map(|(&s, &p)| cache_bytes(256, s, p).unwrap()).sum();
        assert!(used <= room || u == 0, "{used} > {room}");
        if u > 0 && l.iter().any(|&s| s < 128) {
            // Nothing that still fits is left unused.
            let left = room - used;
            assert!(l.iter().zip(&payloads).all(|(&s, &p)| s == 128 || p + 8 > left));
        }
        println!("{mib} MiB: uniform {} slots, layered {} ({}..{})", u * 40, l.iter().sum::<usize>(),
            l.iter().min().unwrap(), l.iter().max().unwrap());
    }
}

#[test]
fn layered_edges() {
    // Exact capacity: two layers of one slot each, and one byte less than a second slot for the small one.
    let fixed = (16 + 4) * 4;
    let room = 2 * (fixed + 100 + 8);
    assert_eq!(layered_slots(room, 16, &[100, 100]), Some(vec![1, 1]));
    assert_eq!(layered_slots(room - 1, 16, &[100, 100]), Some(vec![0, 0]));
    // Sized by the 100 byte expert: the 10 byte layer takes what is left over.
    assert_eq!(layered_slots(room, 16, &[10, 100]), Some(vec![6, 1]));
    assert_eq!(layered_slots(u64::MAX, 16, &[u64::MAX, 1]), Some(vec![0, 0]));
    assert_eq!(layered_slots(1000, 16, &[]), None);
    assert_eq!(layered_slots(1000, 16, &[1, 0]), None);
    assert_eq!(layered_slots(1000, 0, &[1]), None);
}

#[test]
fn heap_bytes_keeps_the_budgets_apart() {
    use Residency::*;
    let got = heap_bytes(16, [(1600, Device), (1600, Host(2)), (1600, Disk(2)), (1600, Host(0)), (1600, Cpu)]).unwrap();
    let cache = cache_bytes(16, 2, 100).unwrap();
    assert_eq!(got, HeapBytes { device: 1600 + 2 * cache, host: 3200 });
    assert_eq!(heap_bytes(16, [(u64::MAX, Device), (1, Device)]), None);
    assert_eq!(heap_bytes(16, [(u64::MAX, Host(0)), (1, Host(0))]), None);
    assert_eq!(heap_bytes(16, [(1600, Host(17))]), None);
    assert_eq!(heap_bytes(0, [(1600, Device)]), None);
}

#[test]
fn optional_parts_keep_the_first_fatal_cause() {
    use std::cell::Cell;
    struct Part<'a>(&'a Cell<u32>);
    impl Drop for Part<'_> {
        fn drop(&mut self) { self.0.set(self.0.get() + 1) }
    }
    for (error, fatal) in [("out of memory", false), ("device lost", true)] {
        let (calls, drops) = (Cell::new(0u32), Cell::new(0u32));
        let got = all_or_none(4, |i| {
            calls.set(calls.get() + 1);
            if i == 2 { Err(error) } else { Ok(Part(&drops)) }
        }, |e| *e == "out of memory");
        match got {
            Ok(None) => assert!(!fatal),
            Err(e) => assert!(fatal && e == error),
            Ok(Some(_)) => panic!("partial set returned"),
        }
        assert_eq!((calls.get(), drops.get()), (3, 2));
    }
    assert_eq!(all_or_none(3, Ok::<usize, ()>, |_| false), Ok(Some(vec![0, 1, 2])));
}

/// SYNTHETIC report, not a measurement: LRU hit rate of each layer's cache under the same seeded, skewed expert
/// ids for both placements. Run with `--ignored --nocapture`.
#[cfg(test)]
#[test]
#[ignore = "report only"]
fn pe_synthetic_hits_per_mib() {
    let sizes: Vec<u64> = (0..12).map(|i| [64u64, 160, 96][i % 3] * (128 << 20) / 64).collect();
    let (experts, min) = (128usize, 8usize);
    let payloads: Vec<u64> = sizes.iter().map(|&b| b / experts as u64).collect();
    let largest = *payloads.iter().max().unwrap();
    for room in [1u64 << 30, 2 << 30, 3 << 30] {
        let uniform = uniform_slots(room, sizes.len(), experts, largest);
        for (name, slots) in [("uniform", vec![uniform; sizes.len()]), ("layered", layered_slots(room, experts, &payloads).unwrap())] {
            if slots.iter().any(|&s| s < min) {
                println!("room={} MiB {name}: refused", room >> 20);
                continue;
            }
            let (mut seed, mut hits, mut total, mut missed) = (0x2545_f491_4f6c_dd1du64, 0u64, 0u64, 0u64);
            for (il, &s) in slots.iter().enumerate() {
                let mut lru = std::collections::VecDeque::new();
                for _ in 0..20_000 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
                    let id = (u * u * u * experts as f64) as usize;
                    total += 1;
                    match lru.iter().position(|&x| x == id) {
                        Some(at) => {
                            hits += 1;
                            lru.remove(at);
                        }
                        None => {
                            missed += sizes[il] / experts as u64;
                            if lru.len() == s {
                                lru.pop_front();
                            }
                        }
                    }
                    lru.push_back(id);
                }
            }
            let used = heap_bytes(experts, sizes.iter().zip(&slots).map(|(&b, &s)| (b, Residency::Disk(s)))).unwrap().device;
            let rate = hits as f64 / total as f64;
            println!("room={} MiB {name}: used={} MiB slots={:?}..{:?} hit={:.4} missed={} MiB hit_pct_per_GiB={:.2}",
                room >> 20, used >> 20, slots.iter().min().unwrap(), slots.iter().max().unwrap(), rate, missed >> 20,
                100.0 * rate / (used as f64 / (1u64 << 30) as f64));
        }
    }
}
