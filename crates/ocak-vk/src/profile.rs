//! Per-kernel GPU timing (`OCAK_GPU_PROFILE=1`).
use std::sync::Mutex;

/// Accumulated per-pipeline GPU time (name -> (dispatches, ns)) when profiling.
pub(crate) static GPU_PROF: Mutex<Option<std::collections::HashMap<&'static str, (u64, f64)>>> = Mutex::new(None);

/// Timestamp queries per recording (2 per timed dispatch); later dispatches go untimed.
pub(crate) const PROF_QUERIES: u32 = 16384;

/// Per-pipeline GPU time table accumulated since the last call, then reset (None unless
/// OCAK_GPU_PROFILE is set and something was recorded).
pub fn take_gpu_profile_report() -> Option<String> {
    let prof = GPU_PROF.lock().ok()?.take()?;
    if prof.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = prof.iter().map(|(k, v)| (*k, *v)).collect();
    rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    let total: f64 = rows.iter().map(|r| r.1 .1).sum();
    let mut s = format!("ocak GPU profile (dispatches serialized), total {:.1} ms\n", total / 1e6);
    s += &format!("{:<40} {:>9} {:>10} {:>6} {:>9}\n", "pipeline", "calls", "ms", "%", "us/call");
    for (name, (n, ns)) in rows {
        s += &format!(
            "{:<40} {:>9} {:>10.2} {:>6.1} {:>9.1}\n",
            name,
            n,
            ns / 1e6,
            100.0 * ns / total,
            ns / 1e3 / n as f64
        );
    }
    Some(s)
}

// Read only shape words for known push layouts. No tensor, address or token data.
// Indexed work is measured in entries, grouped work in columns, not prompt tokens.
#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
struct Shape(&'static str, u32, u32, &'static str, u32);

fn shape(name: &str, pc: &[u8], gy: u32) -> Option<Shape> {
    let word = |i: usize| Some(u32::from_ne_bytes(pc.get(4*i..4*i+4)?.try_into().ok()?));
    let (family, _) = name.split_once('_')?;
    let (input, start, unit, count) = match family {
        "qmvi" if pc.len() == 32 => ("f32", 3, "entries", gy),
        "qmvqi" if pc.len() == 44 => ("q8", 4, "entries", gy),
        "qmvqid" if pc.len() == 52 => ("q8", 4, "entries", gy),
        "qmmg" if pc.len() == 52 => ("f32", 3, "cols", word(10)?),
        "qmmqg" | "qmmqgcm" if pc.len() == 52 => ("q8", 4, "cols", word(10)?),
        "qmvm" if pc.len() == 28 => ("f32", 3, "batch", word(6)?),
        "qmmt" if pc.len() == 36 => ("f32", 3, "batch", word(6)?),
        "qmvq" | "qmvqr" | "qmvqr16" | "qmvqr5r2c" if pc.len() == 32 => ("q8", 4, "batch", word(7)?),
        "qmmq" | "qmmq256" | "qmmqcm" if pc.len() == 40 => ("q8", 4, "batch", word(7)?),
        _ => return None,
    };
    Some(Shape(input, word(start)?, word(start+1)?, unit, count))
}

#[test]
fn pe_route_shapes() {
    for ty in ["iq2_s", "iq2_xs", "iq2_xxs", "iq3_s"] {
        let w = [0u32,0,0,2048,1021,11,8,7];
        let pc = bytemuck::cast_slice(&w);
        let name = format!("qmvi_{ty}");
        assert_eq!(shape(&name, pc, 6), Some(Shape("f32",2048,1021,"entries",6)));
        assert_eq!(shape(&name, &pc[..24], 6), None);
        assert_eq!(shape("qmvq_q8_0", pc, 1), Some(Shape("q8",1021,11,"batch",7)));
    }
    let w = [0u32,0,0,512,1024,256,0,0,0,4,120,0,120];
    let pc = bytemuck::cast_slice(&w);
    assert_eq!(shape("qmmg_iq2_s", pc, 4), Some(Shape("f32",512,1024,"cols",120)));
    assert_eq!(shape("qmmqg_iq2_s", pc, 4), Some(Shape("q8",1024,256,"cols",120)));
    assert_eq!(shape("unknown", pc, 1), None);
}

pub(crate) fn profile_key(name: &'static str, gx: u32, gy: u32, gz: u32, pc: &[u8]) -> &'static str {
    static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("OCAK_GPU_PROFILE").unwrap_or_default());
    let route = match mode.as_str() {
        "grid" => None,
        "routes" => shape(name, pc, gy),
        _ => return name,
    };
    type Keys = std::collections::HashMap<(&'static str, u32, u32, u32, Option<Shape>), &'static str>;
    static KEYS: Mutex<Option<Keys>> = Mutex::new(None);
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let map = keys.get_or_insert_with(Default::default);
    let key = (name, gx, gy, gz, route);
    if let Some(label) = map.get(&key) { return label; }
    // q_names retains static labels. Bound cardinality in long profiling sessions.
    if mode == "routes" && map.len() >= 4096 { return name; }
    let mut label = format!("{name} [{gx}x{gy}x{gz}]");
    if let Some(Shape(input, k, m, unit, count)) = route {
        label.push_str(&format!(" input={input} k={k} m={m} {unit}={count}"));
    }
    let label: &'static str = Box::leak(label.into_boxed_str());
    map.insert(key, label);
    label
}

pub(crate) fn gpu_profile() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OCAK_GPU_PROFILE").is_ok_and(|v| v != "0"))
}
