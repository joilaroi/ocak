//! DISCO review: synthetic acceptance probes. A failing test marks a reproduced gap.
//! Rule under test: equivalent bytes or safe refusal.
use super::*;
use std::path::{Path, PathBuf};

const N: usize = 16; // experts per layer
const ROW: usize = 64; // f32 per row

struct Tmp(PathBuf);
impl Tmp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("disco-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn put(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

/// Minimal GGUF: `layers` MoE layers of (up, down) F32 [ROW, rows, N], followed by a dense tail tensor.
fn write_gguf(path: &Path, layers: usize, rows: usize, seed: u8) {
    let mut names = Vec::new();
    for il in 0..layers {
        names.push((format!("blk.{il}.ffn_up_exps.weight"), vec![ROW as u64, rows as u64, N as u64]));
        names.push((format!("blk.{il}.ffn_down_exps.weight"), vec![ROW as u64, rows as u64, N as u64]));
    }
    names.push(("output.weight".into(), vec![32768u64])); // 128 KiB dense tail
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(names.len() as u64).to_le_bytes());
    h.extend_from_slice(&2u64.to_le_bytes());
    put(&mut h, "general.architecture");
    h.extend_from_slice(&8u32.to_le_bytes());
    put(&mut h, "gpt-oss");
    put(&mut h, "general.description"); // 96 KiB: pushes expert data past the 64 KiB head sample
    h.extend_from_slice(&8u32.to_le_bytes());
    put(&mut h, &"x".repeat(96 << 10));
    let mut off = 0u64;
    for (n, d) in &names {
        put(&mut h, n);
        h.extend_from_slice(&(d.len() as u32).to_le_bytes());
        for x in d {
            h.extend_from_slice(&x.to_le_bytes());
        }
        h.extend_from_slice(&0u32.to_le_bytes()); // F32
        h.extend_from_slice(&off.to_le_bytes());
        off = (off + 4 * d.iter().product::<u64>()).next_multiple_of(32);
    }
    h.resize(h.len().next_multiple_of(32), 0);
    let start = h.len();
    h.extend((0..off as usize).map(|i| ((i as u64).wrapping_mul(2654435761).wrapping_add(seed as u64 * 977) >> 11) as u8));
    assert!(h.len() > start);
    std::fs::write(path, h).unwrap();
}

struct Src {
    shards: Vec<ShardFile>,
    layers: Vec<Option<LayerDiskDesc>>,
}

fn load(path: &Path) -> Src {
    let g = GgufFile::open_as_stored(path).unwrap();
    let mut layers = Vec::new();
    let mut il = 0;
    while let Some(up) = g.tensor(&format!("blk.{il}.ffn_up_exps.weight")) {
        let dn = g.tensor(&format!("blk.{il}.ffn_down_exps.weight")).unwrap();
        let (_, a) = g.tensor_file_location(up).unwrap();
        let (_, b) = g.tensor_file_location(dn).unwrap();
        layers.push(Some(LayerDiskDesc {
            n_tensors: 2,
            shard_idx: [0; 3],
            base_off: [a, b, 0],
            slice_bytes: [up.n_bytes / N as u64, dn.n_bytes / N as u64, 0],
            total_bytes: [up.n_bytes, dn.n_bytes, 0],
            n_expert: N,
        }));
        il += 1;
    }
    Src {
        shards: vec![open_shard(path, false).unwrap()],
        layers,
    }
}

fn build(src: &Path, sc: &Path) -> Result<PackedSidecar, EngineError> {
    let s = load(src);
    build_sidecar_at(sc, &s.shards, &s.shards, &s.layers, false)
}

/// Number of expert records whose sidecar bytes differ from the source GGUF.
fn mismatches(src: &Path, sc: &PackedSidecar) -> usize {
    let s = load(src);
    let file = std::fs::read(src).unwrap();
    let mut bad = 0;
    for (il, d) in s.layers.iter().enumerate() {
        let d = d.unwrap();
        let p = sc.layers[il].unwrap();
        for e in 0..N {
            let mut want = Vec::new();
            for k in 0..2 {
                let sl = d.slice_bytes[k] as usize;
                let o = d.base_off[k] as usize + e * sl;
                want.extend_from_slice(&file[o..o + sl]);
            }
            let mut got = vec![0u8; want.len()];
            let r = read_shard_exact_at(&sc.shard, p.base_off + (e * p.packed_stride) as u64, &mut got);
            if r.is_err() || got != want {
                bad += 1;
            }
        }
    }
    bad
}

fn flip(path: &Path, at: u64) {
    let mut v = std::fs::read(path).unwrap();
    v[at as usize] ^= 0x5a;
    std::fs::write(path, v).unwrap();
}

fn reopen(src: &Path, sc: &Path) -> Result<Option<PackedSidecar>, String> {
    let s = load(src);
    let (size, hash) = compute_source_fingerprint(&s.shards).unwrap();
    try_open_sidecar_at(sc, size, hash, &s.layers, false)
}

#[test]
fn control_clean_build_head_change_and_truncation() {
    let t = Tmp::new("ctl");
    let (src, sc) = (t.0.join("m.gguf"), t.0.join("m.gguf.ocak-exp"));
    write_gguf(&src, 3, 64, 1);
    assert_eq!(mismatches(&src, &build(&src, &sc).unwrap()), 0);
    assert!(reopen(&src, &sc).unwrap().is_some());
    let pristine = std::fs::read(&src).unwrap();
    flip(&src, 1000);
    assert!(reopen(&src, &sc).is_err(), "change inside head sample");
    std::fs::write(&src, &pristine).unwrap();
    let full = std::fs::read(&sc).unwrap();
    for cut in [0, 100, ALIGN - 1, ALIGN, full.len() - 1] {
        std::fs::write(&sc, &full[..cut]).unwrap();
        assert!(reopen(&src, &sc).is_err(), "truncated at {cut}");
    }
}

#[test]
#[ignore = "DISCO: reproduced gap, run with --ignored"]
fn r1_source_change_between_samples_must_refuse_sidecar() {
    let t = Tmp::new("r1");
    let (src, sc) = (t.0.join("m.gguf"), t.0.join("m.gguf.ocak-exp"));
    write_gguf(&src, 3, 64, 1);
    build(&src, &sc).unwrap();
    let s = load(&src);
    flip(&src, s.layers[1].unwrap().base_off[0] + 5);
    match reopen(&src, &sc) {
        Err(_) => {}
        Ok(x) => panic!("stale sidecar accepted; differing records = {}", mismatches(&src, &x.unwrap())),
    }
}

#[test]
fn r2_shifted_layer_offset_must_refuse_sidecar() {
    let t = Tmp::new("r2a");
    let (src, sc) = (t.0.join("m.gguf"), t.0.join("m.gguf.ocak-exp"));
    write_gguf(&src, 3, 64, 1);
    build(&src, &sc).unwrap();
    let mut v = std::fs::read(&sc).unwrap();
    let o = SIDECAR_HDR_PREFIX + 16; // base_off of layer 0
    let b = u64::from_le_bytes(v[o..o + 8].try_into().unwrap()) + ALIGN as u64;
    v[o..o + 8].copy_from_slice(&b.to_le_bytes());
    std::fs::write(&sc, v).unwrap();
    match reopen(&src, &sc) {
        Err(_) => {}
        Ok(x) => panic!("shifted table accepted; differing records = {}", mismatches(&src, &x.unwrap())),
    }
}

/// Split with `--delete-source` semantics; returns the original bytes.
fn split_sole(src: &Path, bb: &Path) -> Vec<u8> {
    let original = std::fs::read(src).unwrap();
    split_gguf_experts(src, bb, None, true).unwrap();
    assert!(!src.exists());
    original
}

fn restored_experts_equal(bb: &Path, original_path: &Path, original: &[u8]) -> Result<bool, EngineError> {
    let out = bb.with_extension("restored");
    let _ = std::fs::remove_file(&out);
    restore_split_gguf(bb, &out)?;
    std::fs::write(original_path, original).unwrap();
    let a = GgufFile::open_as_stored(original_path).unwrap();
    let b = GgufFile::open_as_stored(&out).unwrap();
    Ok(a.tensors.len() == b.tensors.len()
        && a.tensors
            .iter()
            .all(|t| b.tensor(&t.name).is_some_and(|u| a.tensor_data(t) == b.tensor_data(u))))
}

#[test]
fn control_split_restore_roundtrip_and_truncated_sole_source() {
    let t = Tmp::new("rt");
    let (src, bb) = (t.0.join("m.gguf"), t.0.join("m-backbone.gguf"));
    write_gguf(&src, 3, 64, 1);
    let original = split_sole(&src, &bb);
    assert!(restored_experts_equal(&bb, &t.0.join("cmp.gguf"), &original).unwrap());
    let sc = sidecar_path_for(&src);
    let v = std::fs::read(&sc).unwrap();
    std::fs::write(&sc, &v[..v.len() - 1]).unwrap();
    let out = t.0.join("out2.gguf");
    assert!(restore_split_gguf(&bb, &out).is_err());
    assert!(!out.exists());
}

#[test]
#[ignore = "DISCO: reproduced gap, run with --ignored"]
fn r2_corrupt_payload_of_sole_source_must_not_restore_silently() {
    let t = Tmp::new("r2b");
    let (src, bb) = (t.0.join("m.gguf"), t.0.join("m-backbone.gguf"));
    write_gguf(&src, 3, 64, 1);
    let original = split_sole(&src, &bb);
    flip(&sidecar_path_for(&src), 3 * ALIGN as u64);
    match restored_experts_equal(&bb, &t.0.join("cmp.gguf"), &original) {
        Err(_) => {}
        Ok(eq) => assert!(eq, "restore returned Ok with altered expert bytes"),
    }
}

#[test]
fn r4_build_must_not_replace_sole_source_sidecar() {
    let t = Tmp::new("r4a");
    let (src, bb) = (t.0.join("m.gguf"), t.0.join("m-backbone.gguf"));
    write_gguf(&src, 3, 64, 1);
    let original = split_sole(&src, &bb);
    write_gguf(&src, 3, 64, 2); // newer model downloaded under the same name
    // Same call that OCAK_EXPERT_SIDECAR=build|rebuild makes for `src`.
    let built = build(&src, &sidecar_path_for(&src));
    if built.is_ok() {
        let r = restored_experts_equal(&bb, &t.0.join("cmp.gguf"), &original);
        panic!(
            "sole-source sidecar replaced; old backbone restore = {:?}",
            r.map_err(|e| e.to_string())
        );
    }
}

#[test]
fn r4_second_split_must_not_replace_sole_source_sidecar() {
    let t = Tmp::new("r4b");
    let (src, bb) = (t.0.join("m.gguf"), t.0.join("m-backbone.gguf"));
    write_gguf(&src, 3, 64, 1);
    let original = split_sole(&src, &bb);
    write_gguf(&src, 3, 64, 2);
    if split_gguf_experts(&src, &t.0.join("v2-backbone.gguf"), None, false).is_ok() {
        let r = restored_experts_equal(&bb, &t.0.join("cmp.gguf"), &original);
        panic!(
            "second split replaced the sidecar; old backbone restore = {:?}",
            r.map_err(|e| e.to_string())
        );
    }
}

#[test]
#[ignore = "DISCO: reproduced gap, run with --ignored"]
fn r3_concurrent_builders_never_publish_incomplete_state() {
    let t = Tmp::new("r3");
    let (src, sc) = (t.0.join("m.gguf"), t.0.join("m.gguf.ocak-exp"));
    write_gguf(&src, 4, 512, 1); // 16 MiB of expert data
    let (rounds, mut ok, mut err, mut bad_ok, mut bad_file) = (200, 0, 0, 0, 0);
    for r in 0..rounds {
        let _ = std::fs::remove_file(&sc);
        let res: Vec<_> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..2)
                .map(|i| {
                    let (src, sc) = (&src, &sc);
                    s.spawn(move || {
                        std::thread::sleep(std::time::Duration::from_micros(i * (r as u64 * 997 % 60000)));
                        // Check the moment this builder reports success, while the other may still run.
                        build(src, sc).map(|p| mismatches(src, &p))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for x in res {
            match x {
                Ok(m) => {
                    ok += 1;
                    bad_ok += usize::from(m != 0);
                }
                Err(_) => err += 1,
            }
        }
        if let Ok(Some(p)) = reopen(&src, &sc) {
            bad_file += usize::from(mismatches(&src, &p) != 0);
        } else if sc.exists() {
            bad_file += 1;
        }
    }
    println!("rounds={rounds} ok={ok} err={err} ok_with_wrong_bytes={bad_ok} published_bad={bad_file}");
    assert!(ok >= rounds);
    assert_eq!((bad_ok, bad_file), (0, 0));
}

#[test]
fn control_reads_unaligned_overlapping_and_eof() {
    let t = Tmp::new("io");
    let p = t.0.join("blob");
    let data: Vec<u8> = (0..3 * (1 << 20) + 123).map(|i| (i * 31 + (i >> 9)) as u8).collect();
    std::fs::write(&p, &data).unwrap();
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().sync_all().unwrap();
    for want_direct in [false, true] {
        let s = open_shard(&p, want_direct).unwrap();
        println!("want_direct={want_direct} direct={}", s.direct);
        std::thread::scope(|sc| {
            for w in 0..6 {
                let (s, data) = (&s, &data);
                sc.spawn(move || {
                    let mut b = AlignedBuf::new(ALIGN);
                    for i in 0..300usize {
                        let len = 1 + (i * 7919 + w * 13) % 20000;
                        let off = (i * 104729 + w * 4095) % (data.len() - len);
                        let mut got = vec![0u8; len];
                        read_shard_slice(s, off as u64, &mut got, &mut b).unwrap();
                        assert!(got == data[off..off + len], "off={off} len={len}");
                    }
                });
            }
        });
        let mut b = AlignedBuf::new(ALIGN);
        let mut tail = vec![0u8; 200];
        read_shard_slice(&s, (data.len() - 200) as u64, &mut tail, &mut b).unwrap();
        assert!(tail == data[data.len() - 200..]);
        for off in [data.len() - 199, data.len(), data.len() + ALIGN] {
            assert!(read_shard_slice(&s, off as u64, &mut tail, &mut b).is_err(), "past EOF {off}");
        }
        let mut z = AlignedBuf::new(2 * ALIGN);
        assert!(read_shard_aligned_zero_copy(&s, (data.len() / ALIGN * ALIGN) as u64, z.slice_mut(ALIGN), None).is_err());
    }
}

/// Helper process for the kill probe; does nothing unless DISCO_R3_SRC is set.
#[test]
#[ignore = "DISCO: helper process"]
fn r3_child_builder() {
    if let Ok(src) = std::env::var("DISCO_R3_SRC") {
        let src = PathBuf::from(src);
        let _ = build(&src, &sidecar_path_for(&src));
    }
}

#[test]
#[ignore = "DISCO: reproduced gap, run with --ignored"]
fn r3_killed_second_process_must_not_leave_incomplete_sidecar() {
    let t = Tmp::new("r3k");
    let src = t.0.join("m.gguf");
    let sc = sidecar_path_for(&src);
    write_gguf(&src, 4, 512, 1);
    let started = std::time::Instant::now();
    build(&src, &sc).unwrap();
    let one = started.elapsed().as_micros() as u64;
    let (rounds, mut first_ok, mut persistent_bad, mut accepted_bad) = (150u64, 0, 0, 0);
    for r in 0..rounds {
        let _ = std::fs::remove_file(&sc);
        let mut child = None;
        let res = std::thread::scope(|s| {
            let h = s.spawn(|| build(&src, &sc).map(drop));
            std::thread::sleep(std::time::Duration::from_micros(r * 997 % one.max(1)));
            child = Some(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["disk_expert_store::disco_review_tests::r3_child_builder", "--exact", "--ignored"])
                    .env("DISCO_R3_SRC", &src)
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .unwrap(),
            );
            h.join().unwrap()
        });
        let mut child = child.unwrap();
        let _ = child.kill(); // the second process dies as soon as the first reports
        child.wait().unwrap();
        if res.is_ok() {
            first_ok += 1;
            if sc.exists() {
                match reopen(&src, &sc) {
                    Ok(Some(p)) if mismatches(&src, &p) != 0 => {
                        persistent_bad += 1;
                        accepted_bad += 1;
                    }
                    Ok(_) => {}
                    Err(_) => persistent_bad += 1,
                }
            }
        }
    }
    println!("rounds={rounds} first_ok={first_ok} persistent_bad={persistent_bad} accepted_on_reopen={accepted_bad}");
    assert!(first_ok > 0);
    assert_eq!(persistent_bad, 0);
}

#[test]
#[ignore = "DISCO: run with OCAK_EXPERT_SIDECAR=build"]
fn r4_runtime_build_mode_must_not_replace_sole_source_sidecar() {
    assert_eq!(std::env::var("OCAK_EXPERT_SIDECAR").as_deref(), Ok("build"));
    let t = Tmp::new("r4c");
    let (src, bb) = (t.0.join("m.gguf"), t.0.join("m-backbone.gguf"));
    write_gguf(&src, 3, 64, 1);
    let original = split_sole(&src, &bb);
    write_gguf(&src, 3, 64, 2);
    let g = GgufFile::open_as_stored(&src).unwrap();
    let pairs: Vec<_> = (0..3)
        .map(|il| {
            let up = g.tensor(&format!("blk.{il}.ffn_up_exps.weight")).unwrap();
            Some([up, g.tensor(&format!("blk.{il}.ffn_down_exps.weight")).unwrap()])
        })
        .collect();
    let store = DiskExpertStore::from_gguf_pairs_with_policy(&g, &pairs, RamBudgetPolicy::fixed(1 << 20));
    if store.is_ok() {
        let r = restored_experts_equal(&bb, &t.0.join("cmp.gguf"), &original);
        panic!(
            "public loader replaced the sole-source sidecar; old restore = {:?}",
            r.map_err(|e| e.to_string())
        );
    }
}

#[test]
fn pe_split_reuse_compares_unsampled_bytes_even_when_source_is_kept() {
    let t = Tmp::new("reuse");
    let (src, bb) = (t.0.join("m.gguf"), t.0.join("new.gguf"));
    write_gguf(&src, 3, 64, 1);
    let sc = sidecar_path_for(&src);
    build(&src, &sc).unwrap();
    let at = load(&src).layers[1].unwrap().base_off[0] + 5;
    flip(&src, at);
    assert!(reopen(&src, &sc).unwrap().is_some()); // header alone is insufficient
    assert!(split_gguf_experts(&src, &bb, None, false).is_err());
    assert!(src.exists() && sc.exists() && !bb.exists());
}

#[test]
fn pe_split_does_not_truncate_an_existing_partial() {
    let dir = Tmp::new("claim");
    let src = dir.0.join("src.gguf");
    let bb = dir.0.join("bb.gguf");
    let partial = dir.0.join("bb.gguf.partial");
    write_gguf(&src, 3, 64, 1);
    std::fs::write(&partial, b"other writer").unwrap();
    assert!(split_gguf_experts(&src, &bb, None, false).is_err());
    assert_eq!(std::fs::read(partial).unwrap(), b"other writer");
    assert!(src.exists() && !bb.exists());
}

#[test]
fn rev_int_unrelated_broken_gguf_blocks_rebuild() {
    let t = Tmp::new("revint-dep");
    let (src, sc) = (t.0.join("m.gguf"), t.0.join("m.experts.ocak"));
    write_gguf(&src, 2, 4, 1);
    drop(build(&src, &sc).unwrap());
    // an unrelated, half downloaded model beside it
    std::fs::write(t.0.join("other-download.gguf"), b"GGUF\x03\x00\x00\x00truncated").unwrap();
    write_gguf(&src, 2, 4, 2); // source changed: the sidecar must be rebuilt
    let r = build(&src, &sc);
    println!("REVINT dep: rebuild -> {}", match &r { Ok(_) => "ok".to_string(), Err(e) => e.to_string() });
    assert!(r.err().unwrap().to_string().contains("other-download.gguf"));
}

#[cfg(unix)]
#[test]
fn rev_int_second_builder_reuses_valid_sidecar() {
    use std::os::unix::fs::MetadataExt;
    let t = Tmp::new("revint-twice");
    let (src, sc) = (t.0.join("m.gguf"), t.0.join("m.experts.ocak"));
    write_gguf(&src, 2, 4, 1);
    let first = build(&src, &sc).unwrap();
    let a = std::fs::metadata(&sc).unwrap().ino();
    drop(build(&src, &sc).unwrap()); // a builder that was waiting on the lock
    let b = std::fs::metadata(&sc).unwrap().ino();
    assert_eq!(a, b);
    assert_eq!(mismatches(&src, &first), 0);
    println!("REVINT twice: inode {a} -> {b}; old reader mismatches={}", mismatches(&src, &first));
}
