// Adapted from Sonnet PE-AUD-02. Fixture data generated offline.
// Harness de auditoria (não faz parte do candidato). Carrega o GGUF sintético e chama ffn_routed_batch.
use super::*;
#[test]
#[ignore = "needs synthetic GGUF from polaris/host.py"]
fn aud_strides() {
    let d = std::env::var("AUD_IN").unwrap();
    let out = std::env::var("AUD_OUT").unwrap();
    for c in ["gateQ4_upQ8", "gateQ8_upQ4", "controlo_Q8_Q8"] {
        for n in [1usize, 5] {
            let rd = |e: &str| -> Vec<f32> { std::fs::read(format!("{d}/{c}.{n}.{e}")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };
            let (x, l) = (rd("x"), rd("l"));
            let r = std::panic::catch_unwind(|| {
                let g = std::sync::Arc::new(GgufFile::open(format!("{d}/{c}.gguf")).unwrap());
                let ex = Qwen4Exec::new(g, 64).unwrap();
                ex.ffn_routed_batch(0, &x, &l, n).unwrap()
            });
            match r {
                Ok(y) => std::fs::write(format!("{out}/{c}.{n}.out"), y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap(),
                Err(_) => panic!("AUD panic {c} n={n}"),
            }
        }
    }
}
#[test]
#[ignore = "needs synthetic GGUF from polaris/host.py"]
fn pe_cpu_rebuild() {
    let path = std::env::var("AUD_IN").unwrap() + "/gateQ4_upQ8.gguf";
    let make = || Qwen4Exec::new(Arc::new(GgufFile::open(&path).unwrap()), 64).unwrap();
    let mut ex = make();
    assert!(!ex.step(9999, 0, true).unwrap_err().requires_reload());
    ex.step(1, 0, true).unwrap();
    ex.fail_after_history = true;
    let err = ex.step(2, 1, true).unwrap_err();
    assert!(err.requires_reload() && !err.is_device_lost());
    assert!(ex.reset_recurrent().is_err(), "retired CPU reset");
    assert!(ex.step(2, 1, true).is_err());
    drop(ex);
    for seq in [[1,2,3], [4,5,6]] {
        let (mut restored, mut fresh) = (make(), make());
        for (i,t) in seq.into_iter().enumerate() {
            restored.step(t, i, true).unwrap();
            fresh.step(t, i, true).unwrap();
            assert!(restored.logits.iter().all(|v| v.is_finite()));
            assert_eq!(restored.logits, fresh.logits);
        }
    }
}

#[test]
#[ignore = "needs synthetic GGUF from polaris/host.py"]
fn pe_cpu_branch() {
    let path = std::env::var("AUD_IN").unwrap() + "/gateQ8_upQ4.gguf";
    let make = || Qwen4Exec::new(Arc::new(GgufFile::open(&path).unwrap()), 64).unwrap();
    let mut ex = make();
    for (i,t) in [1,2].into_iter().enumerate() { ex.step(t,i,true).unwrap(); }
    let prefix = ex.state_clone();
    for tail in [[3,4],[5,6],[3,4]] {
        let mut copy = prefix.clone();
        ex.swap_state(&mut copy);
        let mut fresh = make();
        for (i,t) in [1,2].into_iter().chain(tail).enumerate() {
            fresh.step(t,i,true).unwrap();
            if i>=2 {
                ex.step(t,i,true).unwrap();
                assert_eq!(fresh.logits,ex.logits);
            }
        }
    }
    ex.reset_recurrent().unwrap();
    assert!(ex.cpu_snapshot().0.is_empty());
    assert!(ex.st.kv_k.iter().all(Vec::is_empty));
    assert!(ex.st.kv_v.iter().all(Vec::is_empty));
}
