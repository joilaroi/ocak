//! FP32 parity through the public batched entry points (Q8 off), including B1/2/4/8, more than eight rows, row tails and
//! the `ys[t * m + r]` layout. One test only: `OCAK_CPU_Q8` is read once per process.
use ocak_cpu::gemv::{gemm, gemm_serial, gemv_f32};
use ocak_gguf::GgmlType;

#[test]
fn batched_fp32_matches_one_row_at_a_time() {
    std::env::set_var("OCAK_CPU_Q8", "0");
    assert!(!ocak_cpu::q8::enabled());
    let mut s = 17u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::Q4K] {
        let (be, bb) = ty.block().unwrap();
        for k in [256usize, 768] {
            for m in [1usize, 3, 5, 65, 130] {
                let mut w: Vec<u8> = (0..k / be * bb * m).map(|_| next() as u8).collect();
                for b in w.chunks_exact_mut(bb) {
                    // Ordinary half-float scale (and minimum, for Q4_K).
                    b[..2].copy_from_slice(&0x2000u16.to_le_bytes());
                    if ty == GgmlType::Q4K {
                        b[2..4].copy_from_slice(&0x2400u16.to_le_bytes());
                    }
                }
                for n in [1usize, 2, 4, 8, 9, 17] {
                    let xs: Vec<f32> = (0..n * k).map(|_| (next() % 100_000) as f32 * 1e-4 - 5.0).collect();
                    let mut want = vec![0f32; n * m];
                    for (x, y) in xs.chunks_exact(k).zip(want.chunks_exact_mut(m)) {
                        gemv_f32(ty, &w, x, y, k, m);
                    }
                    for (name, f) in [
                        ("gemm", gemm as fn(_, &[u8], &[f32], &mut [f32], _, _, _)),
                        ("gemm_serial", gemm_serial),
                    ] {
                        let mut ys = vec![123.0f32; n * m + 7];
                        f(ty, &w, &xs, &mut ys[..n * m], k, m, n);
                        let same = ys.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(same, "{name} {} k={k} m={m} n={n}", ty.name());
                        assert!(ys[n * m..].iter().all(|&v| v == 123.0));
                    }
                }
            }
        }
    }
}
