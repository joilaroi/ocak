//! AVX2 kernels for f32 activations that keep the reduction order of the scalar ones, so their results are the same
//! bits. IQ2 blocks are decoded eight weights at a time; in a batch each SIMD lane is one activation row and adds its
//! products in element order. No FMA: the reference rounds the product before adding it.
use ocak_gguf::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use ocak_gguf::quant::get_scale_min_k4;
use ocak_gguf::GgmlType;
use std::arch::x86_64::*;

const BLOCK: usize = 256;
const LANES: usize = 8;

/// The same three features the other f32 kernels ask for. `std` also checks that the OS saves the YMM registers.
pub(crate) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}

pub(crate) fn is_iq2(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S)
}

fn f16_at(b: &[u8], o: usize) -> f32 {
    half::f16::from_le_bytes([b[o], b[o + 1]]).to_f32()
}

/// Eight weights: `grid` bytes times `scale`, negated where `signs` has a bit set.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn group(grid: u64, signs: u8, scale: f32, out: &mut [f32]) {
    debug_assert!(out.len() >= 8);
    let g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(grid as i64)));
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let set = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(signs as i32), bits), bits);
    let flip = _mm256_castsi256_ps(_mm256_slli_epi32(set, 31));
    _mm256_storeu_ps(out.as_mut_ptr(), _mm256_xor_ps(_mm256_mul_ps(_mm256_set1_ps(scale), g), flip));
}

/// Same values as `dequantize_row` for one 256-element IQ2 block.
#[target_feature(enable = "avx2")]
unsafe fn decode_iq2(ty: GgmlType, b: &[u8], out: &mut [f32; BLOCK]) {
    let d = f16_at(b, 0);
    let scale = |s: u8| d * (0.5 + s as f32) * 0.25;
    for (t, o) in out.chunks_exact_mut(8).enumerate() {
        let (ib, l) = (t / 4, t % 4);
        match ty {
            GgmlType::IQ2XXS => {
                let at = 2 + 8 * ib;
                let a1 = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]);
                group(
                    IQ2XXS_GRID[b[at + l] as usize],
                    KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize],
                    scale((a1 >> 28) as u8),
                    o,
                );
            }
            GgmlType::IQ2XS => {
                let q = u16::from_le_bytes([b[2 + 2 * t], b[3 + 2 * t]]);
                let s = (b[66 + ib] >> (4 * (l / 2))) & 0xF;
                group(IQ2XS_GRID[(q & 511) as usize], KSIGNS_IQ2XS[(q >> 9) as usize], scale(s), o);
            }
            _ => {
                let high = ((b[66 + ib] as usize) << (8 - 2 * l)) & 0x300;
                let s = (b[74 + ib] >> (4 * (l / 2))) & 0xF;
                group(IQ2S_GRID[b[2 + t] as usize | high], b[34 + t], scale(s), o);
            }
        }
    }
}

/// `dot_iq_generic` with the block decoded by AVX2.
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn dot_iq2(ty: GgmlType, w: &[u8], x: &[f32]) -> f32 {
    let mut tmp = [0f32; BLOCK];
    let mut acc = 0f32;
    let bb = ty.block().map_or(1, |(_, bb)| bb);
    for (b, xb) in w.chunks_exact(bb).zip(x.chunks_exact(BLOCK)) {
        decode_iq2(ty, b, &mut tmp);
        let mut s = 0f32;
        for i in 0..BLOCK {
            s += tmp[i] * xb[i];
        }
        acc += s;
    }
    acc
}

/// `n` activation rows of `k` elements, stored element-major in groups of `LANES` (missing lanes are zero).
pub(crate) struct Batch {
    lanes: Vec<f32>,
    k: usize,
    n: usize,
}

impl Batch {
    /// None when this format, width or CPU has no batched kernel, or for a single row.
    pub(crate) fn new(ty: GgmlType, xs: &[f32], k: usize, n: usize) -> Option<Self> {
        if !(is_iq2(ty) || ty == GgmlType::Q4K) || n < 2 || k == 0 || !k.is_multiple_of(BLOCK) || !available() {
            return None;
        }
        let xs = &xs[..n.checked_mul(k)?];
        let mut lanes = vec![0f32; n.div_ceil(LANES).checked_mul(LANES)?.checked_mul(k)?];
        for (t, x) in xs.chunks_exact(k).enumerate() {
            let base = t / LANES * k * LANES + t % LANES;
            for (i, &v) in x.iter().enumerate() {
                lanes[base + i * LANES] = v;
            }
        }
        Some(Self { lanes, k, n })
    }

    /// `out[t] = dot(row, xs[t])` for every activation row. `row` is one weight row of the batch's width.
    pub(crate) fn dot_row(&self, ty: GgmlType, row: &[u8], out: &mut [f32]) {
        assert!(out.len() == self.n && ty.row_bytes(self.k) == Some(row.len()));
        for (x, o) in self.lanes.chunks_exact(self.k * LANES).zip(out.chunks_mut(LANES)) {
            let mut y = [0f32; LANES];
            // SAFETY: `new` checked the CPU features.
            unsafe {
                if ty == GgmlType::Q4K {
                    q4k_lanes(row, x, &mut y);
                } else {
                    iq2_lanes(ty, row, x, &mut y);
                }
            }
            o.copy_from_slice(&y[..o.len()]);
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2_lanes(ty: GgmlType, w: &[u8], x: &[f32], y: &mut [f32; LANES]) {
    let mut tmp = [0f32; BLOCK];
    let mut acc = _mm256_setzero_ps();
    let bb = ty.block().map_or(1, |(_, bb)| bb);
    for (b, xb) in w.chunks_exact(bb).zip(x.chunks_exact(BLOCK * LANES)) {
        decode_iq2(ty, b, &mut tmp);
        let mut s = _mm256_setzero_ps();
        for (i, &v) in tmp.iter().enumerate() {
            s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_set1_ps(v), _mm256_loadu_ps(xb.as_ptr().add(i * LANES))));
        }
        acc = _mm256_add_ps(acc, s);
    }
    _mm256_storeu_ps(y.as_mut_ptr(), acc);
}

/// `dot_q4k` with one activation row per lane: the same two half-group sums, combined in the same order.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k_lanes(w: &[u8], x: &[f32], y: &mut [f32; LANES]) {
    let mut acc = _mm256_setzero_ps();
    for (b, xb) in w.chunks_exact(144).zip(x.chunks_exact(BLOCK * LANES)) {
        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
        for g in 0..4 {
            let q = &b[16 + g * 32..48 + g * 32];
            let xg = xb[g * 64 * LANES..(g + 1) * 64 * LANES].as_ptr();
            let (sc1, m1) = get_scale_min_k4(2 * g, &b[4..16]);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, &b[4..16]);
            let mut sum = [_mm256_setzero_ps(); 2];
            let mut sx = [_mm256_setzero_ps(); 2];
            for (l, &z) in q.iter().enumerate() {
                for (half, code) in [z & 0xF, z >> 4].into_iter().enumerate() {
                    let xv = _mm256_loadu_ps(xg.add((half * 32 + l) * LANES));
                    sum[half] = _mm256_add_ps(sum[half], _mm256_mul_ps(_mm256_set1_ps(code as f32), xv));
                    sx[half] = _mm256_add_ps(sx[half], xv);
                }
            }
            for (half, (sc, min)) in [(sc1, m1), (sc2, m2)].into_iter().enumerate() {
                let a = _mm256_mul_ps(_mm256_set1_ps(d * sc as f32), sum[half]);
                let c = _mm256_mul_ps(_mm256_set1_ps(dmin * min as f32), sx[half]);
                acc = _mm256_add_ps(acc, _mm256_sub_ps(a, c));
            }
        }
    }
    _mm256_storeu_ps(y.as_mut_ptr(), acc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocak_gguf::quant::dequantize_row;

    const TYPES: [GgmlType; 4] = [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::Q4K];

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Random payloads with ordinary half-float scales (offsets 0, and 2 for Q4_K, of each block).
    fn weights(ty: GgmlType, k: usize, m: usize, r: &mut Rng) -> Vec<u8> {
        let (be, bb) = ty.block().unwrap();
        let mut w: Vec<u8> = (0..k / be * bb * m).map(|_| r.next() as u8).collect();
        for b in w.chunks_exact_mut(bb) {
            b[..2].copy_from_slice(&half::f16::from_f32((r.next() % 997) as f32 * 1e-4 - 0.05).to_le_bytes());
            if ty == GgmlType::Q4K {
                b[2..4].copy_from_slice(&half::f16::from_f32((r.next() % 991) as f32 * 1e-4).to_le_bytes());
            }
        }
        w
    }

    fn activations(len: usize, r: &mut Rng) -> Vec<f32> {
        (0..len)
            .map(|i| match i % 97 {
                0 => 0.0,
                1 => -0.0,
                // Large and small magnitudes, so a different reduction order would show.
                2 => 3.0e7,
                3 => 1.0e-7,
                _ => (r.next() % 100_000) as f32 * 1e-4 - 5.0,
            })
            .collect()
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The scalar kernels as they were: decode with `ocak-gguf` and add in element order (Q4_K: per half group).
    fn reference(ty: GgmlType, w: &[u8], x: &[f32]) -> f32 {
        let (be, bb) = ty.block().unwrap();
        let mut acc = 0f32;
        for (b, xb) in w.chunks_exact(bb).zip(x.chunks_exact(be)) {
            if ty != GgmlType::Q4K {
                let mut tmp = [0f32; BLOCK];
                dequantize_row(ty, b, &mut tmp, be);
                acc += tmp.iter().zip(xb).fold(0f32, |s, (a, b)| s + a * b);
                continue;
            }
            let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
            for h in 0..8 {
                let (sc, min) = get_scale_min_k4(h, &b[4..16]);
                let (mut sum, mut sx) = (0f32, 0f32);
                for l in 0..32 {
                    let z = b[16 + h / 2 * 32 + l];
                    sum += (if h % 2 == 0 { z & 15 } else { z >> 4 }) as f32 * xb[h * 32 + l];
                    sx += xb[h * 32 + l];
                }
                acc += d * sc as f32 * sum - dmin * min as f32 * sx;
            }
        }
        acc
    }

    #[test]
    fn iq2_decode_matches_gguf_for_every_bit_pattern_sampled() {
        if !available() {
            return;
        }
        let mut r = Rng(7);
        for ty in &TYPES[..3] {
            for _ in 0..4000 {
                let (_, bb) = ty.block().unwrap();
                // Any bytes, including non-finite and denormal scales.
                let b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
                let (mut got, mut want) = ([0f32; BLOCK], [0f32; BLOCK]);
                unsafe { decode_iq2(*ty, &b, &mut got) };
                dequantize_row(*ty, &b, &mut want, BLOCK);
                assert!(got.iter().zip(&want).all(|(a, b)| same(*a, *b)), "{}", ty.name());
            }
        }
    }

    #[test]
    fn public_entry_points_keep_the_scalar_bits() {
        let mut r = Rng(11);
        for ty in TYPES {
            for k in [256usize, 512, 2048] {
                for m in [1usize, 3, 65] {
                    for n in [1usize, 2, 3, 4, 7, 8, 9, 17] {
                        let w = weights(ty, k, m, &mut r);
                        let xs = activations(k * n, &mut r);
                        let rb = ty.row_bytes(k).unwrap();
                        let want: Vec<f32> = (0..n * m)
                            .map(|i| reference(ty, &w[(i % m) * rb..(i % m + 1) * rb], &xs[(i / m) * k..(i / m + 1) * k]))
                            .collect();
                        for (t, x) in xs.chunks_exact(k).enumerate() {
                            let mut y = vec![0f32; m];
                            crate::gemv::gemv_f32(ty, &w, x, &mut y, k, m);
                            assert!(
                                y.iter().zip(&want[t * m..]).all(|(a, b)| same(*a, *b)),
                                "gemv {} {k} {m}",
                                ty.name()
                            );
                        }
                        if let Some(batch) = Batch::new(ty, &xs, k, n) {
                            let mut out = vec![0f32; n];
                            for row in 0..m {
                                batch.dot_row(ty, &w[row * rb..(row + 1) * rb], &mut out);
                                assert!((0..n).all(|t| same(out[t], want[t * m + row])), "batch {} {k} {m} {n}", ty.name());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn non_finite_activations_and_scales_stay_in_their_row() {
        let mut r = Rng(13);
        for ty in TYPES {
            let (k, n) = (512usize, 5);
            let mut w = weights(ty, k, 1, &mut r);
            let mut xs = activations(k * n, &mut r);
            xs[k + 300] = f32::NAN;
            xs[3 * k + 511] = f32::INFINITY;
            for pass in 0..2 {
                if pass == 1 {
                    w[..2].copy_from_slice(&0x7C00u16.to_le_bytes());
                }
                if let Some(batch) = Batch::new(ty, &xs, k, n) {
                    let mut out = vec![0f32; n];
                    batch.dot_row(ty, &w, &mut out);
                    assert!(
                        (0..n).all(|t| same(out[t], reference(ty, &w, &xs[t * k..(t + 1) * k]))),
                        "{}",
                        ty.name()
                    );
                    assert!(!out[1].is_finite() && !out[3].is_finite() && (pass == 1 || out[0].is_finite()));
                }
            }
        }
    }

    #[test]
    fn batch_refuses_what_it_does_not_cover() {
        let xs = vec![0f32; 1024];
        assert!(Batch::new(GgmlType::IQ2XS, &xs, 256, 1).is_none());
        assert!(Batch::new(GgmlType::IQ2XS, &xs, 128, 4).is_none());
        assert!(Batch::new(GgmlType::Q8_0, &xs, 256, 4).is_none());
        assert!(Batch::new(GgmlType::IQ2XS, &xs, 0, 4).is_none());
    }
}
