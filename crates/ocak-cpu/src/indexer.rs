//! Block selection of the sparse-attention indexer for a batch of query positions (CPU).
//!
//! Same arithmetic as the one-token reference in `qwen4_exec.rs::indexer_select`: per head the dot product is added in
//! element order, clamped with `max(0)`, scaled, and the heads are added in order. The AVX2 path holds eight pooled keys
//! per register (one lane each) and uses no FMA, so the scores are the same bits as the scalar ones.

/// Keys per SIMD register.
const LANES: usize = 8;

/// Queries of one layer. `q` is `pos.len() * n_heads * dim` values (already normed and rotated), `pools` the normed
/// pooled keys, `dim` values per block, in block order.
pub struct Queries<'a> {
    pub q: &'a [f32],
    pub pools: &'a [f32],
    /// Cache position of each query. A query only sees the `(pos + 1) / kpool` blocks complete at its position.
    pub pos: &'a [usize],
    pub n_heads: usize,
    pub dim: usize,
    pub kpool: usize,
    pub top_pool: usize,
}

impl Queries<'_> {
    fn blocks(&self, t: usize) -> usize {
        (self.pos[t] + 1) / self.kpool
    }

    /// For each query the ascending positions to attend to, or `None` while every position is kept.
    ///
    /// Panics if `dim`, `n_heads` or `kpool` is zero, or `q` / `pools` are shorter than the queries need.
    pub fn select(&self) -> Vec<Option<Vec<usize>>> {
        assert!(self.dim > 0 && self.n_heads > 0 && self.kpool > 0);
        let row = self.n_heads.checked_mul(self.dim).expect("query size overflow");
        assert!(self.q.len() >= row.checked_mul(self.pos.len()).expect("query size overflow"));
        // Queries that keep every position need no scores.
        let nv: Vec<usize> = (0..self.pos.len())
            .map(|t| Some(self.blocks(t)).filter(|&n| n > self.top_pool).unwrap_or(0))
            .collect();
        let most = nv.iter().copied().max().unwrap_or(0);
        assert!(self.pools.len() >= most.checked_mul(self.dim).expect("key size overflow"));
        let mut scores: Vec<Vec<f32>> = nv.iter().map(|&n| vec![0f32; n]).collect();
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2; the lengths were checked above.
            unsafe { score_avx2(self, most, &mut scores) };
            return self.expand(scores);
        }
        self.score_scalar(&mut scores);
        self.expand(scores)
    }

    fn score_scalar(&self, scores: &mut [Vec<f32>]) {
        let (nih, dim) = (self.n_heads, self.dim);
        let wscale = 1.0 / (dim as f32).sqrt();
        for (t, out) in scores.iter_mut().enumerate() {
            let q = &self.q[t * nih * dim..(t + 1) * nih * dim];
            for (s, kp) in out.iter_mut().zip(self.pools.chunks_exact(dim)) {
                for qh in q.chunks_exact(dim) {
                    *s += qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wscale;
                }
            }
        }
    }

    fn expand(&self, scores: Vec<Vec<f32>>) -> Vec<Option<Vec<usize>>> {
        let kpool = self.kpool;
        scores
            .into_iter()
            .enumerate()
            .map(|(t, s)| {
                if self.blocks(t) <= self.top_pool {
                    return None;
                }
                let mut ranked: Vec<(f32, usize)> = s.into_iter().zip(0..).collect();
                // Highest score first; ties go to the earlier block.
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                ranked.truncate(self.top_pool);
                let mut blocks: Vec<usize> = ranked.into_iter().map(|(_, b)| b).collect();
                blocks.sort_unstable();
                let mut ts: Vec<usize> = blocks.iter().flat_map(|&b| b * kpool..(b + 1) * kpool).collect();
                // The incomplete block of the query itself.
                let pos = self.pos[t];
                ts.extend(pos + 1 - (pos + 1) % kpool..=pos);
                Some(ts)
            })
            .collect()
    }
}

/// # Safety
/// Needs AVX2, and the lengths `select` checks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn score_avx2(a: &Queries, most: usize, scores: &mut [Vec<f32>]) {
    use std::arch::x86_64::*;
    let (nih, dim) = (a.n_heads, a.dim);
    let wscale = _mm256_set1_ps(1.0 / (dim as f32).sqrt());
    let zero = _mm256_setzero_ps();
    let mut keys = vec![0f32; dim * LANES];
    for first in (0..most).step_by(LANES) {
        let n = (most - first).min(LANES);
        // Transpose up to eight keys; unused lanes are zero and never read back.
        keys.fill(0.0);
        for l in 0..n {
            for d in 0..dim {
                keys[d * LANES + l] = a.pools[(first + l) * dim + d];
            }
        }
        for (t, out) in scores.iter_mut().enumerate() {
            if out.len() <= first {
                continue;
            }
            let q = &a.q[t * nih * dim..(t + 1) * nih * dim];
            let mut total = zero;
            // Four heads at a time, so that four independent addition chains run side by side.
            for heads in q.chunks(4 * dim) {
                let mut acc = [zero; 4];
                let m = heads.len() / dim;
                if m == 4 {
                    for d in 0..dim {
                        let k = _mm256_loadu_ps(keys.as_ptr().add(d * LANES));
                        for (h, s) in acc.iter_mut().enumerate() {
                            *s = _mm256_add_ps(*s, _mm256_mul_ps(_mm256_set1_ps(heads[h * dim + d]), k));
                        }
                    }
                } else {
                    for d in 0..dim {
                        let k = _mm256_loadu_ps(keys.as_ptr().add(d * LANES));
                        for (h, s) in acc.iter_mut().enumerate().take(m) {
                            *s = _mm256_add_ps(*s, _mm256_mul_ps(_mm256_set1_ps(heads[h * dim + d]), k));
                        }
                    }
                }
                for &s in &acc[..m] {
                    // `max_ps` returns its second operand for NaN, like `f32::max(NaN, 0.0)`.
                    total = _mm256_add_ps(total, _mm256_mul_ps(_mm256_max_ps(s, zero), wscale));
                }
            }
            let mut y = [0f32; LANES];
            _mm256_storeu_ps(y.as_mut_ptr(), total);
            let m = (out.len() - first).min(LANES);
            out[first..first + m].copy_from_slice(&y[..m]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn values(&mut self, n: usize) -> Vec<f32> {
            (0..n)
                .map(|i| match i % 89 {
                    0 => -0.0,
                    1 => 3.0e7,
                    2 => 1.0e-7,
                    _ => (self.next() % 2001) as f32 * 1e-3 - 1.0,
                })
                .collect()
        }
    }

    /// The selection as `qwen4_exec.rs` computes it for one position, copied rather than shared.
    fn reference(q: &[f32], pools: &[f32], pos: usize, nih: usize, idim: usize, kpool: usize, top: usize) -> Option<Vec<usize>> {
        let nv = (pos + 1) / kpool;
        if nv <= top {
            return None;
        }
        let wscale = 1.0 / (idim as f32).sqrt();
        let mut score: Vec<(f32, usize)> = (0..nv)
            .map(|b| {
                let kp = &pools[b * idim..(b + 1) * idim];
                let mut s = 0f32;
                for h in 0..nih {
                    let qh = &q[h * idim..(h + 1) * idim];
                    s += qh.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wscale;
                }
                (s, b)
            })
            .collect();
        score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        score.truncate(top);
        let mut blocks: Vec<usize> = score.iter().map(|&(_, b)| b).collect();
        blocks.sort_unstable();
        let mut ts: Vec<usize> = blocks.iter().flat_map(|&b| b * kpool..(b + 1) * kpool).collect();
        ts.extend(pos + 1 - (pos + 1) % kpool..=pos);
        Some(ts)
    }

    fn check(a: &Queries) {
        let row = a.n_heads * a.dim;
        let got = a.select();
        assert_eq!(got.len(), a.pos.len());
        for (t, g) in got.iter().enumerate() {
            let q = &a.q[t * row..(t + 1) * row];
            let want = reference(q, a.pools, a.pos[t], a.n_heads, a.dim, a.kpool, a.top_pool);
            assert_eq!(*g, want, "t={t} pos={} nih={} dim={}", a.pos[t], a.n_heads, a.dim);
        }
        // The scores themselves must be the same bits, not only give the same ranking.
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let nv: Vec<usize> = (0..a.pos.len()).map(|t| a.blocks(t)).collect();
            let mut x: Vec<Vec<f32>> = nv.iter().map(|&n| vec![0f32; n]).collect();
            let mut y = x.clone();
            unsafe { score_avx2(a, nv.iter().copied().max().unwrap_or(0), &mut x) };
            a.score_scalar(&mut y);
            let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&x), bits(&y), "nih={} dim={}", a.n_heads, a.dim);
        }
    }

    #[test]
    fn matches_the_one_token_reference() {
        let mut r = Rng(5);
        for n in [1usize, 2, 3, 4, 7, 8, 9, 17] {
            for nih in [1usize, 3, 4, 5, 8] {
                for dim in [1usize, 7, 64, 128] {
                    for (kpool, top) in [(4usize, 3usize), (32, 2), (5, 9), (1, 0)] {
                        // Consecutive positions, so the causal boundary moves inside the batch.
                        let start = (r.next() % 120) as usize;
                        let pos: Vec<usize> = (start..start + n).collect();
                        let q = r.values(n * nih * dim);
                        let pools = r.values((start + n) / kpool * dim);
                        check(&Queries {
                            q: &q,
                            pools: &pools,
                            pos: &pos,
                            n_heads: nih,
                            dim,
                            kpool,
                            top_pool: top,
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn ties_keep_the_earlier_blocks() {
        // Every score is zero (all dot products negative), then all equal and positive.
        for sign in [-1.0f32, 1.0] {
            let (q, pools) = (vec![sign; 4 * 8], vec![1.0f32; 20 * 8]);
            let a = Queries {
                q: &q,
                pools: &pools,
                pos: &[81],
                n_heads: 4,
                dim: 8,
                kpool: 4,
                top_pool: 3,
            };
            assert_eq!(a.select()[0], Some((0..12).chain(80..=81).collect()));
            check(&a);
        }
    }

    #[test]
    fn later_keys_are_not_visible() {
        let mut r = Rng(9);
        let (q, mut pools) = (r.values(3 * 4 * 16), r.values(40 * 16));
        let pos = [30usize, 63, 100];
        let run = |pools: &[f32]| {
            Queries {
                q: &q,
                pools,
                pos: &pos,
                n_heads: 4,
                dim: 16,
                kpool: 4,
                top_pool: 2,
            }
            .select()
        };
        let first = run(&pools);
        // Blocks past the first query's 7 must not change its result.
        pools[7 * 16..].fill(1.0e9);
        assert_eq!(run(&pools)[0], first[0]);
        // Only the keys the longest query needs are required.
        assert_eq!(run(&pools[..25 * 16]).len(), 3);
    }

    #[test]
    fn non_finite_keys_and_queries() {
        let mut r = Rng(21);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (mut q, mut pools) = (r.values(2 * 5 * 16), r.values(30 * 16));
            q[3 * 16 + 2] = bad;
            for b in [0, 9, 29] {
                pools[b * 16 + 5] = bad;
            }
            check(&Queries {
                q: &q,
                pools: &pools,
                pos: &[118, 119],
                n_heads: 5,
                dim: 16,
                kpool: 4,
                top_pool: 6,
            });
        }
    }

    #[test]
    fn short_contexts_and_empty_batches() {
        let q = [0f32; 8];
        let a = Queries {
            q: &q,
            pools: &[],
            pos: &[0, 7],
            n_heads: 1,
            dim: 4,
            kpool: 4,
            top_pool: 2,
        };
        assert_eq!(a.select(), vec![None, None]);
        assert!(Queries { pos: &[], ..a }.select().is_empty());
    }
}
