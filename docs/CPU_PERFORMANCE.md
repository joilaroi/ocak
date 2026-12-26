# CPU Performance notes

Working log of CPU backend performance work on Ocak (`ocak-cpu` and CPU execution paths in
`ocak-engine`: `CpuExec`, plus CPU-offloaded MoE expert paths in `Qwen4Exec`, `NemoChonk`,
`Nemotron-H`, and `XingExec`). It records the test hardware, exact measurement commands,
profiling breakdowns, every optimization landed with before/after numbers, and what was tried
and **reverted** so the same dead ends are not repeated.

## Hardware & Build Environment

Measured on a single laptop APU host (`ocak hw` / `lscpu`):

- **CPU:** AMD Ryzen 5 5500U with Radeon Graphics (Zen 2 Lucienne, Family 23 Model 104),
  6 physical cores / 12 logical threads (SMT), 1400–4050 MHz boost, 15W sustained / ~22W burst
  STAPM power envelope.
- **Cache hierarchy:**
  - L1d: 192 KiB (6 × 32 KiB, 8-way)
  - L1i: 192 KiB (6 × 32 KiB)
  - L2: 3 MiB (6 × 512 KiB unified, private per core)
  - L3: 8 MiB (2 × 4 MiB shared across 2 CCXs of 3 cores each)
- **ISA extensions:** `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`, `sse4_1`, `sse4_2`, `ssse3`,
  `popcnt`, `3dnowprefetch` (no AVX-512, no AVX-VNNI).
- **RAM:** 11.02 GiB total (~7.0 GiB available during benchmarks; heavy GUI apps closed).
- **OS & Toolchain:** Linux `7.4.0-3-cachyos`, `rustc 1.101.0 (4fe83d837 2026-12-22)`,
  `cargo 1.101.0`.
- **Release profile (`Cargo.toml`):** `opt-level = 3`, `lto = "thin"`, `codegen-units = 4`,
  `debug = false` (portable default x86_64 target; AVX2/FMA/F16C kernels dispatched at runtime
  via `is_x86_feature_detected!`, keeping scalar fallbacks sound).

## How to measure

- **Always benchmark release builds:** `cargo build --release` (or `CARGO_PROFILE_RELEASE_DEBUG=true`
  when collecting `gprofng` profiles with full symbols/disassembly).
- **Thermal warmup:** On a 15W/22W laptop APU, cold runs turbo briefly at ~22W and then settle
  into the 15W sustained envelope (~2–5% drift). Always run 1 warmup pass and average 3 warm runs.
- **Never benchmark concurrently** with builds, profiling, or other CPU-heavy tasks.
- **End-to-end benchmark commands** (local models in `/home/mechres/models/`):
  ```bash
  # Dense Q4_K_M + Q6_K (1.03 GiB)
  ./target/release/ocak bench --backend cpu --models-dir /home/mechres/models \
    --filter Qwen3-1.7B --prompt-tokens 128 --decode-tokens 64

  # Hybrid 24× DeltaNet + 8× Full Attention, Q4_K + Q5_K + Q6_K (2.55 GiB)
  ./target/release/ocak bench --backend cpu --models-dir /home/mechres/models \
    --filter Qwen3.5-4B --prompt-tokens 128 --decode-tokens 32

  # Dense IQ4_XS + Q5_K + Q6_K (4.27 GiB)
  ./target/release/ocak bench --backend cpu --models-dir /home/mechres/models \
    --filter Qwen3-8B --prompt-tokens 64 --decode-tokens 16
  ```
- **Micro-benchmarks:**
  ```bash
  cargo test --release -p ocak-cpu attention_cpu_bench -- --ignored --nocapture
  cargo test --release -p ocak-cpu iq_expert_gemv_bench -- --ignored --nocapture
  ```
- **Profiling (`gprofng`):** `perf` was unavailable (`perf_event_paranoid = 2`), so profiles and
  hot-loop disassemblies were captured with GNU `gprofng` into `perf_artifacts/` (gitignored):
  ```bash
  gprofng collect app -p hi -O perf_artifacts/prof.er -- \
    ./target/release/ocak bench --backend cpu --models-dir /home/mechres/models \
      --filter Qwen3-1.7B --prompt-tokens 256 --decode-tokens 64
  gprofng display text -limit 30 -functions perf_artifacts/prof.er
  gprofng display text -disasm ocak_cpu::q8::avx2::dot4_q4k perf_artifacts/prof.er
  ```
- **Correctness gate (run after every commit):**
  - `cargo test -p ocak-cpu` (includes bit-identity checks `gemm == gemv == gemm_serial`,
    AVX2 vs scalar quantization parity, multi-page GQA attention vs scalar reference, and
    `deltanet_batch` bit-identity vs sequential `deltanet_step`).
  - `cargo test -p ocak-engine --lib` (CPU/engine unit tests; note: `hip_exec` tests abort on
    this host's Renoir iGPU due to ROCm `isXnackSupported()` assertion, unrelated to CPU).
  - Greedy decode parity against baseline (`--temp 0`):
    ```bash
    ./target/release/ocak run --backend cpu --raw --temp 0 --max-tokens 64 \
      --model /home/mechres/models/Qwen3-1.7B-Q4_K_M.gguf \
      --prompt "The capital of France is"
    ```

## Summary: Baseline (`4d817ef`) vs Final (`616e347`)

All end-to-end numbers are the mean of 3 warm runs on `perf/cpu-optimizations`.

| Benchmark | Workload | Baseline (`4d817ef`) | Final (`616e347`) | Delta |
|---|---|---:|---:|---:|
| `Qwen3-1.7B-Q4_K_M` (1.03 GiB) — Prefill | 128p / 64d | 42.2 tok/s | **102.9 tok/s** (`103.1, 101.8, 103.7`) | **+143.8% (2.44×)** |
| `Qwen3-1.7B-Q4_K_M` (1.03 GiB) — Decode | 128p / 64d | 19.7 tok/s | **22.7 tok/s** (`22.8, 23.1, 22.2`) | **+15.2%** |
| `Qwen3.5-4B-Q4_K_M` (2.55 GiB) — Prefill | 128p / 32d | 13.0 tok/s | **42.7 tok/s** (`43.1, 42.2, 42.7`) | **+228.5% (3.28×)** |
| `Qwen3.5-4B-Q4_K_M` (2.55 GiB) — Decode | 128p / 32d | 6.53 tok/s | **8.77 tok/s** (`9.2, 8.6, 8.5`) | **+34.3%** |
| `Qwen3-8B-IQ4_XS` (4.27 GiB) — Prefill | 64p / 16d | 12.95 tok/s | **22.5 tok/s** (`22.7, 22.1, 22.8`) | **+73.7% (1.74×)** |
| `Qwen3-8B-IQ4_XS` (4.27 GiB) — Decode | 64p / 16d | 5.0 tok/s | **4.9 tok/s** (`4.9, 4.9, 4.9`) | -2.0% (within thermal jitter; 5.15 peak at `b57bf95`) |
| `attention_cpu_bench` (32q/8kv, hd=128, pos=1023) | Micro-bench | 4.857 ms/call | **0.635 ms/call** | **7.65× faster** |
| `iq_expert_gemv_bench` (IQ2_XS 768×4096 cold, 1T) | Micro-bench | — | `gemv_serial` 487.1 µs / `q8k` **368.9 µs** | 1.32× (`q8k` vs `q8`) |

## Profiling Breakdowns (Before vs After)

### 1. `Qwen3-1.7B-Q4_K_M` (256 prompt + 64 decode tokens)

`gprofng` Exclusive Total CPU time dropped **85.87 s → 57.12 s (-33.5%)**.

| Baseline (`4d817ef`) — 85.87 s total | Excl. CPU | Share | Final (`616e347`) — 57.12 s total | Excl. CPU | Share |
|---|---:|---:|---|---:|---:|
| `ocak_cpu::q8::avx2::dot4_q4k` | 49.46 s | 57.6% | `ocak_cpu::q8::avx2::rows_tile_dot8_q4k` | 21.79 s | 38.1% |
| `ocak_cpu::q8::avx2::dot_q4k` | 10.25 s | 11.9% | `ocak_cpu::q8::avx2::dot_q4k` | 12.76 s | 22.3% |
| `ocak_cpu::q8::avx2::dot_q6k` | 8.68 s | 10.1% | `ocak_cpu::q8::avx2::dot_q6k` | 8.30 s | 14.5% |
| `ocak_cpu::q8::avx2::dot4_q6k` | 6.12 s | 7.1% | `ocak_cpu::q8::avx2::rows_tile_dot8_q6k` | 4.42 s | 7.7% |
| `sched_yield` (Rayon spin/sleep) | 4.20 s | 4.9% | `sched_yield` | 2.63 s | 4.6% |
| `dot_f32_avx2` + `axpy_f32_avx2` | 1.93 s | 2.3% | `axpy_f32_2q_avx2` + `dot_f32_2q_avx2` | 3.57 s | 6.2% |
| `crossbeam` steal/pin + `syscall` | 2.16 s | 2.5% | `crossbeam` steal/pin + `syscall` | 1.45 s | 2.5% |

Key disassembly findings in the baseline (`perf_artifacts/disasm_dot4_q4k.txt`, `disasm_dot_q4k.txt`,
`disasm_dot_q6k.txt`, `disasm_dot4_iq4xs.txt`):
1. **`half::f16::to_f32()` emitted a runtime CPUID check + ~60-instruction software fallback**
   plus 3 GPR spills per superblock inside every `#[target_feature(enable = "avx2,fma")]` kernel
   because `f16c` was not enabled on the functions.
2. **YMM register spills in `dot4_q4k` / `dot4_q5k` / `dot4_q6k`:** Holding 4 separate 256-bit
   float accumulators (`acc0..acc3`) plus unpacked weights, scales, and per-token pointers spilled
   YMM registers to the stack inside the 256-element K loop.
3. **Bounds checks & redundant scale/min math inside the inner loop:** `get_scale_min_k4` branched
   per sub-block and `d[b] * sum[b]` was recomputed on every output row instead of once at
   activation quantization.
4. **4-token `gemm` overhead:** `gemm` quantized into separate `Vec`s per token, allocated a
   temporary `m × n` transposed buffer (`rt`), dispatched 4-row Rayon chunks (causing heavy
   work-stealing), and serially transposed `rt` back into `ys`.

### 2. `Qwen3.5-4B-Q4_K_M` (128 prompt + 32 decode tokens)

`gprofng` Exclusive Total CPU time dropped **116.72 s → 67.87 s (-41.9%)**, while wall-time
prefill throughput more than tripled (**13.0 → 42.7 tok/s**).

| Baseline (`4d817ef`) — 116.72 s total | Excl. CPU | Share | Final (`616e347`) — 67.87 s total | Excl. CPU | Share |
|---|---:|---:|---|---:|---:|
| `ocak_cpu::q8::avx2::dot4_q4k` | 49.75 s | 42.6% | `ocak_cpu::q8::avx2::rows_tile_dot8_q4k` | 22.16 s | 32.7% |
| `ocak_cpu::q8::avx2::dot4_q5k` | 17.50 s | 15.0% | `ocak_cpu::q8::avx2::dot_q4k` | 12.61 s | 18.6% |
| `ocak_cpu::q8::avx2::dot_q4k` | 16.67 s | 14.3% | `ocak_cpu::q8::avx2::dot_q6k` | 9.67 s | 14.3% |
| `ocak_cpu::q8::avx2::dot_q6k` | 12.03 s | 10.3% | `ocak_cpu::q8::avx2::rows_tile_dot8_q5k` | 7.19 s | 10.6% |
| `ocak_cpu::q8::avx2::dot_q5k` | 7.09 s | 6.1% | `ocak_cpu::q8::avx2::dot_q5k` | 4.69 s | 6.9% |
| `ocak_cpu::q8::avx2::dot4_q6k` | 5.74 s | 4.9% | `ocak_cpu::q8::avx2::rows_tile_dot8_q6k` | 4.36 s | 6.4% |
| `sched_yield` | 3.04 s | 2.6% | `sched_yield` | 2.00 s | 3.0% |
| `deltanet_step` (serial on 1T!) | 0.035 s* | 0.03%* | `deltanet_row_avx2` + `deltanet_batch` | 1.52 s | 2.2% |

*\*Why `gprofng` initially disguised DeltaNet:* In the baseline, `deltanet_step` ran serially on 1
thread while 11 Rayon worker threads sat blocked on futexes (which accumulate zero CPU samples).
Once matmul prefill became ~2× faster at commit `249b60a`, wall-clock timing immediately exposed
that 24 layers × 128 sequential scalar `deltanet_step` calls were consuming **~50% of prefill wall
time**. Vectorizing the row inner loop (`caca85d`) jumped prefill from **19.4 → 37.1 tok/s (+91.2%)**,
and turning it into a head-parallel L2-resident batch kernel (`92a65ad`) pushed it to **42.8 tok/s**.

### 3. `Qwen3-8B-IQ4_XS` (64 prompt + 16 decode tokens, baseline profile)

Baseline `gprofng` (87.18 s total): `dot4_iq4xs` 51.45 s (59.0%), `dot_iq4xs` 24.99 s (28.7%),
`dot_q6k` 3.50 s (4.0%), `sched_yield` 1.86 s (2.1%), `dot4_q5k` 1.49 s (1.7%). Optimizing IQ4_XS
scale unpacking, hoisted LUTs (`0e96d51`), and 8-token packed tiles (`5aa3c53`) lifted prefill
from **12.95 → 22.5 tok/s (+73.7%)**.

## Iteration Log (What Worked)

Every optimization was landed as one atomic commit on `perf/cpu-optimizations`, tested for
correctness, and benchmarked before moving on.

| # | Commit | Summary & Why It Worked | Measured Effect (warm avg) |
|---|---|---|---|
| 1 | `3b9ec74` | **Hardware F16C (`_mm_cvtph_ps`) for block scales** (`q8.rs`). Replaced `half::f16::to_f32()` (runtime CPUID check + ~60-inst software branch per superblock) with `f16c` helpers `h()` and `h2()` (loads adjacent `d, dmin` pair in one conversion). Runtime dispatch checks `avx2 && fma && f16c`. | 1.7B: prefill 42.2 → 43.4 (+2.8%), decode 19.7 → 20.6 (+4.6%).<br>3.5-4B: 13.0/6.53 → 13.3/6.7 (+2.3%/+2.6%).<br>8B-IQ4: 12.95/5.0 → 13.2/5.1 (+1.9%/+2.0%). |
| 2 | `2f20a23` | **Precomputed `dsum`, branchless K4 scales, zero-spill Q4_K / Q5_K** (`q8.rs`). Precomputed `dsum[b] = d[b] * sum[b]` once in `Q8Act::quantize`; branchless 3-word `unpack_scales_k4`; shift+mask `qh` high bits in `Q5_K`; unpack+add `hsum4_epi32` (avoids slower `vphaddd` on Zen 2) into a single `__m128` `acc`/`minacc`, eliminating YMM spills and bounds checks while keeping `gemm` bit-identical to `gemv`. | 1.7B: prefill 43.4 → **52.6 (+21.2%)**, decode 20.6 → 20.4.<br>3.5-4B: prefill 13.3 → **15.6 (+17.3%)**, decode 6.7 → 6.6. |
| 3 | `b073826` | **Unsigned zero-sign Q6_K using half-block `sum16`** (`q8.rs`). Added 16-element half-block sums `sum16` to `Q8Act` (reusing `s01`/`s23` already computed in `quantize_avx2`); kept 6-bit weights unsigned in `[0..63]` (`63 * 127 * 2 = 16002 <= 32767` fits signed `i16` in `vpmaddubsw`) and subtracted `32 * (s0 * a + s1 * b)` in `i32`, eliminating `sub_epi8` and all `vpsignb` instructions. | 1.7B: prefill 52.6 → 53.7 median (+2.1%), decode 20.4 → **21.1 (+3.4%)**.<br>3.5-4B: prefill 15.6 → 15.2 (-2.6% temporary `Vec` alloc overhead fixed in #5), decode 6.6 → 6.6. |
| 4 | `0e96d51` | **Optimized IQ4_XS, IQ4_NL, Q8_0, Q4_0, Q5_0 AVX2 Q8 kernels** (`q8.rs`). Hoisted 256-bit `KVALUES_IQ4NL` LUT and precomputed `\|LUT\|` (avoiding per-block `abs_epi8`); single `u32 + u16` scale unpack in `IQ4_XS`; unsigned `q` + `-8*sum`/`-16*sum` correction in `Q4_0`/`Q5_0`; `hsum4_epi32` + `__m128` accumulators. | 8B-IQ4: prefill 13.2 → **14.3 (+8.3%)**, decode 5.1 → 5.13.<br>`ocak parity-test` Vulkan vs CPU cosine = `0.999487` (> `0.999`). |
| 5 | `5aa3c53` | **Packed 8-token `Q8Batch`, `rows_tile_dot8_*` microkernels, zero-alloc `gemm`** (`q8.rs`, `gemv.rs`). Thread-local reused `Q8Batch` stores 8 tokens contiguously per block tile (quantized in parallel); `rows_tile_dot8_*` (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q4_0, Q5_0) unpacks each weight row once per 8 tokens (2× less unpack work), loads scales/`dsum`/`sum16` with single 256-bit `vmovups` (zero gathers, zero spills), and writes 16-row strips directly into `ys` (eliminating `rt` allocation, serial transpose, and 4-row Rayon chunks). | 1.7B: prefill 53.7 → **94.8 (+76.5%; 2.25× base!)**, decode 20.1.<br>3.5-4B: prefill 15.2 → **17.4 (+14.5%)**, decode 6.6.<br>8B-IQ4: prefill 14.3 → **22.0 (+53.5%; 1.70× base!)**, decode 4.85. |
| 6 | `b57bf95` | **Prefetched `hsum4` decode kernels, tuned `gemv` chunking, multi-target APIs** (`q8.rs`, `gemv.rs`, `lib.rs`). Vectorized 4-subblock `hsum4_epi32` + `_mm_prefetch` (2 superblocks ahead) keeping 1 sequential weight stream per thread; single-dispatch `rows_dot_q8` per Rayon chunk; tuned chunk size (`32` rows, `128` for vocab `>= 32768`); exported `gemv_multi` / `gemm_multi`. | 1.7B: decode 20.1 → **20.7 (+3.0%)**, prefill 94.9.<br>8B-IQ4: decode 4.85 → **5.15 (+6.2%)**, prefill 22.0.<br>3.5-4B: prefill 17.6, decode 6.53. |
| 7 | `249b60a` | **Fused QKV / Gate+Up / DeltaNet matmuls, `chunk_len = 64`, decode scratch reuse** (`gemv.rs`, `cpu_exec.rs`). Zero-alloc stack prefix tables in `gemv_multi`/`gemm_multi`; fused QKV, Gate+Up, and 4-way DeltaNet projections in `CpuExec` (cutting Rayon barriers/layer from 7–8 to 4 and quantizing shared inputs once); raised dense prefill `chunk_len` 32 → 64; persistent `CpuScratch` in `CpuExec::run_layers`. | 1.7B: prefill 94.9 → **100.6 (+6.0%)**, decode 20.8.<br>3.5-4B: prefill 17.6 → **19.4 (+10.1%)**, decode 6.53 → **7.50 (+14.9%!)**.<br>8B-IQ4: prefill 22.0 → **22.7 (+3.2%)**, decode 4.85. |
| 8 | `caca85d` | **GQA-grouped page-walk AVX2 attention, AVX2 DeltaNet, AVX2 RMSNorm/add** (`ops.rs`). Rewrote `attention_swa_cap_vis_sinks` (KV-head outer, page-by-page walk, 2q/4q AVX2 dot & axpy sharing each K/V vector across GQA query heads, thread-local `ATTN_SCORES`, KV-head parallelism on long-context decode without nested Rayon). Added AVX2/FMA `deltanet_row_avx2` + stack `q_norm`/`k_norm`, and AVX2/FMA `rms_norm`, `rms_norm_heads`, `add`. | `attention_cpu_bench`: **4.857 → 0.635 ms/call (7.65×)**.<br>1.7B: prefill 100.6 → **102.3**, decode 20.8 → **22.5 (+8.2%)**.<br>3.5-4B: prefill 19.4 → **37.1 (+91.2%; 2.85× base!)**, decode 7.50 → **7.90 (+5.3%)**. |
| 9 | `92a65ad` | **Head-parallel L2-resident `deltanet_batch` & parallel `deltanet_step`** (`ops.rs`, `cpu_exec.rs`). Added `ops::deltanet_batch`: channel-parallel conv1d+SiLU, then head-parallel DeltaNet recurrence & gated RMSNorm with tokens as the inner loop so each head's 64 KiB `ssm_state` stays L2-resident across all 64 chunk tokens (bit-identical to sequential loop). Parallelized `deltanet_step` across value heads for decode. | 3.5-4B: prefill 37.1 → **42.8 (+15.4%; 3.30× base!)**, decode 7.90 → **8.03 (+1.6%; 8.77 on final 3-run avg)**. |
| 10 | `616e347` | **CPU-offloaded MoE expert paths & AVX2 `Q8KAct::quantize`** (`q8.rs`, `gemv.rs`, `qwen4_exec.rs`, `nemochonk_vk.rs`, `nemochonk_exec.rs`, `nemotron_h_exec.rs`, `xing_exec.rs`). Added AVX2 `quantize_q8k_avx2`; added single-thread Q8 AVX2 `gemv_serial` (and routed `gemm_serial(..., n==1)` to it); replaced slow f32 `row_dot` in `Qwen4Exec` with Q8 AVX2 + shared `Q8Act` across routed experts + delegated `delta_net_step` to `ops::deltanet_step`; parallelized routed experts with shared `Q8Act` in `NemoChonk` & `Nemotron-H`; AVX2 `dot_f32`/`axpy_f32` + Q8 `gemv_serial` in `XingExec` MLA CPU fallback. | `iq_expert_gemv_bench` (1T cold): IQ2_XS 768×4096 487.1 µs (`q8k` 368.9 µs, 1.32×); 4096×768 466.2 µs (`q8k` 352.1 µs, 1.32×); IQ3_S 4096×768 473.2 µs (`q8k` 416.1 µs, 1.14×). All 3 dense/hybrid CPU models stayed at full peak speed. |

## Tried and Rejected (Dead Ends & Negative Findings)

- **4-row simultaneous decode (`dot_4rows_q4k` / `dot_4rows_q6k`) + coarse static Rayon chunking (`chunk = m / 48`)** — *Tested between commits #5 and #6, reverted.*
  - **Hypothesis:** Processing 4 output weight rows simultaneously per thread during decode should amortize loading the quantized activation `Q8Act` 4×, and larger static chunks (`m / 48`) should cut Rayon scheduling overhead.
  - **Result:** **Regressed decode across the board:**
    - `Qwen3-1.7B-Q4_K_M`: decode `20.1 → 18.0 tok/s (-10.4%)`
    - `Qwen3.5-4B-Q4_K_M`: decode `6.6 → 6.33 tok/s (-4.1%)`
  - **Why it failed:**
    1. `Q8Act` for a single decode token is only ~2–6 KiB and already sits hot in L1d (32 KiB/core); amortizing L1 hits saved almost nothing.
    2. Meanwhile, 4 concurrent strided weight streams × 12 SMT threads = 48 concurrent streams, which overwhelmed Zen 2's hardware L1/L2 stride prefetchers and caused cache-set conflicts.
    3. Holding 4× unpacked scale arrays simultaneously spilled registers to the stack.
    4. Coarse static chunks (`m / 48`) created tail stragglers across the two 4 MiB CCXs when one SMT sibling stalled.
  - **Resolution:** Reverted immediately; replaced in `b57bf95` with single-stream prefetched 4-subblock `hsum4_epi32` decode + chunk size `32` (`128` for vocab `>= 32768`), which **gained +3.0% on 1.7B and +6.2% on 8B decode**.

- **Restricting Rayon thread count to physical cores (`RAYON_NUM_THREADS=6`)** — *Tested on baseline `Qwen3-1.7B-Q4_K_M` (128p / 64d), kept default 12 threads.*
  - Sweep results:
    | `RAYON_NUM_THREADS` | Prefill (tok/s) | Decode (tok/s) |
    |---:|---:|---:|
    | 4 | 34.6 | 16.1 |
    | 6 (physical cores) | 40.8 | 17.9 |
    | 8 | 41.7 | 19.2 |
    | 10 | 42.6 | 20.4 |
    | **12 (default SMT)** | **42.4** | **20.9** |
  - **Why:** On Zen 2, decode is DRAM-latency-sensitive (2-channel DDR4/LPDDR4X) and benefits from SMT hiding memory stalls across 12 hardware contexts (+16.8% decode at 12T vs 6T), while prefill peaks at 10–12T. Keeping the default Rayon pool (all 12 threads) is optimal.

## Correctness & Reference Parity

- **Unit test suite at `616e347`:**
  - `cargo test -p ocak-cpu`: **16 passed, 0 failed**, including:
    - `gemm_four_token_kernels_are_bit_identical_to_gemv` & `gemm_serial_is_bit_identical_to_gemm`: all Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / Q8_0 / Q4_0 / Q5_0 kernels use identical exact integer intra-block reduction (`hsum4_epi32`) and identical FMA accumulation order across `gemv`, `gemm`, and `gemm_serial`.
    - `q8_quantize_avx2_matches_scalar` & `q8k_quantize_avx2_matches_scalar`.
    - `attention_gqa_multipage_matches_scalar_reference`.
    - `deltanet_batch_is_bit_identical_to_sequential`.
  - `cargo test -p ocak-engine --lib` (excluding GPU/HIP integration tests): **87 passed, 0 failed**.
- **End-to-end greedy decode (`--temp 0`):**
  - `Qwen3-1.7B-Q4_K_M` (64 tokens): **exact byte-for-byte match** vs baseline (`4d817ef`).
  - `Qwen3.5-4B-Q4_K_M` (32 tokens): **exact byte-for-byte match** vs baseline (`4d817ef`).
  - `Qwen3-8B-IQ4_XS` (16 tokens): at commit `0e96d51`, integer intra-block reduction before float scaling (1-ULP more accurate than the baseline's 8-lane float sum) resolved an open-ended tie at token 6 of `"The capital of France is"` from `"France"` (repeating) to `"Italy"` (`" Paris. The capital of Italy is Rome..."`), matching Vulkan's own greedy output. `ocak parity-test` confirmed Vulkan vs CPU logit cosine similarity = **`0.999487`** (passes the `0.999` gate; `libllama.so` was not built in this environment).
- **Portability & `unsafe` scope:** Every AVX2/FMA/F16C kernel lives in an `#[cfg(target_arch = "x86_64")]` helper marked `#[target_feature(enable = "avx2,fma,f16c")]` (or `"avx2,fma"` for pure FP32 ops) and is only entered after runtime `is_x86_feature_detected!`. Scalar fallbacks remain intact and verified by unit tests.

## Open Ideas (Not Tried Yet)

- **Multi-token (`rows_tile_dot8_*`) kernels for IQ2_XS / IQ2_S / IQ3_S / Q2_K / Q3_K:** Currently `rows_tile_dot8_*` accelerates the 8 most common dense/expert formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `Q8_0`, `Q4_0`, `Q5_0`), while ultra-low-bit formats (`IQ1_*`, `IQ2_*`, `IQ3_*`, `Q2_K`, `Q3_K`) still fall back to 4-token or 1-token kernels during CPU prefill.
- **Last-layer FFN row skip on CPU prefill:** Matching the Vulkan optimization in `docs/PERFORMANCE.md` (only running the final layer's FFN on the last prompt token when earlier logits are unused) would give another ~1–3% on short/medium prompts.
- **Persistent worker barrier / custom spin-barrier pool:** `gprofng` still shows ~4.6% (`2.63 s` on 1.7B) in `sched_yield` + ~2.5% in `crossbeam` work-stealing across ~4 Rayon barriers per layer; a lightweight static-range parallel-for spin pool for fixed-size GEMV/GEMM sweeps could shave another ~3–5% off decode latency on small models.
- **AVX-VNNI / AVX-512 VNNI dispatch (`vpdpbusd`):** Not present on this Zen 2 host, but adding an `#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]` or `avxvnni` path on Zen 4 / Intel Alder Lake+ would collapse `vpmaddubsw + vpmaddwd + vpaddd` into a single `vpdpbusd` per 32-element block.
