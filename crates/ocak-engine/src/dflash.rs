//! DFlash / DFlash-2 speculative block-diffusion drafter on Vulkan.
//!
//! Shares the target model's `VkContext`, `token_embd`, and `output` (LM head) weights so no large
//! embedding or vocabulary tables are duplicated. When free VRAM is tight (e.g. a 14.6 GiB target on a
//! 12 GB card), DFlash weights are placed in host-visible GTT so zero target layers are evicted from VRAM.
//! With `--draft-gpu` it runs on another card, with a context and copies of those two tables of its own. The layer
//! inputs it follows and its drafts go through host memory either way.
//!
//! References: `llama.cpp/src/models/dflash.cpp` and `dflash2.cpp`.

use std::path::Path;
use std::sync::Arc;

use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};
use ocak_vk::{Buffer, VkContext, WType};
use rayon::prelude::*;

use crate::exec::EngineError;

const INJECT_CHUNK: usize = 64;

struct Wt {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
}

/// What the drafter uses of the target model: context, token table and output matrix (buffer, type, columns, rows).
type Shared = (Arc<VkContext>, Arc<Buffer>, WType, u32, u32, Arc<Buffer>, WType, u32, u32);

struct DFlashLayer {
    attn_norm: Buffer,
    attn_conv_base: Option<Buffer>,
    attn_conv_proj: Option<Wt>,
    attn_gate: Option<Wt>,
    wq: Wt,
    wk: Wt,
    wv: Wt,
    wo: Wt,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    ffn_norm: Buffer,
    ffn_conv_base: Option<Buffer>,
    ffn_conv_proj: Option<Wt>,
    w_gate: Wt,
    w_up: Wt,
    w_down: Wt,
    k_cache: Buffer,
    v_cache: Buffer,
}

struct DSparkMarkov {
    w1_ti: TensorInfo,
    w2: Wt,
    rank: usize,
    w1_row_buf: Buffer,
    bias_buf: Buffer,
    conf_w: Option<Vec<f32>>,
    conf_b: f32,
}

struct DFlash2Selector {
    hidden: Wt,
    prev_ti: TensorInfo,
    next_ti: TensorInfo,
    rank: usize,
    top_k: usize,
}

pub struct DFlashDrafter {
    /// Decides step by step whether drafting pays; keeps what it learned from one turn to the next.
    pub(crate) gate: crate::draft_gate::DraftGate,
    g: Arc<GgufFile>,
    ctx: Arc<VkContext>,
    /// Target model's shared token embedding and LM head weights.
    tok_embd: (Arc<Buffer>, WType, u32, u32),
    lm_head: (Arc<Buffer>, WType, u32, u32),

    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    rope_base: f32,
    eps: f32,
    block_size: usize,
    conv_kernel: usize,
    conv_group: usize,
    mask_token_id: u32,
    target_layers: Vec<usize>,
    sliding_window: usize,
    ring_cap: usize,

    fc: Wt,
    fc_norm: Option<Vec<f32>>,
    /// Gated GELU instead of SiLU: `true` for the exact form, `false` for the tanh one.
    gelu_erf: Option<bool>,
    sample_from_anchor: bool,
    enc_norm: Buffer,
    output_norm: Buffer,
    dummy_factors: Buffer,
    layers: Vec<DFlashLayer>,
    selector: Option<DFlash2Selector>,
    markov: Option<DSparkMarkov>,

    // Scratch buffers (sized for max(block_size, INJECT_CHUNK))
    feat_buf: Buffer,
    x: Buffer,
    xn: Buffer,
    conv_dyn: Buffer,
    conv_out: Buffer,
    attn_gate_buf: Option<Buffer>,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    proj_out: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    act_buf: Buffer,
    sel_gate_buf: Option<Buffer>,
    logits_buf: Buffer,
    topk_ids_buf: Buffer,
    topk_vals_buf: Buffer,

    /// What the KV ring cache holds.
    ring: RingState,
    /// Drafts end before a token that the drafter gives less than this chance of being reached and kept (0 = never).
    min_likely: f32,
    /// Most tokens per draft.
    draft_cap: usize,
    /// RNG state for probabilistic DFlash-2 drafting (`temp > 0`).
    rng_state: u64,
}

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn req_t<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name)
        .ok_or_else(|| EngineError::Unsupported(format!("dflash: missing tensor {name}")))
}

fn upload_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Buffer, EngineError> {
    let ti = req_t(g, name)?;
    let v = g.tensor_to_f32(ti);
    let bytes: &[u8] = bytemuck::cast_slice(&v);
    let buf = ctx.create_device_buffer(bytes.len().max(4) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytes).map_err(be)?;
    Ok(buf)
}

fn upload_opt_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Option<Buffer>, EngineError> {
    match g.tensor(name) {
        Some(_) => Ok(Some(upload_f32(ctx, g, name)?)),
        None => Ok(None),
    }
}

/// VRAM left free next to the drafter's weights: its caches and scratch buffers take about 120 MiB of it.
const VRAM_MARGIN: u64 = 512 << 20;

fn upload_wt(ctx: &Arc<VkContext>, g: &GgufFile, name: &str, gtt: bool) -> Result<Wt, EngineError> {
    let ti = req_t(g, name)?;
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let buf = if gtt {
        ctx.create_gtt_buffer_from_slice(raw)
    } else {
        match ctx.create_device_buffer(raw.len().max(4) as u64) {
            Ok(b) => {
                ctx.upload(&b, 0, raw).map_err(be)?;
                Ok(b)
            }
            Err(_) => ctx.create_gtt_buffer_from_slice(raw),
        }
    }
    .map_err(be)?;
    Ok(Wt {
        buf,
        ty,
        k: ti.n_cols() as u32,
        m: ti.n_rows() as u32,
    })
}

fn free_vram_now(ctx: &VkContext) -> u64 {
    crate::gpu_mem::amd_telemetry(ctx)
        .map(|t| t.vram_total_bytes.saturating_sub(t.vram_used_bytes))
        .or_else(|| crate::gpu_mem::free_vram(ctx))
        .unwrap_or(0)
}

/// A copy of `src` for `ctx`, in its VRAM if `in_vram` (and there is room), else in host memory.
pub(crate) fn copy_table(from: &VkContext, src: &Buffer, ctx: &Arc<VkContext>, in_vram: bool) -> Result<Arc<Buffer>, EngineError> {
    let dst = if in_vram { crate::expert_cache::optional_storage(ctx.create_device_buffer(src.size()))? } else { None };
    let dst = match dst {
        Some(b) => b,
        None => ctx.create_gtt_buffer(src.size()).map_err(be)?,
    };
    let mut part = vec![0u8; src.size().min(32 << 20) as usize];
    let mut off = 0;
    while off < src.size() {
        let n = (src.size() - off).min(part.len() as u64) as usize;
        from.download(src, off, &mut part[..n]).map_err(be)?;
        ctx.upload(&dst, off, &part[..n]).map_err(be)?;
        off += n as u64;
    }
    Ok(Arc::new(dst))
}

/// A context on `gpu` with its own copies of the target's token table and output matrix (one copy if they are the same).
fn own_tables(gpu: &crate::GpuDeviceInfo, target: &Shared) -> Result<Shared, EngineError> {
    let (from, eb, ety, ek, em, ob, oty, ok, om) = target;
    let ctx = VkContext::new_on(gpu.index).map_err(be)?;
    let copy = |src: &Buffer| copy_table(from, src, &ctx, src.size() + VRAM_MARGIN <= free_vram_now(&ctx));
    let embd = copy(eb)?;
    let output = if Arc::ptr_eq(eb, ob) { Arc::clone(&embd) } else { copy(ob)? };
    Ok((ctx, embd, *ety, *ek, *em, output, *oty, *ok, *om))
}

impl DFlashDrafter {
    /// Try to discover a `dflash-*.gguf` sibling next to `model_path` (or via `OCAK_DFLASH_MODEL`),
    /// and load it if it matches the target model's embedding dimension and vocabulary. `gpu`: another card to run it on.
    pub fn try_load(
        model_path: &Path,
        target_n_embd: usize,
        target_n_vocab: usize,
        target_n_layer: usize,
        shared: Shared,
        gpu: Option<&crate::GpuDeviceInfo>,
    ) -> Option<Self> {
        if std::env::var("OCAK_DFLASH").is_ok_and(|v| v == "0") {
            return None;
        }
        let dflash_path = if let Ok(p) = std::env::var("OCAK_DFLASH_MODEL") {
            let pb = std::path::PathBuf::from(p);
            if pb.exists() {
                pb
            } else {
                return None;
            }
        } else {
            crate::drafter::find(model_path)?
        };
        let g = match GgufFile::open(&dflash_path) {
            Ok(g) => Arc::new(g),
            Err(e) => {
                eprintln!("ocak: failed to open DFlash drafter {}: {e}", dflash_path.display());
                return None;
            }
        };
        if g.architecture() != Some("dflash") {
            eprintln!("ocak: {} is not a DFlash drafter", dflash_path.display());
            return None;
        }
        let shared = match gpu {
            Some(gpu) => match own_tables(gpu, &shared) {
                Ok(own) => {
                    eprintln!("ocak: the drafter runs on GPU {} ({})", gpu.index, gpu.name);
                    own
                }
                Err(e) => {
                    eprintln!(
                        "ocak: the drafter stays on the model's GPU, GPU {} ({}) failed: {e}",
                        gpu.index, gpu.name
                    );
                    shared
                }
            },
            None => shared,
        };
        match Self::from_gguf(g, target_n_embd, target_n_vocab, target_n_layer, shared) {
            Ok(d) => {
                eprintln!(
                    "ocak: DFlash{} drafter attached ({}, {} layers, block={}, taps={:?})",
                    if d.selector.is_some() { "-2" } else { "" },
                    dflash_path.file_name().and_then(|s| s.to_str()).unwrap_or("dflash"),
                    d.n_layer,
                    d.block_size,
                    d.target_layers,
                );
                Some(d)
            }
            Err(e) => {
                eprintln!("ocak: DFlash drafter {} skipped ({e})", dflash_path.display());
                None
            }
        }
    }

    fn from_gguf(
        g: Arc<GgufFile>,
        target_n_embd: usize,
        target_n_vocab: usize,
        target_n_layer: usize,
        shared: Shared,
    ) -> Result<Self, EngineError> {
        let (ctx, eb, ety, ek, em, ob, oty, ok, om) = shared;
        let req_u = |k: &str| {
            g.arch_u64(k)
                .ok_or_else(|| EngineError::Unsupported(format!("dflash: missing dflash.{k}")))
        };
        let n_layer = req_u("block_count")? as usize;
        let n_embd = req_u("embedding_length")? as usize;
        let n_ff = req_u("feed_forward_length")? as usize;
        let n_head = req_u("attention.head_count")? as usize;
        let n_kv = req_u("attention.head_count_kv")? as usize;
        let head_dim = g
            .arch_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        if n_embd != target_n_embd {
            return Err(EngineError::Unsupported(format!(
                "dflash embedding_length {n_embd} != target {target_n_embd}"
            )));
        }
        if head_dim > 256 {
            return Err(EngineError::Unsupported(format!("dflash head_dim {head_dim} > 256")));
        }
        let gelu_erf = match g.arch_str("hidden_activation") {
            Some(a) if a.eq_ignore_ascii_case("gelu") => Some(true),
            Some(a) if a.eq_ignore_ascii_case("gelu_pytorch_tanh") => Some(false),
            _ => None,
        };
        let has_markov = g.tensor("markov_w1.weight").is_some() && g.tensor("markov_w2.weight").is_some();
        let sample_from_anchor = g.get_bool("dflash.sample_from_anchor").unwrap_or(has_markov);
        let rope_base = g.arch_f64("rope.freq_base").unwrap_or(500_000.0) as f32;
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let block_size = g.arch_u64("block_size").unwrap_or(16) as usize;
        let conv_kernel = g.arch_u64("conv_kernel_size").unwrap_or(0) as usize;
        let conv_group = g.arch_u64("conv_group_size").unwrap_or(16) as usize;
        let sliding_window = g.arch_u64("attention.sliding_window").unwrap_or(2048) as usize;
        let ring_cap = sliding_window + 32;
        let mask_token_id =
            g.get_u64("tokenizer.ggml.mask_token_id")
                .ok_or_else(|| EngineError::Unsupported("dflash: missing tokenizer.ggml.mask_token_id".into()))? as u32;
        let target_layers: Vec<usize> = g
            .ints("dflash.target_layers")
            .ok_or_else(|| EngineError::Unsupported("dflash: missing dflash.target_layers".into()))?
            .iter()
            .map(|&v| v as usize)
            .collect();
        if target_layers.is_empty() || target_layers.iter().any(|&l| l >= target_n_layer) {
            return Err(EngineError::Unsupported("dflash: invalid target_layers".into()));
        }

        // The target model is loaded by now. Each weight goes to VRAM while `VRAM_MARGIN` stays free, the rest to host
        // memory: a drafter that is mostly in VRAM is nearly as fast as one that is all there.
        let wt_bytes: u64 = g
            .tensors
            .iter()
            .filter(|t| !t.name.starts_with("selector_predecessor") && !t.name.starts_with("selector_successor"))
            .map(|t| t.n_bytes)
            .sum();
        let free_vram = free_vram_now(&ctx);
        let mut room = if std::env::var("OCAK_DFLASH_GTT").is_ok_and(|v| v != "0") {
            0
        } else {
            free_vram.saturating_sub(VRAM_MARGIN)
        };
        let mut in_vram = 0u64;
        let mut weight = |name: &str| {
            let n = req_t(&g, name)?.n_bytes;
            let fits = n <= room;
            if fits {
                room -= n;
                in_vram += n;
            }
            upload_wt(&ctx, &g, name, !fits)
        };

        let fc = weight("fc.weight")?;
        let fc_norm = match g.tensor("fc_norm.weight") {
            Some(ti) => {
                let v = g.tensor_to_f32(ti);
                let expect = target_layers.len() * n_embd;
                if v.len() != expect {
                    return Err(EngineError::Unsupported(format!(
                        "dflash fc_norm.weight len {} != {expect}",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        let enc_norm = upload_f32(&ctx, &g, "enc.output_norm.weight")?;
        let output_norm = upload_f32(&ctx, &g, "output_norm.weight")?;
        let dummy_factors = ctx.create_device_buffer(4).map_err(be)?;

        let kv_buf_bytes = (ring_cap * n_kv * head_dim * 4) as u64;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(DFlashLayer {
                attn_norm: upload_f32(&ctx, &g, &p("attn_norm.weight"))?,
                attn_conv_base: upload_opt_f32(&ctx, &g, &p("attn_conv_base"))?,
                attn_conv_proj: g
                    .tensor(&p("attn_conv_proj.weight"))
                    .map(|_| weight(&p("attn_conv_proj.weight")))
                    .transpose()?,
                attn_gate: g
                    .tensor(&p("attn_gate.weight"))
                    .map(|_| weight(&p("attn_gate.weight")))
                    .transpose()?,
                wq: weight(&p("attn_q.weight"))?,
                wk: weight(&p("attn_k.weight"))?,
                wv: weight(&p("attn_v.weight"))?,
                wo: weight(&p("attn_output.weight"))?,
                q_norm: upload_opt_f32(&ctx, &g, &p("attn_q_norm.weight"))?,
                k_norm: upload_opt_f32(&ctx, &g, &p("attn_k_norm.weight"))?,
                ffn_norm: upload_f32(&ctx, &g, &p("ffn_norm.weight"))?,
                ffn_conv_base: upload_opt_f32(&ctx, &g, &p("ffn_conv_base"))?,
                ffn_conv_proj: g
                    .tensor(&p("ffn_conv_proj.weight"))
                    .map(|_| weight(&p("ffn_conv_proj.weight")))
                    .transpose()?,
                w_gate: weight(&p("ffn_gate.weight"))?,
                w_up: weight(&p("ffn_up.weight"))?,
                w_down: weight(&p("ffn_down.weight"))?,
                k_cache: ctx.create_device_buffer(kv_buf_bytes).map_err(be)?,
                v_cache: ctx.create_device_buffer(kv_buf_bytes).map_err(be)?,
            });
        }

        let selector = if g.tensor("selector_hidden.weight").is_some() {
            let rank = g.arch_u64("selector_rank").unwrap_or(256) as usize;
            let top_k = g.arch_u64("selector_top_k").unwrap_or(16) as usize;
            Some(DFlash2Selector {
                hidden: weight("selector_hidden.weight")?,
                prev_ti: req_t(&g, "selector_predecessor.weight")?.clone(),
                next_ti: req_t(&g, "selector_successor.weight")?.clone(),
                rank,
                top_k,
            })
        } else {
            None
        };

        let markov = if has_markov {
            let w1_ti = req_t(&g, "markov_w1.weight")?.clone();
            let rank = w1_ti.n_cols();
            let w2 = weight("markov_w2.weight")?;
            if w2.k as usize != rank || w2.m != om || om as usize != target_n_vocab {
                return Err(EngineError::Unsupported(format!(
                    "dflash markov_w2.weight is {}x{}, expected {rank}x{target_n_vocab}",
                    w2.k, w2.m
                )));
            }
            let w1_row_buf = ctx.create_device_buffer((rank.max(1) * 4) as u64).map_err(be)?;
            let bias_buf = ctx.create_device_buffer((target_n_vocab.max(1) * 4) as u64).map_err(be)?;
            let conf_w = match g.tensor("conf_proj.weight") {
                Some(ti) => {
                    let v = g.tensor_to_f32(ti);
                    let expect = n_embd + rank;
                    if v.len() != expect {
                        return Err(EngineError::Unsupported(format!(
                            "dflash conf_proj.weight len {} != {expect}",
                            v.len()
                        )));
                    }
                    Some(v)
                }
                None => None,
            };
            let conf_b = g
                .tensor("conf_proj.bias")
                .map(|ti| g.tensor_to_f32(ti).first().copied().unwrap_or(0.0))
                .unwrap_or(0.0);
            Some(DSparkMarkov {
                w1_ti,
                w2,
                rank,
                w1_row_buf,
                bias_buf,
                conf_w,
                conf_b,
            })
        } else {
            None
        };

        eprintln!(
            "ocak: dflash weights: {:.2} of {:.2} GiB in VRAM, the rest in host memory (VRAM was {:.2} GiB free)",
            in_vram as f64 / (1u64 << 30) as f64,
            wt_bytes as f64 / (1u64 << 30) as f64,
            free_vram as f64 / (1u64 << 30) as f64,
        );

        let max_b = block_size.max(INJECT_CHUNK);
        let mk = |n_f32: usize| ctx.create_device_buffer((n_f32.max(1) * 4) as u64).map_err(be);
        let conv_proj_dim = if conv_kernel > 0 {
            2 * conv_kernel * (n_embd / conv_group.max(1))
        } else {
            1
        };
        let sel_gate_buf = selector.as_ref().map(|s| mk(block_size * s.rank)).transpose()?;
        let feat_buf = mk(INJECT_CHUNK * fc.k as usize)?;
        let x = mk(max_b * n_embd)?;
        let xn = mk(max_b * n_embd)?;
        let conv_dyn = mk(block_size * conv_proj_dim)?;
        let conv_out = mk(block_size * n_embd)?;
        if let Some(w) = layers
            .iter()
            .filter_map(|l| l.attn_gate.as_ref())
            .find(|w| w.k as usize != n_embd || w.m as usize != n_head)
        {
            return Err(EngineError::Unsupported(format!(
                "dflash attn_gate.weight is {}x{}, expected {n_embd}x{n_head}",
                w.k, w.m
            )));
        }
        let has_attn_gate = layers.iter().any(|l| l.attn_gate.is_some());
        let attn_gate_buf = if has_attn_gate { Some(mk(block_size * n_head)?) } else { None };
        let q = mk(block_size * n_head * head_dim)?;
        let k = mk(max_b * n_kv * head_dim)?;
        let v = mk(max_b * n_kv * head_dim)?;
        let attn_out = mk(block_size * n_head * head_dim)?;
        let proj_out = mk(block_size * n_embd)?;
        let gate_buf = mk(block_size * n_ff)?;
        let up_buf = mk(block_size * n_ff)?;
        let act_buf = mk(block_size * n_ff)?;
        let logits_buf = mk(block_size * target_n_vocab)?;
        let topk_cap = selector.as_ref().map_or(1, |s| s.top_k).clamp(1, 32);
        let topk_ids_buf = mk(block_size * topk_cap)?;
        let topk_vals_buf = mk(block_size * topk_cap)?;

        Ok(Self {
            g,
            ctx,
            tok_embd: (eb, ety, ek, em),
            lm_head: (ob, oty, ok, om),
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            rope_base,
            eps,
            block_size,
            conv_kernel,
            conv_group,
            mask_token_id,
            target_layers,
            sliding_window,
            ring_cap,
            min_likely: 0.0,
            draft_cap: if sample_from_anchor {
                block_size
            } else {
                block_size.saturating_sub(1)
            },
            fc,
            fc_norm,
            gelu_erf,
            sample_from_anchor,
            enc_norm,
            output_norm,
            dummy_factors,
            layers,
            selector,
            markov,
            feat_buf,
            x,
            xn,
            conv_dyn,
            conv_out,
            attn_gate_buf,
            q,
            k,
            v,
            attn_out,
            proj_out,
            gate_buf,
            up_buf,
            act_buf,
            sel_gate_buf,
            logits_buf,
            topk_ids_buf,
            topk_vals_buf,
            ring: RingState::default(),
            gate: Default::default(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
        })
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    pub fn sliding_window(&self) -> usize {
        self.sliding_window
    }

    pub fn max_drafts(&self) -> usize {
        self.draft_cap
    }

    /// For a target whose plain steps are fast: drafts of at most `cap` tokens, which end where the drafter is unsure.
    pub fn short_drafts(&mut self, cap: usize) {
        let max_b = if self.sample_from_anchor {
            self.block_size
        } else {
            self.block_size.saturating_sub(1)
        };
        self.draft_cap = cap.min(max_b);
        self.min_likely = 0.25;
    }

    pub fn reset(&mut self) {
        self.ring = RingState::default();
    }

    /// Rewinds the ring KV cache to a prefix-cached turn `prefix` (`0..cache_n`), whose rows the target does not compute
    /// again. The drafter goes on with those the ring still holds, or with none: a new chat behind a known system prompt,
    /// or one that comes back after another.
    pub fn resume(&mut self, prefix: &[u32]) {
        self.ring.resume(prefix, self.ring_cap);
    }

    /// Project and inject the target layer features of `toks` (`[toks.len(), n_taps * n_embd]`) into the DFlash KV ring
    /// cache. `before`: all tokens of the sequence before them, of which the ring may lack some.
    /// A failure can leave part of the rows written over older ones, so the whole ring is then forgotten.
    pub fn inject(&mut self, features: &[f32], before: &[u32], toks: &[u32]) -> Result<(), EngineError> {
        let done = self.inject_rows(features, before, toks);
        if done.is_err() {
            self.reset();
        }
        done
    }

    fn inject_rows(&mut self, features: &[f32], before: &[u32], toks: &[u32]) -> Result<(), EngineError> {
        let (pos0, n_tokens) = (before.len(), toks.len());
        if n_tokens == 0 {
            return Ok(());
        }
        let feat_dim = self.fc.k as usize;
        debug_assert!(features.len() >= n_tokens * feat_dim);
        // Only the last `sliding_window` tokens matter for the ring buffer.
        let skip = n_tokens.saturating_sub(self.sliding_window);
        let kv_row_floats = self.n_kv * self.head_dim;
        let kv_row_bytes = (kv_row_floats * 4) as u64;
        let ne = self.n_embd as u32;
        let nkv = self.n_kv as u32;
        let hd = self.head_dim as u32;

        let mut off = skip;
        while off < n_tokens {
            let chunk = (n_tokens - off).min(INJECT_CHUNK);
            let p0 = pos0 + off;
            let slice = &features[off * feat_dim..(off + chunk) * feat_dim];
            if let Some(fcn) = &self.fc_norm {
                let n_taps = self.target_layers.len();
                let ne_usize = self.n_embd;
                let mut normed = slice.to_vec();
                for tok_i in 0..chunk {
                    let row = &mut normed[tok_i * feat_dim..(tok_i + 1) * feat_dim];
                    for t in 0..n_taps {
                        let sub = &mut row[t * ne_usize..(t + 1) * ne_usize];
                        let ss: f32 = sub.iter().map(|&v| v * v).sum();
                        let inv = 1.0 / (ss / ne_usize as f32 + self.eps).sqrt();
                        let w = &fcn[t * ne_usize..(t + 1) * ne_usize];
                        for (x, &wi) in sub.iter_mut().zip(w.iter()) {
                            *x *= inv * wi;
                        }
                    }
                }
                self.ctx.upload(&self.feat_buf, 0, bytemuck::cast_slice(&normed)).map_err(be)?;
            } else {
                self.ctx.upload(&self.feat_buf, 0, bytemuck::cast_slice(slice)).map_err(be)?;
            }

            let mut rec = self.ctx.try_begin().map_err(be)?;
            rec.set_defer_barriers(true);
            let bt = chunk as u32;
            // enc = rms_norm(fc @ features, enc_norm)
            rec.qmm(self.fc.ty, &self.fc.buf, 0, &self.feat_buf, 0, &self.x, 0, self.fc.k, self.fc.m, bt);
            rec.barrier();
            rec.rms_norm_batch(&self.x, 0, &self.enc_norm, 0, &self.xn, 0, ne, self.eps, bt);
            rec.barrier();

            let slot0 = p0 % self.ring_cap;
            let first_run = chunk.min(self.ring_cap - slot0);
            let second_run = chunk - first_run;

            for l in &self.layers {
                rec.qmm(l.wk.ty, &l.wk.buf, 0, &self.xn, 0, &self.k, 0, l.wk.k, l.wk.m, bt);
                rec.qmm(l.wv.ty, &l.wv.buf, 0, &self.xn, 0, &self.v, 0, l.wv.k, l.wv.m, bt);
                rec.barrier();
                if let Some(kn) = &l.k_norm {
                    rec.rms_norm_heads_batch(&self.k, 0, kn, nkv, hd, self.eps, bt);
                    rec.barrier();
                }
                rec.rope_ext_batch(
                    &self.k,
                    0,
                    &self.k,
                    0,
                    &self.dummy_factors,
                    false,
                    0,
                    nkv,
                    hd,
                    hd,
                    p0 as u32,
                    self.rope_base,
                    1, // NEOX
                    bt,
                );
                rec.barrier();
                rec.copy_buf_region(&self.k, 0, &l.k_cache, slot0 as u64 * kv_row_bytes, first_run as u64 * kv_row_bytes);
                rec.copy_buf_region(&self.v, 0, &l.v_cache, slot0 as u64 * kv_row_bytes, first_run as u64 * kv_row_bytes);
                if second_run > 0 {
                    rec.copy_buf_region(
                        &self.k,
                        first_run as u64 * kv_row_bytes,
                        &l.k_cache,
                        0,
                        second_run as u64 * kv_row_bytes,
                    );
                    rec.copy_buf_region(
                        &self.v,
                        first_run as u64 * kv_row_bytes,
                        &l.v_cache,
                        0,
                        second_run as u64 * kv_row_bytes,
                    );
                }
            }
            rec.finish_and_wait().map_err(be)?;
            off += chunk;
        }

        self.ring.wrote(before, toks, skip);
        Ok(())
    }

    /// Generate up to `want` (<= `block_size - 1`) speculative draft tokens starting after `anchor_tok` at `pos0`.
    /// When `temp > 0.0` (DFlash-2), samples each step from `softmax(scores / temp)` and also returns the
    /// per-step top-k draft distributions for exact speculative rejection sampling.
    pub fn draft(&mut self, anchor_tok: u32, pos0: usize, want: usize) -> Result<Vec<u32>, EngineError> {
        Ok(self.draft_sampled(anchor_tok, pos0, want, 0.0)?.0)
    }

    pub fn draft_sampled(
        &mut self,
        anchor_tok: u32,
        pos0: usize,
        want: usize,
        temp: f32,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), EngineError> {
        let n_draft = want.min(self.max_drafts());
        if n_draft == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let b_len = if self.sample_from_anchor { n_draft } else { n_draft + 1 };
        let bt = b_len as u32;
        let mut blk_toks = vec![self.mask_token_id; b_len];
        blk_toks[0] = anchor_tok;

        let ne = self.n_embd as u32;
        let nh = self.n_head as u32;
        let nkv = self.n_kv as u32;
        let hd = self.head_dim as u32;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let ctx_len = self.ring.readable(pos0, self.sliding_window);
        let ctx_start = (pos0 - ctx_len) % self.ring_cap;

        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);

        // Embed [anchor_tok, MASK, ..., MASK] using the target model's token embedding table.
        rec.embed_batch(self.tok_embd.1, &self.tok_embd.0, &blk_toks, &self.x, 0, ne);
        rec.barrier();

        for l in &self.layers {
            rec.rms_norm_batch(&self.x, 0, &l.attn_norm, 0, &self.xn, 0, ne, self.eps, bt);
            rec.barrier();

            let has_attn_conv = l.attn_conv_proj.is_some() && l.attn_conv_base.is_some();
            if let (Some(cp), Some(cb)) = (&l.attn_conv_proj, &l.attn_conv_base) {
                rec.qmm(cp.ty, &cp.buf, 0, &self.xn, 0, &self.conv_dyn, 0, cp.k, cp.m, bt);
                rec.barrier();
                rec.dflash2_conv(
                    &self.xn,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    0,
                );
                rec.barrier();
            }
            let attn_in = if has_attn_conv { &self.conv_out } else { &self.xn };

            rec.qmm(l.wq.ty, &l.wq.buf, 0, attn_in, 0, &self.q, 0, l.wq.k, l.wq.m, bt);
            rec.qmm(l.wk.ty, &l.wk.buf, 0, attn_in, 0, &self.k, 0, l.wk.k, l.wk.m, bt);
            rec.qmm(l.wv.ty, &l.wv.buf, 0, attn_in, 0, &self.v, 0, l.wv.k, l.wv.m, bt);
            rec.barrier();

            if let Some(qn) = &l.q_norm {
                rec.rms_norm_heads_batch(&self.q, 0, qn, nh, hd, self.eps, bt);
            }
            if let Some(kn) = &l.k_norm {
                rec.rms_norm_heads_batch(&self.k, 0, kn, nkv, hd, self.eps, bt);
            }
            if l.q_norm.is_some() || l.k_norm.is_some() {
                rec.barrier();
            }

            rec.rope_ext_batch(
                &self.q,
                0,
                &self.k,
                0,
                &self.dummy_factors,
                false,
                nh,
                nkv,
                hd,
                hd,
                pos0 as u32,
                self.rope_base,
                1, // NEOX
                bt,
            );
            rec.barrier();

            rec.dflash_attn(
                &self.q,
                &l.k_cache,
                &l.v_cache,
                &self.k,
                &self.v,
                &self.attn_out,
                bt,
                ctx_start as u32,
                ctx_len as u32,
                self.ring_cap as u32,
                nh,
                nkv,
                hd,
                scale,
            );
            rec.barrier();

            if let (Some(ag), Some(agb)) = (&l.attn_gate, &self.attn_gate_buf) {
                rec.qmm(ag.ty, &ag.buf, 0, attn_in, 0, agb, 0, ag.k, ag.m, bt);
                rec.barrier();
                rec.mul_head_sigmoid_batch(&self.attn_out, agb, nh, hd, bt);
                rec.barrier();
            }

            rec.qmm(l.wo.ty, &l.wo.buf, 0, &self.attn_out, 0, &self.proj_out, 0, l.wo.k, l.wo.m, bt);
            rec.barrier();

            if let Some(cb) = &l.attn_conv_base {
                rec.dflash2_conv(
                    &self.proj_out,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    1,
                );
                rec.barrier();
                rec.add(&self.x, 0, &self.conv_out, 0, bt * ne);
            } else {
                rec.add(&self.x, 0, &self.proj_out, 0, bt * ne);
            }
            rec.barrier();

            // FFN (SwiGLU)
            rec.rms_norm_batch(&self.x, 0, &l.ffn_norm, 0, &self.xn, 0, ne, self.eps, bt);
            rec.barrier();

            let has_ffn_conv = l.ffn_conv_proj.is_some() && l.ffn_conv_base.is_some();
            if let (Some(cp), Some(cb)) = (&l.ffn_conv_proj, &l.ffn_conv_base) {
                rec.qmm(cp.ty, &cp.buf, 0, &self.xn, 0, &self.conv_dyn, 0, cp.k, cp.m, bt);
                rec.barrier();
                rec.dflash2_conv(
                    &self.xn,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    0,
                );
                rec.barrier();
            }
            let ffn_in = if has_ffn_conv { &self.conv_out } else { &self.xn };

            rec.qmm(
                l.w_gate.ty,
                &l.w_gate.buf,
                0,
                ffn_in,
                0,
                &self.gate_buf,
                0,
                l.w_gate.k,
                l.w_gate.m,
                bt,
            );
            rec.qmm(l.w_up.ty, &l.w_up.buf, 0, ffn_in, 0, &self.up_buf, 0, l.w_up.k, l.w_up.m, bt);
            rec.barrier();
            if let Some(erf) = self.gelu_erf {
                rec.geglu(&self.gate_buf, 0, &self.up_buf, 0, &self.act_buf, 0, bt * self.n_ff as u32, erf);
            } else {
                rec.swiglu(&self.gate_buf, 0, &self.up_buf, 0, &self.act_buf, 0, bt * self.n_ff as u32);
            }
            rec.barrier();
            rec.qmm(
                l.w_down.ty,
                &l.w_down.buf,
                0,
                &self.act_buf,
                0,
                &self.proj_out,
                0,
                l.w_down.k,
                l.w_down.m,
                bt,
            );
            rec.barrier();

            if let Some(cb) = &l.ffn_conv_base {
                rec.dflash2_conv(
                    &self.proj_out,
                    &self.conv_dyn,
                    cb,
                    &self.conv_out,
                    ne,
                    bt,
                    self.conv_kernel as u32,
                    self.conv_group as u32,
                    1,
                );
                rec.barrier();
                rec.add(&self.x, 0, &self.conv_out, 0, bt * ne);
            } else {
                rec.add(&self.x, 0, &self.proj_out, 0, bt * ne);
            }
            rec.barrier();
        }

        // Final norm -> LM head on rows 0..n_draft (sample_from_anchor) or 1..b_len (standard DFlash)
        rec.rms_norm_batch(&self.x, 0, &self.output_norm, 0, &self.xn, 0, ne, self.eps, bt);
        rec.barrier();
        let n_vocab = self.lm_head.3 as usize;
        let head_off = if self.sample_from_anchor { 0u64 } else { ne as u64 };
        rec.qmm(
            self.lm_head.1,
            &self.lm_head.0,
            0,
            &self.xn,
            head_off,
            &self.logits_buf,
            0,
            self.lm_head.2,
            self.lm_head.3,
            n_draft as u32,
        );
        if let (Some(sel), Some(sg)) = (&self.selector, &self.sel_gate_buf) {
            rec.qmm(
                sel.hidden.ty,
                &sel.hidden.buf,
                0,
                &self.xn,
                head_off,
                sg,
                0,
                sel.hidden.k,
                sel.hidden.m,
                n_draft as u32,
            );
        }
        rec.barrier();

        if let Some(mk) = &self.markov {
            static CONF_THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
            let conf_thresh = *CONF_THRESH.get_or_init(|| {
                std::env::var("OCAK_DSPARK_CONF_THRESH")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0.0)
            });
            let need_conf = conf_thresh > 0.0 && mk.conf_w.is_some();
            let mut x_host = if need_conf { vec![0f32; n_draft * self.n_embd] } else { Vec::new() };
            if need_conf {
                rec.finish_and_read(&mut [(&self.x, 0, bytemuck::cast_slice_mut(&mut x_host))])
                    .map_err(be)?;
            } else {
                rec.finish_and_read(&mut []).map_err(be)?;
            }
            let w1_data = self.g.tensor_data(&mk.w1_ti);
            let w1_rb = mk.w1_ti.row_bytes();
            let mut w1_row = vec![0f32; mk.rank];
            let mut prev_tok = anchor_tok as usize;
            let mut ids = Vec::with_capacity(n_draft);
            for p in 0..n_draft {
                if prev_tok < mk.w1_ti.n_rows() {
                    dequantize_row(
                        mk.w1_ti.ty,
                        &w1_data[prev_tok * w1_rb..(prev_tok + 1) * w1_rb],
                        &mut w1_row,
                        mk.rank,
                    );
                } else {
                    w1_row.fill(0.0);
                }
                if need_conf && p > 0 {
                    if let Some(cw) = &mk.conf_w {
                        let xp = &x_host[p * self.n_embd..(p + 1) * self.n_embd];
                        let mut dot = mk.conf_b;
                        for (a, b) in xp.iter().zip(cw.iter()) {
                            dot += a * b;
                        }
                        for (a, b) in w1_row.iter().zip(cw[self.n_embd..].iter()) {
                            dot += a * b;
                        }
                        let conf = 1.0 / (1.0 + (-dot).exp());
                        if conf < conf_thresh {
                            break;
                        }
                    }
                }
                self.ctx.upload(&mk.w1_row_buf, 0, bytemuck::cast_slice(&w1_row)).map_err(be)?;
                let mut r2 = self.ctx.try_begin().map_err(be)?;
                r2.set_defer_barriers(true);
                r2.qmv(mk.w2.ty, &mk.w2.buf, 0, &mk.w1_row_buf, 0, &mk.bias_buf, 0, mk.w2.k, mk.w2.m);
                r2.barrier();
                let lo = (p * n_vocab) as u64;
                r2.add(&mk.bias_buf, 0, &self.logits_buf, lo, n_vocab as u32);
                r2.barrier();
                r2.argmax(&mk.bias_buf, 0, &self.topk_ids_buf, n_vocab as u32);
                r2.barrier();
                let mut next_id = [0u32; 1];
                r2.finish_and_read(&mut [(&self.topk_ids_buf, 0, bytemuck::cast_slice_mut(&mut next_id))])
                    .map_err(be)?;
                ids.push(next_id[0]);
                prev_tok = next_id[0] as usize;
            }
            return Ok((ids, Vec::new()));
        }

        if let (Some(sel), Some(sg)) = (&self.selector, &self.sel_gate_buf) {
            let mut gates = vec![0f32; n_draft * sel.rank];
            if sel.top_k <= 32 {
                let k = sel.top_k;
                rec.dflash_topk(
                    &self.logits_buf,
                    &self.topk_ids_buf,
                    &self.topk_vals_buf,
                    n_draft as u32,
                    n_vocab as u32,
                    k as u32,
                );
                rec.barrier();
                let mut ids = vec![0u32; n_draft * k];
                let mut vals = vec![0f32; n_draft * k];
                rec.finish_and_read(&mut [
                    (&self.topk_ids_buf, 0, bytemuck::cast_slice_mut(&mut ids)),
                    (&self.topk_vals_buf, 0, bytemuck::cast_slice_mut(&mut vals)),
                    (sg, 0, bytemuck::cast_slice_mut(&mut gates)),
                ])
                .map_err(be)?;
                let top_per_pos: Vec<Vec<(u32, f32)>> = (0..n_draft)
                    .map(|p| (0..k).map(|j| (ids[p * k + j], vals[p * k + j])).collect())
                    .collect();
                Ok(self.selector_walk_topk(&top_per_pos, &gates, anchor_tok, n_draft, temp))
            } else {
                let mut logits = vec![0f32; n_draft * n_vocab];
                rec.finish_and_read(&mut [
                    (&self.logits_buf, 0, bytemuck::cast_slice_mut(&mut logits)),
                    (sg, 0, bytemuck::cast_slice_mut(&mut gates)),
                ])
                .map_err(be)?;
                Ok(self.selector_walk(&logits, &gates, anchor_tok, n_draft, n_vocab, temp))
            }
        } else {
            rec.dflash_topk(
                &self.logits_buf,
                &self.topk_ids_buf,
                &self.topk_vals_buf,
                n_draft as u32,
                n_vocab as u32,
                1,
            );
            rec.barrier();
            let mut ids = vec![0u32; n_draft];
            rec.finish_and_read(&mut [(&self.topk_ids_buf, 0, bytemuck::cast_slice_mut(&mut ids))])
                .map_err(be)?;
            Ok((ids, Vec::new()))
        }
    }

    fn splitmix_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// DFlash-2 selector walk across `n_draft` positions (top-k candidates + pairwise bigram transition).
    /// Greedy when `temp <= 0.0`; probabilistic (`softmax(scores / temp)`) when `temp > 0.0`.
    fn selector_walk(
        &mut self,
        logits: &[f32],
        gates: &[f32],
        anchor_tok: u32,
        n_draft: usize,
        n_vocab: usize,
        temp: f32,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let sel = self.selector.as_ref().expect("selector_walk called without selector");
        let top_k = sel.top_k;

        // Top-k candidates per draft position in parallel on CPU.
        let top_per_pos: Vec<Vec<(u32, f32)>> = logits
            .par_chunks_exact(n_vocab)
            .map(|row| {
                let mut best: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
                let mut min_val = f32::NEG_INFINITY;
                for (id, &v) in row.iter().enumerate() {
                    if best.len() < top_k {
                        best.push((id as u32, v));
                        if best.len() == top_k {
                            best.sort_by(|a, b| b.1.total_cmp(&a.1));
                            min_val = best[top_k - 1].1;
                        }
                    } else if v > min_val {
                        best[top_k - 1] = (id as u32, v);
                        best.sort_by(|a, b| b.1.total_cmp(&a.1));
                        min_val = best[top_k - 1].1;
                    }
                }
                best.sort_by(|a, b| b.1.total_cmp(&a.1));
                best
            })
            .collect();

        self.selector_walk_topk(&top_per_pos, gates, anchor_tok, n_draft, temp)
    }

    fn selector_walk_topk(
        &mut self,
        top_per_pos: &[Vec<(u32, f32)>],
        gates: &[f32],
        anchor_tok: u32,
        n_draft: usize,
        temp: f32,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let sel = self.selector.as_ref().expect("selector_walk called without selector");
        let top_k = sel.top_k;
        let rank = sel.rank;

        let prev_data = self.g.tensor_data(&sel.prev_ti);
        let next_data = self.g.tensor_data(&sel.next_ti);
        let prev_rb = sel.prev_ti.row_bytes();
        let next_rb = sel.next_ti.row_bytes();
        let prev_ty = sel.prev_ti.ty;
        let next_ty = sel.next_ti.ty;
        let mut prev_vec = vec![0f32; rank];
        let mut next_vec = vec![0f32; rank];
        let mut cond = vec![0f32; rank];
        let mut scores = vec![0f32; top_k];

        let mut rng = self.rng_state;
        let sampled = temp.is_finite() && temp > 0.0;
        let inv_t = if sampled { 1.0 / temp.max(1e-6) } else { 1.0 };
        let mut out = Vec::with_capacity(n_draft);
        let mut dists = if sampled { Vec::with_capacity(n_draft) } else { Vec::new() };
        let mut prev_tok = anchor_tok as usize;
        let mut likely = 1.0f32;
        for pos in 0..n_draft {
            let p_off = prev_tok * prev_rb;
            if p_off + prev_rb <= prev_data.len() {
                dequantize_row(prev_ty, &prev_data[p_off..p_off + prev_rb], &mut prev_vec, rank);
            } else {
                prev_vec.fill(0.0);
            }
            let g_row = &gates[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                cond[r] = prev_vec[r] * g_row[r];
            }
            let cands = &top_per_pos[pos];
            let mut best_idx = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (ci, &(cand_id, unary)) in cands.iter().enumerate() {
                let n_off = cand_id as usize * next_rb;
                let trans = if n_off + next_rb <= next_data.len() {
                    dequantize_row(next_ty, &next_data[n_off..n_off + next_rb], &mut next_vec, rank);
                    let mut s = 0f32;
                    for r in 0..rank {
                        s += next_vec[r] * cond[r];
                    }
                    s
                } else {
                    0.0
                };
                let sc = unary + trans;
                scores[ci] = sc;
                if sc > best_score {
                    best_score = sc;
                    best_idx = ci;
                }
            }
            if self.min_likely > 0.0 {
                // Decided before the token is drawn: a cut that depended on it would skew sampled text.
                let sum: f32 = scores[..cands.len()].iter().map(|s| ((s - best_score) * inv_t).exp()).sum();
                likely /= sum.max(1.0);
                if pos > 0 && likely < self.min_likely {
                    break;
                }
            }
            let chosen_id = if sampled {
                let mut sum = 0.0f32;
                let mut dist = Vec::with_capacity(cands.len());
                for (ci, &(cand_id, _)) in cands.iter().enumerate() {
                    let w = ((scores[ci] - best_score) * inv_t).exp();
                    sum += w;
                    dist.push((cand_id, w));
                }
                let inv_sum = 1.0 / sum.max(1e-30);
                for (_, w) in &mut dist {
                    *w *= inv_sum;
                }
                let mut u = Self::splitmix_f32(&mut rng);
                let mut pick = dist[dist.len() - 1].0;
                for &(cand_id, p) in &dist {
                    u -= p;
                    if u <= 0.0 {
                        pick = cand_id;
                        break;
                    }
                }
                dists.push(dist);
                pick
            } else {
                cands[best_idx].0
            };
            out.push(chosen_id);
            prev_tok = chosen_id as usize;
        }
        self.rng_state = rng;
        (out, dists)
    }
}

/// True if a matching `dflash-*.gguf` sibling (or `OCAK_DFLASH_MODEL`) is available and DFlash is not disabled.
pub fn has_dflash_for(model_path: &Path) -> bool {
    if std::env::var("OCAK_DFLASH").is_ok_and(|v| v == "0") {
        return false;
    }
    if let Ok(p) = std::env::var("OCAK_DFLASH_MODEL") {
        return std::path::Path::new(&p).exists();
    }
    crate::drafter::find(model_path).is_some()
}

/// The positions that the drafter gets at the end of a reply of `kept` tokens in all: those of the last `rows` layer rows,
/// which end `unkept` positions after the kept tokens.
pub(crate) fn kept_rows(rows: usize, kept: usize, unkept: usize) -> std::ops::Range<usize> {
    (kept + unkept).saturating_sub(rows).min(kept)..kept
}

/// Which positions of which sequence the drafter's KV ring holds.
#[derive(Default)]
struct RingState {
    /// The sequence up to the last position written, also the tokens from before the rows the ring got.
    tokens: Vec<u32>,
    /// The ring got every row from here on (it may have overwritten the oldest since).
    first: usize,
}

impl RingState {
    fn rows(&self) -> usize {
        self.tokens.len() - self.first
    }

    /// How many positions right before `pos` a draft reads: at most a window, although the ring may have got more rows.
    fn readable(&self, pos: usize, window: usize) -> usize {
        self.rows().min(pos).min(window)
    }

    /// See `DFlashDrafter::resume`.
    fn resume(&mut self, prefix: &[u32], cap: usize) {
        let n = prefix.len();
        if self.tokens.starts_with(prefix) {
            self.first = self.first.max(self.tokens.len().saturating_sub(cap)).min(n);
            self.tokens.truncate(n);
        } else {
            // Another text: none of its rows are here.
            self.tokens = prefix.to_vec();
            self.first = n;
        }
    }

    /// The rows of `toks`, which follow `before`, were written, except the first `skip`.
    fn wrote(&mut self, before: &[u32], toks: &[u32], skip: usize) {
        let (pos0, end) = (before.len(), self.tokens.len());
        // Not a continuation of the rows there are: a gap, or a sequence that was cut (context shift).
        if skip > 0 || pos0 < self.first || pos0 > end || pos0 + toks.len() < end {
            self.tokens.clear();
            self.first = pos0 + skip;
        }
        self.tokens.truncate(pos0);
        self.tokens.extend_from_slice(&before[self.tokens.len()..]);
        self.tokens.extend_from_slice(toks);
    }
}

#[cfg(test)]
mod ring_tests {
    use super::{kept_rows, RingState};

    const CAP: usize = 2080;
    const WINDOW: usize = 2048;

    fn seq(n: u32) -> Vec<u32> {
        (0..n).map(|i| i * 7 + 3).collect()
    }

    /// A ring after `t[..from]` was skipped (the target keeps only its last rows) and the rest written.
    fn ring(t: &[u32], from: usize) -> RingState {
        let mut r = RingState::default();
        r.resume(&[], CAP);
        r.wrote(&t[..from], &t[from..], 0);
        r
    }

    #[test]
    fn rewound_ring_keeps_what_was_not_overwritten() {
        // Short text: everything is there. Long text rewound by 500: the ring lost the oldest 468 of the window.
        for (n, end, left) in [(300, 400, 300), (5000, 5000, 2048), (4500, 5000, 1580), (1000, 5000, 0)] {
            let t = seq(end);
            let mut r = ring(&t, 0);
            r.resume(&t[..n], CAP);
            assert_eq!(r.readable(n, WINDOW), left, "{end} back to {n}");
        }
    }

    #[test]
    fn a_draft_reads_at_most_a_window() {
        // The last 2048 rows of a prompt, then a reply: the ring got 2248 rows, the oldest are overwritten by now.
        let t = seq(6777);
        let mut r = ring(&t[..6577], 6577 - WINDOW);
        assert_eq!(r.readable(6577, WINDOW), WINDOW);
        r.wrote(&t[..6577], &t[6577..], 0);
        assert_eq!(r.rows(), WINDOW + 200);
        assert_eq!(r.readable(6777, WINDOW), WINDOW);
        // Fewer rows than a window: only those.
        assert_eq!(ring(&t[..300], 0).readable(300, WINDOW), 300);
    }

    #[test]
    fn a_prompt_longer_than_the_window_is_resumed() {
        let t = seq(6577);
        let mut r = ring(&t, 6577 - WINDOW);
        assert_eq!(r.rows(), WINDOW);
        // A reply of 200 tokens, in steps; then the next prompt goes back to the page before the end of the first one.
        let mut talk = t.clone();
        for i in 0..200 {
            r.wrote(&talk, &[90_000 + i], 0);
            talk.push(90_000 + i);
        }
        for turn in 0..5 {
            r.resume(&t[..6576], CAP);
            // The rows before the first one written never count, nor those the reply overwrote.
            assert_eq!(r.rows(), 6576 - (6777 - CAP), "turn {turn}");
            r.wrote(&t[..6576], &[1; 201], 0);
        }
    }

    #[test]
    fn rows_that_were_never_written_do_not_count() {
        let t = seq(6577);
        let mut r = ring(&t, 6577 - WINDOW);
        r.resume(&t[..6560], CAP);
        assert_eq!(r.rows(), WINDOW - 17);
    }

    #[test]
    fn another_start_leaves_no_rows() {
        let t = seq(6577);
        for at in [0, 10, 6577 - WINDOW - 1, 6577 - WINDOW, 6575] {
            let mut r = ring(&t, 6577 - WINDOW);
            let mut other = t[..6576].to_vec();
            other[at] += 1;
            r.resume(&other, CAP);
            assert_eq!(r.rows(), 0, "token {at} differs");
            // The drafter goes on with the rows of the new text only.
            r.wrote(&other, &[1; 20], 0);
            assert_eq!(r.readable(6596, WINDOW), 20);
        }
        // Longer than what the ring was written for.
        let mut r = ring(&t, 0);
        r.resume(&seq(6578), CAP);
        assert_eq!(r.rows(), 0);
    }

    #[test]
    fn a_new_chat_behind_the_same_system_prompt_starts_with_its_own_rows() {
        let (system, mut a) = (seq(3000), seq(3000));
        a.extend([5; 4000]);
        // The first chat overwrote the rows of the system prompt.
        let mut r = ring(&a, 0);
        r.resume(&system[..2992], CAP);
        assert_eq!(r.rows(), 0);
        let b = [&system[..], &[6; 30]].concat();
        r.wrote(&b[..2992], &b[2992..], 0);
        assert_eq!(r.rows(), 38);
        // A shorter one left some of them.
        let mut r = ring(&a[..3100], 0);
        r.resume(&system[..2992], CAP);
        assert_eq!(r.rows(), 2992 - (3100 - CAP));
        // Back to the first chat: its rows are gone.
        r.wrote(&b[..2992], &b[2992..], 0);
        r.resume(&a[..3088], CAP);
        assert_eq!(r.rows(), 0);
    }

    #[test]
    fn rows_overwritten_before_a_rewind_stay_lost() {
        let t = seq(5000);
        let mut r = ring(&t, 0);
        r.resume(&t[..4500], CAP);
        assert_eq!(r.rows(), 1580);
        r.wrote(&t[..4500], &t[4500..4510], 0);
        r.resume(&t[..4505], CAP);
        assert_eq!(r.rows(), 1585);
    }

    #[test]
    fn a_reply_that_ends_at_a_draft_is_resumed() {
        let t = seq(6800);
        // Steps without drafts since the last inject, then a verify at `pos`: its token and `nd` drafts. The reply ends at
        // draft `acc`: the end-of-turn token (not kept), or one that completes a stop text (kept).
        for pos in 6700..6716 {
            for (plain, nd, stop) in [(0, 7, 0), (0, 7, 1), (5, 7, 0), (5, 7, 1), (0, 1, 0), (0, 1, 1)] {
                for acc in 0..nd {
                    let mut r = ring(&t[..pos - plain], 6577 - WINDOW);
                    let taps: Vec<usize> = (pos - plain..pos + nd + 1).collect();
                    let kept = pos + 1 + acc + stop;
                    let new = kept_rows(taps.len(), kept, nd - acc - stop);
                    // Every row goes to its own position, those of dropped drafts to none.
                    assert!(new.clone().eq(taps[..new.len()].iter().copied()));
                    r.wrote(&t[..new.start], &t[new], 0);
                    assert_eq!(r.tokens.len(), kept);
                    // The next turn resumes at the last full page.
                    let (first, page) = (r.first.max(kept - CAP), kept / 16 * 16);
                    r.resume(&t[..page], CAP);
                    assert_eq!(r.rows(), page - first, "pos {pos}, draft {acc} of {nd}");
                }
            }
        }
        // Only steps without drafts, or no rows at all.
        assert_eq!(kept_rows(3, 100, 0), 97..100);
        assert_eq!(kept_rows(0, 100, 0), 100..100);
        assert_eq!(kept_rows(0, 100, 4), 100..100);
    }

    #[test]
    fn a_gap_or_a_cut_sequence_starts_the_rows_anew() {
        let t = seq(9000);
        // A long tail after a resumed prefix, of which the target kept the last rows.
        let mut r = ring(&t[..3000], 0);
        r.wrote(&t[..9000 - WINDOW], &t[9000 - WINDOW..], 0);
        assert_eq!(r.rows(), WINDOW);
        r.resume(&t[..8990], CAP);
        assert_eq!(r.rows(), WINDOW - 10);
        // A context shift: another, shorter sequence.
        let short = [&t[..100], &t[4000..8000]].concat();
        r.wrote(&short[..4100 - WINDOW], &short[4100 - WINDOW..], 0);
        assert_eq!(r.rows(), WINDOW);
        r.resume(&short[..4096], CAP);
        assert_eq!(r.rows(), WINDOW - 4);
        r.resume(&t[..4096], CAP);
        assert_eq!(r.rows(), 0);
    }
}

#[cfg(test)]
mod own_gpu_tests {
    use super::*;

    /// The drafter with its own context and tables (`--draft-gpu`) gives the same drafts as with the model's.
    /// `OCAK_TEST_DFLASH_TARGET` is the model, its drafter lies next to it. Prints the time per draft; `OCAK_DFLASH_GTT=1`
    /// shows it with the drafter in host memory.
    #[test]
    #[ignore = "needs a GPU and a model with a DFlash drafter"]
    fn own_tables_draft_the_same() {
        let _lock = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = std::env::var("OCAK_TEST_DFLASH_TARGET").expect("OCAK_TEST_DFLASH_TARGET");
        let model = GgufFile::open(&path).unwrap();
        let cfg = crate::config::ModelConfig::from_gguf(&model).unwrap();
        let file = crate::drafter::find(Path::new(&path)).expect("no drafter next to the model");
        let ctx = VkContext::new().unwrap();
        let table = |name: &str| upload_wt(&ctx, &model, name, false).unwrap();
        let e = table("token_embd.weight");
        let o = model.tensor("output.weight").map(|_| table("output.weight"));
        let e_buf = Arc::new(e.buf);
        let (o_buf, oty, ok, om) = match o {
            Some(o) => (Arc::new(o.buf), o.ty, o.k, o.m),
            None => (Arc::clone(&e_buf), e.ty, e.k, e.m),
        };
        let shared: Shared = (Arc::clone(&ctx), e_buf, e.ty, e.k, e.m, o_buf, oty, ok, om);
        let gpu = crate::selected_gpu().unwrap();
        let own = own_tables(&gpu, &shared).unwrap();
        assert!(!Arc::ptr_eq(&own.0, &ctx));
        let mut drafts = Vec::new();
        for (name, tables) in [("shared", shared), ("own", own)] {
            let g = Arc::new(GgufFile::open(&file).unwrap());
            let mut d = DFlashDrafter::from_gguf(g, cfg.n_embd, cfg.n_vocab, cfg.n_layer, tables).unwrap();
            let n = 200;
            let mut seed = 7u64;
            let feats: Vec<f32> = (0..n * d.fc.k as usize)
                .map(|_| DFlashDrafter::splitmix_f32(&mut seed) * 2.0 - 1.0)
                .collect();
            let toks: Vec<u32> = (0..n as u32).collect();
            d.inject(&feats, &[], &toks).unwrap();
            let full = d.max_drafts();
            let sampled = d.draft_sampled(1234, n, full, 0.8).unwrap();
            for want in [full, 7] {
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    d.draft(1234, n, want).unwrap();
                }
                eprintln!("{name}: {:.2} ms per draft of {want}", t.elapsed().as_secs_f64() * 50.0);
            }
            drafts.push((sampled, d.draft(77, n, full).unwrap()));
        }
        assert_eq!(drafts[0], drafts[1]);
    }
}
