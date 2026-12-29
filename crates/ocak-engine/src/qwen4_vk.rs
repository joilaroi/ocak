//! Vulkan executor for `qwen4exp`: hyper-connection mixers, gated DeltaNet / gated attention, router, shared
//! expert, routed experts and the output head all run on the GPU in one submit per token (two when the PLE layer
//! is reached). The routed experts live in VRAM for as many layers as fit, the rest in host-visible GTT memory that
//! the GPU reads over PCIe; layers that fit in neither fall back to the CPU (`Qwen4Exec`, which is also the
//! numerical reference and does the PLE n-gram gather).
use crate::residency::{Capture, Closure, Frame, Layer as RouteLayer, stride as route_stride};
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::qwen4_exec::{Hc, Mat, Mixer, Qwen4Exec};
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, VkContext, WType};
use std::sync::Arc;

/// Records with deferred barriers (OCAK_QWEN4_DEFER=0 turns them off): a dispatch is followed by a barrier only where
/// the recording asks for one, so independent work in one phase (the down experts' cache fill next to the gate/up
/// matvecs, the shared expert next to the routed ones, q/k/v and the router) can overlap on the GPU.
fn defer_barriers() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(feature = "polaris-fp32") && *V.get_or_init(|| std::env::var("OCAK_QWEN4_DEFER").map_or(true, |v| v != "0"))
}

fn be(e: ocak_vk::VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

struct GMat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    row_bytes: u64,
}

impl GMat {
    fn rows_off(&self, rows: u32) -> u64 {
        rows as u64 * self.row_bytes
    }
}

struct GHc {
    norm: Buffer,
    down: GMat,
    up: GMat,
    /// Whether `down` also produces the `hc` inject values (4 extra rows).
    inject: bool,
}

/// Sparse-attention indexer of a full layer on the device, with its caches of raw and pooled keys.
struct GIdx {
    q_proj: GMat,
    k_proj: GMat,
    q_norm: Buffer,
    k_norm: Buffer,
    raw: Buffer,
    pooled: Buffer,
}

enum GMixer {
    Linear {
        qkvz: GMat,
        ba: GMat,
        out: GMat,
        conv_w: Buffer,
        dt_bias: Buffer,
        a: Buffer,
        norm: Buffer,
        conv_state: Buffer,
        ssm_state: Buffer,
    },
    Full {
        q: GMat,
        k: GMat,
        v: GMat,
        o: GMat,
        q_norm: Buffer,
        k_norm: Buffer,
        /// This layer's own KV buffer (one per attention layer: no shared 4 GiB-limited buffer, and a layer can be
        /// replaced by a bigger one without touching the others).
        kv: Buffer,
        idx: Option<GIdx>,
    },
}

/// Routed experts of one layer on the device: stacked `[n_expert]` tensors in VRAM or host-visible GTT.
struct GExp {
    gate: GMat,
    up: GMat,
    down: GMat,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    in_gtt: bool,
    /// VRAM LRU cache of this host-resident layer's experts (decode and short batches).
    cache: Option<crate::expert_cache::ExpertCache>,
}

/// Per-token embedding (PLE) layer on the device: low-rank key/value projections of the n-gram embedding gate the
/// residual streams, plus a dilated depthwise conv over the history of earlier normalized vectors.
struct GPle {
    key: GMat,
    value: GMat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv: Buffer,
}

/// Rows of the prompt tail the MTP head can warm its KV with in one submit.
const MTP_WARM_ROWS: usize = 256;

/// The MTP head on the device: one full-attention block with its own KV / indexer caches, the `eh_proj` fusing the
/// token embedding with the main model's 4-stream residual, and its head mixer. Its routed experts live in host memory.
struct GMtp {
    layer: GLayer,
    /// Independent token capacity for the MTP drafter's own KV/indexer buffers (starts at `MTP_CAP0`,
    /// grows only if a single response generates past it, instead of scaling with prompt context).
    cap: usize,
    eh: GMat,
    enorm: Buffer,
    hnorm: Buffer,
    head: GHc,
    /// `[stream][enorm(e); hnorm(h_s)]` input rows of `eh_proj`.
    in4: Buffer,
    emb: Buffer,
    /// Warm-up inputs: residual rows and embeddings of up to `MTP_WARM_ROWS` pairs.
    hrows: Buffer,
    erows: Buffer,
    amax: Buffer,
}

/// Speculative-verify state: DeltaNet rollback snapshots (one slot per verified token but the last), the PLE history
/// before the chunk, and per-row logits / argmax outputs.
struct Ver {
    /// Per linear layer: (conv snapshots, ssm snapshots), `cap` slots each.
    snaps: Vec<(Buffer, Buffer)>,
    ple_snap: Buffer,
    vlogits: Buffer,
    vargmax: Buffer,
    cap: usize,
}

struct GLayer {
    ple: Option<GPle>,
    exp: Option<GExp>,
    hc_attn: GHc,
    hc_ffn: GHc,
    mixer: GMixer,
    router: GMat,
    gate_sh: GMat,
    up_sh: GMat,
    down_sh: GMat,
    sg: GMat,
}

struct Bufs {
    ple_e: Buffer,
    ple_key: Arc<Buffer>,
    ple_keyn: Arc<Buffer>,
    ple_qn: Arc<Buffer>,
    ple_val: Arc<Buffer>,
    ple_g: Arc<Buffer>,
    ple_nrm: Buffer,
    /// The last `(kern - 1) * dil` normalized PLE vectors before the current chunk, oldest first (zero when missing).
    ple_hist: Buffer,
    ple_tmp: Buffer,
    res: Buffer,
    xn: Buffer,
    li: Buffer,
    lo: Buffer,
    inj_a: Buffer,
    inj_f: Buffer,
    gate: Buffer,
    mixed: Buffer,
    block: Buffer,
    moe_up: Buffer,
    qkv_raw: Arc<Buffer>,
    z: Arc<Buffer>,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Arc<Buffer>,
    dn_out: Arc<Buffer>,
    dn_norm: Arc<Buffer>,
    q_full: Arc<Buffer>,
    q: Buffer,
    g: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    router: Buffer,
    sh_g: Buffer,
    sh_u: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    moe_list: Buffer,
    factors: Buffer,
    /// (t, h, w) RoPE triple of each token of the chunk, and of every cache position (for the indexer's block keys).
    rope_pos: Buffer,
    pos3_all: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    idx_k: Buffer,
    idx_q: Buffer,
    idx_score: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    e_gate: Arc<Buffer>,
    e_up: Arc<Buffer>,
    e_act: Arc<Buffer>,
    e_tmp: Buffer,
    logits: Buffer,
    pt: Buffer,
}

/// Model widths the chunk-sized scratch (`Bufs`) is built from (`make_bufs`).
#[derive(Clone)]
struct BufDims {
    n: usize,
    hc: usize,
    q_dim: usize,
    conv_ch: usize,
    vh_sd: usize,
    vh: usize,
    kv_dim: usize,
    n_exp: usize,
    n_used: usize,
    ple_dim: usize,
    ple_hist_rows: usize,
    hc_out: usize,
    n_ff_sh: usize,
    n_ff_exp: usize,
    idx_dim: usize,
    idx_heads: usize,
    idx_top_k: usize,
    idx_kpool: usize,
    n_vocab: usize,
}

/// The scratch for prefill chunks of `p` tokens (and the sequence buffers sized with it: PLE history, the RoPE triples
/// for `cap` positions plus `pad`, the page table `pt`).
fn make_bufs(ctx: &Arc<VkContext>, d: &BufDims, p: usize, cap: usize, pad: usize, pt: Buffer) -> Result<Bufs, EngineError> {
    let z = |n: usize| zeros(ctx, n);
    // Scratch with disjoint lifetimes shares memory. The PLE temporaries are live only inside `rec_ple`, between
    // two layers, when the mixer scratch of the previous layer is dead; the routed-expert intermediates are live
    // only in the FFN half of a layer, when the DeltaNet scratch is dead. A global barrier separates the halves.
    let own = |len: usize| zeros(ctx, len).map(Arc::new);
    let share = |donor: &Arc<Buffer>, len: usize| -> Result<Arc<Buffer>, EngineError> {
        if donor.size() >= (len * 4) as u64 {
            Ok(donor.clone())
        } else {
            own(len)
        }
    };
    let (qkv_raw, qkv_conv, q_full) = (own(p * d.conv_ch)?, own(p * d.conv_ch)?, own(p * 2 * d.q_dim)?);
    let (dn_z, dn_out, dn_norm) = (own(p * d.vh_sd)?, own(p * d.vh_sd)?, own(p * d.vh_sd)?);
    let ple_key = share(&qkv_raw, p * d.hc * d.n)?;
    let ple_keyn = share(&qkv_conv, p * d.hc * d.n)?;
    let ple_qn = share(&q_full, p * d.hc * d.n)?;
    // `ple_key` is dead once its norm is written, before `ple_gate` writes `ple_g` (a barrier sits between).
    let ple_g = ple_key.clone();
    let ple_val = share(&dn_norm, p * d.n)?;
    let e_gate = share(&dn_z, p * d.n_used * d.n_ff_exp.max(512))?;
    let e_up = share(&dn_out, p * d.n_used * d.n_ff_exp.max(512))?;
    let e_act = share(&dn_norm, p * d.n_used * d.n_ff_exp.max(512))?;
    Ok(Bufs {
        res: z(p * d.hc * d.n)?,
        xn: z(p * d.hc * d.n)?,
        li: z(p * (d.hc * d.n).min(512).max(d.hc_out))?,
        ple_e: z(p * d.ple_dim)?,
        ple_key,
        ple_keyn,
        ple_qn,
        ple_val,
        ple_g,
        ple_nrm: z(p * d.hc * d.n)?,
        ple_hist: z(d.ple_hist_rows * d.hc * d.n)?,
        ple_tmp: z(d.ple_hist_rows * d.hc * d.n)?,
        lo: z(p * d.hc_out.max(256))?,
        inj_a: z(p * d.hc.max(4))?,
        inj_f: z(p * d.hc.max(4))?,
        gate: z(p * d.hc * d.n)?,
        mixed: z(p * d.n)?,
        block: z(p * d.n)?,
        moe_up: z(p * d.n)?,
        qkv_raw,
        z: dn_z,
        alpha: z(p * d.vh)?,
        beta: z(p * d.vh)?,
        qkv_conv,
        dn_out,
        dn_norm,
        q_full,
        q: z(p * d.q_dim)?,
        g: z(p * d.q_dim)?,
        k: z(p * d.kv_dim)?,
        v: z(p * d.kv_dim)?,
        attn: z(p * d.q_dim)?,
        router: z(p * d.n_exp)?,
        sh_g: z(p * d.n_ff_sh.max(512))?,
        sh_u: z(p * d.n_ff_sh.max(512))?,
        sh_mid: z(p * d.n_ff_sh.max(512))?,
        sh_out: z(p * d.n)?,
        sg: z(p * 4)?,
        moe_list: z(d.n_exp * (p + 1))?,
        factors: z(16)?,
        rope_pos: z(p * 3)?,
        pos3_all: z((cap + pad) * 3)?,
        cache_ids: z(crate::expert_cache::MAX_IDS_LIMIT)?,
        cache_misses: z(1 + 2 * crate::expert_cache::MAX_IDS_LIMIT)?,
        idx_k: z(p * d.idx_dim.max(1))?,
        idx_q: z(p * d.idx_heads.max(1) * d.idx_dim.max(1))?,
        idx_score: z((ocak_vk::idx_score_slice() as usize) * (cap / d.idx_kpool.max(1) + 8))?,
        idx_ids: z(p * (d.idx_top_k / d.idx_kpool.max(1)).max(1))?,
        idx_cnt: z(p)?,
        top_ids: z(p * d.n_used)?,
        top_w: z(p * d.n_used)?,
        e_gate,
        e_up,
        e_act,
        e_tmp: z(p * d.n_used.max(d.hc) * d.n)?,
        logits: z(d.n_vocab)?,
        pt,
    })
}

/// Everything one sequence leaves behind on the device and the CPU: full-attention KV and indexer key caches, DeltaNet
/// conv/SSM states, the RoPE triples of its positions, the PLE conv history and the token history. The working
/// sequence's set lives in the layers and `Bufs`; each multi-slot sequence owns one, exchanged with the working one by
/// handle (`swap_seq`), so loading or saving a slot copies nothing.
struct SeqSet {
    cap: usize,
    /// Whether this set's buffers are in host-visible GTT memory (VRAM was full when it was made).
    gtt: bool,
    /// Per full-attention layer: KV, and the indexer's (raw, pooled) key caches.
    full: Vec<(Buffer, Option<(Buffer, Buffer)>)>,
    /// Per linear layer: (conv state, SSM state).
    lin: Vec<(Buffer, Buffer)>,
    pos3_all: Buffer,
    ple_hist: Buffer,
    cpu: crate::qwen4_exec::State,
    /// Per-slot MTP drafter state (own KV / indexer caches and capacity), swapped with `GMtp` around a step.
    mtp: Option<MtpSlot>,
    /// Deferred single-row drafter KV gap-fills belonging to this slot (see `pending_mtp_warm`).
    pending_warm: Vec<(Vec<f32>, u32, usize)>,
}

/// One allocation plan is used both for placement and for creating the buffers.
#[derive(Clone, Copy)]
struct DraftLayout {
    cap: usize,
    kv: u64,
    index: Option<(u64, u64)>,
    raw_gtt: bool,
}

impl DraftLayout {
    fn vram(self) -> u64 {
        self.kv + self.index.map_or(0, |(raw, pooled)| pooled + if self.raw_gtt { 0 } else { raw })
    }
}

#[test]
fn slot_mtp_budget_counts_only_device_buffers() {
    let mut plan = DraftLayout {
        cap: 256,
        kv: 4096,
        index: Some((1024, 512)),
        raw_gtt: false,
    };
    assert_eq!(plan.vram(), 5632);
    plan.raw_gtt = true;
    assert_eq!(plan.vram(), 4608);
    plan.index = None;
    assert_eq!(plan.vram(), 4096);
}

/// Per-slot buffers of the native MTP drafter block (Qwen4 multi-slot MTP).
struct MtpSlot {
    kv: Buffer,
    raw: Option<Buffer>,
    pooled: Option<Buffer>,
    cap: usize,
}

/// One row of a multi-slot decode step: the sequence's slot, its cache position and its RoPE position.
#[derive(Clone, Copy)]
struct RowSeq {
    slot: usize,
    pos: usize,
    rope: i32,
}

/// Most sequences one multi-slot submit carries (more are run in groups).
const MAX_ROWS: usize = 8;

/// Per-row scratch of a multi-slot step: the sequence-state kernels read and write rows at offset 0, so each row's
/// slice is copied here, stepped against its own sequence's state, and copied back.
struct RowScratch {
    qkv_raw: Buffer,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Buffer,
    dn_out: Buffer,
    q: Buffer,
    attn: Buffer,
    idx_q: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    ple_nrm: Buffer,
    ple_g: Buffer,
    ple_res: Buffer,
    ple_tmp: Buffer,
}

pub struct Qwen4VkExec {
    capture: Option<(Capture, Closure, Buffer)>,
    admission: Option<crate::placement_cost::Admission>,
    route_status: Buffer,
    invalid: bool,
    cpu: Qwen4Exec,
    ctx: Arc<VkContext>,
    layers: Vec<GLayer>,
    head: GHc,
    output: GMat,
    b: Bufs,
    /// VRAM copies of one layer's experts (gate, up, down) for the grouped matmuls over host-resident layers.
    stage: Option<[Buffer; 3]>,
    /// Second staging set (`stage_overlap`): prefill copies the next host layer's experts into one set while the
    /// current layer's matmuls read the other.
    stage2: Option<[Buffer; 3]>,
    /// Host-resident experts are read in place by the prefill matmuls, with no staging copy (`direct_host_experts`).
    direct_host: bool,
    /// Context limit, and the token capacity the KV, indexer and MTP caches are allocated for now (`grow`).
    max_ctx: usize,
    cap: usize,
    /// Prefill chunk (tokens): 2048 on 14+ GiB GPUs, 1024 on <=12 GiB GPUs (`OCAK_QWEN4_PB` overrides). Raised to
    /// `pb_lend` while a long prompt borrows expert-cache VRAM (`lend_for`).
    pb: usize,
    pb_base: usize,
    /// Bigger chunk a long prompt may borrow expert-cache VRAM for (0: never).
    pb_lend: usize,
    /// Chunk padding of the sequence buffers: `max(pb_base, pb_lend)`.
    pb_pad: usize,
    /// VRAM the expert caches have lent to the bigger chunk's scratch right now (0 when not lending).
    lent: u64,
    bd: BufDims,
    /// First capacity: the tiers are this doubled.
    cap_base: usize,
    shrink_on: bool,
    gguf: Arc<GgufFile>,
    gs: GrowState,
    /// Text RoPE offset (positions after images) and, for the chunk being recorded, whether it needs the multimodal
    /// rotary kernel (and otherwise at which position its rotation starts).
    delta: i64,
    /// OCAK_QWEN4_PROF: wall-clock seconds per phase of single-token steps, summed (see `run_inputs`).
    prof: Option<([f64; 8], usize)>,
    /// OCAK_QWEN4_TRACE=file: the routed expert ids of every layer for every decoded token (cache studies).
    trace: Option<(Buffer, std::io::BufWriter<std::fs::File>)>,
    chunk_mrope: bool,
    chunk_rope0: i64,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    ple_layer: Option<usize>,
    mtp: Option<GMtp>,
    ver: Option<Ver>,
    /// Drafted tokens per verify the snapshots are sized for (set by `reserve_verify_state`).
    ver_cap: usize,
    /// Tokens of the verify chunk being run (0 outside verify).
    vbt: usize,
    /// Whether the running verify chunk reads its per-row logits back (sampled verify); greedy verify needs only the
    /// device argmax of each row (~1 MB of logits per row saved).
    vlogits_out: bool,
    /// Verify outputs of the last verify: logits rows, argmax per row, and the 4-stream residual rows.
    vout: (Vec<f32>, Vec<u32>, Vec<f32>),
    /// Also read back the last token's 4-stream residual (the MTP head's `h`) after a plain forward.
    want_h: bool,
    h_last: Vec<f32>,
    /// Prefill tail collection: first chunk-local row whose residual is wanted, and the rows read back.
    collect_from: Option<usize>,
    collected: Vec<f32>,
    /// Single-row MTP KV gap-fills deferred from `mtp_warm` and folded into the next `mtp_draft_step` submit.
    pending_mtp_warm: Vec<(Vec<f32>, u32, usize)>,
    /// PLE conv kernel and dilation (1, 1 without PLE).
    ple_conv: (u32, u32),
    n_vocab: usize,
    /// Multi-slot sequence states by slot id (`slot_state_alloc`).
    slots: Vec<Option<SeqSet>>,
    /// Finished sequences parked in host memory by the engine (`park_sequence`): the valid length and a copy of the set.
    parked: Vec<Option<(usize, SeqSet)>>,
    /// Whether the working sequence's buffers are in GTT (a slot's set swapped in).
    seq_gtt: bool,
    /// Rows of the multi-slot step being recorded (empty: the chunk is consecutive tokens of the working sequence).
    rows: Vec<RowSeq>,
    row_scratch: Vec<RowScratch>,
    /// Logits of every row of a multi-slot step (`MAX_ROWS` x vocabulary), and the last step's rows read back.
    row_logits_buf: Option<Buffer>,
    row_logits: Vec<f32>,
    /// Token capacity the capacity-sized scratch (`idx_score`, the identity page table) is allocated for: the largest
    /// capacity of the working set and every slot set.
    scratch_cap: usize,
}

/// One input position: its embedding (token or image), the token the PLE hash sees, and its RoPE triple.
struct Inp {
    emb: Vec<f32>,
    hist_tok: u32,
    rope: [i32; 3],
}

fn validate_gpu_layout(m: &Mat, ty: &WType) -> Result<(), EngineError> {
    let layout = m.info.checked_layout().ok_or_else(|| EngineError::Unsupported(format!("invalid weight {}", m.info.name)))?;
    if layout.dims[0] > u32::MAX as u64 || layout.dims[1] > u32::MAX as u64
        || layout.row > u32::MAX as u64 || ty.ggml() != layout.ty
        || (cfg!(feature = "polaris-fp32") && !layout.fits_u32(0))
    {
        return Err(EngineError::Unsupported(format!("{}: GPU offset or stride incompatible", m.info.name)));
    }
    Ok(())
}

fn upload_mat(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    validate_gpu_layout(m, &ty)?;
    let raw = g.checked_tensor_data(&m.info).ok_or_else(|| EngineError::Gguf(format!("unmapped tensor {}", m.info.name)))?;
    let buf = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
    ctx.upload(&buf, 0, raw).map_err(be)?;
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

/// Uploads a stacked expert tensor to VRAM (`gtt == false`) or into host-visible GTT memory.
fn upload_experts(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat, gtt: bool) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    validate_gpu_layout(m, &ty)?;
    let raw = g.checked_tensor_data(&m.info).ok_or_else(|| EngineError::Gguf(format!("unmapped tensor {}", m.info.name)))?;
    let buf = if gtt {
        ctx.create_gtt_buffer_from_slice(raw).map_err(be)?
    } else {
        let b = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
        ctx.upload(&b, 0, raw).map_err(be)?;
        b
    };
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

fn upload_f32(ctx: &Arc<VkContext>, data: &[f32]) -> Result<Buffer, EngineError> {
    let buf = ctx.create_device_buffer((data.len() * 4).max(16) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(data)).map_err(be)?;
    Ok(buf)
}

fn zeros(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    upload_f32(ctx, &vec![0f32; n.max(4)])
}

fn zeros_gtt(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    let data = vec![0f32; n.max(4)];
    ctx.create_gtt_buffer_from_slice(bytemuck::cast_slice(&data)).map_err(be)
}

fn zeros_idx_raw(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    if crate::qwen4_exec::qwen4_raw_in_gtt() {
        zeros_gtt(ctx, n)
    } else {
        zeros(ctx, n)
    }
}

/// Replaces `buf` with a `new_bytes` one (zeroed when `zero`); growing copies the old contents over.
fn regrow_in(ctx: &Arc<VkContext>, buf: &mut Buffer, new_bytes: u64, zero: bool, in_gtt: bool) -> Result<(), EngineError> {
    if new_bytes == buf.size() {
        return Ok(());
    }
    let nb = if in_gtt {
        if zero {
            zeros_gtt(ctx, (new_bytes / 4) as usize)?
        } else {
            ctx.create_gtt_buffer(new_bytes).map_err(be)?
        }
    } else if zero {
        zeros(ctx, (new_bytes / 4) as usize)?
    } else {
        ctx.create_device_buffer(new_bytes).map_err(be)?
    };
    // Growing keeps the contents; shrinking is only done when they are dead (a request with no reusable prefix).
    if new_bytes > buf.size() {
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.copy_buf_region(buf, 0, &nb, 0, buf.size());
        rec.finish_and_wait().map_err(be)?;
    }
    *buf = nb;
    Ok(())
}

/// Whether prefill reads host-resident experts in place instead of copying each layer into VRAM staging buffers first.
/// On an APU / integrated GPU "VRAM" is the same system RAM, so the copy only moves bytes from RAM to RAM; there it is
/// on by default. `OCAK_QWEN4_NO_STAGE=1` forces it (a discrete card then reads them over PCIe, slower), `0` keeps the
/// copies. Output is bit-identical either way.
fn direct_host_experts(ctx: &VkContext, tel: Option<&ocak_sysfs::amdgpu::GpuTelemetry>) -> bool {
    match std::env::var("OCAK_QWEN4_NO_STAGE").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => ctx.is_integrated() || tel.is_some_and(|t| t.is_apu()),
    }
}

/// The bigger prefill chunk a long prompt may borrow expert-cache VRAM for: `OCAK_QWEN4_PB_LEND` (256-3072, `0` off),
/// default 3072; 0 (never) when it is not bigger than the normal chunk `pb`.
fn qwen4_pb_lend(pb: usize) -> usize {
    let n = match std::env::var("OCAK_QWEN4_PB_LEND").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => return 0,
        Some(n) => n.clamp(256, 3072),
        None => 3072,
    };
    if n > pb {
        n
    } else {
        0
    }
}

/// Free dedicated VRAM now: amdgpu's figure on an AMD card, the driver's memory budget on other discrete GPUs; `None`
/// on an APU / integrated GPU (no separate VRAM) or when neither is known.
fn dgpu_free(ctx: &VkContext) -> Option<u64> {
    match crate::gpu_mem::amd_telemetry(ctx) {
        Some(t) if t.is_apu() => None,
        Some(t) => Some(t.vram_total_bytes.saturating_sub(t.vram_used_bytes)),
        None if ctx.is_integrated() => None,
        None => ctx.vram_free(),
    }
}

/// Whether `bytes` more fit in VRAM with 256 MiB left free (true without a figure: there only a failed allocation
/// tells).
pub(crate) fn vram_fits(ctx: &VkContext, bytes: u64) -> bool {
    dgpu_free(ctx).is_none_or(|free| free.checked_sub(bytes).is_some_and(|r| r >= 256 << 20))
}

/// Missing or malformed values use the default grace. Zero explicitly disables idle shrink.
fn idle_grace_ms(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(30_000)
}

/// First capacity of a multi-slot sequence's caches (`OCAK_QWEN4_SLOT_CAP0`, default 2048 tokens).
fn slot_cap0() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_QWEN4_SLOT_CAP0")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2048)
            .max(256)
    })
}

fn regrow(ctx: &Arc<VkContext>, buf: &mut Buffer, new_bytes: u64, zero: bool) -> Result<(), EngineError> {
    regrow_in(ctx, buf, new_bytes, zero, false)
}

fn upload_hc(ctx: &Arc<VkContext>, g: &GgufFile, hc: &Hc) -> Result<GHc, EngineError> {
    let (down, inject) = match (&hc.down_inject, &hc.down) {
        (Some(d), _) => (upload_mat(ctx, g, d)?, true),
        (None, Some(d)) => (upload_mat(ctx, g, d)?, false),
        _ => unreachable!(),
    };
    Ok(GHc {
        norm: upload_f32(ctx, &hc.norm)?,
        down,
        up: upload_mat(ctx, g, &hc.up)?,
        inject,
    })
}

/// The MTP GGUF that belongs to `g`: `OCAK_MTP_FROM`, or `mtp-<file name>` next to it.
fn find_mtp_file(g: &GgufFile) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("OCAK_MTP_FROM") {
        return Some(p.into());
    }
    // A combined file carries its own MTP block.
    if crate::qwen4_exec::has_embedded_mtp(g) {
        return Some(g.path.clone());
    }
    // Next to the path as given, then next to the file a symlink points at.
    [Some(g.path.clone()), std::fs::canonicalize(&g.path).ok()]
        .into_iter()
        .flatten()
        .find_map(|path| {
            let name = path.file_name()?.to_str()?;
            let p = path.with_file_name(format!("mtp-{name}"));
            p.is_file().then_some(p)
        })
}

/// VRAM per cached token of the MTP head: its KV (2 KB) and indexer keys (128 floats).
/// MTP head KV + indexer bytes per token (~2.5 KB).
const MTP_KV_PER_TOK: u64 = 2048 + 128 * 4;
/// Initial MTP drafter KV/indexer token capacity (4k tokens = ~10 MiB; `mtp_pos` resets to 0 on every
/// request and only tracks <= 255 warmup rows + generated tokens, never the full prompt context).
const MTP_CAP0: usize = 4096;

/// Where a layer's routed experts live.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    /// All experts in VRAM.
    Resident,
    /// In host-visible memory, with a VRAM LRU cache of this many experts (0: none).
    Host(usize),
    /// Computed on the CPU from the mmap'd weights.
    Cpu,
}

fn materialized(exp: Option<&GExp>) -> Place {
    match exp {
        None => Place::Cpu,
        Some(e) if e.in_gtt => Place::Host(e.cache.as_ref().map_or(0, |c| c.slots as usize)),
        Some(_) => Place::Resident,
    }
}

fn transfer_sizes(e: &GExp, st: &[Buffer; 3], count: u64) -> Result<[u64; 3], EngineError> {
    crate::placement_cost::stage_triplet(
        [e.g_slice, e.u_slice, e.d_slice], count,
        [e.gate.buf.size(), e.up.buf.size(), e.down.buf.size()],
        [st[0].size(), st[1].size(), st[2].size()],
    ).ok_or_else(|| EngineError::Backend("invalid staging extent".into()))
}

/// Uploads one layer's routed experts for `pl` (`None` for the CPU): VRAM when resident, host-visible memory with an
/// optional VRAM cache otherwise.
fn build_exp(ctx: &Arc<VkContext>, g: &GgufFile, w: [&Mat; 3], pl: Place, n_exp_total: usize) -> Result<Option<GExp>, EngineError> {
    if pl == Place::Cpu {
        return Ok(None);
    }
    let gtt = pl != Place::Resident;
    let gate = upload_experts(ctx, g, w[0], gtt)?;
    let up = upload_experts(ctx, g, w[1], gtt)?;
    let down = upload_experts(ctx, g, w[2], gtt)?;
    let (g_slice, u_slice, d_slice) = (
        gate.m as u64 * gate.row_bytes,
        up.m as u64 * up.row_bytes,
        down.m as u64 * down.row_bytes,
    );
    let cache = match pl {
        Place::Host(slots) if slots > 0 => crate::expert_cache::ExpertCache::try_new(ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots).map_err(be)?,
        _ => None,
    };
    Ok(Some(GExp {
        g_slice,
        u_slice,
        d_slice,
        gate,
        up,
        down,
        in_gtt: gtt,
        cache,
    }))
}

/// State `grow` needs: the VRAM expert budget for a capacity, what the placement depends on, and the placement now.
struct GrowState {
    reserve: u64,
    budget: Box<dyn Fn(usize) -> u64 + Send + Sync>,
    /// Whether the budget for a capacity leaves room for the second staging set (prefill copy overlap).
    stage2_room: Box<dyn Fn(usize) -> bool + Send + Sync>,
    /// `stage2_room` for the capacity planned last.
    room2: bool,
    pi: PlanInputs,
    place: Vec<Place>,
}

/// What the expert placement depends on besides the VRAM budget.
struct PlanInputs {
    lbytes: Vec<u64>,
    /// Layers that live in host memory (the largest ones that fit the host-visible budget).
    host_set: Vec<bool>,
    max_expert_bytes: u64,
    experts: usize,
    gtt_budget: u64,
    cache_off: bool,
    min_slots: usize,
}

impl PlanInputs {
    fn new(lbytes: Vec<u64>, n_exp_total: usize, gtt_budget: u64) -> Self {
        let n_l = lbytes.len();
        // Host-resident layers: the largest ones that fit the host-visible budget (the smaller rest stays in VRAM).
        let mut by_size: Vec<usize> = (0..n_l).collect();
        by_size.sort_by_key(|&i| std::cmp::Reverse(lbytes[i]));
        let (mut host_set, mut h) = (vec![false; n_l], 0u64);
        for &i in &by_size {
            if h + lbytes[i] <= gtt_budget {
                h += lbytes[i];
                host_set[i] = true;
            }
        }
        let max_expert_bytes = (0..n_l)
            .filter(|&i| host_set[i])
            .map(|i| lbytes[i] / n_exp_total.max(1) as u64)
            .max()
            .unwrap_or(1);
        // Smallest per-layer cache worth having. Decode with the VRAM budget set just above each size (9 layers resident,
        // 31 cached, 12 GB RX 6700 XT, greedy, 120 tokens): no cache 34.5 tok/s, 8 slots 36.2, 13 slots 46.9, 18 slots
        // 49.2, 25 slots 46.9-53.9 (31 slots 53.9). The knee is near 12; it used to be 24, which dropped the cache entirely
        // for any `max_ctx` above about 20k. OCAK_QWEN4_MIN_SLOTS overrides it.
        let min_slots = std::env::var("OCAK_QWEN4_MIN_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(12);
        Self {
            lbytes,
            host_set,
            max_expert_bytes,
            experts: n_exp_total,
            gtt_budget,
            cache_off: std::env::var("OCAK_EXPERT_CACHE").is_ok_and(|v| v == "0"),
            min_slots,
        }
    }

    /// Where each layer's routed experts live for `vram_budget` bytes of VRAM, and the cache slots per host layer of
    /// the cached plan. Preferred plan: as many layers as host memory can hold keep their experts there with a VRAM
    /// LRU cache each (routing is skewed: a 32-slot cache hit 78% and a 96-slot one 95% on a 300-token story), the
    /// rest stay fully resident; the VRAM budget is split between the two. OCAK_EXPERT_CACHE=0 (or too little VRAM for
    /// a useful cache) gives the older plan: resident layers first, then uncached host layers, then CPU.
    fn plan(&self, vram_budget: u64) -> (Vec<Place>, Option<usize>) {
        let n_l = self.lbytes.len();
        let n_host = self.host_set.iter().filter(|&&x| x).count();
        let resident_bytes: u64 = (0..n_l).filter(|&i| !self.host_set[i]).map(|i| self.lbytes[i]).sum();
        let cached_plan = {
            let left = vram_budget.saturating_sub(resident_bytes);
            let slots = crate::placement_cost::uniform_slots(left, n_host, self.experts, self.max_expert_bytes);
            (!self.cache_off && vram_budget < self.lbytes.iter().sum::<u64>() && resident_bytes <= vram_budget && slots.min(128) >= self.min_slots)
                .then(|| slots.min(128))
        };
        let mut place = vec![Place::Cpu; n_l];
        match cached_plan {
            Some(slots) => {
                for il in 0..n_l {
                    place[il] = if self.host_set[il] { Place::Host(slots) } else { Place::Resident };
                }
            }
            None => {
                let (mut v, mut h) = (0u64, 0u64);
                for il in 0..n_l {
                    place[il] = if v + self.lbytes[il] <= vram_budget {
                        v += self.lbytes[il];
                        Place::Resident
                    } else if h + self.lbytes[il] <= self.gtt_budget {
                        h += self.lbytes[il];
                        Place::Host(0)
                    } else {
                        Place::Cpu
                    };
                }
            }
        }
        (place, cached_plan)
    }
}

/// `(VRAM, host-visible bytes)` the MTP head needs: dense weights, KV and indexer caches, a 48-expert cache and the
/// verify snapshots in VRAM; its routed experts in host memory.
fn mtp_memory(m: &GgufFile, max_ctx: usize) -> (u64, u64) {
    let (mut dense, mut exps, mut slice) = (0u64, 0u64, 0u64);
    // Only the MTP block: a combined file also holds the main layers.
    let pfx = format!("blk.{}.", m.arch_u64("block_count").unwrap_or(1).saturating_sub(1));
    for t in m.tensors.iter().filter(|t| t.name.starts_with(&pfx)) {
        if t.name.contains("_exps.") {
            exps += t.n_bytes;
            slice += t.n_bytes / t.ne[2].max(1);
        } else {
            dense += t.n_bytes;
        }
    }
    let kv = max_ctx as u64 * MTP_KV_PER_TOK;
    (dense + kv + 48 * slice + (128 << 20), exps)
}

impl Qwen4VkExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let ctx = VkContext::new().map_err(be)?;
        let cpu = Qwen4Exec::new(Arc::clone(&g), max_ctx)?;
        let (n, hc, n_head, n_kv, hd, _n_rot) = cpu.dims();
        let (kh, vh, sd, k_conv) = cpu.ssm_dims();
        let (idx_heads, idx_dim, idx_top_k, idx_kpool) = cpu.idx_params();
        let _ = (idx_heads, idx_top_k);
        // attn_sparse.comp is written for head_dim 256 and 8 query heads per KV head.
        if idx_dim > 0 && (hd != 256 || n_head != 8 * n_kv) {
            return Err(EngineError::Unsupported(format!(
                "qwen4exp sparse attention supports head_dim 256 with 8 query heads per KV head (got head_dim {hd}, {n_head} heads, {n_kv} KV heads)"
            )));
        }
        let (layers_w, output_w, head_w) = cpu.weights();
        let page_words = ocak_vk::kv_page_words(n_kv, hd);
        let mut layers = Vec::with_capacity(layers_w.len());
        let mut ple_layer = None;
        // Expert placement: VRAM first (OCAK_QWEN4_VRAM_EXPERTS_MB, default 6500), then host-visible GTT; layers
        // that fit in neither keep their routed experts on the CPU.
        let pb = crate::qwen4_vk_batch_for(ctx.vram_bytes());
        // Sequence buffers padded by a prefill chunk (`cap + pb`) are padded for the biggest chunk used, the lent one
        // included, so a lend never has to resize them.
        let pb_lend = if cfg!(feature = "polaris-fp32") { 0 } else { qwen4_pb_lend(pb) };
        let pb_pad = pb.max(pb_lend);
        let plan = crate::qwen4_exec::Qwen4Mem::for_vulkan(&g, pb);
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let direct_host = direct_host_experts(&ctx, tel.as_ref());
        let env_mb = |k: &str| -> Result<Option<u64>, EngineError> {
            std::env::var_os(k).map(|s| {
                s.to_str().and_then(|t| t.parse::<u64>().ok())
                    .and_then(|v| v.checked_mul(1 << 20))
                    .ok_or_else(|| EngineError::Unsupported(format!("invalid MiB setting {k}")))
            }).transpose()
        };
        // MTP head: a sibling `mtp-<model>.gguf` (or OCAK_MTP_FROM). Its experts take host-visible memory and its dense
        // weights, KV, expert cache and the verify snapshots VRAM, so both budgets shrink by that much.
        // On by default with one draft per step (OCAK_QWEN4_MTP=0 turns it off): every extra verified token needs its own
        // routed experts, so more drafts cost more than they win (see docs/DESIGN-qwen4exp.md).
        let mtp_file = if cfg!(feature = "polaris-fp32") || std::env::var_os("OCAK_DISABLE_MTP").is_some() || std::env::var("OCAK_QWEN4_MTP").is_ok_and(|v| v == "0") {
            None
        } else {
            find_mtp_file(&g)
                .and_then(|p| GgufFile::open(p).ok())
                .map(Arc::new)
                .filter(|m| cpu.load_mtp(m).is_some())
        };
        // Growth: the KV and indexer caches start at `cap` tokens (not `max_ctx`) and are reallocated when a request reaches
        // further (`grow`); see docs/DESIGN-kv-grow.md. OCAK_QWEN4_GROW=0 allocates `max_ctx` up front as before,
        // OCAK_QWEN4_CAP0 sets the first capacity (tests use a small one to force tier crossings).
        let grow_off = cfg!(feature = "polaris-fp32") || std::env::var("OCAK_QWEN4_GROW").is_ok_and(|v| v == "0") || tel.as_ref().is_some_and(|t| t.is_apu());
        let cap = if grow_off {
            max_ctx
        } else {
            std::env::var("OCAK_QWEN4_CAP0")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(16384)
                .clamp(256, max_ctx.max(256))
                .min(max_ctx)
        };
        let n_pages = pe_pages(cap) as usize;
        let mtp_cap0 = MTP_CAP0.min(max_ctx.max(256));
        let (mtp_base_vram, mtp_gtt) = mtp_file.as_ref().map_or((0, 0), |m| mtp_memory(m, 0));
        let mtp_kv_fixed = if mtp_file.is_some() { mtp_cap0 as u64 * MTP_KV_PER_TOK } else { 0 };
        let mtp_vram = mtp_base_vram + mtp_kv_fixed;
        // VRAM left for routed experts when the caches hold `cap` tokens: free VRAM at load minus the dense weights,
        // scratch, one staging layer, the KV/indexer caches for `cap`, the MTP head's fixed-window caches and a margin.
        let vk_vram = ctx.vram_bytes();
        let vk_free = dgpu_free(&ctx);
        let ceiling = env_mb("OCAK_QWEN4_VRAM_EXPERTS_MB")?;
        let reserve = env_mb("POLARIS_VRAM_RESERVE_MIB")?.unwrap_or(0);
        // Fixed-capacity Polaris also pays actual requirements on every reported
        // heap. The logical Admission below remains a separate, stricter test.
        let load_owner = Arc::clone(&ctx);
        let _load_window = if cfg!(feature = "polaris-fp32") && ctx.local_heap_budget().is_some() {
            let floor = reserve.checked_add(512 << 20)
                .ok_or_else(|| EngineError::Admission("reserve overflow".into()))?;
            Some(load_owner.allocation_window(floor, vk_free).map_err(be)?)
        } else { None };
        let mut admission = None;
        let budget_for: Box<dyn Fn(usize) -> u64 + Send + Sync> = match ceiling {
            _ if cfg!(feature = "polaris-fp32") => {
                let p = plan.as_ref().ok_or_else(|| EngineError::Unsupported("missing target memory plan".into()))?;
                if ctx.is_integrated() || tel.as_ref().is_some_and(|t| t.is_apu()) {
                    return Err(EngineError::Unsupported("Polaris VRAM plan requires dedicated memory".into()));
                }
                let heap = ctx.local_heap_budget();
                let physical_free = tel.as_ref().map(|t| t.vram_total_bytes.saturating_sub(t.vram_used_bytes));
                let mut a = crate::placement_cost::Admission {
                    uuid: ctx.physical_uuid(), heap: heap.map(|h| h.0), total: heap.map_or(vk_vram, |h| h.1),
                    budget: heap.map(|h| h.2), usage: heap.map(|h| h.3), physical_free,
                    margin: if heap.is_some() || physical_free.is_some() { 512 << 20 } else { 1024 << 20 },
                    reserve, weights: p.dense, scratch: p.scratch, staging: p.expert_layer,
                    kv: pe_pages(cap).checked_mul(p.page_bytes).ok_or_else(|| EngineError::Admission("KV overflow".into()))?,
                    other: crate::qwen4_exec::Qwen4Mem::vision_reserve(&g).checked_add(mtp_vram)
                        .ok_or_else(|| EngineError::Admission("fixed cost overflow".into()))?,
                    transient: 0, expert_limit: 0, planned_experts: 0, planned_host: 0,
                };
                let available = a.room().ok_or_else(|| EngineError::Admission(format!("insufficient heap: {a:?}")))?;
                a.expert_limit = available;
                admission = Some(a);
                Box::new(move |c| if c == cap { available } else { 0 })
            }
            Some(v) => Box::new(move |_| v),
            _ => match (&plan, &tel) {
                // On an APU, VRAM and GTT are the same physical RAM: skip a separate VRAM expert cache
                // so GTT isn't double-counted and place GPU-accessible experts via `gtt_budget` below.
                (_, Some(t)) if t.is_apu() => Box::new(|_| 0),
                (Some(p), Some(t)) => {
                    let free = t.vram_total_bytes.saturating_sub(t.vram_used_bytes);
                    let fixed = (512 << 20) + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + mtp_vram;
                    let page = p.page_bytes;
                    Box::new(move |c| free.saturating_sub(fixed).saturating_sub(pe_pages(c).saturating_mul(page)))
                }
                // Not an amdgpu device (NVIDIA / Intel, Windows): the driver's memory budget, else Vulkan's
                // DEVICE_LOCAL heap less a 768 MiB desktop reserve.
                (Some(p), None) if vk_vram > 0 => {
                    // With the driver's figure the same 512 MiB margin as on amdgpu. With the heap fallback 256 MiB:
                    // that keeps every expert resident through the 128K tier on a big card (the KV/indexer term below
                    // otherwise squeezes the budget under the expert total).
                    let (free, margin) = match vk_free {
                        Some(f) => (f, 512u64 << 20),
                        None => (vk_vram.saturating_sub(768 << 20), 256 << 20),
                    };
                    let fixed = margin + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + mtp_vram;
                    let page = p.page_bytes;
                    Box::new(move |c| free.saturating_sub(fixed).saturating_sub(pe_pages(c).saturating_mul(page)))
                }
                _ => Box::new(|_| 6500 << 20),
            },
        };
        // The second staging set (prefill copy overlap) comes out of the expert budget, needed only when some experts
        // end up in host memory.
        let stage2_bytes = match &plan {
            Some(p) if crate::qwen4_exec::qwen4_stage_overlap() && ctx.has_copy_queue() => p.expert_layer,
            _ => 0,
        };
        // Near max context the budget can be smaller than the set: then there is none and the experts keep what is left.
        let raw: Arc<dyn Fn(usize) -> u64 + Send + Sync> = Arc::new(move |c| {
            let b = budget_for(c);
            let net = if cfg!(feature = "polaris-fp32") { b } else { b.saturating_sub(reserve) };
            net.min(ceiling.unwrap_or(u64::MAX))
        });
        type Room = Box<dyn Fn(usize) -> bool + Send + Sync>;
        let (budget_for, stage2_room): (Box<dyn Fn(usize) -> u64 + Send + Sync>, Room) = match (&plan, stage2_bytes) {
            (Some(p), s2) if s2 > 0 => {
                let all = p.experts;
                let (r1, r2) = (Arc::clone(&raw), raw);
                (
                    Box::new(move |c| {
                        let b = r1(c);
                        if b >= all || b < s2 {
                            b
                        } else {
                            b - s2
                        }
                    }),
                    Box::new(move |c| {
                        let b = r2(c);
                        b < all && b >= s2
                    }),
                )
            }
            _ => (Box::new(move |c| raw(c)), Box::new(|_| false)),
        };
        let room2 = stage2_room(cap);
        let vram_budget = budget_for(cap);
        let gtt_ceiling = env_mb("OCAK_QWEN4_GTT_EXPERTS_MB")?;
        let automatic_gtt = match (&plan, &tel) {
            (Some(p), Some(t)) if t.is_apu() => {
                let raw_extra = if crate::qwen4_exec::qwen4_raw_in_gtt() {
                    p.raw_page_bytes
                } else {
                    0
                };
                let ctx = pe_pages(cap).saturating_mul(p.page_bytes.saturating_add(raw_extra));
                t.effective_free_bytes().saturating_sub(
                    ((512 << 20) + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + mtp_vram + mtp_gtt).saturating_add(ctx),
                )
            }
            (Some(p), Some(t)) if t.gtt_total_bytes > 0 => {
                let raw_gtt = if crate::qwen4_exec::qwen4_raw_in_gtt() {
                    pe_pages(cap).saturating_mul(p.raw_page_bytes)
                } else {
                    0
                };
                t.gtt_total_bytes
                    .saturating_sub(t.gtt_used_bytes)
                    .saturating_sub(((512 << 20) + mtp_gtt).saturating_add(raw_gtt))
            }
            (_, Some(t)) if t.gtt_total_bytes > 0 => t
                .gtt_total_bytes
                .saturating_sub(t.gtt_used_bytes)
                .saturating_sub((512 << 20) + mtp_gtt),
            _ => crate::gpu_mem::clamp_to_host(14500 << 20),
        };
        let gtt_budget = if cfg!(feature = "polaris-fp32") {
            automatic_gtt.min(gtt_ceiling.unwrap_or(u64::MAX))
        } else {
            gtt_ceiling.unwrap_or(automatic_gtt)
        };
        let (n_exp_total, fanout) = cpu.n_expert_used();
        if n_exp_total > 256 || fanout == 0 || fanout > n_exp_total {
            return Err(EngineError::Unsupported("unsupported GPU router geometry".into()));
        }
        let n_l = layers_w.len();
        let mut sizes = Vec::with_capacity(n_l);
        let mut total = 0u64;
        for l in layers_w.iter() {
            let f = &l.ffn;
            let mut parts = [0; 3];
            for (dst, m) in parts.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                let layout = m.info.checked_layout().ok_or_else(|| EngineError::Admission("expert layout".into()))?;
                if layout.dims[2] != n_exp_total as u64 || layout.dims[3] != 1 {
                    return Err(EngineError::Admission("expert cardinality".into()));
                }
                *dst = layout.bytes;
            }
            let gate = f.gate_exps.info.ne;
            let down = f.down_exps.info.ne;
            if gate != f.up_exps.info.ne || gate[0] != down[1] || gate[1] != down[0] {
                return Err(EngineError::Admission("expert matrix shapes".into()));
            }
            if parts.iter().any(|&v| v == 0 || v % n_exp_total as u64 != 0) {
                return Err(EngineError::Admission("invalid expert extent".into()));
            }
            let bytes = parts.into_iter().try_fold(0u64, u64::checked_add)
                .ok_or_else(|| EngineError::Admission("expert layer overflow".into()))?;
            total = total.checked_add(bytes).ok_or_else(|| EngineError::Admission("expert model overflow".into()))?;
            sizes.push(bytes);
        }
        let mut pi = PlanInputs::new(sizes, n_exp_total, gtt_budget);
        pi.min_slots = pi.min_slots.max(fanout);
        if cfg!(feature = "polaris-fp32") {
            eprintln!("PE-A02 cap={cap} pages={n_pages} vram_experts={vram_budget} gtt_experts={gtt_budget} reserve={reserve} min_slots={}", pi.min_slots);
        }
        let n_host = pi.host_set.iter().filter(|&&x| x).count();
        let (mut place, cached_plan) = pi.plan(vram_budget);
        if let Some(a) = admission.as_mut() {
            let fail = || EngineError::Admission("expert placement exceeds device or host budget".into());
            a.expert_limit = vram_budget;
            if room2 { a.transient = stage2_bytes; }
            for (p, &bytes) in place.iter().zip(&pi.lbytes) {
                let held = match *p {
                    Place::Resident => bytes,
                    Place::Host(slots) => {
                        a.planned_host = a.planned_host.checked_add(bytes).ok_or_else(fail)?;
                        crate::placement_cost::cache_bytes(n_exp_total, slots, bytes / n_exp_total as u64).ok_or_else(fail)?
                    }
                    Place::Cpu => 0,
                };
                a.planned_experts = a.planned_experts.checked_add(held).ok_or_else(fail)?;
            }
            if a.planned_experts > vram_budget || a.planned_host > gtt_budget || a.room().is_none_or(|b| b < a.planned_experts) {
                return Err(fail());
            }
        }
        eprintln!(
            "ocak: qwen4exp expert budgets: VRAM {} MiB, host-visible {} MiB; {n_host} of {n_l} layers fit host memory",
            vram_budget >> 20,
            gtt_budget >> 20
        );
        if cap < max_ctx {
            eprintln!("ocak: qwen4exp KV capacity {cap} of {max_ctx} tokens (grows on demand)");
        }
        let (mut vram_used, mut gtt_used) = (0u64, 0u64);
        let (mut n_vram, mut n_gtt, mut n_cpu, mut n_cached) = (0usize, 0usize, 0usize, 0usize);
        // Staging must fit the largest host-resident layer (mixed-quant GGUFs differ per layer).
        let mut stage_max = [0u64; 3];
        for (il, l) in layers_w.iter().enumerate() {
            if l.ple.is_some() {
                ple_layer = Some(il);
            }
            let mixer = match &l.mixer {
                Mixer::Linear {
                    qkvz,
                    conv1d,
                    dt_bias,
                    a,
                    beta_alpha,
                    norm,
                    out,
                } => {
                    let conv_ch = 2 * kh * sd + vh * sd;
                    GMixer::Linear {
                        qkvz: upload_mat(&ctx, &g, qkvz)?,
                        ba: upload_mat(&ctx, &g, beta_alpha)?,
                        out: upload_mat(&ctx, &g, out)?,
                        conv_w: upload_f32(&ctx, conv1d)?,
                        dt_bias: upload_f32(&ctx, dt_bias)?,
                        a: upload_f32(&ctx, a)?,
                        norm: upload_f32(&ctx, norm)?,
                        conv_state: zeros(&ctx, conv_ch * (k_conv - 1))?,
                        ssm_state: zeros(&ctx, vh * sd * sd)?,
                    }
                }
                Mixer::Full {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    o,
                    idx,
                } => GMixer::Full {
                    q: upload_mat(&ctx, &g, q)?,
                    k: upload_mat(&ctx, &g, k)?,
                    v: upload_mat(&ctx, &g, v)?,
                    o: upload_mat(&ctx, &g, o)?,
                    q_norm: upload_f32(&ctx, q_norm)?,
                    k_norm: upload_f32(&ctx, k_norm)?,
                    kv: ctx.create_device_buffer(((n_pages * page_words) as u64 * 4).max(16)).map_err(be)?,
                    idx: match idx {
                        Some(w) => Some(GIdx {
                            q_proj: upload_mat(&ctx, &g, &w.q_proj)?,
                            k_proj: upload_mat(&ctx, &g, &w.k_proj)?,
                            q_norm: upload_f32(&ctx, &w.q_norm)?,
                            k_norm: upload_f32(&ctx, &w.k_norm)?,
                            raw: zeros_idx_raw(&ctx, (cap + pb_pad) * idx_dim)?,
                            pooled: zeros(&ctx, (cap / idx_kpool.max(1) + 8) * idx_dim)?,
                        }),
                        None => None,
                    },
                },
            };
            let f = &l.ffn;
            let sg = {
                let buf = upload_f32(&ctx, &f.gate_sh_inp)?;
                GMat {
                    buf,
                    ty: WType::F32,
                    k: f.gate_sh_inp.len() as u32,
                    m: 1,
                    row_bytes: f.gate_sh_inp.len() as u64 * 4,
                }
            };
            let bytes = f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes;
            let exp = build_exp(&ctx, &g, [&f.gate_exps, &f.up_exps, &f.down_exps], place[il], n_exp_total)?;
            place[il] = materialized(exp.as_ref());
            match &exp {
                None => n_cpu += 1,
                Some(e) if e.in_gtt => {
                    gtt_used += bytes;
                    n_gtt += 1;
                    n_cached += usize::from(e.cache.is_some());
                    for (m, t) in stage_max.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                        *m = (*m).max(t.info.n_bytes);
                    }
                }
                Some(_) => {
                    vram_used += bytes;
                    n_vram += 1;
                }
            }
            let ple = match &l.ple {
                Some(p) => Some(GPle {
                    key: upload_mat(&ctx, &g, &p.key)?,
                    value: upload_mat(&ctx, &g, &p.value)?,
                    norm_key: upload_f32(&ctx, &p.norm_key)?,
                    norm_query: upload_f32(&ctx, &p.norm_query)?,
                    norm_conv: upload_f32(&ctx, &p.norm_conv)?,
                    conv: upload_f32(&ctx, &p.conv)?,
                }),
                None => None,
            };
            layers.push(GLayer {
                ple,
                exp,
                hc_attn: upload_hc(&ctx, &g, &l.hc_attn)?,
                hc_ffn: upload_hc(&ctx, &g, &l.hc_ffn)?,
                mixer,
                router: upload_mat(&ctx, &g, &f.router)?,
                gate_sh: upload_mat(&ctx, &g, &f.gate_sh)?,
                up_sh: upload_mat(&ctx, &g, &f.up_sh)?,
                down_sh: upload_mat(&ctx, &g, &f.down_sh)?,
                sg,
            });
        }
        eprintln!(
            "ocak: qwen4exp experts: {n_vram} layers in VRAM ({} MiB), {n_gtt} in host memory ({} MiB, {n_cached} with a VRAM cache of {} experts), {n_cpu} on the CPU",
            vram_used >> 20,
            gtt_used >> 20,
            cached_plan.unwrap_or(0)
        );
        let head = upload_hc(&ctx, &g, head_w)?;
        let output = upload_mat(&ctx, &g, output_w)?;
        let n_vocab = output.m as usize;
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((n_pages * 4).max(16) as u64).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        let q_dim = n_head * hd;
        let conv_ch = 2 * kh * sd + vh * sd;
        let (n_exp, n_used) = cpu.n_expert_used();
        let p = pb;
        let (ple_kern, ple_dil, ple_dim) = cpu.ple_params().unwrap_or((1, 1, 0));
        let ple_hist_rows = (ple_kern - 1) * ple_dil;
        // Scratch widths follow the model instead of the 35B-A3B constants.
        let hc_out = layers.iter().flat_map(|l| [l.hc_attn.down.m, l.hc_ffn.down.m]).max().unwrap_or(0) as usize;
        let n_ff_sh = layers.iter().map(|l| l.gate_sh.m as usize).max().unwrap_or(0);
        let n_ff_exp = layers_w.iter().map(|l| l.ffn.gate_exps.info.ne[1] as usize).max().unwrap_or(0);
        let bd = BufDims {
            n,
            hc,
            q_dim,
            conv_ch,
            vh_sd: vh * sd,
            vh,
            kv_dim: n_kv * hd,
            n_exp,
            n_used,
            ple_dim,
            ple_hist_rows,
            hc_out,
            n_ff_sh,
            n_ff_exp,
            idx_dim,
            idx_heads,
            idx_top_k,
            idx_kpool,
            n_vocab,
        };
        let b = make_bufs(&ctx, &bd, p, cap, pb_pad, pt_buf)?;
        let stage = if n_gtt > 0 && !direct_host {
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            Some([mk(stage_max[0])?, mk(stage_max[1])?, mk(stage_max[2])?])
        } else {
            None
        };
        let stage2 = if room2 && n_gtt > 0 && n_cpu == 0 && !direct_host {
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            Some([mk(stage_max[0])?, mk(stage_max[1])?, mk(stage_max[2])?])
        } else {
            None
        };
        let trace = match std::env::var("OCAK_QWEN4_TRACE") {
            // The trace buffer holds 8 expert ids for each of up to 64 layers (the MTP block included).
            Ok(_) if n_used != 8 || layers.len() + 1 > 64 => {
                eprintln!("ocak: OCAK_QWEN4_TRACE needs 8 experts per token and at most 63 layers; ignored");
                None
            }
            Ok(path) => Some((
                zeros(&ctx, 64 * 8)?,
                std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| EngineError::Backend(e.to_string()))?),
            )),
            Err(_) => None,
        };
        let mut ex = Self {
            capture: None,
            admission,
            route_status: zeros(&ctx, 2)?,
            invalid: false,
            cpu,
            ctx,
            layers,
            head,
            output,
            b,
            stage,
            stage2,
            direct_host,
            max_ctx,
            cap,
            pb,
            pb_base: pb,
            pb_lend,
            pb_pad,
            lent: 0,
            bd,
            cap_base: cap,
            shrink_on: !grow_off && !std::env::var("OCAK_QWEN4_SHRINK").is_ok_and(|v| v == "0"),
            gguf: Arc::clone(&g),
            gs: GrowState {
                reserve,
                budget: budget_for,
                stage2_room,
                room2,
                pi,
                place: place.clone(),
            },
            delta: 0,
            prof: std::env::var_os("OCAK_QWEN4_PROF").map(|_| ([0.0; 8], 0)),
            trace,
            chunk_mrope: false,
            chunk_rope0: 0,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n],
            ple_layer,
            mtp: None,
            ver: None,
            ver_cap: 3,
            vbt: 0,
            vlogits_out: false,
            vout: (Vec::new(), Vec::new(), Vec::new()),
            want_h: false,
            h_last: Vec::new(),
            collect_from: None,
            collected: Vec::new(),
            pending_mtp_warm: Vec::new(),
            ple_conv: (ple_kern as u32, ple_dil as u32),
            n_vocab,
            slots: Vec::new(),
            parked: Vec::new(),
            seq_gtt: false,
            rows: Vec::new(),
            row_scratch: Vec::new(),
            row_logits_buf: None,
            row_logits: Vec::new(),
            scratch_cap: cap,
        };
        if let Some(m) = &mtp_file {
            match ex.attach_mtp(m) {
                Ok(()) => eprintln!("ocak: qwen4exp MTP head attached ({})", m.path.display()),
                Err(e) => eprintln!("ocak: qwen4exp MTP head not usable: {e}"),
            }
        }
        Ok(ex)
    }

    /// The capacity tier that holds `need` tokens: the first capacity doubled until it fits, at most `max_ctx`.
    fn tier_for(&self, need: usize) -> usize {
        let mut c = self.tier_base().max(256);
        while c < need {
            c = c.saturating_mul(2);
        }
        c.min(self.max_ctx)
    }

    /// First capacity of the working set's tiers: while slots hold sequences, sets grow from the small slot base
    /// (each sequence pays only for its own length) instead of the solo `cap_base`.
    fn tier_base(&self) -> usize {
        if self.slot_mode() {
            slot_cap0().min(self.cap_base)
        } else {
            self.cap_base
        }
    }

    /// True while any multi-slot sequence state is allocated.
    fn slot_mode(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    fn reserve_tier(&mut self, want: usize, fresh: bool) -> Result<(), EngineError> {
        if want > self.cap {
            self.grow(want)
        } else if fresh && self.shrink_on && want < self.cap && !self.slot_mode() {
            self.shrink(want)
        } else {
            Ok(())
        }
    }

    fn ensure_cap(&mut self, need: usize) -> Result<(), EngineError> {
        if need <= self.cap || self.cap >= self.max_ctx {
            return Ok(());
        }
        self.grow(self.tier_for(need))
    }

    /// Gives VRAM back after a long request: moves to the smaller capacity `new_cap` and the expert placement a fresh load
    /// with that context would choose. Only for a request that reuses nothing in the caches (their contents are dropped).
    fn shrink(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let t0 = std::time::Instant::now();
        let old_cap = self.cap;
        let ctx = Arc::clone(&self.ctx);
        ctx.check_health().map_err(be)?;
        let Some((_, total, limit, used)) = ctx.local_heap_budget() else { return Ok(()) };
        let free = dgpu_free(&ctx).unwrap_or(u64::MAX).min(total.min(limit).saturating_sub(used));
        if !self.resize_charge(new_cap, self.seq_gtt, 0)
            .is_some_and(|n| Transition::default().fits(free, self.gs.reserve.saturating_add(96 << 20), n)) {
            return Ok(()); // optional shrink cannot pay its transient
        }
        let window = ctx.allocation_window(self.gs.reserve.saturating_add(96 << 20), Some(free)).map_err(be)?;
        if let Err(e) = self.resize_buffers(new_cap, 0) {
            self.invalid = true;
            return Err(e.partial());
        }
        drop(window);
        self.cap = new_cap;
        // Other programs may have taken VRAM since load: never plan past what is free now. The driver releases freed
        // buffers lazily, so wait (up to 3 s) for the telemetry to show the memory just given back.
        let plan_budget = self.plan_budget(new_cap);
        self.gs.room2 = (self.gs.stage2_room)(new_cap);
        let mut budget = plan_budget;
        let held = self.held_payload();
        for _ in 0..30 {
            let Some(free) = dgpu_free(&self.ctx) else {
                break;
            };
            let live = held.saturating_add(free).saturating_sub(512 << 20);
            budget = plan_budget.min(live);
            if live >= plan_budget {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        self.restore_if_safe(budget)?;
        self.log_capacity(old_cap, t0);
        Ok(())
    }

    /// VRAM the expert placement may use at capacity `cap`: the load-time plan's budget less what is lent to a bigger
    /// prefill chunk right now.
    fn plan_budget(&self, cap: usize) -> u64 {
        (self.gs.budget)(cap).saturating_sub(self.lent)
    }

    /// Activation scratch of prefill chunks of `p` tokens, as the load-time plan counts it.
    fn scratch_bytes(&self, p: usize) -> u64 {
        crate::qwen4_exec::Qwen4Mem::for_vulkan(&self.gguf, p).map_or(0, |m| m.scratch)
    }

    /// A prompt of `n` tokens that needs fewer chunks at `pb_lend` borrows the bigger chunk's scratch from the expert
    /// caches: they shrink (every layer keeps its kind, so no weights move) and the chunk-sized buffers are rebuilt;
    /// `unlend` reverses both at the first short call after the prompt. Long prompts then stream the host-resident experts over PCIe fewer
    /// times, without the bigger scratch costing decode its cache all the time. Returns whether it lent.
    fn lend_for(&mut self, n: usize) -> Result<bool, EngineError> {
        let big = self.pb_lend;
        // Lending and giving back take ~0.4 s together on a 12 GB card; a chunk saved is ~0.3 s. Once lent, the bigger
        // chunk stays until a call of at most one normal chunk (decode, verify, slot steps: `run_inputs`), so the
        // segments one long prompt arrives in (snapshot points) share one lend.
        if self.lent > 0 {
            return Ok(true);
        }
        if big <= self.pb || n.div_ceil(self.pb) < n.div_ceil(big) + 2 || self.slot_mode() {
            return Ok(false);
        }
        if self.gs.place.iter().all(|p| *p == Place::Resident) {
            return Ok(false); // nothing streams over PCIe: a bigger chunk gains little
        }
        let extra = self.scratch_bytes(big).saturating_sub(self.scratch_bytes(self.pb));
        if extra == 0 { return Ok(false); }
        let budget = self.plan_budget(self.cap).saturating_sub(extra);
        let (target, slots) = self.gs.pi.plan(budget);
        let only_caches = slots.is_some()
            && target.iter().zip(&self.gs.place).all(|(t, c)| match (t, c) {
                (Place::Host(a), Place::Host(b)) => a <= b,
                (a, b) => a == b,
            });
        if !only_caches {
            return Ok(false);
        }
        let ctx = Arc::clone(&self.ctx);
        ctx.check_health().map_err(be)?;
        let Some((_, total, limit, used)) = ctx.local_heap_budget() else { return Ok(false) };
        let free = dgpu_free(&ctx).unwrap_or(u64::MAX).min(total.min(limit).saturating_sub(used));
        let Some(cost) = self.transition(budget, self.gs.room2) else { return Ok(false) };
        // Include both the temporary minimal set and the replacement set.
        let small = self.scratch_bytes(1);
        let full = self.scratch_bytes(big);
        if small == 0 || full == 0 || !small.checked_add(full).is_some_and(|b| cost.fits(free, self.gs.reserve.saturating_add(512 << 20), b)) {
            return Ok(false);
        }
        let _window = ctx.allocation_window(self.gs.reserve.saturating_add(512 << 20), Some(free)).map_err(be)?;
        let t0 = std::time::Instant::now();
        self.lent = extra;
        if let Err(e) = self.replan(budget).and_then(|()| self.rebuild_chunk_bufs(big)) {
            self.invalid = true;
            return Err(e.partial());
        }
        if std::env::var_os("OCAK_QWEN4_PROF").is_some() {
            eprintln!(
                "ocak: qwen4exp prefill chunk {} -> {big} tokens for {n} tokens ({} MiB from the expert caches, {:.0} ms)",
                self.pb_base,
                extra >> 20,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(true)
    }

    /// Gives the lent VRAM back: the normal chunk scratch, then the expert caches as planned for the capacity. A no-op
    /// when nothing is lent.
    fn unlend(&mut self) -> Result<(), EngineError> {
        if self.lent == 0 && self.pb == self.pb_base {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let free0 = dgpu_free(&self.ctx);
        let freed = self.scratch_bytes(self.pb).saturating_sub(self.scratch_bytes(self.pb_base));
        let ctx = Arc::clone(&self.ctx);
        let window = ctx.allocation_window(self.gs.reserve.saturating_add(96 << 20), dgpu_free(&ctx)).map_err(be)?;
        if let Err(e) = self.rebuild_chunk_bufs(self.pb_base) {
            self.invalid = true;
            return Err(e.partial());
        }
        drop(window);
        self.lent = 0;
        // The driver may release freed buffers lazily, and on amdgpu caches allocated before the scratch's memory shows
        // as free would push other buffers out of VRAM rather than fail. Wait (up to 1 s) until the free figure has grown
        // by most of what was freed; on RADV it already has (0 polls measured).
        let mut waited = 0;
        if let Some(f0) = free0 {
            while waited < 40 && dgpu_free(&self.ctx).is_some_and(|f| f < f0.saturating_add(freed.saturating_mul(3) / 4)) {
                std::thread::sleep(std::time::Duration::from_millis(25));
                waited += 1;
            }
        }
        let t_wait = t0.elapsed().as_secs_f64() * 1e3;
        // Never past what is free now (other programs may have taken VRAM meanwhile).
        let plan_budget = self.plan_budget(self.cap);
        let held = self.held_payload();
        let budget = dgpu_free(&self.ctx).map_or(plan_budget, |free| plan_budget.min(held.saturating_add(free).saturating_sub(512 << 20)));
        self.restore_if_safe(budget)?;
        if std::env::var_os("OCAK_QWEN4_PROF").is_some() {
            eprintln!(
                "ocak: qwen4exp expert caches restored in {:.0} ms (scratch + wait {t_wait:.0} ms, {waited} polls; budget {} of {} MiB)",
                t0.elapsed().as_secs_f64() * 1e3,
                budget >> 20,
                plan_budget >> 20
            );
        }
        Ok(())
    }

    // Restoration is optional. Old placement is still usable until replan starts.
    fn restore_if_safe(&mut self, budget: u64) -> Result<(), EngineError> {
        let ctx = Arc::clone(&self.ctx);
        ctx.check_health().map_err(be)?;
        let Some((_, total, limit, used)) = ctx.local_heap_budget() else { return Ok(()) };
        let free = dgpu_free(&ctx).unwrap_or(u64::MAX).min(total.min(limit).saturating_sub(used));
        let Some(cost) = self.transition(budget, self.gs.room2) else { return Ok(()) };
        if !cost.fits(free, self.gs.reserve.saturating_add(512 << 20), 0) { return Ok(()); }
        let _window = ctx.allocation_window(self.gs.reserve.saturating_add(512 << 20), Some(free)).map_err(be)?;
        if let Err(e) = self.replan(budget) {
            self.invalid = true;
            return Err(e.partial());
        }
        Ok(())
    }

    /// Rebuilds the chunk-sized scratch for chunks of `p` tokens, keeping the sequence buffers in it. The old scratch is
    /// freed before the new one is made, so the two never coexist; a partial replacement retires the executor.
    fn rebuild_chunk_bufs(&mut self, p: usize) -> Result<(), EngineError> {
        if p == self.pb {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        let tiny = make_bufs(&ctx, &self.bd, 1, 0, 0, zeros(&ctx, 4)?)?;
        let keep = {
            let old = std::mem::replace(&mut self.b, tiny);
            let Bufs {
                ple_hist,
                ple_tmp,
                pos3_all,
                idx_score,
                logits,
                pt,
                factors,
                ..
            } = old;
            (ple_hist, ple_tmp, pos3_all, idx_score, logits, pt, factors)
        };
        let mut nb = make_bufs(&ctx, &self.bd, p, 0, 0, zeros(&ctx, 4)?)?;
        (nb.ple_hist, nb.ple_tmp, nb.pos3_all, nb.idx_score, nb.logits, nb.pt, nb.factors) = keep;
        self.b = nb;
        self.pb = p;
        Ok(())
    }

    // Upper limit for the *logical* expert plan only. Never count absent
    // caches, the table, padding, a host copy, or an unrelated heap as room.
    fn held_payload(&self) -> u64 {
        let Some((heap, ..)) = self.ctx.local_heap_budget() else { return 0 };
        let mut held = 0u64;
        for exp in self.layers.iter().filter_map(|l| l.exp.as_ref()) {
            let resident = [&exp.gate.buf, &exp.up.buf, &exp.down.buf];
            let payload = resident.into_iter().filter(|_| !exp.in_gtt)
                .chain(exp.cache.iter().flat_map(|c| c.bufs.iter()));
            for b in payload {
                if b.allocation_on(&self.ctx).is_some_and(|(h, n)| h == heap && n >= b.size()) {
                    let Some(sum) = held.checked_add(b.size()) else { return 0 };
                    held = sum;
                }
            }
        }
        held
    }

    // Estimate new logical allocations in execution order. No speculative
    // release, including a KV buffer about to be replaced or an old bank.
    fn resize_charge(&self, cap: usize, gtt: bool, parked: usize) -> Option<u64> {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, dim, _, pool) = self.cpu.idx_params();
        let pool = pool.max(1);
        let padded = cap.checked_add(self.pb_pad)?;
        let pages = pe_pages(cap);
        let kv_size = pages.checked_mul(ocak_vk::kv_page_words(n_kv, hd) as u64)?.checked_mul(4)?;
        let raw = padded.checked_mul(dim)?.checked_mul(4)? as u64;
        let pooled = (cap / pool).checked_add(8)?.checked_mul(dim)?.checked_mul(4)? as u64;
        let mut charge = 0u64;
        let mut replace = |b: &Buffer, size: u64, host: bool| -> Option<()> {
            if b.size() != size && !host { charge = charge.checked_add(size.max(16))?; }
            Some(())
        };
        for l in &self.layers {
            if let GMixer::Full { kv, idx, .. } = &l.mixer {
                replace(kv, kv_size, gtt)?;
                if let Some(ix) = idx {
                    replace(&ix.raw, raw, gtt || crate::qwen4_exec::qwen4_raw_in_gtt())?;
                    replace(&ix.pooled, pooled, gtt)?;
                }
            }
        }
        replace(&self.b.pos3_all, padded.checked_mul(12)? as u64, gtt)?;
        let scratch = self.slots.iter().flatten().map(|s| s.cap).fold(cap.max(parked), usize::max);
        if scratch != self.scratch_cap {
            let score = (ocak_vk::idx_score_slice() as usize).min(self.pb)
                .checked_mul((scratch / pool).checked_add(8)?)?.checked_mul(4)?;
            charge = charge.checked_add((score as u64).max(16))?
                .checked_add(pe_pages(scratch).checked_mul(4)?.max(16))?;
        }
        Some(charge)
    }

    fn transition(&self, budget: u64, room2: bool) -> Option<Transition> {
        let target = self.gs.pi.plan(budget).0;
        let mut cost = self.gs.pi.exchange(&self.gs.place, &target)?;
        let (lw, _, _) = self.cpu.weights();
        let mut need = [0; 3];
        for (l, p) in lw.iter().zip(&target) {
            if !self.direct_host && matches!(p, Place::Host(_)) {
                let f = &l.ffn;
                for (n,m) in need.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                    *n = (*n).max(m.info.n_bytes);
                }
            }
        }
        let sizes = |bank: &Option<[Buffer; 3]>| bank.as_ref().map(|b| [b[0].size(), b[1].size(), b[2].size()]);
        cost.banks(need, sizes(&self.stage), sizes(&self.stage2), room2 && !target.contains(&Place::Cpu))?;
        Some(cost)
    }

    fn grow(&mut self, cap: usize) -> Result<(), EngineError> {
        self.grow_with_parked(cap, None)
    }

    fn grow_with_parked(&mut self, cap: usize, parked: Option<usize>) -> Result<(), EngineError> {
        let t0 = std::time::Instant::now();
        let old = self.cap;
        let ctx = Arc::clone(&self.ctx);
        ctx.check_health().map_err(be)?;
        let slots = parked.is_some() || self.slot_mode();
        let budget = self.plan_budget(cap);
        let room2 = (self.gs.stage2_room)(cap);
        let floor = self.gs.reserve.saturating_add(if slots { 256 << 20 } else { 96 << 20 });
        let fail = || EngineError::Admission(format!("cannot bound {cap}-token memory transition"));
        let physical = crate::gpu_mem::amd_telemetry(&ctx)
            .map(|t| t.vram_total_bytes.saturating_sub(t.vram_used_bytes));
        let (_, total, limit, used) = ctx.local_heap_budget().ok_or_else(fail)?;
        let free = total.min(limit).saturating_sub(used).min(physical.unwrap_or(u64::MAX));
        let cost = if slots { Transition::default() } else { self.transition(budget, room2).ok_or_else(fail)? };
        let other = parked.unwrap_or(0);
        let mut gtt = self.seq_gtt;
        let mut resize = self.resize_charge(cap, gtt, other).ok_or_else(fail)?;
        if slots && !gtt && !cost.fits(free, floor, resize) {
            gtt = true;
            resize = self.resize_charge(cap, true, other).ok_or_else(fail)?;
        }
        if !cost.fits(free, floor, resize) {
            return Err(EngineError::Admission(format!("growth {old}->{cap}: free={free} floor={floor} new_seq={resize} {cost:?}")));
        }
        let _window = ctx.allocation_window(floor, physical).map_err(|e| {
            ctx.check_health().err().map(be).unwrap_or_else(|| EngineError::Admission(e.to_string()))
        })?;
        // Past this boundary admission is never a clean error. No generic
        // retry over a partly replaced sequence or a failed copy.
        self.seq_gtt = gtt;
        let result = (|| {
            if !slots {
                self.gs.room2 = room2;
                self.replan(budget)?;
            }
            self.resize_buffers(cap, other)?;
            ctx.check_health().map_err(be)
        })();
        if let Err(e) = result {
            self.invalid = true;
            return Err(e.partial());
        }
        self.cap = cap;
        self.log_capacity(old, t0);
        Ok(())
    }


    fn resize_buffers(&mut self, new_cap: usize, parked: usize) -> Result<(), EngineError> {
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let new_pages = pe_pages(new_cap);
        let raw_bytes = ((new_cap + self.pb_pad) * idx_dim * 4) as u64;
        let pooled_bytes = ((new_cap / kpool + 8) * idx_dim * 4) as u64;
        let gtt = self.seq_gtt;
        let regrow_mixer = |m: &mut GMixer| -> Result<(), EngineError> {
            if let GMixer::Full { kv, idx, .. } = m {
                regrow_in(&ctx, kv, new_pages * page_bytes, false, gtt)?;
                if let Some(ix) = idx {
                    regrow_in(&ctx, &mut ix.raw, raw_bytes, true, gtt || crate::qwen4_exec::qwen4_raw_in_gtt())?;
                    regrow_in(&ctx, &mut ix.pooled, pooled_bytes, true, gtt)?;
                }
            }
            Ok(())
        };
        for l in &mut self.layers {
            regrow_mixer(&mut l.mixer)?;
        }
        regrow_in(&ctx, &mut self.b.pos3_all, ((new_cap + self.pb_pad) * 12) as u64, true, gtt)?;
        let scratch = self.slots.iter().flatten().map(|s| s.cap).fold(new_cap.max(parked), usize::max);
        self.fit_scratch(scratch)
    }

    /// Exchanges the working sequence's state with `s` (buffer handles only).
    fn swap_seq(&mut self, s: &mut SeqSet) {
        use std::mem::swap;
        let (mut fi, mut li) = (0, 0);
        for l in &mut self.layers {
            match &mut l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let f = &mut s.full[fi];
                    fi += 1;
                    swap(kv, &mut f.0);
                    if let (Some(ix), Some((raw, pooled))) = (idx.as_mut(), f.1.as_mut()) {
                        swap(&mut ix.raw, raw);
                        swap(&mut ix.pooled, pooled);
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let x = &mut s.lin[li];
                    li += 1;
                    swap(conv_state, &mut x.0);
                    swap(ssm_state, &mut x.1);
                }
            }
        }
        swap(&mut self.b.pos3_all, &mut s.pos3_all);
        swap(&mut self.b.ple_hist, &mut s.ple_hist);
        swap(&mut self.cap, &mut s.cap);
        swap(&mut self.seq_gtt, &mut s.gtt);
        self.cpu.swap_state(&mut s.cpu);
        // The MTP drafter's own caches travel with the sequence: each slot has its own drafter state.
        if let (Some(m), Some(ms)) = (&mut self.mtp, &mut s.mtp) {
            if let GMixer::Full { kv, idx, .. } = &mut m.layer.mixer {
                swap(kv, &mut ms.kv);
                if let (Some(ix), Some(raw), Some(pooled)) = (idx.as_mut(), ms.raw.as_mut(), ms.pooled.as_mut()) {
                    swap(&mut ix.raw, raw);
                    swap(&mut ix.pooled, pooled);
                }
            }
            swap(&mut m.cap, &mut ms.cap);
        }
        swap(&mut self.pending_mtp_warm, &mut s.pending_warm);
    }

    /// Copies the working sequence's state into `set` (`to_set`) or back, each buffer up to the smaller of the two sizes:
    /// every cache is indexed by position, so a set sized for fewer tokens holds their prefix.
    fn copy_seq(&self, set: &SeqSet, to_set: bool) -> Result<(), EngineError> {
        let mut rec = self.ctx.try_begin().map_err(be)?;
        let mut cp = |work: &Buffer, other: &Buffer| {
            let n = work.size().min(other.size());
            if to_set {
                rec.copy_buf_region(work, 0, other, 0, n);
            } else {
                rec.copy_buf_region(other, 0, work, 0, n);
            }
        };
        let (mut fi, mut li) = (0, 0);
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let f = &set.full[fi];
                    fi += 1;
                    cp(kv, &f.0);
                    if let (Some(ix), Some((raw, pooled))) = (idx.as_ref(), f.1.as_ref()) {
                        cp(&ix.raw, raw);
                        cp(&ix.pooled, pooled);
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let x = &set.lin[li];
                    li += 1;
                    cp(conv_state, &x.0);
                    cp(ssm_state, &x.1);
                }
            }
        }
        cp(&self.b.pos3_all, &set.pos3_all);
        cp(&self.b.ple_hist, &set.ple_hist);
        rec.finish_and_wait().map_err(be)
    }

    /// A fresh (zeroed) sequence state for `cap` tokens, in VRAM or else in GTT.
    fn new_seq(&self, cap: usize) -> Result<SeqSet, EngineError> {
        let draft = self.mtp.as_ref().filter(|_| crate::engine::slot_mtp_enabled()).and_then(|m| {
            let GMixer::Full { kv, idx, .. } = &m.layer.mixer else {
                return None;
            };
            Some(DraftLayout {
                cap: m.cap,
                kv: kv.size(),
                index: idx.as_ref().map(|i| (i.raw.size(), i.pooled.size())),
                raw_gtt: crate::qwen4_exec::qwen4_raw_in_gtt(),
            })
        });
        let bytes = self.seq_vram_bytes(cap).saturating_add(draft.map_or(0, DraftLayout::vram));
        if std::env::var("OCAK_QWEN4_SLOT_GTT").is_ok_and(|v| v == "1") || !vram_fits(&self.ctx, bytes) {
            return self.new_seq_in(cap, true, draft);
        }
        self.new_seq_in(cap, false, draft).or_else(|_| self.new_seq_in(cap, true, draft))
    }

    /// VRAM one sequence's caches take at `cap` tokens when they are not in GTT.
    fn seq_vram_bytes(&self, cap: usize) -> u64 {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let raw_gtt = crate::qwen4_exec::qwen4_raw_in_gtt();
        let mut bytes = ((cap + self.pb_pad) * 12) as u64 + self.b.ple_hist.size();
        for l in &self.layers {
            bytes += match &l.mixer {
                GMixer::Full { idx, .. } => {
                    let kv = pe_pages(cap) * page_bytes;
                    let ix = match idx {
                        Some(_) => {
                            let raw = if raw_gtt { 0 } else { (cap + self.pb_pad) * idx_dim * 4 };
                            (raw + (cap / kpool + 8) * idx_dim * 4) as u64
                        }
                        None => 0,
                    };
                    kv + ix
                }
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
            };
        }
        bytes
    }

    fn new_seq_in(&self, cap: usize, gtt: bool, draft: Option<DraftLayout>) -> Result<SeqSet, EngineError> {
        let ctx = &self.ctx;
        let z = |n: usize| if gtt { zeros_gtt(ctx, n) } else { zeros(ctx, n) };
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let kv_bytes = pe_pages(cap) * page_bytes;
        let mut full = Vec::new();
        let mut lin = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { idx, .. } => {
                    let kv = if gtt {
                        ctx.create_gtt_buffer(kv_bytes)
                    } else {
                        ctx.create_device_buffer(kv_bytes)
                    }
                    .map_err(be)?;
                    let ix = match idx {
                        Some(_) => {
                            let raw = if gtt || crate::qwen4_exec::qwen4_raw_in_gtt() {
                                zeros_gtt(ctx, (cap + self.pb_pad) * idx_dim)?
                            } else {
                                zeros(ctx, (cap + self.pb_pad) * idx_dim)?
                            };
                            Some((raw, z((cap / kpool + 8) * idx_dim)?))
                        }
                        None => None,
                    };
                    full.push((kv, ix));
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    lin.push((z(conv_state.size() as usize / 4)?, z(ssm_state.size() as usize / 4)?));
                }
            }
        }
        // Parked snapshots never carry draft buffers: resumed requests warm a new drafter.
        let mtp = if let Some(plan) = draft {
            let kv = if gtt {
                ctx.create_gtt_buffer(plan.kv)
            } else {
                ctx.create_device_buffer(plan.kv)
            }
            .map_err(be)?;
            let (raw, pooled) = if let Some((r, p)) = plan.index {
                let raw = if gtt || plan.raw_gtt {
                    zeros_gtt(ctx, r as usize / 4)?
                } else {
                    zeros(ctx, r as usize / 4)?
                };
                (Some(raw), Some(z(p as usize / 4)?))
            } else {
                (None, None)
            };
            Some(MtpSlot {
                kv,
                raw,
                pooled,
                cap: plan.cap,
            })
        } else {
            None
        };
        Ok(SeqSet {
            cap,
            gtt,
            full,
            lin,
            pos3_all: z((cap + self.pb_pad) * 3)?,
            ple_hist: z(self.b.ple_hist.size() as usize / 4)?,
            cpu: Default::default(),
            mtp,
            pending_warm: Vec::new(),
        })
    }

    /// Host memory of a parked sequence with room for `cap` tokens (the buffers of `new_seq_in`).
    fn parked_seq_bytes(&self, cap: usize) -> u64 {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kv = pe_pages(cap) as usize * ocak_vk::kv_page_words(n_kv, hd) * 4;
        let index = (cap + self.pb_pad + cap / kpool.max(1) + 8) * idx_dim * 4;
        let layers: u64 = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Full { idx, .. } => (kv + if idx.is_some() { index } else { 0 }) as u64,
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
            })
            .sum();
        layers + ((cap + self.pb_pad) * 12) as u64 + self.b.ple_hist.size()
    }

    /// Makes room for `need` tokens in slot `id`'s caches (grown in place through the working set).
    fn ensure_slot_cap(&mut self, id: usize, need: usize) -> Result<(), EngineError> {
        let want = self.tier_for(need); // before removing the last slot
        let Some(mut set) = self.slots.get_mut(id).and_then(Option::take) else {
            return Err(EngineError::Backend(format!("qwen4exp slot {id} not allocated")));
        };
        let r = if need > set.cap && set.cap < self.max_ctx {
            self.swap_seq(&mut set);
            let r = self.grow_with_parked(want, Some(set.cap));
            self.swap_seq(&mut set);
            r
        } else {
            Ok(())
        };
        self.slots[id] = Some(set);
        r?;
        let m = self.slots.iter().flatten().map(|s| s.cap).fold(self.cap, usize::max);
        if m > self.scratch_cap {
            let ctx = Arc::clone(&self.ctx);
            let _window = ctx.allocation_window(self.gs.reserve.saturating_add(256 << 20), dgpu_free(&ctx)).map_err(be)?;
            if let Err(e) = self.fit_scratch(m) {
                self.invalid = true;
                return Err(e.partial());
            }
        }
        Ok(())
    }

    fn ensure_row_scratch(&mut self) -> Result<(), EngineError> {
        if self.row_scratch.len() >= MAX_ROWS && self.row_logits_buf.is_some() {
            return Ok(());
        }
        let ctx = &self.ctx;
        let z = |n: usize| zeros(ctx, n);
        let (n, streams, n_head, _, hd, _) = self.cpu.dims();
        let (kh, vh, sd, _) = self.cpu.ssm_dims();
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let conv_ch = 2 * kh * sd + vh * sd;
        let ch = n * streams;
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let mut v = Vec::with_capacity(MAX_ROWS);
        for _ in 0..MAX_ROWS {
            v.push(RowScratch {
                qkv_raw: z(conv_ch)?,
                alpha: z(vh)?,
                beta: z(vh)?,
                qkv_conv: z(conv_ch)?,
                dn_out: z(vh * sd)?,
                q: z(n_head * hd)?,
                attn: z(n_head * hd)?,
                idx_q: z(ih.max(1) * idim.max(1))?,
                idx_ids: z((itop / kpool.max(1)).max(1))?,
                idx_cnt: z(1)?,
                ple_nrm: z(ch)?,
                ple_g: z(ch)?,
                ple_res: z(ch)?,
                ple_tmp: z(hl.max(1) * ch)?,
            });
        }
        let lb = ctx.create_device_buffer((MAX_ROWS * self.n_vocab * 4) as u64).map_err(be)?;
        self.row_scratch = v;
        self.row_logits_buf = Some(lb);
        Ok(())
    }

    /// Sizes the capacity-dependent scratch (`idx_score`, the identity page table) for `cap` tokens.
    fn fit_scratch(&mut self, cap: usize) -> Result<(), EngineError> {
        if cap == self.scratch_cap {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        let kpool = self.cpu.idx_params().3.max(1);
        let pages = pe_pages(cap);
        let score = zeros(&ctx, (ocak_vk::idx_score_slice() as usize).min(self.pb) * (cap / kpool + 8))?;
        let pt: Vec<u32> = (0..pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((pages * 4).max(16)).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        self.b.idx_score = score;
        self.b.pt = pt_buf;
        self.scratch_cap = cap;
        Ok(())
    }

    fn log_capacity(&self, old_cap: usize, t0: std::time::Instant) {
        let new_cap = self.cap;
        let (mut nres, mut nhost, mut ncpu) = (0, 0, 0);
        for p in &self.gs.place {
            match p {
                Place::Resident => nres += 1,
                Place::Host(_) => nhost += 1,
                Place::Cpu => ncpu += 1,
            }
        }
        eprintln!(
            "ocak: qwen4exp context capacity {old_cap} -> {new_cap} tokens in {:.0} ms (experts: {nres} resident, {nhost} host, {ncpu} CPU)",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    /// Moves the expert placement exactly onto the plan for `budget` bytes of VRAM, the one a fresh load with that context
    /// would choose. Experts are not state (their weights are the mmap'd GGUF), so layers may move in either direction;
    /// everything that changes is released before anything is allocated.
    fn replan(&mut self, budget: u64) -> Result<(), EngineError> {
        let (target, _) = self.gs.pi.plan(budget);
        let ctx = Arc::clone(&self.ctx);
        let g = Arc::clone(&self.gguf);
        let n_exp_total = self.cpu.n_expert_used().0;
        let (lw, _, _) = self.cpu.weights();
        let before = self.gs.place.clone();
        // Release first, then allocate: what a layer gives up pays for what another takes. A layer whose build fails
        // stays on the CPU, which is always valid.
        for il in 0..target.len() {
            let (cur, eff) = (before[il], target[il]);
            if cur == eff {
                continue;
            }
            if matches!((cur, eff), (Place::Host(_), Place::Host(_))) {
                if let Some(e) = self.layers[il].exp.as_mut() {
                    e.cache = None;
                }
            } else {
                self.layers[il].exp = None;
                self.gs.place[il] = Place::Cpu;
            }
        }
        for il in 0..target.len() {
            let (cur, eff) = (before[il], target[il]);
            if cur == eff {
                continue;
            }
            let f = &lw[il].ffn;
            if matches!((cur, eff), (Place::Host(_), Place::Host(_))) {
                if let (Some(e), Place::Host(b)) = (self.layers[il].exp.as_mut(), eff) {
                    if b > 0 {
                        e.cache = crate::expert_cache::ExpertCache::try_new(&ctx, &[e.g_slice, e.u_slice, e.d_slice], n_exp_total, b).map_err(be)?;
                    }
                }
            } else if eff != Place::Cpu {
                self.layers[il].exp = build_exp(&ctx, &g, [&f.gate_exps, &f.up_exps, &f.down_exps], eff, n_exp_total)?;
            }
            self.gs.place[il] = materialized(self.layers[il].exp.as_ref());
        }
        // The staging buffers hold one host layer; a resident layer that moved to host memory may be larger.
        let mut need = [0u64; 3];
        for (il, l) in self.layers.iter().enumerate() {
            if !self.direct_host && l.exp.as_ref().is_some_and(|e| e.in_gtt) {
                let f = &lw[il].ffn;
                for (m, t) in need.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                    *m = (*m).max(t.info.n_bytes);
                }
            }
        }
        let fits = need.iter().all(|&n| n == 0)
            || self
                .stage
                .as_ref()
                .is_some_and(|s| s.iter().zip(need).all(|(b, n)| b.size() >= n.max(16)));
        if !fits {
            self.stage = None;
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            self.stage = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
        }
        // The second set follows the first (dropped while no layer is host-resident or some run on the CPU).
        let want2 = self.gs.room2 && need.iter().any(|&n| n > 0) && self.layers.iter().all(|l| l.exp.is_some());
        let fits2 = self
            .stage2
            .as_ref()
            .is_some_and(|s| s.iter().zip(need).all(|(b, n)| b.size() >= n.max(16)));
        if !want2 {
            self.stage2 = None;
        } else if !fits2 {
            self.stage2 = None;
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            self.stage2 = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
        }
        Ok(())
    }

    /// Uploads the MTP head from `mg` (see `Qwen4Exec::load_mtp`); its experts go to host-visible memory.
    fn attach_mtp(&mut self, mg: &Arc<GgufFile>) -> Result<(), EngineError> {
        let w = self
            .cpu
            .load_mtp(mg)
            .ok_or_else(|| EngineError::Unsupported("not a matching Qwen4 MTP file".into()))?;
        let ctx = Arc::clone(&self.ctx);
        let (n, hc, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, idx_kpool) = self.cpu.idx_params();
        let mtp_cap = MTP_CAP0.min(self.max_ctx.max(256));
        let n_pages = pe_pages(mtp_cap) as usize;
        let page_words = ocak_vk::kv_page_words(n_kv, hd);
        let l = &w.layer;
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            idx,
        } = &l.mixer
        else {
            return Err(EngineError::Unsupported("MTP block is not a full-attention layer".into()));
        };
        let mixer = GMixer::Full {
            q: upload_mat(&ctx, mg, q)?,
            k: upload_mat(&ctx, mg, k)?,
            v: upload_mat(&ctx, mg, v)?,
            o: upload_mat(&ctx, mg, o)?,
            q_norm: upload_f32(&ctx, q_norm)?,
            k_norm: upload_f32(&ctx, k_norm)?,
            kv: ctx.create_device_buffer(((n_pages * page_words) as u64 * 4).max(16)).map_err(be)?,
            idx: match idx {
                Some(w) => Some(GIdx {
                    q_proj: upload_mat(&ctx, mg, &w.q_proj)?,
                    k_proj: upload_mat(&ctx, mg, &w.k_proj)?,
                    q_norm: upload_f32(&ctx, &w.q_norm)?,
                    k_norm: upload_f32(&ctx, &w.k_norm)?,
                    raw: zeros_idx_raw(&ctx, (mtp_cap + self.pb_pad) * idx_dim)?,
                    pooled: zeros(&ctx, (mtp_cap / idx_kpool.max(1) + 8) * idx_dim)?,
                }),
                None => None,
            },
        };
        // The MTP block runs one token at a time, so its experts never take the grouped path that copies a layer
        // into the staging buffers: their size does not matter here.
        let f = &l.ffn;
        let gate = upload_experts(&ctx, mg, &f.gate_exps, true)?;
        let up = upload_experts(&ctx, mg, &f.up_exps, true)?;
        let down = upload_experts(&ctx, mg, &f.down_exps, true)?;
        let (g_slice, u_slice, d_slice) = (
            gate.m as u64 * gate.row_bytes,
            up.m as u64 * up.row_bytes,
            down.m as u64 * down.row_bytes,
        );
        let n_exp_total = f.router.info.ne[1] as usize;
        let slots = std::env::var("OCAK_QWEN4_MTP_CACHE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48usize);
        let cache = if slots >= 8 {
            crate::expert_cache::ExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots)
        } else {
            None
        };
        let sg = GMat {
            buf: upload_f32(&ctx, &f.gate_sh_inp)?,
            ty: WType::F32,
            k: f.gate_sh_inp.len() as u32,
            m: 1,
            row_bytes: f.gate_sh_inp.len() as u64 * 4,
        };
        let layer = GLayer {
            ple: None,
            exp: Some(GExp {
                g_slice,
                u_slice,
                d_slice,
                gate,
                up,
                down,
                in_gtt: true,
                cache,
            }),
            hc_attn: upload_hc(&ctx, mg, &l.hc_attn)?,
            hc_ffn: upload_hc(&ctx, mg, &l.hc_ffn)?,
            mixer,
            router: upload_mat(&ctx, mg, &f.router)?,
            gate_sh: upload_mat(&ctx, mg, &f.gate_sh)?,
            up_sh: upload_mat(&ctx, mg, &f.up_sh)?,
            down_sh: upload_mat(&ctx, mg, &f.down_sh)?,
            sg,
        };
        self.mtp = Some(GMtp {
            layer,
            cap: mtp_cap,
            eh: upload_mat(&ctx, mg, &w.eh_proj)?,
            enorm: upload_f32(&ctx, &w.enorm)?,
            hnorm: upload_f32(&ctx, &w.hnorm)?,
            head: upload_hc(&ctx, mg, &w.head)?,
            in4: zeros(&ctx, hc * 2 * n)?,
            emb: zeros(&ctx, n)?,
            hrows: zeros(&ctx, MTP_WARM_ROWS * hc * n)?,
            erows: zeros(&ctx, MTP_WARM_ROWS * n)?,
            amax: zeros(&ctx, 4)?,
        });
        Ok(())
    }

    /// Records one MTP block pass for the pair (residual `b.res`, embedding `emb`) at drafter slot `pos`; the block's
    /// output residual is left in `b.res` (the next chained draft's `h`).
    fn rec_mtp_block(&self, rec: &mut ocak_vk::Recorder<'_>, m: &GMtp, emb: (&Buffer, u64), pos: usize) -> Result<(), EngineError> {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let l = &m.layer;
        // Compute enorm(e) once and copy to the other streams, in parallel with per-stream hnorm(h_s).
        rec.rms_norm_batch_io(emb.0, emb.1, nn, &m.enorm, 0, &m.in4, 0, nn, nn, eps, 1);
        for s in 0..streams {
            let o = (s * n) as u64;
            rec.rms_norm_batch_io(
                &b.res,
                o,
                nn,
                &m.hnorm,
                o,
                &m.in4,
                s as u64 * 2 * n as u64 + n as u64,
                nn,
                nn,
                eps,
                1,
            );
        }
        rec.barrier();
        for s in 1..streams {
            rec.copy(&m.in4, 0, &m.in4, s as u64 * 2 * n as u64, nn);
        }
        rec.barrier();
        Self::mm(rec, &m.eh, 0, m.eh.m, &m.in4, &b.res, st);
        rec.barrier();
        let rope0 = (pos as i64 + self.delta) as u32;
        self.rec_hc_mix(rec, &l.hc_attn, &b.inj_a, 1);
        self.rec_full(rec, l, pos, 1, rope0, false);
        rec.hc_combine_batch(&b.res, &b.block, &b.inj_a, nn, st, 1);
        rec.barrier();
        self.rec_hc_mix(rec, &l.hc_ffn, &b.inj_f, 1);
        self.rec_ffn_in(rec, l, 1);
        self.rec_routed(rec, l.exp.as_ref().unwrap(), 1, 40, Some(l), None, false)?;
        rec.hc_combine_add_batch(&b.res, &b.sh_out, &b.moe_up, &b.inj_f, nn, st, 1);
        rec.barrier();
        Ok(())
    }

    /// Records only the KV and indexer cache writes of the MTP block for `bt` pairs (`h_in`, `e_in`) starting at
    /// drafter slot `pos0`. Skips Q projection, attention, output projection, and the FFN/MoE block, none of which
    /// affect persistent state when warming the drafter's KV cache.
    fn rec_mtp_kv_only(&self, rec: &mut ocak_vk::Recorder<'_>, m: &GMtp, h_in: (&Buffer, u64), e_in: (&Buffer, u64), pos0: usize, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let l = &m.layer;
        let in_buf = if bt == 1 { &m.in4 } else { &b.e_tmp };
        let h_stride = st * nn;
        let in_stride = st * 2 * nn;
        if bt == 1 {
            rec.rms_norm_batch_io(e_in.0, e_in.1, nn, &m.enorm, 0, in_buf, 0, nn, nn, eps, 1);
            for s in 0..streams {
                let o = (s * n) as u64;
                rec.rms_norm_batch_io(
                    h_in.0,
                    h_in.1 + o,
                    h_stride,
                    &m.hnorm,
                    o,
                    in_buf,
                    s as u64 * 2 * n as u64 + n as u64,
                    in_stride,
                    nn,
                    eps,
                    1,
                );
            }
            rec.barrier();
            for s in 1..streams {
                rec.copy(in_buf, 0, in_buf, s as u64 * 2 * n as u64, nn);
            }
            rec.barrier();
        } else {
            for s in 0..streams {
                let o = (s * n) as u64;
                rec.rms_norm_batch_io(
                    e_in.0,
                    e_in.1,
                    nn,
                    &m.enorm,
                    0,
                    in_buf,
                    s as u64 * 2 * n as u64,
                    in_stride,
                    nn,
                    eps,
                    bt,
                );
                rec.rms_norm_batch_io(
                    h_in.0,
                    h_in.1 + o,
                    h_stride,
                    &m.hnorm,
                    o,
                    in_buf,
                    s as u64 * 2 * n as u64 + n as u64,
                    in_stride,
                    nn,
                    eps,
                    bt,
                );
            }
            rec.barrier();
        }
        Self::mm(rec, &m.eh, 0, m.eh.m, in_buf, &b.res, bt * st);
        rec.barrier();
        let rope0 = (pos0 as i64 + self.delta) as u32;
        self.rec_hc_mix(rec, &l.hc_attn, &b.inj_a, bt);
        self.rec_full_kv_only(rec, l, pos0, bt, rope0);
    }

    /// Ensures the MTP drafter's own KV/indexer buffers can hold `need` tokens (independent of main `self.cap`).
    fn ensure_mtp_cap(&mut self, need: usize) -> Result<(), EngineError> {
        let Some(cur_cap) = self.mtp.as_ref().map(|m| m.cap) else {
            return Ok(());
        };
        if need <= cur_cap {
            return Ok(());
        }
        let mut new_cap = cur_cap.max(256);
        while new_cap < need {
            new_cap = new_cap.saturating_mul(2);
        }
        let new_cap = new_cap.min(self.max_ctx.max(need));
        if new_cap > self.cap {
            self.ensure_cap(new_cap)?;
        }
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = ocak_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let new_pages = pe_pages(new_cap);
        let raw_bytes = ((new_cap + self.pb_pad) * idx_dim * 4) as u64;
        let pooled_bytes = ((new_cap / kpool + 8) * idx_dim * 4) as u64;
        if let Some(m) = &mut self.mtp {
            if let GMixer::Full { kv, idx, .. } = &mut m.layer.mixer {
                regrow(&ctx, kv, new_pages * page_bytes, false)?;
                if let Some(ix) = idx {
                    regrow_in(&ctx, &mut ix.raw, raw_bytes, true, crate::qwen4_exec::qwen4_raw_in_gtt())?;
                    regrow(&ctx, &mut ix.pooled, pooled_bytes, true)?;
                }
            }
            m.cap = new_cap;
        }
        Ok(())
    }

    /// One MTP draft: greedy next-token prediction for the pair (`h`, `token`) at drafter slot `pos`. `h` is the main
    /// model's 4-stream residual, or None to chain from the previous draft's output. Any deferred 1-row gap-fill warms
    /// from `mtp_warm_rows` are folded into this submit (KV/indexer only) so they pay no extra fence wait or FFN work.
    fn mtp_draft_step(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        let (width, streams, _, _, _, _) = self.cpu.dims();
        if let Some(row) = h {
            if width.checked_mul(streams) != Some(row.len()) {
                return Err(EngineError::Unsupported("MTP residual width mismatch".into()));
            }
            crate::qwen4_exec::check_finite(row, "MTP residual")?;
        } else if !self.pending_mtp_warm.is_empty() {
            return Err(EngineError::Unsupported("deferred MTP warm would overwrite residual".into()));
        }
        let max_pos = self.pending_mtp_warm.iter().map(|w| w.2).fold(pos, usize::max);
        self.ensure_mtp_cap(max_pos + 8)?;
        let ctx = Arc::clone(&self.ctx);
        let pending = std::mem::take(&mut self.pending_mtp_warm);
        let pending_embs: Vec<Vec<f32>> = pending.iter().map(|w| self.cpu.embed_row(w.1)).collect();
        let emb = self.cpu.embed_row(token);
        let m = self.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("no MTP head".into()))?;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        for ((wh, _, wpos), wemb) in pending.iter().zip(&pending_embs) {
            rec.update(&self.b.res, 0, bytemuck::cast_slice(wh));
            rec.update(&m.emb, 0, bytemuck::cast_slice(wemb));
            rec.barrier();
            self.rec_mtp_kv_only(&mut rec, m, (&self.b.res, 0), (&m.emb, 0), *wpos, 1);
        }
        rec.update(&m.emb, 0, bytemuck::cast_slice(&emb));
        if let Some(h) = h {
            rec.update(&self.b.res, 0, bytemuck::cast_slice(h));
        }
        rec.barrier();
        rec.update(&self.route_status, 0, &[0u8; 8]);
        rec.barrier();
        self.rec_mtp_block(&mut rec, m, (&m.emb, 0), pos)?;
        self.rec_hc_mix(&mut rec, &m.head, &self.b.inj_a, 1);
        let o = &self.output;
        rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
        rec.barrier();
        rec.argmax(&self.b.logits, 0, &m.amax, self.n_vocab as u32);
        rec.barrier();
        let mut out = [0u32; 1];
        let mut status = [u32::MAX; 2];
        rec.finish_and_read(&mut [(&m.amax, 0, bytemuck::cast_slice_mut(&mut out)),
            (&self.route_status, 0, bytemuck::cast_slice_mut(&mut status))]).map_err(be)?;
        check_receipt(status, 1).map_err(EngineError::partial)?;
        Ok(out[0])
    }

    /// Feeds pairs (`hs[i]`, `tokens[i]`) to the drafter at slots `pos0 + i` (KV only, no prediction), one submit.
    /// Single-row gap-fills during decode are deferred and folded into the next `mtp_draft_step` submit.
    fn mtp_warm_rows(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hw = n * streams;
        let cnt = hs.len().min(tokens.len()).min(MTP_WARM_ROWS);
        if cnt == 0 {
            return Ok(0);
        }
        if self.mtp.is_none() {
            return Err(EngineError::Unsupported("no MTP head".into()));
        }
        for row in &hs[..cnt] {
            if row.len() != hw {
                return Err(EngineError::Unsupported("MTP warm width mismatch".into()));
            }
            crate::qwen4_exec::check_finite(row, "MTP warm")?;
        }
        if cnt == 1 && self.pending_mtp_warm.len() < 4 {
            self.ensure_mtp_cap(pos0 + 8)?;
            self.pending_mtp_warm.push((hs[0].clone(), tokens[0], pos0));
            return Ok(1);
        }
        self.pending_mtp_warm.clear();
        self.ensure_mtp_cap(pos0 + MTP_WARM_ROWS + 8)?;
        let ctx = Arc::clone(&self.ctx);
        let m = self.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("no MTP head".into()))?;
        let mut h_all = Vec::with_capacity(cnt * hw);
        let mut e_all = Vec::with_capacity(cnt * n);
        for i in 0..cnt {
            h_all.extend_from_slice(&hs[i]);
            e_all.extend(self.cpu.embed_row(tokens[i]));
        }
        ctx.upload(&m.hrows, 0, bytemuck::cast_slice(&h_all)).map_err(be)?;
        ctx.upload(&m.erows, 0, bytemuck::cast_slice(&e_all)).map_err(be)?;
        let t0 = std::time::Instant::now();
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        let max_bt = ((self.b.e_tmp.size() as usize / 4) / (streams * 2 * n)).max(1);
        let mut off = 0usize;
        while off < cnt {
            let bt = (cnt - off).min(max_bt);
            self.rec_mtp_kv_only(
                &mut rec,
                m,
                (&m.hrows, (off * hw) as u64),
                (&m.erows, (off * n) as u64),
                pos0 + off,
                bt as u32,
            );
            off += bt;
        }
        rec.finish_and_wait().map_err(be)?;
        if std::env::var_os("OCAK_QWEN4_PROF").is_some() {
            eprintln!("ocak: mtp warm {cnt} rows in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(cnt)
    }

    /// Allocates the speculative-verify state (rollback snapshots, per-row logits) for up to `cap` drafted tokens.
    fn ensure_ver(&mut self, cap: usize) -> Result<(), EngineError> {
        if self.ver.as_ref().is_some_and(|v| v.cap >= cap) {
            return Ok(());
        }
        self.ver = None;
        let ctx = &self.ctx;
        let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
        let mut snaps = Vec::new();
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                snaps.push((mk(conv_state.size() * cap as u64)?, mk(ssm_state.size() * cap as u64)?));
            }
        }
        self.ver = Some(Ver {
            snaps,
            ple_snap: mk(self.b.ple_hist.size())?,
            vlogits: mk((cap as u64 + 1) * self.n_vocab as u64 * 4)?,
            vargmax: mk((cap as u64 + 1) * 4)?,
            cap,
        });
        Ok(())
    }

    /// Runs a verify chunk (2..=4 tokens); false when verification is unavailable.
    fn verify(&mut self, tokens: &[u32], pos0: usize, logits: bool) -> Result<bool, EngineError> {
        if !(2..=self.ver_cap + 1).contains(&tokens.len()) || self.ensure_ver(self.ver_cap).is_err() {
            return Ok(false);
        }
        self.check_ready()?;
        if tokens.iter().any(|&t| t as usize >= self.cpu.embedding_rows()) {
            return Err(EngineError::Admission("token outside embedding table".into()));
        }
        let inputs: Vec<Inp> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| Inp {
                emb: self.cpu.embed_row(t),
                hist_tok: t,
                rope: [(pos0 as i64 + i as i64 + self.delta) as i32; 3],
            })
            .collect();
        self.vbt = tokens.len();
        self.vlogits_out = logits;
        let r = self.run_inputs(&inputs, pos0, true);
        self.vbt = 0;
        r.map(|_| true)
    }

    fn verify_rows(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let hw = self.vout.2.len() / self.vout.1.len().max(1);
        (
            self.vout.0.chunks(self.n_vocab).map(<[f32]>::to_vec).collect(),
            self.vout.2.chunks(hw.max(1)).map(<[f32]>::to_vec).collect(),
        )
    }

    /// Matmul of `bt` token rows: matvec for a single token (bit-identical to the decode path), tiled matmul otherwise.
    #[allow(clippy::too_many_arguments)]
    fn mm(rec: &mut ocak_vk::Recorder<'_>, m: &GMat, w_off: u64, rows: u32, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows);
        } else {
            rec.qmm(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows, bt);
        }
    }

    /// Hyper-connection mixer on the GPU for `bt` tokens: `res` -> `mixed` (and the inject values into `inj`).
    fn rec_hc_mix(&self, rec: &mut ocak_vk::Recorder<'_>, hc: &GHc, inj: &Buffer, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        rec.rms_norm_groups_quant_io(&b.res, 0, st * nn, &hc.norm, 0, &b.xn, 0, st * nn, nn, eps, bt, st);
        rec.barrier();
        Self::mm(rec, &hc.down, 0, hc.down.m, &b.xn, &b.li, bt);
        rec.barrier();
        let n_inj = if hc.inject { st } else { 0 };
        rec.hc_lo_batch(&b.li, &b.lo, inj, hc.down.m - n_inj, n_inj, 1.0 / streams as f32, bt);
        rec.barrier();
        Self::mm(rec, &hc.up, 0, hc.up.m, &b.lo, &b.gate, bt);
        rec.barrier();
        rec.hc_gate_mix_quant(&b.xn, &b.gate, &b.mixed, nn, st, bt);
        rec.barrier();
    }

    /// PLE layer on the GPU for `bt` tokens (their embeddings are in `b.ple_e`): updates `res` and the conv history.
    fn rec_ple(&self, rec: &mut ocak_vk::Recorder<'_>, p: &GPle, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        if let (Some(v), true) = (&self.ver, self.vbt >= 2) {
            rec.copy_buf_region(&b.ple_hist, 0, &v.ple_snap, 0, (hl * ch) as u64 * 4);
        }
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_conv(&b.ple_hist, &b.ple_nrm, &p.conv, &b.ple_g, &b.res, ch, kern, dil, bt);
        rec.barrier();
        // New history = last `hl` rows of [history; chunk].
        let rb = ch as u64 * 4;
        if bt >= hl {
            rec.copy_buf_region(&b.ple_nrm, (bt - hl) as u64 * rb, &b.ple_hist, 0, hl as u64 * rb);
        } else {
            let keep = (hl - bt) as u64 * rb;
            rec.copy_buf_region(&b.ple_hist, bt as u64 * rb, &b.ple_tmp, 0, keep);
            rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
            rec.copy_buf_region(&b.ple_nrm, 0, &b.ple_hist, keep, bt as u64 * rb);
        }
        rec.barrier();
    }

    fn rec_linear(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32, snap: Option<&(Buffer, Buffer)>) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            conv_state,
            ssm_state,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let b = &self.b;
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        Self::mm(rec, ba, 0, vh as u32, &b.mixed, &b.beta, bt);
        Self::mm(rec, ba, ba.rows_off(vh as u32), vh as u32, &b.mixed, &b.alpha, bt);
        rec.barrier();
        let n_snap = bt.saturating_sub(1);
        let snap = snap.filter(|_| (2..=9).contains(&bt));
        match snap {
            Some((cs, _)) => rec.ssm_conv_silu_batch_snap(
                &b.qkv_raw,
                conv_w,
                conv_state,
                &b.qkv_conv,
                conv_ch,
                k_conv as u32,
                bt,
                Some((cs, n_snap)),
            ),
            None => rec.ssm_conv_silu_batch(&b.qkv_raw, conv_w, conv_state, &b.qkv_conv, conv_ch, k_conv as u32, bt),
        }
        rec.barrier();
        rec.deltanet_step_batch_snap(
            &b.qkv_conv,
            &b.alpha,
            &b.beta,
            dt_bias,
            a,
            ssm_state,
            &b.dn_out,
            kh as u32,
            vh as u32,
            sd as u32,
            eps,
            bt,
            snap.map(|(_, ss)| (ss, n_snap)),
        );
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vh as u32, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    /// Records only the KV and indexer key writes of a full-attention layer (used for MTP prompt warmup and
    /// 1-row gap-fills, where the layer's attention output and FFN are discarded).
    fn rec_full_kv_only(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, pos0: usize, bt: u32, rope0: u32) {
        let GMixer::Full { k, v, k_norm, kv, idx, .. } = &l.mixer else {
            unreachable!()
        };
        let (_, _, _, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nkv, hdu) = (n_kv as u32, hd as u32);
        let (_, idim, _, kpool) = self.cpu.idx_params();
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        if let Some(ix) = idx {
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
        }
        rec.barrier();
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        if let Some(ix) = idx {
            rec.copy(&b.idx_k, 0, &ix.raw, (pos0 * idim) as u64, bt * idim as u32);
        }
        rec.barrier();
        if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, 0, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, 0, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        if let Some(ix) = idx {
            let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
            if b_hi > b_lo {
                let secs = self.cpu.rope_sections().map(|v| v as u32);
                rec.idx_pool(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    b_lo as u32,
                    (b_hi - b_lo) as u32,
                    kpool as u32,
                    idim as u32,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                );
            }
        }
        rec.barrier();
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_full(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, pos0: usize, bt: u32, rope0: u32, mrope: bool) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            kv,
            idx,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        let secs = self.cpu.rope_sections().map(|v| v as u32);
        if mrope {
            rec.rope_imrope_batch(&b.q, 0, &b.k, 0, &b.rope_pos, nh, nkv, hdu, n_rot as u32, secs, base, bt);
        } else if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, nh, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, nh, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        rec.barrier();
        // Indexer: keep the raw/pooled key caches current; past ~2050 tokens also pick the blocks to attend.
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let top_pool = (itop / kpool.max(1)) as u32;
        let sparse =
            idx.is_some() && pos0 + bt as usize > top_pool as usize * kpool + kpool - 1 && std::env::var("OCAK_QWEN4_DENSE").is_err();
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            rec.copy(&b.idx_k, 0, &ix.raw, (pos0 * idim) as u64, bt * idu);
            if sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            if sparse {
                // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                if mrope {
                    rec.rope_imrope_batch(&b.idx_q, 0, &b.idx_k, 0, &b.rope_pos, ihu, 1, idu, n_rot as u32, secs, base, bt);
                } else if bt == 1 {
                    rec.rope(&b.idx_q, 0, &b.idx_k, 0, ihu, 1, idu, n_rot as u32, rope0, base, 1);
                } else {
                    rec.rope_ext_batch(
                        &b.idx_q,
                        0,
                        &b.idx_k,
                        0,
                        &b.factors,
                        false,
                        ihu,
                        1,
                        idu,
                        n_rot as u32,
                        rope0,
                        base,
                        1,
                        bt,
                    );
                }
            }
            let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
            if b_hi > b_lo {
                rec.idx_pool(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    b_lo as u32,
                    (b_hi - b_lo) as u32,
                    kp,
                    idu,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                );
            }
            rec.barrier();
            if sparse {
                let stride = (self.cap / kpool + 8) as u32;
                let wscale = 1.0 / (idim as f32).sqrt();
                rec.idx_topk(
                    &b.idx_q,
                    &ix.pooled,
                    &b.idx_score,
                    &b.idx_ids,
                    &b.idx_cnt,
                    pos0 as u32,
                    kp,
                    top_pool,
                    ihu,
                    idu,
                    stride,
                    wscale,
                    bt,
                );
                rec.barrier();
            }
        }
        if sparse {
            let scale = 1.0 / (hd as f32).sqrt();
            rec.attn_sparse(
                &b.q,
                kv,
                0,
                &b.pt,
                &b.idx_ids,
                &b.idx_cnt,
                &b.attn,
                nh,
                nkv,
                hdu,
                pos0 as u32,
                kpool as u32,
                top_pool,
                scale,
                bt,
            );
        } else if bt >= 16 {
            rec.attention_prefill(&b.q, 0, kv, 0, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
        } else {
            // Small batches (MTP speculative verify): per-token decode attention keeps
            // split-K parallelism instead of launching 256-row flash prefill for 2-3 queries.
            let qd = (nh * hdu) as u64;
            for t in 0..bt as u64 {
                rec.attention_swa(
                    &b.q,
                    t * qd,
                    kv,
                    0,
                    &b.pt,
                    0,
                    &b.attn,
                    t * qd,
                    nh,
                    nkv,
                    hdu,
                    pos0 as u32 + t as u32,
                    0,
                );
            }
        }
        rec.barrier();
        rec.mul_sigmoid(&b.attn, &b.g, bt * nh * hdu);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    fn row_set(&self, r: &RowSeq) -> &SeqSet {
        self.slots[r.slot].as_ref().expect("multi-slot row without a sequence state")
    }

    /// `rec_ple` for the rows of a multi-slot step: the projections and norms run batched, the conv and the history
    /// update per row against that row's sequence.
    fn rec_ple_rows(&self, rec: &mut ocak_vk::Recorder<'_>, p: &GPle) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        let off = |r: usize| (r * ch as usize) as u64;
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            rec.copy(&b.ple_nrm, off(r), &rs.ple_nrm, 0, ch);
            rec.copy(&b.ple_g, off(r), &rs.ple_g, 0, ch);
            rec.copy(&b.res, off(r), &rs.ple_res, 0, ch);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let hist = &self.row_set(row).ple_hist;
            rec.ple_conv(hist, &rs.ple_nrm, &p.conv, &rs.ple_g, &rs.ple_res, ch, kern, dil, 1);
        }
        rec.barrier();
        // Each sequence's history moves on by its one row: drop the oldest, append the new one.
        for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
            rec.copy(&rs.ple_res, 0, &b.res, off(r), ch);
            if hl > 1 {
                rec.copy(&self.row_set(row).ple_hist, ch as u64, &rs.ple_tmp, 0, (hl - 1) * ch);
            }
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let hist = &self.row_set(row).ple_hist;
            if hl > 1 {
                rec.copy(&rs.ple_tmp, 0, hist, 0, (hl - 1) * ch);
            }
            if hl > 0 {
                rec.copy(&rs.ple_nrm, 0, hist, ((hl - 1) * ch) as u64, ch);
            }
        }
        rec.barrier();
    }

    /// `rec_linear` for the rows of a multi-slot step: projections batched, the conv and DeltaNet step of each row on
    /// its own sequence's states (linear layer `li`).
    fn rec_linear_rows(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, li: usize) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let (vhu, dn) = (vh as u32, (vh * sd) as u32);
        let b = &self.b;
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        Self::mm(rec, ba, 0, vhu, &b.mixed, &b.beta, bt);
        Self::mm(rec, ba, ba.rows_off(vhu), vhu, &b.mixed, &b.alpha, bt);
        rec.barrier();
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            let r = r as u64;
            rec.copy(&b.qkv_raw, r * conv_ch as u64, &rs.qkv_raw, 0, conv_ch);
            rec.copy(&b.alpha, r * vhu as u64, &rs.alpha, 0, vhu);
            rec.copy(&b.beta, r * vhu as u64, &rs.beta, 0, vhu);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let (cs, _) = &self.row_set(row).lin[li];
            rec.ssm_conv_silu_batch(&rs.qkv_raw, conv_w, cs, &rs.qkv_conv, conv_ch, k_conv as u32, 1);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let (_, ss) = &self.row_set(row).lin[li];
            rec.deltanet_step_batch_snap(
                &rs.qkv_conv,
                &rs.alpha,
                &rs.beta,
                dt_bias,
                a,
                ss,
                &rs.dn_out,
                kh as u32,
                vhu,
                sd as u32,
                eps,
                1,
                None,
            );
        }
        rec.barrier();
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            rec.copy(&rs.dn_out, 0, &b.dn_out, r as u64 * dn as u64, dn);
        }
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vhu, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    /// `rec_full` for the rows of a multi-slot step: projections batched; RoPE, the KV and indexer-key writes, the
    /// block selection and attention per row, each at its own position in its own sequence's caches (full layer `fi`).
    fn rec_full_rows(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, fi: usize) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            idx,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        let (qd, kvd) = (nh * hdu, nkv * hdu);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        for (r, row) in rows.iter().enumerate() {
            let r = r as u64;
            rec.rope(
                &b.q,
                r * qd as u64,
                &b.k,
                r * kvd as u64,
                nh,
                nkv,
                hdu,
                n_rot as u32,
                row.rope as u32,
                base,
                1,
            );
        }
        rec.barrier();
        for (r, row) in rows.iter().enumerate() {
            let r = r as u64;
            let kv = &self.row_set(row).full[fi].0;
            rec.kv_write(
                &b.k,
                r * kvd as u64,
                &b.v,
                r * kvd as u64,
                kv,
                0,
                &b.pt,
                0,
                row.pos as u32,
                kvd,
                hdu,
            );
        }
        rec.barrier();
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let top_pool = (itop / kpool.max(1)) as u32;
        let dense_env = std::env::var("OCAK_QWEN4_DENSE").is_ok();
        let sparse: Vec<bool> = rows
            .iter()
            .map(|r| idx.is_some() && r.pos + 1 > top_pool as usize * kpool + kpool - 1 && !dense_env)
            .collect();
        let any_sparse = sparse.iter().any(|&x| x);
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            let secs = self.cpu.rope_sections().map(|v| v as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if any_sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            for (r, row) in rows.iter().enumerate() {
                let (raw, _) = self.row_set(row).full[fi].1.as_ref().expect("indexer caches");
                rec.copy(&b.idx_k, (r * idim) as u64, raw, (row.pos * idim) as u64, idu);
            }
            if any_sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            for (r, row) in rows.iter().enumerate() {
                if sparse[r] {
                    // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                    let (qo, ko) = ((r * ih * idim) as u64, (r * idim) as u64);
                    rec.rope(&b.idx_q, qo, &b.idx_k, ko, ihu, 1, idu, n_rot as u32, row.rope as u32, base, 1);
                }
                if (row.pos + 1).is_multiple_of(kpool) {
                    let set = self.row_set(row);
                    let (raw, pooled) = set.full[fi].1.as_ref().expect("indexer caches");
                    rec.idx_pool(
                        raw,
                        &ix.k_norm,
                        pooled,
                        &set.pos3_all,
                        (row.pos / kpool) as u32,
                        1,
                        kp,
                        idu,
                        n_rot as u32,
                        base,
                        eps,
                        [secs[0], secs[1], secs[2]],
                    );
                }
            }
            rec.barrier();
            if any_sparse {
                for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
                    if sparse[r] {
                        rec.copy(&b.idx_q, (r * ih * idim) as u64, &rs.idx_q, 0, ihu * idu);
                        rec.copy(&b.q, r as u64 * qd as u64, &rs.q, 0, qd);
                    }
                }
                rec.barrier();
                let wscale = 1.0 / (idim as f32).sqrt();
                // The rows share the score scratch: one selection at a time.
                for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
                    if !sparse[r] {
                        continue;
                    }
                    let set = self.row_set(row);
                    let pooled = &set.full[fi].1.as_ref().expect("indexer caches").1;
                    let stride = (set.cap / kpool + 8) as u32;
                    rec.idx_topk(
                        &rs.idx_q,
                        pooled,
                        &b.idx_score,
                        &rs.idx_ids,
                        &rs.idx_cnt,
                        row.pos as u32,
                        kp,
                        top_pool,
                        ihu,
                        idu,
                        stride,
                        wscale,
                        1,
                    );
                    rec.barrier();
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
            let kv = &self.row_set(row).full[fi].0;
            if sparse[r] {
                rec.attn_sparse(
                    &rs.q,
                    kv,
                    0,
                    &b.pt,
                    &rs.idx_ids,
                    &rs.idx_cnt,
                    &rs.attn,
                    nh,
                    nkv,
                    hdu,
                    row.pos as u32,
                    kpool as u32,
                    top_pool,
                    scale,
                    1,
                );
            } else {
                let off = r as u64 * qd as u64;
                rec.attention_swa(&b.q, off, kv, 0, &b.pt, 0, &b.attn, off, nh, nkv, hdu, row.pos as u32, 0);
            }
        }
        rec.barrier();
        if any_sparse {
            for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
                if sparse[r] {
                    rec.copy(&rs.attn, 0, &b.attn, r as u64 * qd as u64, qd);
                }
            }
            rec.barrier();
        }
        rec.mul_sigmoid(&b.attn, &b.g, bt * qd);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    /// Router logits and the shared expert (gated) for the FFN input in `mixed`.
    /// Router and shared-expert input projections (one phase).
    fn rec_ffn_in(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        Self::mm(rec, &l.router, 0, l.router.m, &b.mixed, &b.router, bt);
        Self::mm(rec, &l.gate_sh, 0, l.gate_sh.m, &b.mixed, &b.sh_g, bt);
        Self::mm(rec, &l.up_sh, 0, l.up_sh.m, &b.mixed, &b.sh_u, bt);
        Self::mm(rec, &l.sg, 0, l.sg.m, &b.mixed, &b.sg, bt);
        rec.barrier();
    }

    fn rec_ffn_dense(&self, rec: &mut ocak_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        self.rec_ffn_in(rec, l, bt);
        rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        rec.barrier();
        Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
        rec.barrier();
        rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
        rec.barrier();
    }

    /// Whether a prompt chunk of `bt` tokens copies this layer's experts to VRAM before its matmuls.
    fn copies_experts(&self, e: &GExp, bt: u32) -> bool {
        let types = [e.gate.ty, e.up.ty, e.down.ty];
        e.in_gtt && self.grouped_for(e, bt) && crate::expert_cache::copy_experts_first(&self.ctx, bt, 160, &types)
    }

    /// Whether `rec_routed` runs `bt` tokens through the expert-grouped matmuls (host-resident layers then read a
    /// VRAM staging copy of all their experts).
    fn grouped_for(&self, e: &GExp, bt: u32) -> bool {
        bt >= if e.in_gtt { 32 } else { 8 }
            && self.ctx.grouped_ready([(e.gate.ty, e.gate.k), (e.up.ty, e.up.k), (e.down.ty, e.down.k)])
    }

    /// Routed experts on the GPU: router top-k, gate/up/down, weighted sum into `moe_up`. Prefill-sized batches use
    /// the expert-grouped matmuls (host-resident layers are first copied wholesale into the VRAM staging buffers).
    /// With `sh` (decode-sized, after `rec_ffn_in`) the shared expert's remaining steps are recorded inside the routed
    /// experts' barrier phases instead of before them, so they overlap the router, lookup and PCIe copies.
    fn rec_routed(
        &self,
        rec: &mut ocak_vk::Recorder<'_>,
        e: &GExp,
        bt: u32,
        il: usize,
        sh: Option<&GLayer>,
        pre: Option<&[Buffer; 3]>,
        multi: bool,
    ) -> Result<&'static str, EngineError> {
        let b = &self.b;
        debug_assert!(sh.is_none() || bt <= 4);
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let (n, _, _, _, _, _) = self.cpu.dims();
        let (n_exp, n_used, ne) = (n_exp as u32, n_used as u32, n as u32);
        let n_ffe = e.gate.m;
        let grouped = !multi && self.grouped_for(e, bt);
        let entries = bt.checked_mul(n_used).ok_or_else(|| EngineError::Admission("route overflow".into()))?;
        if bt == 0 || n_used == 0 || n_used > n_exp || n_exp > 256 ||
            u64::from(bt) * u64::from(n_exp) * 4 > b.router.size() ||
            u64::from(entries) * 4 > b.top_ids.size().min(b.top_w.size()) ||
            (grouped && u64::from(n_exp) * (u64::from(bt)+1) * 4 > b.moe_list.size()) ||
            (!grouped && [e.gate.ty, e.up.ty, e.down.ty].iter().any(|&ty| !self.ctx.id_ready(ty))) {
            return Err(EngineError::Unsupported("incomplete MoE pipeline set or route capacity".into()));
        }
        if let Some(l) = sh {
            rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        }
        rec.polaris_route(&b.router, &b.top_ids, &b.top_w, n_exp, n_used, &self.route_status, bt);
        rec.barrier();
        if let (Some((buf, _)), 1) = (&self.trace, bt) {
            let off = (il as u64).checked_mul(32).ok_or_else(|| EngineError::Backend("trace offset".into()))?;
            if n_used == 8 && off.checked_add(32).is_some_and(|end| end <= buf.size()) {
                rec.copy_buf_region(&b.top_ids, 0, buf, off, 32);
            }
        }
        // Batched multi-slot decode rows are decode-sized: they always take the cache path below, never the
        // expert-grouped prefill path (which would copy every host-resident expert to VRAM).
        let path;
        if grouped {
            let stage = self.stage.as_ref().filter(|_| self.copies_experts(e, bt));
            path = if pre.is_some() { "async" } else if stage.is_some() { "stage" }
                else if e.in_gtt { "host_grouped" } else { "resident_grouped" };
            let (wg, wu, wd) = match (pre.or(stage), e.in_gtt) {
                (Some(st), true) if pre.is_some() => (&st[0], &st[1], &st[2]),
                (Some(st), true) => {
                    let bytes = transfer_sizes(e, st, u64::from(n_exp))?;
                    rec.copy_buf_bytes(&e.gate.buf, &st[0], bytes[0]);
                    rec.copy_buf_bytes(&e.up.buf, &st[1], bytes[1]);
                    (&st[0], &st[1], &st[2])
                }
                _ => (&e.gate.buf, &e.up.buf, &e.down.buf),
            };
            rec.moe_group(&b.top_ids, &b.moe_list, bt * n_used, n_exp, bt);
            rec.barrier();
            let list = Some(&b.moe_list);
            // Stage the down experts alongside the gate/up matmuls; the barrier after gate/up synchronises it.
            if let (Some(st), true, None) = (stage, e.in_gtt, pre) {
                rec.copy_buf_bytes(&e.down.buf, &st[2], e.d_slice * n_exp as u64);
            }
            if !rec.qmm_grouped(
                e.gate.ty, wg, 0, e.g_slice, &b.mixed, 0, ne, n_used, bt, &b.e_gate, 0, e.gate.k, e.gate.m, n_exp, list, bt,
            ) { return Err(EngineError::Backend("grouped recording failed".into())); }
            if !rec.qmm_grouped(
                e.up.ty, wu, 0, e.u_slice, &b.mixed, 0, ne, n_used, bt, &b.e_up, 0, e.up.k, e.up.m, n_exp, list, bt,
            ) { return Err(EngineError::Backend("grouped recording failed".into())); }
            rec.barrier();
            if rec
                .quantize_swiglu_q8(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, n_ffe, bt * n_used, e.down.ty, false)
                .is_none()
            {
                rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
                rec.barrier();
            }
            if !rec.qmm_grouped(
                e.down.ty,
                wd,
                0,
                e.d_slice,
                &b.e_act,
                0,
                n_ffe,
                1,
                bt * n_used,
                &b.e_tmp,
                0,
                e.down.k,
                e.down.m,
                n_exp,
                list,
                bt,
            ) { return Err(EngineError::Backend("grouped recording failed".into())); }
        } else {
            // Host-resident layers with a cache serve short batches from VRAM slots (up to 32 routed ids, or up to
            // `MAX_IDS_LIMIT` for the batched multi-slot decode where one pass covers several rows).
            let max_ids = if multi {
                crate::expert_cache::MAX_IDS_LIMIT
            } else {
                crate::expert_cache::MAX_IDS
            };
            let cached = e.cache.as_ref().filter(|c| (bt * n_used) as usize <= max_ids.min(c.slots as usize));
            if let Some(l) = sh {
                Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
            }
            path = if cached.is_some() { "cache" } else if !e.in_gtt { "resident" }
                else if e.cache.is_some() { "over_limit" } else { "host" };
            let mut sh_done = false;
            if let Some(c) = cached {
                let srcs = [&e.gate.buf, &e.up.buf, &e.down.buf];
                let sizes = [e.g_slice, e.u_slice, e.d_slice];
                // Gate and up are copied first; the down copy shares the phase of the gate/up matvecs (it is needed
                // only after the barrier that follows them).
                c.record_head(
                    rec,
                    &b.top_ids,
                    &b.cache_ids,
                    &b.cache_misses,
                    bt * n_used,
                    n_exp,
                    &srcs,
                    &sizes,
                    2,
                    |rec| {
                        if let Some(l) = sh {
                            rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
                        }
                        // Pre-quantize all `bt` rows of `mixed` in this phase so `qmv_id_batch` hits `q8_cache`
                        // after `fill_from(down)` without inserting a barrier that stalls the down copy.
                        if matches!(e.gate.ty, WType::Q4K | WType::Q5K | WType::Q6K | WType::IQ4XS | WType::Q8_0)
                            || matches!(e.up.ty, WType::Q4K | WType::Q5K | WType::Q6K | WType::IQ4XS | WType::Q8_0)
                        {
                            for t in 0..bt {
                                rec.prequantize_q8_deferred(&b.mixed, (t * ne) as u64, ne, 1);
                            }
                        }
                    },
                );
                c.fill_from(rec, &b.cache_misses, bt * n_used, &srcs, &sizes, 2);
                sh_done = true;
            }
            let (ids, wg, wu, wd) = match cached {
                Some(c) => (&b.cache_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2]),
                None => (&b.top_ids, &e.gate.buf, &e.up.buf, &e.down.buf),
            };
            for t in 0..bt {
                let y_off = (t * n_used * n_ffe) as u64;
                let x_off = (t * ne) as u64;
                rec.qmv_id_batch(
                    e.gate.ty,
                    wg,
                    ids,
                    t * n_used,
                    n_used,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_gate,
                    y_off,
                    e.gate.k,
                    e.gate.m,
                    e.g_slice,
                );
                rec.qmv_id_batch(
                    e.up.ty,
                    wu,
                    ids,
                    t * n_used,
                    n_used,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_up,
                    y_off,
                    e.up.k,
                    e.up.m,
                    e.u_slice,
                );
            }
            rec.barrier();
            if let (Some(l), false) = (sh, sh_done) {
                // Uncached layer: the shared expert's down projection ran with the gate/up matvecs.
                rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
            }
            rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
            rec.barrier();
            for t in 0..bt {
                let a_off = (t * n_used * n_ffe) as u64;
                rec.qmv_id_batch(
                    e.down.ty,
                    wd,
                    ids,
                    t * n_used,
                    n_used,
                    &b.e_act,
                    a_off,
                    n_ffe,
                    &b.e_tmp,
                    (t * n_used * ne) as u64,
                    e.down.k,
                    e.down.m,
                    e.d_slice,
                );
            }
        }
        rec.barrier();
        rec.add_scaled_id_tokens(&b.moe_up, 0, &b.e_tmp, 0, &b.top_w, ne, 0, n_used, true, bt);
        rec.barrier();
        Ok(path)
    }

    /// Runs `tokens` (at most `PB`) starting at position `pos0` through all layers; the logits and the final hidden
    /// state of the last token are produced when `want_logits`.
    fn run(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        self.check_ready()?;
        if tokens.iter().any(|&t| t as usize >= self.cpu.embedding_rows()) {
            return Err(EngineError::Admission("token outside embedding table".into()));
        }
        let inputs: Vec<Inp> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| Inp {
                emb: self.cpu.embed_row(t),
                hist_tok: t,
                rope: [(pos0 as i64 + i as i64 + self.delta) as i32; 3],
            })
            .collect();
        self.run_inputs(&inputs, pos0, want_logits)
    }

    fn reset_healthy_sequence(&mut self) -> Result<(), EngineError> {
        self.ctx.upload(&self.route_status, 0, &[0u8; 8]).map_err(be)?;
        self.pending_mtp_warm.clear();
        self.cpu.reset_recurrent()?;
        self.ctx
            .upload(&self.b.ple_hist, 0, &vec![0u8; self.b.ple_hist.size() as usize])
            .map_err(be)?;
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let z = vec![0u8; st.size() as usize];
                    self.ctx.upload(st, 0, &z).map_err(be)?;
                }
            }
        }
        Ok(())
    }

    fn run_inputs(&mut self, inputs: &[Inp], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        self.check_ready()?;
        if cfg!(feature = "polaris-fp32") && (!self.rows.is_empty() || self.vbt != 0
            || inputs.is_empty() || inputs.len() > self.pb
            || pos0.checked_add(inputs.len()).is_none_or(|end| end > self.cap)
            || std::env::var_os("OCAK_QWEN4_LAYERS").is_some())
        {
            return Err(EngineError::Unsupported("Polaris requires one full target sequence within capacity".into()));
        }
        let width = self.cpu.dims().0;
        if inputs.is_empty() || (self.rows.is_empty() && inputs.len() > self.pb) || pos0.checked_add(inputs.len()).and_then(|n| n.checked_add(8)).is_none() {
            return Err(EngineError::Admission("invalid input range".into()));
        }
        for input in inputs {
            if input.emb.len() != width || input.emb.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::Admission("invalid input embedding".into()));
            }
        }
        // A rejected grow at this point has not consumed input. Later failures
        // (including after unlend) cannot claim that guarantee.
        if self.rows.is_empty() && self.lent == 0 {
            self.reserve_context(pos0 + inputs.len(), false)?;
        }
        self.invalid = true;
        let result = self.run_inputs_inner(inputs, pos0, want_logits);
        self.invalid = result.is_err();
        result.map_err(|cause| match self.ctx.drain_failed_work() {
            Ok(()) => cause.partial(),
            Err(cleanup) => cause.with_cleanup(be(cleanup)),
        })
    }

    fn run_inputs_inner(&mut self, inputs: &[Inp], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        let mut status_bits = [u32::MAX; 2];
        let mut expected = 0u32;
        // Positions up to a few drafted tokens past the chunk may be written (verify, MTP slots). Multi-slot rows
        // live in their own sequences' caches (`forward_multi_slot` sizes those).
        let multi = !self.rows.is_empty();
        debug_assert!(!multi || (self.rows.len() == inputs.len() && want_logits && self.vbt == 0));
        if self.lent > 0 && inputs.len() <= self.pb_base {
            self.unlend()?; // the long prompt is done: the expert caches get their VRAM back
        }
        if !multi {
            self.ensure_cap(pos0 + inputs.len() + 8)?;
        }
        let tokens = inputs;
        let bt = tokens.len() as u32;
        debug_assert!(!tokens.is_empty() && tokens.len() <= self.pb);
        let t_start = std::time::Instant::now();
        let mut laps = [0f64; 8];
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let ctx = Arc::clone(&self.ctx);
        let mut res = Vec::with_capacity(tokens.len() * streams * n);
        let mut ple_embs = Vec::with_capacity(tokens.len());
        for (i, inp) in tokens.iter().enumerate() {
            if multi {
                // Each row extends its own sequence's token history (the PLE n-gram hash reads it).
                let row = self.rows[i];
                let set = self.slots[row.slot].as_mut().expect("multi-slot row without a sequence state");
                self.cpu.swap_state(&mut set.cpu);
                let e = self.cpu.begin_input(inp.hist_tok, row.pos, inp.rope);
                self.cpu.swap_state(&mut set.cpu);
                ple_embs.push(e?);
            }
            crate::qwen4_exec::check_finite(&inp.emb, "GPU embedding")?;
            if inp.emb.len() != n {
                return Err(EngineError::Unsupported("input embedding width does not match the model".into()));
            }
            for _ in 0..streams {
                res.extend_from_slice(&inp.emb);
            }
        }
        // RoPE positions of the chunk: plain split-half rotation while they are one consecutive run of equal
        // triples (all text), the multimodal kernel otherwise.
        let first = tokens[0].rope[0] as i64;
        self.chunk_rope0 = first;
        self.chunk_mrope = tokens.iter().enumerate().any(|(i, t)| t.rope != [(first + i as i64) as i32; 3]);
        let triples: Vec<i32> = tokens.iter().flat_map(|t| t.rope).collect();
        // Prefill computes the PLE embeddings of the whole chunk in one parallel pass: the n-gram table reads are
        // random and dominated by their latency, so overlapping all tokens beats one parallel region per token.
        let batch_pe: Option<Vec<f32>> = if multi {
            None
        } else {
            let hist: Vec<(u32, [i32; 3])> = tokens.iter().map(|inp| (inp.hist_tok, inp.rope)).collect();
            self.cpu.begin_inputs_batch(&hist, pos0)?
        };
        laps[0] = t_start.elapsed().as_secs_f64(); // CPU: PLE gather, embeddings
                                                   // Decode-sized chunks put their small inputs into the same command buffer; prefill chunks upload them first.
        let small = bt <= 4;
        let mut pe: Vec<f32> = Vec::new();
        if self.ple_layer.is_some() {
            if let Some(flat) = batch_pe {
                pe = flat;
            } else {
                for e in &ple_embs {
                    pe.extend_from_slice(e.as_deref().unwrap_or(&[]));
                }
            }
        }
        if !small {
            ctx.upload(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples)).map_err(be)?;
            if !multi {
                ctx.upload(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples))
                    .map_err(be)?;
            }
            ctx.upload(&self.b.res, 0, bytemuck::cast_slice(&res)).map_err(be)?;
            if self.ple_layer.is_some() {
                ctx.upload(&self.b.ple_e, 0, bytemuck::cast_slice(&pe)).map_err(be)?;
            }
        }
        let lim = std::env::var("OCAK_QWEN4_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        let n_layers = self.layers.len().min(lim);
        let n_exp = self.cpu.n_expert_used().0;
        let mut ffn_in = vec![0f32; tokens.len() * n];
        let mut router = vec![0f32; tokens.len() * n_exp];
        laps[1] = t_start.elapsed().as_secs_f64(); // uploads done
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.update(&self.route_status, 0, &[0u8; 8]);
        rec.barrier();
        rec.set_defer_barriers(defer_barriers());
        if multi {
            for (row, t) in self.rows.iter().zip(triples.chunks_exact(3)) {
                let set = self.slots[row.slot].as_ref().expect("multi-slot row without a sequence state");
                rec.update(&set.pos3_all, (row.pos * 12) as u64, bytemuck::cast_slice(t));
            }
        }
        if small {
            rec.update(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples));
            if !multi {
                rec.update(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples));
            }
            rec.update(&self.b.res, 0, bytemuck::cast_slice(&res));
            if self.ple_layer.is_some() {
                rec.update(&self.b.ple_e, 0, bytemuck::cast_slice(&pe));
            }
        }
        let split_at = std::env::var("OCAK_QWEN4_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(10);
        let split_every = std::env::var("OCAK_QWEN4_PREFILL_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(8);
        // Prefill chunks over host-resident layers: the copy queue stages the experts of host layer k into set k % 2,
        // only after the previous reader of a bank has a queue receipt.
        let host: Vec<usize> = match (&self.stage, &self.stage2) {
            (Some(_), Some(_))
                if !small && !multi && ctx.has_copy_queue() && rec.can_split() && self.layers.iter().all(|l| l.exp.is_some()) =>
            {
                // A chunk that stops after the last mixer never runs that layer's experts: no copy for it.
                let ffn_layers = if !want_logits && self.collect_from.is_none() {
                    n_layers - 1
                } else {
                    n_layers
                };
                (0..ffn_layers)
                    .filter(|&il| self.layers[il].exp.as_ref().is_some_and(|e| self.copies_experts(e, bt)))
                    .collect()
            }
            _ => Vec::new(),
        };
        let stage_sets: [Option<&[Buffer; 3]>; 2] = [self.stage.as_ref(), self.stage2.as_ref()];
        let mut staged = Vec::with_capacity(host.len());
        if !host.is_empty() {
            rec.stage_banks([stage_sets[0].unwrap(), stage_sets[1].unwrap()]).map_err(be)?;
            for (k, &il) in host.iter().enumerate() {
                let e = self.layers[il].exp.as_ref().expect("host layer");
                let st = stage_sets[k % 2].expect("staging set");
                let [gate, up, down] = transfer_sizes(e, st, n_exp as u64)?;
                staged.push([(&e.gate.buf, gate), (&e.up.buf, up), (&e.down.buf, down)]);
            }
            for (k, &batch) in staged.iter().take(2).enumerate() {
                rec.stage_copy(k, batch).map_err(be)?;
            }
        }
        let mut host_k = 0usize;
        let fanout = self.cpu.n_expert_used().1;
        let count = tokens.len() * fanout;
        let pitch = route_stride(count).ok_or_else(|| EngineError::Backend("trace geometry".into()))?;
        let mut captured = Vec::new();
        // True while the previous layer's routed experts came from the CPU and still have to be folded in.
        let mut pending_cpu = false;
        let (nn, st) = (n as u32, streams as u32);
        let mut lin_idx = 0usize;
        let mut full_idx = 0usize;
        for il in 0..n_layers {
            let l = &self.layers[il];
            if small && il == split_at && split_at > 0 {
                // The GPU starts on the first layers while the rest is still being recorded.
                rec.split().map_err(be)?;
            } else if !small && il > 0 && il % split_every == 0 {
                // A full prefill chunk is one long GPU job; amdgpu kills jobs that run past its hang timeout (2 s by
                // default), which a 2048-token chunk deep into a long prompt can reach on mid-range cards (issue #8).
                if rec.can_split() {
                    rec.split().map_err(be)?;
                } else {
                    // Profiling, or a driver without push descriptors.
                    rec.finish_and_wait().map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                }
            }
            if pending_cpu {
                rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                rec.barrier();
                pending_cpu = false;
            }
            if let Some(p) = &l.ple {
                if multi {
                    self.rec_ple_rows(&mut rec, p);
                } else {
                    self.rec_ple(&mut rec, p, bt);
                }
            }
            self.rec_hc_mix(&mut rec, &l.hc_attn, &self.b.inj_a, bt);
            match &l.mixer {
                GMixer::Linear { .. } if multi => self.rec_linear_rows(&mut rec, l, lin_idx),
                GMixer::Linear { .. } => {
                    let snap = self.ver.as_ref().filter(|_| self.vbt >= 2).map(|v| &v.snaps[lin_idx]);
                    self.rec_linear(&mut rec, l, bt, snap)
                }
                GMixer::Full { .. } if multi => self.rec_full_rows(&mut rec, l, full_idx),
                GMixer::Full { .. } => self.rec_full(&mut rec, l, pos0, bt, self.chunk_rope0 as u32, self.chunk_mrope),
            }
            match &l.mixer {
                GMixer::Linear { .. } => lin_idx += 1,
                GMixer::Full { .. } => full_idx += 1,
            }
            rec.hc_combine_batch(&self.b.res, &self.b.block, &self.b.inj_a, nn, st, bt);
            rec.barrier();
            if il + 1 == n_layers && !want_logits && self.collect_from.is_none() {
                break; // nothing after the last mixer feeds the state
            }
            self.rec_hc_mix(&mut rec, &l.hc_ffn, &self.b.inj_f, bt);
            let fused = bt == 1 && l.exp.is_some();
            if fused {
                self.rec_ffn_in(&mut rec, l, bt);
            } else {
                self.rec_ffn_dense(&mut rec, l, bt);
            }
            match &l.exp {
                Some(e) => {
                    let mut dependency = None;
                    let pre = if host.get(host_k) == Some(&il) {
                        // The part from here waits for this layer's copy and, once done, frees its set.
                        rec.split().map_err(be)?;
                        if host_k > 0 && host_k + 1 < host.len() {
                            rec.stage_copy((host_k + 1) % 2, staged[host_k + 1]).map_err(be)?;
                        }
                        dependency = Some(rec.consume_stage(host_k % 2).map_err(be)?);
                        Some(stage_sets[host_k % 2].expect("staging set"))
                    } else {
                        None
                    };
                    let path = self.rec_routed(&mut rec, e, bt, il, fused.then_some(l), pre, multi)?;
                    if let Some((_, _, buf)) = &self.capture {
                        let off = (il * pitch * 4) as u64;
                        let len = (4 * count) as u64;
                        rec.copy_buf_region(&self.b.top_ids, 0, buf, off, len);
                        if path == "cache" {
                            rec.copy_buf_region(&self.b.cache_ids, 0, buf, off + len, len);
                            rec.copy_buf_region(&self.b.cache_misses, 0, buf, off + 2 * len, 4 + 2 * len);
                        }
                        captured.push(RouteLayer {
                            layer: il, path, slots: e.cache.as_ref().map_or(0, |c| c.slots),
                            slices: [e.g_slice, e.u_slice, e.d_slice], dependency,
                            ids: Vec::new(), mapped: Vec::new(), fills: Vec::new(),
                        });
                    }
                    expected = expected.checked_add(bt).ok_or_else(|| EngineError::Backend("route count overflow".into()))?;
                    if pre.is_some() {
                        host_k += 1;
                    }
                    rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                    rec.barrier();
                }
                None => {
                    rec.finish_and_read(&mut [
                        (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut ffn_in)),
                        (&self.b.router, 0, bytemuck::cast_slice_mut(&mut router)),
                    ])
                    .map_err(be)?;
                    let moe = self.cpu.ffn_routed_batch(il, &ffn_in, &router, tokens.len())?;
                    ctx.upload(&self.b.moe_up, 0, bytemuck::cast_slice(&moe)).map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                    pending_cpu = true;
                }
            }
        }
        if pending_cpu {
            rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
            rec.barrier();
        }
        let hw = (st * nn) as usize; // floats of one 4-stream residual row
        if multi {
            // Multi-slot step: head and logits for every row.
            let nv = self.n_vocab;
            let lb = self.row_logits_buf.as_ref().expect("multi-slot scratch");
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, bt);
            Self::mm(&mut rec, &self.output, 0, self.output.m, &self.b.mixed, lb, bt);
            rec.barrier();
            let mut lg = std::mem::take(&mut self.row_logits);
            lg.resize(bt as usize * nv, 0.0);
            rec.finish_and_read(&mut [(lb, 0, bytemuck::cast_slice_mut(&mut lg)),
                (&self.route_status, 0, bytemuck::cast_slice_mut(&mut status_bits))]).map_err(be)?;
            check_receipt(status_bits, expected)?;
            crate::qwen4_exec::check_finite(&lg, "slot logits")?;
            self.row_logits = lg;
            return Ok(());
        }
        if self.vbt >= 2 {
            // Verify chunk: head and logits for every row (batched), plus the residual rows for the MTP head.
            let nv = self.n_vocab;
            let v = self.ver.as_ref().expect("verify state");
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, bt);
            let o = &self.output;
            Self::mm(&mut rec, o, 0, o.m, &self.b.mixed, &v.vlogits, bt);
            rec.barrier();
            for r in 0..bt {
                rec.argmax_at(&v.vlogits, r as u64 * nv as u64, &v.vargmax, r, nv as u32);
            }
            rec.barrier();
            let mut lg = vec![0f32; if self.vlogits_out { bt as usize * nv } else { 0 }];
            let mut am = vec![0u32; bt as usize];
            let mut rows = vec![0f32; bt as usize * hw];
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = vec![
                (&v.vargmax, 0, bytemuck::cast_slice_mut(&mut am)),
                (&self.b.res, 0, bytemuck::cast_slice_mut(&mut rows)),
            ];
            if self.vlogits_out {
                reads.push((&v.vlogits, 0, bytemuck::cast_slice_mut(&mut lg)));
            }
            reads.push((&self.route_status, 0, bytemuck::cast_slice_mut(&mut status_bits)));
            rec.finish_and_read(&mut reads).map_err(be)?;
            check_receipt(status_bits, expected)?;
            crate::qwen4_exec::check_finite(&lg, "verify logits")?;
            crate::qwen4_exec::check_finite(&rows, "verify residual")?;
            self.vout = (lg, am, rows);
            return Ok(());
        }
        let mut evidence = Vec::<u32>::new();
        let mut collected_rows: Option<(usize, Vec<f32>)> = None;
        if let Some(from) = self.collect_from.filter(|&f| f < bt as usize) {
            // Prefill tail for the MTP drafter: copy the residual rows `from..bt` into `e_tmp` (dead after the
            // layer loop), saving the 32 MiB a dedicated `rows_buf` would keep allocated.
            let cnt = bt as usize - from;
            rec.copy(&self.b.res, (from * hw) as u64, &self.b.e_tmp, 0, (cnt * hw) as u32);
            rec.barrier();
            collected_rows = Some((cnt, vec![0f32; cnt * hw]));
        }
        if want_logits {
            // Only the last token needs the head: move its residual into slot 0 and mix that single row.
            if bt > 1 {
                rec.copy(&self.b.res, ((bt - 1) * st * nn) as u64, &self.b.res, 0, st * nn);
                rec.barrier();
            }
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, 1);
            let o = &self.output;
            rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
            rec.barrier();
            laps[6] = t_start.elapsed().as_secs_f64(); // everything recorded
            let mut tr_ids = [0u32; 64 * 8];
            if self.want_h {
                self.h_last.resize(hw, 0.0);
            }
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = vec![
                (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut self.hidden)),
                (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.logits)),
            ];
            if let (Some((buf, _)), 1) = (&self.trace, bt) {
                reads.push((buf, 0, bytemuck::cast_slice_mut(&mut tr_ids)));
            }
            if self.want_h {
                reads.push((&self.b.res, 0, bytemuck::cast_slice_mut(&mut self.h_last)));
            }
            if let Some((_, rows)) = &mut collected_rows {
                reads.push((&self.b.e_tmp, 0, bytemuck::cast_slice_mut(rows)));
            }
            reads.push((&self.route_status, 0, bytemuck::cast_slice_mut(&mut status_bits)));
            if let Some((_, _, buf)) = &self.capture {
                let words = captured.len() * pitch;
                let used: u64 = reads.iter().map(|r| (r.2.len() as u64).next_multiple_of(16)).sum();
                if words > 0 && (words as u64 * 4).next_multiple_of(16) <= rec.inline_read_capacity().saturating_sub(used) {
                    evidence.resize(words, 0);
                    reads.push((buf, 0, bytemuck::cast_slice_mut(&mut evidence)));
                }
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
            check_receipt(status_bits, expected)?;
            crate::qwen4_exec::check_finite(&self.logits[..self.n_vocab], "GPU head")?;
            crate::qwen4_exec::check_finite(&self.hidden, "GPU hidden")?;
            if let Some((_, rows)) = collected_rows.take() {
                self.collected = rows;
            }
            if let (Some((_, f)), 1) = (&mut self.trace, bt) {
                use std::io::Write;
                for il in 0..n_layers {
                    let ids = &tr_ids[il * 8..il * 8 + 8];
                    let _ = writeln!(f, "{} {}", il, ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
                }
                let _ = f.flush();
            }
            laps[7] = t_start.elapsed().as_secs_f64(); // GPU ran the rest, logits read back
            if let (Some((acc, cnt)), 1) = (&mut self.prof, bt) {
                for i in 0..8 {
                    acc[i] += laps[i];
                }
                *cnt += 1;
                if *cnt % 32 == 0 {
                    let n_exp_cfg = self.cpu.n_expert_used().0;
                    let (mut hits, mut misses) = (0u64, 0u64);
                    for l in &self.layers {
                        if let Some(c) = l.exp.as_ref().and_then(|e| e.cache.as_ref()) {
                            let Some([prior, fills, dup]) = c.stats(&self.ctx, n_exp_cfg).filter(|v| !v.contains(&u32::MAX)) else {
                                (hits, misses) = (0, 0);
                                break;
                            };
                            hits += u64::from(prior);
                            misses += u64::from(fills) + u64::from(dup);
                        }
                    }
                    if hits + misses > 0 {
                        eprintln!(
                            "expert cache: {:.1}% hits ({hits} hits, {misses} misses)",
                            hits as f64 * 100.0 / (hits + misses) as f64
                        );
                    }
                    let a = |i: usize| acc[i] / *cnt as f64 * 1e3;
                    let (d, bar) = (
                        ocak_vk::DISPATCHES.swap(0, std::sync::atomic::Ordering::Relaxed),
                        ocak_vk::BARRIERS.swap(0, std::sync::atomic::Ordering::Relaxed),
                    );
                    eprintln!("dispatches/token {:.0}, barriers/token {:.0}", d as f64 / 32.0, bar as f64 / 32.0);
                    eprintln!(
                        "prof/token ms: cpu-embed {:.2} | upload {:.2} | record {:.2} | gpu+readback {:.2} | total {:.2}",
                        a(0),
                        a(1) - a(0),
                        a(6) - a(1),
                        a(7) - a(6),
                        a(7)
                    );
                }
            }
            if std::env::var("OCAK_QWEN4_TOP").is_ok() {
                let l = &self.logits;
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + l.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top: Vec<String> = idx[..6].iter().map(|&i| format!("{i}:{:.3}", l[i] - lse)).collect();
                eprintln!("TOP pos={} {}", pos0 + tokens.len() - 1, top.join(" "));
                let h = &self.hidden;
                eprintln!("HID l2={:.4} {:?}", h.iter().map(|v| v * v).sum::<f32>().sqrt(), &h[..6]);
            }
        } else {
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::new();
            if let Some((_, rows)) = &mut collected_rows {
                reads.push((&self.b.e_tmp, 0, bytemuck::cast_slice_mut(rows)));
            }
            reads.push((&self.route_status, 0, bytemuck::cast_slice_mut(&mut status_bits)));
            if let Some((_, _, buf)) = &self.capture {
                let words = captured.len() * pitch;
                let used: u64 = reads.iter().map(|r| (r.2.len() as u64).next_multiple_of(16)).sum();
                if words > 0 && (words as u64 * 4).next_multiple_of(16) <= rec.inline_read_capacity().saturating_sub(used) {
                    evidence.resize(words, 0);
                    reads.push((buf, 0, bytemuck::cast_slice_mut(&mut evidence)));
                }
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
            check_receipt(status_bits, expected)?;
            if let Some((_, rows)) = collected_rows.take() {
                self.collected = rows;
            }
        }
        if let Some((cfg, end, _)) = &mut self.capture {
            let frame = (|| {
                if evidence.is_empty() || n_layers != self.layers.len() || fanout == 0
                    || fanout > n_exp || n_exp > 256 || captured.len().checked_mul(pitch)? != evidence.len()
                    || tokens.len().checked_mul(fanout)? != count { return None; }
                for (layer, raw) in captured.iter_mut().zip(evidence.chunks_exact(pitch)) {
                    layer.decode(raw, count, n_exp)?;
                    for row in layer.ids.chunks_exact(fanout) {
                        if row.iter().enumerate().any(|(i,id)| row[..i].contains(id)) { return None; }
                    }
                }
                Some(Frame {
                    schema: "pe.routes/1", key: cfg.key.clone(), generation: cfg.generation,
                    uuid: ctx.physical_uuid(), heap: self.admission.as_ref()?.heap,
                    ordinal: end.attempted, position: pos0, rows: tokens.len(), fanout, experts: n_exp,
                    head: want_logits, layers: captured,
                })
            })();
            end.publish(&cfg.tx, frame);
        }
        Ok(())
    }
}

impl Executor for Qwen4VkExec {
    fn begin_capture(&mut self, cfg: Capture) -> Result<(), EngineError> {
        self.check_ready()?;
        let reject = || EngineError::Admission("route capture needs fixed GPU layers and explicit headroom".into());
        let plan = self.admission.as_ref().ok_or_else(reject)?;
        if self.capture.is_some() || self.trace.is_some() || self.layers.iter().any(|l| l.exp.is_none())
            || plan.uuid == [0;16] || self.pb == 0 || !cfg!(feature = "polaris-fp32") {
            return Err(reject());
        }
        let count = self.pb.checked_mul(self.cpu.n_expert_used().1).ok_or_else(reject)?;
        let words = route_stride(count).and_then(|v| v.checked_mul(self.layers.len())).ok_or_else(reject)?;
        let bytes = words.checked_mul(4).ok_or_else(reject)?.max(16) as u64;
        let free = plan.room().and_then(|n| n.checked_sub(plan.planned_experts)).ok_or_else(reject)?;
        if bytes > free.min(cfg.max_device_bytes) { return Err(reject()); }
        let buf = zeros(&self.ctx, words)?;
        self.capture = Some((cfg, Closure { allocation: bytes, ..Closure::default() }, buf));
        Ok(())
    }

    fn end_capture(&mut self) -> Option<Closure> {
        self.capture.take().map(|(_, end, _)| end)
    }

    fn discard_sequence(&mut self) -> Result<bool, EngineError> {
        self.check_ready()?;
        if self.mtp.is_some() || !self.rows.is_empty() || self.vbt != 0
            || self.lent != 0 || self.collect_from.is_some() || self.want_h {
            return Ok(false);
        }
        self.reset_recurrent()?;
        self.delta = 0;
        Ok(true)
    }

    fn admission(&self) -> Option<&crate::placement_cost::Admission> { self.admission.as_ref() }
    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        let n = self.cpu.n_expert_used().0;
        let mut t = crate::expert_cache::CacheTotals::default();
        let mut any = false;
        for c in self.layers.iter().filter_map(|l| l.exp.as_ref().and_then(|e| e.cache.as_ref())) {
            c.add_to(&mut t, &self.ctx, n);
            any = true;
        }
        any.then_some(t)
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.cap)
    }
    fn reserve_context(&mut self, tokens: usize, fresh: bool) -> Result<(), EngineError> {
        self.check_ready()?;
        let want = self.tier_for(tokens.checked_add(8).ok_or_else(|| EngineError::Admission("capacity overflow".into()))?);
        let result = self.reserve_tier(want, fresh);
        if let Err(err) = result {
            if matches!(err, EngineError::Admission(_)) { return Err(err); }
            self.invalid = true;
            return Err(err.partial());
        }
        Ok(())
    }
    fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        // close_slot / abort_pending free their sequence state before the batch drains.
        // A remaining slot still owns KV; never force it out of slot mode.
        if !self.shrink_on || self.cap <= self.cap_base || self.slot_mode() {
            return None;
        }
        let base = self.tier_for(8); // same target as reserve_context(0, true)
        let grace_ms = idle_grace_ms(std::env::var("OCAK_QWEN4_IDLE_SHRINK_MS").ok().as_deref());
        (self.cap > base && grace_ms != 0).then_some((base, grace_ms))
    }
    fn check_ready(&self) -> Result<(), EngineError> {
        self.ctx.check_health().map_err(be)?;
        if self.invalid {
            return Err(EngineError::Rebuild("discard engine before using cached state".into()));
        }
        Ok(())
    }

    fn name(&self) -> String {
        "Vulkan (qwen4exp)".into()
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        self.check_ready()?;
        if cfg!(feature = "polaris-fp32") {
            return Ok(false);
        }
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, || None);
        }
        if self.slots[id].is_some() {
            return Ok(true);
        }
        match self.new_seq(slot_cap0().min(self.max_ctx)) {
            Ok(set) => {
                if set.gtt {
                    eprintln!("ocak: qwen4exp slot {id} state is in GTT (VRAM full): its attention will be slower");
                }
                self.slots[id] = Some(set);
                Ok(true)
            }
            Err(e) => {
                eprintln!("ocak: qwen4exp slot {id} state not allocated: {e}");
                Ok(false)
            }
        }
    }

    // Saving and loading exchange buffer handles: `save` after a slot's prefill hands it the working set (and the
    // fresh set it was allocated with becomes the working one), `load` / `save` around a single-slot step swap its
    // set in and back out.
    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.check_ready()?;
        let mut set = self
            .slots
            .get_mut(id)
            .and_then(Option::take)
            .ok_or_else(|| EngineError::Backend(format!("qwen4exp slot {id} not allocated")))?;
        self.swap_seq(&mut set);
        self.slots[id] = Some(set);
        Ok(())
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.slot_state_save(id)
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        self.check_ready()?;
        if len == 0 || len > self.cap {
            return Ok(false);
        }
        let cap = len.next_multiple_of(16);
        if !crate::gpu_mem::host_has_room(self.parked_seq_bytes(cap)) {
            return Ok(false);
        }
        let Ok(mut set) = self.new_seq_in(cap, true, None) else {
            return Ok(false);
        };
        self.copy_seq(&set, true)?;
        set.cpu = self.cpu.state_clone();
        if self.parked.len() <= id {
            self.parked.resize_with(id + 1, || None);
        }
        self.parked[id] = Some((len, set));
        Ok(true)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        self.check_ready()?;
        let Some((len, set)) = self.parked.get_mut(id).and_then(Option::take) else {
            return Ok(false);
        };
        self.invalid = true;
        let result = (|| -> Result<_, EngineError> {
            self.ensure_cap(len + 1)?;
            self.copy_seq(&set, false)?;
            let mut cpu = set.cpu;
            self.cpu.swap_state(&mut cpu);
            self.pending_mtp_warm.clear();
            Ok(true)
        })();
        self.invalid = result.is_err();
        result.map_err(|cause| match self.ctx.drain_failed_work() {
            Ok(()) => cause.partial(),
            Err(cleanup) => cause.with_cleanup(be(cleanup)),
        })
    }

    fn drop_parked(&mut self, id: usize) {
        if let Some(p) = self.parked.get_mut(id) {
            *p = None;
        }
    }

    fn parked_bytes(&self) -> u64 {
        self.parked
            .iter()
            .flatten()
            .map(|(_, s)| {
                let b = |x: &Buffer| x.size();
                s.full
                    .iter()
                    .map(|(kv, ix)| b(kv) + ix.as_ref().map_or(0, |(r, p)| b(r) + b(p)))
                    .chain(s.lin.iter().map(|(c, m)| b(c) + b(m)))
                    .sum::<u64>()
                    + b(&s.pos3_all)
                    + b(&s.ple_hist)
            })
            .sum()
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(s) = self.slots.get_mut(id) {
            *s = None;
        }
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        self.check_ready()?;
        if steps.is_empty() || steps.iter().any(|s| !matches!(self.slots.get(s.rec_slot), Some(Some(_)))) {
            return Ok(None);
        }
        for s in steps {
            self.ensure_slot_cap(s.rec_slot, s.pos.checked_add(8).ok_or_else(|| EngineError::Admission("slot length overflow".into()))?)?;
        }
        self.ensure_row_scratch()?;
        let nv = self.n_vocab;
        let mut out = Vec::with_capacity(steps.len());
        // The VRAM expert caches of host-resident layers serve up to `MAX_IDS_LIMIT` routed ids per step, limited by
        // the smallest cache's slot count: a group wider than that would read those layers' experts over PCIe
        // (8 rows uncached: ~170 ms per step instead of ~2 x 22 ms). Without any cache, keep the 32-id grouping.
        let n_used = self.cpu.n_expert_used().1.max(1);
        let cache_slots = self
            .layers
            .iter()
            .filter_map(|l| l.exp.as_ref()?.cache.as_ref())
            .map(|c| c.slots as usize)
            .min()
            .unwrap_or(crate::expert_cache::MAX_IDS);
        let max_ids = crate::expert_cache::MAX_IDS_LIMIT.min(cache_slots);
        let group_rows = (max_ids / n_used).clamp(1, MAX_ROWS.min(self.pb));
        for group in steps.chunks(group_rows) {
            self.rows = group
                .iter()
                .map(|s| RowSeq {
                    slot: s.rec_slot,
                    pos: s.pos,
                    rope: (s.pos as i64 + s.rope_delta) as i32,
                })
                .collect();
            let inputs: Vec<Inp> = group
                .iter()
                .zip(&self.rows)
                .map(|(s, r)| Inp {
                    emb: self.cpu.embed_row(s.token),
                    hist_tok: s.token,
                    rope: [r.rope; 3],
                })
                .collect();
            let r = self.run_inputs(&inputs, 0, true);
            self.rows.clear();
            r?;
            out.extend(self.row_logits.chunks_exact(nv).take(group.len()).map(<[f32]>::to_vec));
        }
        Ok(Some(out))
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.check_ready()?;
        self.invalid = true;
        let result = self.reset_healthy_sequence();
        self.invalid = result.is_err();
        result.map_err(EngineError::partial)
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.want_h = out.hidden && out.logits;
        let r = self.run(&[token], pos, out.logits);
        self.want_h = false;
        r
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        if std::env::var("OCAK_QWEN4_NOBATCH").is_ok() {
            for (i, &t) in tokens.iter().enumerate() {
                self.run(&[t], pos0 + i, out.logits && i + 1 == tokens.len())?;
            }
            return Ok(());
        }
        let lent = self.lend_for(tokens.len())?;
        let mut at = 0;
        let mut r = Ok(());
        while at < tokens.len() {
            let end = (at + self.pb).min(tokens.len());
            let last = end == tokens.len();
            self.want_h = last && out.hidden && out.logits;
            r = self.run(&tokens[at..end], pos0 + at, last && out.logits);
            self.want_h = false;
            if r.is_err() {
                break;
            }
            at = end;
        }
        if lent && r.is_err() {
            self.unlend()?;
        }
        r
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self.verify(tokens, pos0, true)?.then(|| self.verify_rows()))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self
            .verify(tokens, pos0, false)?
            .then(|| (self.vout.1.clone(), self.verify_rows().1)))
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, true)? {
            return Ok(None);
        }
        let (mut l, mut h) = self.verify_rows();
        let (l1, h1) = (l.pop().unwrap(), h.pop().unwrap());
        Ok(Some(([l.pop().unwrap(), l1], [h.pop().unwrap(), h1])))
    }

    fn forward_verify2_argmax(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, false)? {
            return Ok(None);
        }
        let mut h = self.verify_rows().1;
        let h1 = h.pop().unwrap();
        Ok(Some(([self.vout.1[0], self.vout.1[1]], [h.pop().unwrap(), h1])))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    /// State after verified token `k` (0-based): DeltaNet conv/SSM from the snapshots, the PLE history rebuilt from the
    /// chunk's normalized vectors. Nothing to do when `k` is the last verified token.
    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        self.check_ready()?;
        let bt = self.vout.1.len();
        if k >= bt { return Err(EngineError::Admission("rollback outside verification".into())); }
        if k + 1 == bt {
            return Ok(());
        }
        let Some(v) = self.ver.as_ref() else {
            return Err(EngineError::Unsupported("no verify state".into()));
        };
        // The CPU history still holds the rejected verify tokens; an export before the next forward must not see them.
        self.invalid = true;
        let result = (|| -> Result<_, EngineError> {
            self.cpu.cpu_drop_last(bt - k - 1);
            let mut rec = self.ctx.try_begin().map_err(be)?;
            let mut li = 0;
            for l in &self.layers {
                if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                    let (cs, ss) = (conv_state.size(), ssm_state.size());
                    rec.copy_buf_region(&v.snaps[li].0, k as u64 * cs, conv_state, 0, cs);
                    rec.copy_buf_region(&v.snaps[li].1, k as u64 * ss, ssm_state, 0, ss);
                    li += 1;
                }
            }
            if self.ple_layer.is_some() {
                let (n, streams, _, _, _, _) = self.cpu.dims();
                let rb = (n * streams * 4) as u64;
                let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as u64;
                let m = k as u64 + 1; // chunk rows kept
                let b = &self.b;
                if m >= hl {
                    rec.copy_buf_region(&b.ple_nrm, (m - hl) * rb, &b.ple_hist, 0, hl * rb);
                } else {
                    let keep = (hl - m) * rb;
                    rec.copy_buf_region(&v.ple_snap, m * rb, &b.ple_tmp, 0, keep);
                    rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
                    rec.copy_buf_region(&b.ple_nrm, 0, &b.ple_hist, keep, m * rb);
                }
            }
            rec.finish_and_wait().map_err(be)
        })();
        self.invalid = result.is_err();
        result.map_err(|cause| match self.ctx.drain_failed_work() {
            Ok(()) => cause.partial(),
            Err(cleanup) => cause.with_cleanup(be(cleanup)),
        })
    }

    fn native_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        self.check_ready()?;
        self.invalid = true;
        let result = self.mtp_draft_step(h, token, pos);
        self.invalid = result.is_err();
        result.map_err(|cause| match self.ctx.drain_failed_work() {
            Ok(()) => cause.partial(),
            Err(cleanup) => cause.with_cleanup(be(cleanup)),
        })
    }

    fn mtp_warm(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        self.mtp_warm_rows(hs, tokens, pos0)
    }

    fn max_verify_drafts(&self) -> usize {
        if cfg!(feature = "polaris-fp32") { 0 } else { 3 }
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        if cfg!(feature = "polaris-fp32") {
            return 0;
        }
        // Allocated now, sized for the drafts the engine will use, so a shortage turns speculation off at load
        // instead of pushing buffers out of VRAM at the first verify.
        self.ver_cap = want_drafts.clamp(1, 3);
        if let Err(e) = self.ensure_ver(self.ver_cap) {
            eprintln!("ocak: qwen4exp verify state not allocated ({e}); speculation off");
            self.ver_cap = 0;
        }
        self.ver_cap
    }

    fn mtp_hidden(&self) -> &[f32] {
        &self.h_last
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let total = tokens.len();
        let hw = {
            let (n, streams, _, _, _, _) = self.cpu.dims();
            n * streams
        };
        let from = total.saturating_sub(tail);
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); total];
        let lent = self.lend_for(total)?;
        let mut at = 0;
        let mut r = Ok(());
        while at < total {
            let end = (at + self.pb).min(total);
            let last = end == total;
            self.collect_from = (end > from).then(|| from.max(at) - at);
            self.want_h = last;
            r = self.run(&tokens[at..end], pos0 + at, last);
            let f = self.collect_from.take();
            self.want_h = false;
            if r.is_err() {
                break;
            }
            if let Some(f) = f {
                for (i, row) in self.collected.chunks(hw).enumerate() {
                    rows[at + f + i] = row.to_vec();
                }
            }
            at = end;
        }
        if lent && r.is_err() {
            self.unlend()?;
        }
        r.map(|()| rows)
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb_base
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.delta = delta;
        self.cpu.set_delta(delta);
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.forward_image_batch(&[embd], &[deepstack.to_vec()], pos, &[rope], page_table, out)
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        _deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        _page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        if embds.len() != rope.len() || embds.is_empty() {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        let hist = self.cpu.image_token();
        let mut at = 0;
        while at < embds.len() {
            let end = (at + self.pb).min(embds.len());
            let inputs: Vec<Inp> = (at..end)
                .map(|i| Inp {
                    emb: embds[i].to_vec(),
                    hist_tok: hist,
                    rope: rope[i],
                })
                .collect();
            self.run_inputs(&inputs, pos0 + at, end == embds.len() && out.logits)?;
            at = end;
        }
        Ok(())
    }

    /// Whole-sequence state for prefix reuse: token history, PLE conv history, DeltaNet conv/SSM states.
    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        self.check_ready()?;
        let (toks, _) = self.cpu.cpu_snapshot();
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let mut hist = vec![0f32; if self.ple_layer.is_some() { hl * streams * n } else { 0 }];
        if !hist.is_empty() {
            self.ctx
                .download(&self.b.ple_hist, 0, bytemuck::cast_slice_mut(&mut hist))
                .map_err(be)?;
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&toks));
        out.extend_from_slice(&(hist.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&hist));
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let at = out.len();
                    out.resize(at + st.size() as usize, 0u8);
                    self.ctx.download(st, 0, &mut out[at..]).map_err(be)?;
                }
            }
        }
        Ok(Some(out))
    }

    fn import_linear_prefix(&mut self, data: &[u8], prefix: &[u32]) -> Result<bool, EngineError> {
        self.check_ready()?;
        if !matches_prefix(data, prefix) { return Ok(false); }
        self.import_linear_state(data)
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.check_ready()?;
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let history = if self.ple_layer.is_some() {
            let (kernel,dilation) = self.ple_conv;
            (kernel as usize).checked_sub(1).and_then(|k| k.checked_mul(dilation as usize))
                .and_then(|k| k.checked_mul(streams)).and_then(|k| k.checked_mul(n))
        } else { Some(0) };
        let need = self.layers.iter().try_fold(0usize, |acc,l| match &l.mixer {
            GMixer::Linear { conv_state, ssm_state, .. } =>
                acc.checked_add(usize::try_from(conv_state.size()).ok()?)?.checked_add(usize::try_from(ssm_state.size()).ok()?),
            _ => Some(acc),
        });
        let (Some(history),Some(need)) = (history,need) else { return Ok(false) };
        let Some((toks,hist,mut at)) = decode_snapshot(data, self.cap, self.n_vocab, history, need) else {
            return Ok(false);
        };
        self.invalid = true;
        let result = (|| -> Result<_, EngineError> {
            self.pending_mtp_warm.clear();
            for l in &self.layers {
                if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                    for st in [conv_state, ssm_state] {
                        let sz = st.size() as usize;
                        self.ctx.upload(st, 0, &data[at..at + sz]).map_err(be)?;
                        at += sz;
                    }
                }
            }
            if !hist.is_empty() {
                self.ctx.upload(&self.b.ple_hist, 0, bytemuck::cast_slice(&hist)).map_err(be)?;
            }
            self.cpu.cpu_restore(toks, &[]);
            Ok(true)
        })();
        self.invalid = result.is_err();
        result.map_err(|cause| match self.ctx.drain_failed_work() {
            Ok(()) => cause.partial(),
            Err(cleanup) => cause.with_cleanup(be(cleanup)),
        })
    }

    fn logits(&self) -> &[f32] {
        &self.logits[..self.n_vocab]
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::{Executor, Out};

    #[test]
    fn idle_grace_defaults_and_zero_override() {
        assert_eq!(idle_grace_ms(None), 30_000);
        assert_eq!(idle_grace_ms(Some("invalid")), 30_000);
        assert_eq!(idle_grace_ms(Some(" 0 ")), 0);
        assert_eq!(idle_grace_ms(Some("1500")), 1500);
    }

    fn model() -> Option<Arc<GgufFile>> {
        let p = std::env::var("OCAK_QWEN4_TEST_MODEL").ok()?;
        Some(Arc::new(GgufFile::open(p).ok()?))
    }

    fn argmax(l: &[f32]) -> usize {
        (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
    }

    /// Largest difference over the 16 highest logits of `b` (the full-vocabulary maximum is dominated by noise on
    /// tokens that never matter).
    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        let mut idx: Vec<usize> = (0..b.len()).collect();
        idx.sort_by(|&x, &y| b[y].total_cmp(&b[x]));
        idx[..16].iter().map(|&i| (a[i] - b[i]).abs()).fold(0.0, f32::max)
    }

    /// Verify chunks reproduce sequential single-token decoding, and restoring to a rollback point leaves the state a
    /// sequential run would have (needs OCAK_QWEN4_TEST_MODEL, a GPU and several GiB).
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn verify_matches_sequential_and_rolls_back() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 2048).unwrap();
        let prompt: Vec<u32> = vec![
            760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
        ];
        let chunk: [u32; 3] = [9564, 13, 561];
        let alt: u32 = 11751;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let n = prompt.len();
        let pt: Vec<u32> = Vec::new();

        // Reference: sequential.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let mut seq = Vec::new();
        for (i, &t) in chunk.iter().enumerate() {
            ex.forward(t, n + i, &pt, out).unwrap();
            seq.push(ex.logits().to_vec());
        }
        // Reference for the rollback case: after chunk[0], chunk[1], then `alt`.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        ex.forward_batch(&chunk[..2], n, &pt, out).unwrap();
        ex.forward(alt, n + 2, &pt, out).unwrap();
        let seq_alt = ex.logits().to_vec();

        // Plain batched forward of the same chunk (the prefill path): the noise floor of batching.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        ex.forward_batch(&chunk, n, &pt, out).unwrap();
        eprintln!("plain batch vs sequential, last row: {:.4}", maxdiff(ex.logits(), &seq[2]));
        let ex_batch_last = ex.logits().to_vec();

        // Verify chunk.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let (ls, _hs) = ex.forward_verify_logits(&chunk, n, &pt).unwrap().expect("verify supported");
        // The last row is exactly the plain batched forward; earlier rows differ from it only by batch-width noise.
        for i in 0..3 {
            let d = maxdiff(&ls[i], &seq[i]);
            eprintln!("row {i}: max |diff| {d:.4}, argmax {} vs {}", argmax(&ls[i]), argmax(&seq[i]));
        }
        for i in 0..3 {
            assert_eq!(ex.vout.1[i] as usize, argmax(&ls[i]), "device argmax of row {i}");
        }
        assert!(
            maxdiff(&ls[2], ex_batch_last.as_slice()) < 1e-3,
            "verify differs from the plain batch"
        );
        // Roll back to the state after chunk[1], then continue with `alt`.
        ex.restore_recurrent_to(1).unwrap();
        ex.forward(alt, n + 2, &pt, out).unwrap();
        let d = maxdiff(ex.logits(), &seq_alt);
        eprintln!("after rollback: max |diff| {d:.4}");
        assert!(d < 0.5, "rollback state diverges: {d}");
    }

    /// Multi-slot decode reproduces solo decode: four sequences prefilled into slots, then stepped together with
    /// teacher-forced tokens, plus single-slot load/forward/save steps. Bit-identical while every routed-expert layer
    /// runs on the GPU (CPU-placed layers batch the rows and differ by rounding).
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn multi_slot_matches_solo() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 4096).unwrap();
        // Keep chunk sizes identical between solo and slot prefills (slot_mode disables pb_lend).
        ex.pb_lend = 0;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let mk = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7919 + seed * 104729) % 60000).collect() };
        // The 2036-token one crosses its slot's first capacity (2048) while decoding; the 2300-token one decodes with
        // sparse attention.
        let prompts = [mk(40, 1), mk(2300, 2), mk(17, 3), mk(2036, 4)];
        let steps = 8;
        let teach = |p: usize, t: usize| 3000 + (p as u32 * 977 + t as u32 * 131) % 30000;
        // Solo reference.
        let mut solo: Vec<Vec<Vec<f32>>> = Vec::new();
        for (pi, p) in prompts.iter().enumerate() {
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let mut ls = vec![ex.logits().to_vec()];
            for t in 0..steps {
                ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                ls.push(ex.logits().to_vec());
            }
            solo.push(ls);
        }
        // Slots: prefill each through the working state, as the engine does.
        for (pi, p) in prompts.iter().enumerate() {
            assert!(ex.slot_state_alloc(pi).unwrap());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let d = maxdiff(ex.logits(), &solo[pi][0]);
            eprintln!("slot {pi} prefill: max |diff| {d:.4}");
            assert!(d < 1e-3, "prefill differs");
            ex.slot_state_save(pi).unwrap();
        }
        let mut worst = 0f32;
        for t in 0..steps {
            if t == 3 {
                // One single-slot step per sequence through load / forward / save.
                for (pi, p) in prompts.iter().enumerate() {
                    ex.slot_state_load(pi).unwrap();
                    ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                    ex.slot_state_save(pi).unwrap();
                    let d = maxdiff(ex.logits(), &solo[pi][t + 1]);
                    eprintln!("t={t} slot {pi} (single): max |diff| {d:.4}");
                    assert!(d < 1e-3, "single-slot step differs");
                }
                continue;
            }
            let st: Vec<SlotStep<'_>> = prompts
                .iter()
                .enumerate()
                .map(|(pi, p)| SlotStep {
                    token: teach(pi, t),
                    pos: p.len() + t,
                    page_table: &pt,
                    rec_slot: pi,
                    rope_delta: 0,
                    swa_lease: 0,
                })
                .collect();
            let ls = ex.forward_multi_slot(&st).unwrap().expect("multi-slot supported");
            for (pi, l) in ls.iter().enumerate() {
                let d = maxdiff(l, &solo[pi][t + 1]);
                worst = worst.max(d);
                eprintln!(
                    "t={t} slot {pi}: max |diff| {d:.4}, argmax {} vs {}",
                    argmax(l),
                    argmax(&solo[pi][t + 1])
                );
                assert_eq!(argmax(l), argmax(&solo[pi][t + 1]), "argmax differs at t={t} slot {pi}");
            }
        }
        assert!(worst < 0.5, "multi-slot logits diverge: {worst}");
    }

    /// Decode throughput of 1, 2, 4 and 8 sequences stepped together through `forward_multi_slot`.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn multi_slot_throughput() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 4096).unwrap();
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let n0 = 300;
        for id in 0..8 {
            let p: Vec<u32> = (0..n0 as u32).map(|i| 1000 + (i * 7919 + id * 104729) % 60000).collect();
            assert!(ex.slot_state_alloc(id as usize).unwrap());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(&p, 0, &pt, out).unwrap();
            ex.slot_state_save(id as usize).unwrap();
        }
        let set = ex.slots[1].as_ref().unwrap();
        let bytes: u64 = set
            .full
            .iter()
            .map(|(kv, ix)| kv.size() + ix.as_ref().map_or(0, |(r, p)| r.size() + p.size()))
            .sum::<u64>()
            + set.lin.iter().map(|(c, s)| c.size() + s.size()).sum::<u64>()
            + set.pos3_all.size()
            + set.ple_hist.size();
        eprintln!("slot state at {} tokens: {} MiB", set.cap, bytes >> 20);
        // Every step rewrites position `n0` (the timing only needs the work, not a coherent sequence).
        for n in [1usize, 2, 4, 8, 1, 2, 4, 8] {
            let reps = 30;
            let t0 = std::time::Instant::now();
            for r in 0..reps {
                let st: Vec<SlotStep<'_>> = (0..n)
                    .map(|i| SlotStep {
                        token: 2000 + (r as u32 * 31 + i as u32 * 977) % 40000,
                        pos: n0,
                        page_table: &pt,
                        rec_slot: i,
                        rope_delta: 0,
                        swa_lease: 0,
                    })
                    .collect();
                ex.forward_multi_slot(&st).unwrap().unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("slots={n}: {ms:.2} ms/step, {:.1} tok/s aggregate", n as f64 * 1e3 / ms);
        }
    }

    /// Acceptance of the MTP head on plain prose (needs OCAK_QWEN4_TEST_MODEL with a sibling mtp-*.gguf).
    #[test]
    #[ignore = "needs a Qwen4 GGUF and its MTP file"]
    fn mtp_draft_acceptance() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 2048).unwrap();
        assert!(ex.native_mtp(), "no MTP head attached");
        let prompt: Vec<u32> = vec![
            623, 279, 3988, 6353, 279, 2235, 7397, 4600, 14428, 1441, 310, 279, 54517, 11, 1332, 780, 2526, 14882, 28260, 364, 1384, 13,
            1216, 12689, 1086, 279, 61789, 11, 14943, 974, 494, 279, 26655, 11, 321, 14936, 279, 6797, 9704, 888, 279, 11012, 2919, 1345,
            500, 346, 68042, 4086, 806, 3294, 13,
        ];
        let n = prompt.len();
        let pt: Vec<u32> = Vec::new();
        ex.reset_recurrent().unwrap();
        let rows = ex.forward_batch_collect_hiddens_tail(&prompt, 0, &pt, 256).unwrap();
        assert_eq!(rows.len(), n);
        assert_eq!(ex.mtp_warm(&rows[..n - 1], &prompt[1..], 0).unwrap(), n - 1);
        let mut h = ex.mtp_hidden().to_vec();
        assert_eq!(h.len(), rows[n - 1].len());
        let mut tok = argmax(ex.logits()) as u32;
        let (mut hit, mut total) = (0, 0);
        let mut text = vec![tok];
        for step in 0..60 {
            let pos = n + step; // position of `tok`
            let d = ex.mtp_draft(Some(&h), tok, pos - 1).unwrap();
            ex.forward(
                tok,
                pos,
                &pt,
                Out {
                    logits: true,
                    hidden: true,
                },
            )
            .unwrap();
            let next = argmax(ex.logits()) as u32;
            h = ex.mtp_hidden().to_vec();
            total += 1;
            hit += usize::from(d == next);
            tok = next;
            text.push(tok);
        }
        eprintln!("MTP draft acceptance: {hit}/{total}; tokens {text:?}");
        assert!(hit * 10 >= total * 3, "acceptance {hit}/{total} is implausibly low");
    }
}

fn pe_pages(tokens: usize) -> u64 {
    tokens.div_ceil(16) as u64 + 1
}

#[test]
fn polaris_pages_and_slots() {
    for (n, expected) in [(255,17), (256,17), (257,18), (4095,257), (4096,257), (4097,258)] {
        assert_eq!(pe_pages(n), expected);
    }
    let mut p = PlanInputs::new(vec![2560], 256, 2560);
    p.cache_off = false;
    p.min_slots = 8;
    assert_eq!(p.plan(1183).1, None);
    assert_eq!(p.plan(1184).1, Some(8));
    assert_eq!(p.plan(2000).1, Some(53));
    p.min_slots = 129;
    assert_eq!(p.plan(2000).1, None);
}

fn check_route_status(bits: u32) -> Result<(), EngineError> {
    if bits != 0 {
        return Err(EngineError::Backend(format!("GPU routing fault {bits:#x}; discard session")));
    }
    Ok(())
}

#[test]
fn polaris_sticky_fault() {
    assert!(check_route_status(0).is_ok());
    for bits in [1, 2, 4, 7, u32::MAX] {
        assert!(check_route_status(bits).is_err());
    }
}

fn check_receipt(status: [u32;2], expected: u32) -> Result<(), EngineError> {
    check_route_status(status[0])?;
    if status[1] != expected {
        return Err(EngineError::Backend(format!("GPU routes completed {} of {expected}", status[1])));
    }
    Ok(())
}

#[test]
fn pe_route_receipt() {
    assert!(check_receipt([0,5],5).is_ok());
    assert!(check_receipt([0,0],0).is_ok());
    assert!(check_receipt([0,0],5).is_err(), "omitted dispatch");
    assert!(check_receipt([u32::MAX;2],5).is_err(), "missing read");
    assert!(check_receipt([1,5],5).is_err(), "ignored fault");
}

#[test]
fn pe_gpu_layout() {
    let mut mat = Mat { info: ocak_gguf::TensorInfo { name:"test".into(), ne:[32,3,2,1], n_dims:3,
        ty:ocak_gguf::GgmlType::Q4_0, offset:32, n_bytes:108 } };
    assert!(validate_gpu_layout(&mat,&WType::Q4_0).is_ok());
    assert!(validate_gpu_layout(&mat,&WType::Q8_0).is_err());
    mat.info.n_bytes -= 1;
    assert!(validate_gpu_layout(&mat,&WType::Q4_0).is_err());
}

fn matches_prefix(data: &[u8], prefix: &[u32]) -> bool {
    data.get(..8) == Some((prefix.len() as u64).to_le_bytes().as_slice())
        && data[8..].chunks_exact(4).take(prefix.len())
            .map(|w| u32::from_le_bytes(w.try_into().unwrap())).eq(prefix.iter().copied())
}

// The serialized linear state omits attention KV, which must still be live for this exact prefix.
fn decode_snapshot(data: &[u8], cap: usize, vocab: usize, history: usize, tail: usize)
    -> Option<(Vec<u32>, Vec<f32>, usize)> {
    let count = |bytes: &[u8]| usize::try_from(u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?)).ok();
    let n = count(data)?;
    if n > cap || n > i32::MAX as usize || tail % 4 != 0 { return None; }
    let off = n.checked_mul(4)?.checked_add(8)?;
    if count(data.get(off..)?)? != history { return None; }
    let start = off.checked_add(8)?;
    let end = history.checked_mul(4)?.checked_add(start)?;
    if end.checked_add(tail)? != data.len() { return None; }
    let tokens: Vec<_> = data[8..off].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    if tokens.iter().any(|&t| t as usize >= vocab) { return None; }
    let values = data[start..].chunks_exact(4).map(|w| f32::from_le_bytes(w.try_into().unwrap()));
    if !values.clone().all(f32::is_finite) { return None; }
    Some((tokens,values.take(history).collect(),end))
}

#[test]
fn pe_snapshot() {
    let mut b = 2u64.to_le_bytes().to_vec();
    for x in [1u32,2] { b.extend(x.to_le_bytes()); }
    b.extend(1u64.to_le_bytes());
    b.extend(0.5f32.to_le_bytes());
    b.extend(1f32.to_le_bytes());
    assert!(matches_prefix(&b,&[1,2]));
    assert!(!matches_prefix(&b,&[1,3]));
    assert_eq!(decode_snapshot(&b,2,3,1,4).unwrap(),(vec![1,2],vec![0.5],28));
    for len in 0..b.len() { assert!(decode_snapshot(&b[..len],2,3,1,4).is_none()); }
    for (cap,vocab,h,t) in [(1,3,1,4),(2,2,1,4),(2,3,0,4),(2,3,1,8)] {
        assert!(decode_snapshot(&b,cap,vocab,h,t).is_none());
    }
    for at in [0,16,24,28] {
        let mut bad = b.clone();
        bad[at..at+4].fill(255);
        assert!(decode_snapshot(&bad,2,3,1,4).is_none());
    }
}

#[derive(Default, Debug)]
struct Transition {
    gross: u64,
    replacement: u64,
    release: u64,
    reinvest: u64,
    stage: u64,
}

impl Transition {
    fn banks(&mut self, need: [u64; 3], first: Option<[u64; 3]>, second: Option<[u64; 3]>, both: bool) -> Option<()> {
        if need == [0; 3] { return Some(()); }
        for bank in [first, second].into_iter().take(if both { 2 } else { 1 }) {
            if !bank.is_some_and(|b| b.into_iter().zip(need).all(|(n,r)| n >= r.max(16))) {
                self.stage = self.stage.checked_add(crate::placement_cost::stage_bytes(need)?)?;
            }
        }
        Some(())
    }

    fn fits(&self, free: u64, floor: u64, resize: u64) -> bool {
        // Even a positive net is not reusable before completion and a new observation.
        [self.reinvest, self.stage, resize, floor].into_iter().try_fold(free, u64::checked_sub).is_some()
    }
}

impl PlanInputs {
    fn exchange(&self, actual: &[Place], target: &[Place]) -> Option<Transition> {
        if actual.len() != self.lbytes.len() || target.len() != actual.len() { return None; }
        let mut c = Transition::default();
        for ((&a, &b), &size) in actual.iter().zip(target).zip(&self.lbytes) {
            if a == b { continue; }
            let bytes = |p| match p {
                Place::Cpu | Place::Host(0) => Some(0),
                Place::Resident => Some(size),
                Place::Host(n) => crate::placement_cost::cache_bytes(self.experts, n, size.checked_div(self.experts as u64)?),
            };
            let (x, y) = (bytes(a)?, bytes(b)?);
            c.gross = c.gross.checked_add(x.saturating_sub(y))?;
            c.replacement = c.replacement.checked_add(y.saturating_sub(x))?;
            c.release = c.release.checked_add(x)?;
            c.reinvest = c.reinvest.checked_add(y)?;
        }
        debug_assert_eq!(c.gross as i128 - c.replacement as i128, c.release as i128 - c.reinvest as i128);
        Some(c)
    }
}

#[test]
fn pe_u07_actual_plans_and_absent_cache() {
    const M: u64 = 1 << 20;
    let mut pi = PlanInputs::new(vec![128*M, 120*M], 128, 128*M);
    pi.cache_off = false;
    pi.min_slots = 12;
    let old = pi.plan(140*M).0;
    let new = pi.plan(130*M).0;
    assert_eq!(old, [Place::Host(19), Place::Resident]);
    assert_eq!(new, [Place::Resident, Place::Host(0)]);
    let t = pi.exchange(&old, &new).unwrap();
    assert_eq!(t.gross, 120*M);
    assert_eq!(t.replacement, 109*M - 680);
    assert_eq!(t.release, 139*M + 680);
    assert_eq!(t.reinvest, 128*M);
    assert!(!t.fits(60*M, 96*M, 10*M));
    let absent = pi.exchange(&[Place::Host(0), Place::Resident], &new).unwrap();
    assert_eq!(absent.release as i128 - absent.reinvest as i128, -8 * M as i128);
    assert!(!absent.fits(106*M, 96*M, 10*M));
    let mono = pi.exchange(&old, &pi.plan(135*M).0).unwrap();
    assert_eq!(mono.release - mono.reinvest, 5*M + 40);
    assert!(mono.fits(120*M + 640, 96*M, 10*M));
    assert!(!mono.fits(120*M + 639, 96*M, 10*M));
    assert!(pi.exchange(&[], &new).is_none());
    let mut tiny = PlanInputs::new(vec![6144, 6144], 128, 6144);
    tiny.cache_off = false;
    tiny.min_slots = 12;
    let x = tiny.exchange(&tiny.plan(7344).0, &tiny.plan(7328).0).unwrap();
    assert_eq!((x.gross, x.replacement), (6144, 4944)); // payload reinvestment 5568 minus 624 table bytes
}

#[test]
fn pe_u07_banks_peak_and_limits() {
    let mut c = Transition::default();
    c.banks([64,32,32], Some([128,16,128]), None, true).unwrap();
    assert_eq!(c.stage, 256);
    assert!(!c.fits(256 + 96 + 10, 96, 128 + 10));
    assert!(c.fits(256 + 96 + 138, 96, 138));
    assert!(!c.fits(u64::MAX, 1, u64::MAX));
    let mut one = Transition::default();
    one.banks([64,32,32], Some([64,32,32]), None, true).unwrap();
    assert_eq!(one.stage, 128);
    assert!(one.banks([u64::MAX,32,32], None, None, false).is_none());
}
