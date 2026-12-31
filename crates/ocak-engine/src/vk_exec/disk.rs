//! Experts read from the model file while the model runs (`OCAK_EXPERT_DISK_CACHE`), for MoE models larger than VRAM and RAM
//! together. The file is only read, never written.
//!
//! A layer without room in VRAM keeps no copy in host memory either: its VRAM cache (`expert_cache`) is filled from
//! `DiskExpertStore`, which keeps recently used experts in RAM and reads the others from the file. Single tokens and small
//! batches look their experts up in the cache; prompt batches put them into the staging buffers of the grouped matmuls.
//! The kernels and the bytes they read are those of experts in host memory, so the output is the same.
//!
//! The CPU has to know the routed experts before it can read them, so a disk layer cuts the recording in two
//! (`Recorder::flush`): the first part runs to the end before the second one is recorded.

use super::*;
use crate::disk_expert_store::{DiskExpertStore, PrefillPrefetcher, RamBudgetPolicy};
use crate::expert_cache::{ExpertCache, MAX_IDS, MAX_SLOTS};
use ocak_vk::SharedBuffer;
use std::collections::VecDeque;

/// Prompt batches from this size on read whole layers, one ahead of the GPU; smaller ones only the experts they use.
const WHOLE_LAYER_ROWS: u32 = 512;

/// When to read experts from the file.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum DiskMode {
    Off,
    /// Not set: only when they are larger than the whole RAM, which could not work otherwise.
    Unset,
    /// When they do not fit in the host memory that is free.
    Auto,
    Force,
}

impl DiskMode {
    pub(super) fn from_env() -> Self {
        match std::env::var("OCAK_EXPERT_DISK_CACHE").as_deref() {
            Ok("auto") => Self::Auto,
            Ok("1" | "on" | "true" | "force") => Self::Force,
            Ok(_) => Self::Off,
            Err(_) => Self::Unset,
        }
    }

    /// `needed`: the experts for host memory, `free`: what is free there with some left for others, `ram`: all of the RAM
    /// (0 if unknown).
    pub(super) fn wants(self, needed: u64, free: u64, ram: u64) -> bool {
        match self {
            Self::Off => false,
            Self::Unset => ram > 0 && needed > ram,
            Self::Auto => needed > free,
            Self::Force => true,
        }
    }
}

/// How many of `n_layers` layers stay in VRAM and how many experts the others cache, in the room of `resident_now` layers.
/// Reading an expert costs far more than copying it from host memory, so the caches get as much as they can use. None if
/// they could not hold the experts of one token. `batch`: the experts that make room for the largest prompt batches, each of
/// which reads the whole file once.
pub(super) fn plan(n_layers: usize, resident_now: usize, n_expert: usize, n_used: usize, batch: usize) -> Option<(usize, usize)> {
    let most = (n_expert * 3 / 8).min(MAX_SLOTS);
    let total = (resident_now * n_expert).saturating_sub(n_expert / 2 + batch);
    let (resident, slots) = crate::expert_cache::plan(true, most, n_layers, resident_now, n_expert, n_used, Some(total));
    (slots >= n_used && n_used <= MAX_IDS).then_some((resident, slots.min(MAX_SLOTS)))
}

pub(super) struct DiskIo {
    store: DiskExpertStore,
    /// The layers read from the file, in order.
    layers: Vec<usize>,
    /// Experts on their way to VRAM: `cap` records of `stride` bytes.
    stage: SharedBuffer,
    cap: usize,
    stride: usize,
    /// What the CPU reads back: the cache's misses, or the number of rows per expert.
    back: SharedBuffer,
    /// Whole layers read ahead for a prompt batch, and the layers still to come from it.
    ahead: Option<PrefillPrefetcher>,
    due: VecDeque<usize>,
    /// How many experts of each layer a prompt leaves in RAM.
    keep: usize,
}

impl DiskIo {
    /// `tensors`: the names of a layer's expert tensors (two or three), `layers`: the layers to read from the file.
    pub(super) fn new(
        ctx: &Arc<VkContext>,
        g: &GgufFile,
        cfg: &ModelConfig,
        tensors: &[&str],
        layers: Range<usize>,
    ) -> Result<Self, EngineError> {
        let m = cfg.moe.as_ref().expect("disk mode without MoE");
        let named = |i: usize, n: &str| g.tensor(&format!("blk.{i}.{n}"));
        let layers: Vec<usize> = layers.filter(|&i| named(i, tensors[0]).is_some()).collect();
        let mut policy = DiskExpertStore::configured_policy();
        if std::env::var_os("OCAK_EXPERT_RAM_MAX_MB").is_none() {
            policy = with_free_ram(policy, ocak_sysfs::amdgpu::host_memory().available_bytes);
        }
        let mut stride = 0;
        let mut threes = vec![None; cfg.n_layer];
        let mut pairs = vec![None; cfg.n_layer];
        for &i in &layers {
            let ts = tensors
                .iter()
                .map(|n| named(i, n).ok_or_else(|| EngineError::Unsupported(format!("missing blk.{i}.{n}"))))
                .collect::<Result<Vec<_>, _>>()?;
            stride = stride.max(ts.iter().map(|t| t.n_bytes as usize / m.n_expert).sum::<usize>());
            match ts[..] {
                [a, b, c] => threes[i] = Some([a, b, c]),
                [a, b] => pairs[i] = Some([a, b]),
                _ => unreachable!("two or three expert tensors"),
            }
        }
        let store = if tensors.len() == 3 {
            DiskExpertStore::from_gguf_with_policy(g, &threes, policy)?
        } else {
            DiskExpertStore::from_gguf_pairs_with_policy(g, &pairs, policy)?
        };
        let cap = (2 * m.n_used).clamp(8, MAX_IDS);
        let shared = |bytes: usize| {
            ctx.create_shared_buffer(bytes as u64)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        let keep = policy.max_bytes as usize / stride.max(1) / layers.len().max(1);
        eprintln!(
            "ocak: expert disk mode: {} layers read from the model file, up to {} MiB of RAM for recently used experts ({})",
            layers.len(),
            policy.max_bytes >> 20,
            if store.is_direct_io() { "direct reads" } else { "page cache" },
        );
        Ok(Self {
            store,
            layers,
            stage: shared(cap * stride)?,
            cap,
            stride,
            back: shared(4 * (1 + 2 * MAX_IDS).max(m.n_expert))?,
            ahead: None,
            due: VecDeque::new(),
            keep,
        })
    }

    pub(super) fn adapt_memory(&mut self) {
        self.store.adapt_memory(false);
    }

    /// Copies expert `e` from record `j` of the stage to place `at` of each of `dst`.
    fn copies<'b>(
        &'b self,
        j: usize,
        at: usize,
        dst: &[&'b Buffer],
        slices: &[u64],
        out: &mut Vec<(&'b Buffer, u64, &'b Buffer, u64, u64)>,
    ) {
        let mut off = (j * self.stride) as u64;
        for (&d, &s) in dst.iter().zip(slices) {
            out.push((self.stage.buffer().as_ref(), off, d, at as u64 * s, s));
            off += s;
        }
    }

    /// Brings `experts` (id, place) of layer `li` into `dst`. Everything recorded before must have run.
    fn load(
        &mut self,
        rec: &mut Recorder<'_>,
        li: usize,
        experts: &[(usize, usize)],
        dst: &[&Buffer],
        slices: &[u64],
    ) -> Result<(), EngineError> {
        for (n, part) in experts.chunks(self.cap).enumerate() {
            if n > 0 {
                rec.flush().map_err(be)?; // the stage is free again
            }
            let ids: Vec<usize> = part.iter().map(|p| p.0).collect();
            self.store.fetch_experts_batch(li, &ids, self.stage.bytes_mut(), self.stride)?;
            let mut copies = Vec::with_capacity(part.len() * slices.len());
            for (j, &(_, at)) in part.iter().enumerate() {
                self.copies(j, at, dst, slices, &mut copies);
            }
            rec.copy_buf_regions(&copies);
        }
        rec.barrier();
        Ok(())
    }

    fn words(&self, n: usize) -> Vec<u32> {
        self.back.bytes()[..n * 4]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// Copies all experts of layer `li` to `dst`, reading the layers after it meanwhile. False when there is no memory to
    /// read ahead into. Everything recorded before must have run.
    fn load_layer(
        &mut self,
        ctx: &Arc<VkContext>,
        rec: &mut Recorder<'_>,
        li: usize,
        last: usize,
        rows: &[u32],
        dst: &[&Buffer],
    ) -> Result<bool, EngineError> {
        if self.ahead.is_none() || self.due.front() != Some(&li) {
            self.ahead = None;
            // The model's last layer is mostly run for one row alone.
            self.due = self.layers.iter().copied().filter(|&i| i >= li && (i < last || i == li)).collect();
            self.ahead = self.store.start_prefill_prefetch(ctx, self.due.iter().copied().collect());
        }
        let Some(ahead) = &mut self.ahead else { return Ok(false) };
        let (sb, offs, lens, secs) = match ahead.take_layer(li) {
            Ok(x) => x,
            Err(e) => {
                self.ahead = None;
                return Err(e);
            }
        };
        self.due.pop_front();
        self.store.record_prefill_stats(lens.iter().sum(), secs);
        let copies: Vec<_> = dst.iter().enumerate().map(|(k, &d)| (sb.buffer().as_ref(), offs[k], d, 0, lens[k])).collect();
        rec.copy_buf_regions(&copies);
        rec.barrier();
        rec.flush().map_err(be)?;
        let part = |k: usize| &sb.bytes()[offs[k] as usize..(offs[k] + lens[k]) as usize];
        let tensors: Vec<&[u8]> = (0..dst.len()).map(part).collect();
        self.store.prewarm_from_counts(li, rows, &tensors, self.keep);
        ahead.recycle(sb);
        if self.due.is_empty() {
            self.ahead = None;
        }
        Ok(true)
    }
}

fn be(e: ocak_vk::VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// Without a limit from the user, recently used experts may take the RAM that is free now, less the reserve. The pool
/// gives it back when other programs need it.
fn with_free_ram(mut p: RamBudgetPolicy, free: u64) -> RamBudgetPolicy {
    if p.dynamic {
        p.max_bytes = p.max_bytes.max(free.saturating_sub(p.reserve_bytes));
    }
    p
}

impl VkExec {
    /// Fills the VRAM cache of disk layer `li` after its lookup of `count` ids has been recorded.
    pub(super) fn disk_fill(
        &self,
        rec: &mut Recorder<'_>,
        li: usize,
        cache: &ExpertCache,
        count: u32,
        slices: &[u64],
    ) -> Result<(), EngineError> {
        let mut io = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        let io = io.as_mut().expect("disk layer without its store");
        let words = 1 + 2 * count as usize;
        rec.copy_to_host(&self.cache_misses, 0, &io.back, 0, words as u64 * 4);
        rec.flush().map_err(be)?;
        let w = io.words(words);
        let n = (w[0] as usize).min(count as usize);
        let missing: Vec<(usize, usize)> = w[1..1 + 2 * n].chunks_exact(2).map(|p| (p[0] as usize, p[1] as usize)).collect();
        let dst: Vec<&Buffer> = cache.bufs.iter().collect();
        let r = io.load(rec, li, &missing, &dst, slices);
        if r.is_err() {
            // The lookup already counts the missing experts as present: forget them all.
            rec.fill_zero(&cache.state);
            let _ = rec.flush();
        }
        r
    }

    /// Puts the experts of disk layer `li` that the `batch` rows of `moe_list` use into the staging buffers `dst`.
    pub(super) fn disk_stage(
        &self,
        rec: &mut Recorder<'_>,
        li: usize,
        batch: u32,
        dst: &[&Buffer],
        slices: &[u64],
    ) -> Result<(), EngineError> {
        let n_expert = self.cfg.moe.as_ref().map_or(0, |m| m.n_expert);
        let mut io = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        let io = io.as_mut().expect("disk layer without its store");
        rec.copy_to_host(&self.moe_list, 0, &io.back, 0, n_expert as u64 * 4);
        rec.flush().map_err(be)?;
        let rows = io.words(n_expert);
        if batch >= WHOLE_LAYER_ROWS && io.load_layer(&self.ctx, rec, li, self.cfg.n_layer - 1, &rows, dst)? {
            return Ok(());
        }
        // The answer goes on with the experts that the prompt used most: those come first and stay in RAM.
        let mut used: Vec<(usize, u32)> = rows.into_iter().enumerate().filter(|&(_, n)| n > 0).collect();
        used.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let hot = used.iter().take(io.keep).take_while(|&&(_, n)| n > 1).count();
        io.store.keep_used(li, &used[..hot]);
        let used: Vec<(usize, usize)> = used.iter().map(|&(e, _)| (e, e)).collect();
        io.load(rec, li, &used, dst, slices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_take_the_room_of_the_layers_in_vram() {
        // gpt-oss-120b on 12 GB: room for 5 of 36 layers becomes caches for all of them.
        let (resident, slots) = plan(36, 5, 128, 4, 33).unwrap();
        assert_eq!(resident, 0);
        assert!((14..=16).contains(&slots), "{slots}");
        // Most layers fit: the others get the biggest cache.
        let (resident, slots) = plan(48, 40, 128, 8, 0).unwrap();
        assert!(resident >= 30 && slots >= 48, "{resident} {slots}");
        // Not even the experts of one token.
        assert_eq!(plan(60, 1, 128, 8, 0), None);
        assert_eq!(plan(4, 4, 128, 8, 0), None);
    }

    #[test]
    fn disk_mode_by_itself_only_for_models_larger_than_ram() {
        let gib = 1u64 << 30;
        // gpt-oss-120b, then a model that only lacks free memory.
        assert!(DiskMode::Unset.wants(56 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Unset.wants(18 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Unset.wants(18 * gib, 14 * gib, 0));
        assert!(DiskMode::Auto.wants(18 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Auto.wants(8 * gib, 14 * gib, 32 * gib));
        assert!(!DiskMode::Off.wants(56 * gib, 14 * gib, 32 * gib));
        assert!(DiskMode::Force.wants(0, 14 * gib, 32 * gib));
    }

    #[test]
    fn free_ram_raises_the_limit() {
        let gib = 1u64 << 30;
        let p = RamBudgetPolicy {
            dynamic: true,
            min_bytes: gib / 4,
            max_bytes: 3 * gib,
            reserve_bytes: 3 * gib,
            hysteresis_bytes: 0,
        };
        assert_eq!(with_free_ram(p, 24 * gib).max_bytes, 21 * gib);
        assert_eq!(with_free_ram(p, 4 * gib).max_bytes, 3 * gib);
        assert_eq!(with_free_ram(RamBudgetPolicy::fixed(gib), 24 * gib).max_bytes, gib);
    }
}
