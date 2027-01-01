//! Fixed-page (16-token) KV cache allocator with Copy-on-Write Radix prefix tree.
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::collections::BTreeSet;

pub const PAGE_TOKENS: usize = 16;
pub type PageId = u32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Always a multiple of `PAGE_TOKENS`.
    pub matched_tokens: usize,
    /// Physical pages (already incref'd for the caller).
    pub pages: Vec<PageId>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct PagerStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub allocs: u64,
}

#[derive(Debug, Clone)]
struct PageMeta {
    refcount: u32,
    node_id: Option<usize>,
    last_access: u64,
    /// Number of cache-hit reuses since allocation; pages with `hits > 0` enter the protected SLRU tier.
    hits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvictTier {
    Probationary,
    Protected,
}

#[derive(Debug, Clone)]
struct Node {
    parent: Option<usize>,
    key: [u32; PAGE_TOKENS],
    page: PageId,
    children: FxHashMap<[u32; PAGE_TOKENS], usize>,
    alive: bool,
    /// If present in an eviction index, holds `(tier, last_access)` stored there.
    in_lru: Option<(EvictTier, u64)>,
}

#[derive(Debug)]
pub struct RadixPager {
    pages: Vec<PageMeta>,
    free_list: Vec<PageId>,
    nodes: Vec<Node>,
    free_nodes: Vec<usize>,
    roots: FxHashMap<[u32; PAGE_TOKENS], usize>,
    /// Evictable one-shot / probationary leaves (`hits == 0`), ordered by `(last_access, nid)`.
    evict_prob: BTreeSet<(u64, usize)>,
    /// Evictable reused / protected leaves (`hits > 0`), ordered by `(last_access, nid)`.
    evict_prot: BTreeSet<(u64, usize)>,
    /// Soft cap on protected evictable leaves (75% of capacity) so stale protected entries can be demoted.
    protected_cap: usize,
    clock: u64,
    stats: PagerStats,
}

impl RadixPager {
    pub fn new(n_pages: usize) -> Self {
        let pages = (0..n_pages)
            .map(|_| PageMeta {
                refcount: 0,
                node_id: None,
                last_access: 0,
                hits: 0,
            })
            .collect();
        let free_list = (0..n_pages as PageId).rev().collect();
        let protected_cap = (n_pages * 3) / 4;
        Self {
            pages,
            free_list,
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            roots: FxHashMap::default(),
            evict_prob: BTreeSet::new(),
            evict_prot: BTreeSet::new(),
            protected_cap,
            clock: 0,
            stats: PagerStats::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.pages.len()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn remove_from_evict(&mut self, nid: usize) {
        if let Some((tier, old_t)) = self.nodes[nid].in_lru.take() {
            match tier {
                EvictTier::Probationary => {
                    self.evict_prob.remove(&(old_t, nid));
                }
                EvictTier::Protected => {
                    self.evict_prot.remove(&(old_t, nid));
                }
            }
        }
    }

    fn sync_evictable(&mut self, nid: usize) {
        self.remove_from_evict(nid);
        let n = &self.nodes[nid];
        if n.alive && n.children.is_empty() {
            let pm = &self.pages[n.page as usize];
            if pm.refcount == 0 {
                let t = pm.last_access;
                let tier = if pm.hits > 0 && self.protected_cap > 0 {
                    EvictTier::Protected
                } else {
                    EvictTier::Probationary
                };
                match tier {
                    EvictTier::Probationary => {
                        self.evict_prob.insert((t, nid));
                    }
                    EvictTier::Protected => {
                        self.evict_prot.insert((t, nid));
                    }
                }
                self.nodes[nid].in_lru = Some((tier, t));
                // Enforce the protected-tier soft cap by demoting the oldest protected leaf to probationary.
                while self.evict_prot.len() > self.protected_cap {
                    let Some((old_t, demoted_nid)) = self.evict_prot.pop_first() else {
                        break;
                    };
                    let pid = self.nodes[demoted_nid].page;
                    self.pages[pid as usize].hits = 0;
                    self.evict_prob.insert((old_t, demoted_nid));
                    self.nodes[demoted_nid].in_lru = Some((EvictTier::Probationary, old_t));
                }
            }
        }
    }

    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        let mut matched = Vec::new();
        let mut cur: Option<usize> = None;
        for chunk in tokens.chunks_exact(PAGE_TOKENS) {
            let key: [u32; PAGE_TOKENS] = chunk.try_into().unwrap();
            let next = match cur {
                None => self.roots.get(&key).copied(),
                Some(nid) => self.nodes[nid].children.get(&key).copied(),
            };
            match next {
                Some(nid) => {
                    let pid = self.nodes[nid].page;
                    let t = self.tick();
                    let pm = &mut self.pages[pid as usize];
                    pm.refcount += 1;
                    pm.last_access = t;
                    pm.hits = pm.hits.saturating_add(1);
                    self.sync_evictable(nid);
                    matched.push(pid);
                    cur = Some(nid);
                }
                None => {
                    self.stats.misses += 1;
                    break;
                }
            }
        }
        self.stats.hits += matched.len() as u64;
        PrefixMatch {
            matched_tokens: matched.len() * PAGE_TOKENS,
            pages: matched,
        }
    }

    pub fn alloc_page(&mut self) -> Option<PageId> {
        if let Some(pid) = self.free_list.pop() {
            let t = self.tick();
            let pm = &mut self.pages[pid as usize];
            debug_assert_eq!(pm.refcount, 0);
            debug_assert!(pm.node_id.is_none());
            pm.refcount = 1;
            pm.last_access = t;
            pm.hits = 0;
            self.stats.allocs += 1;
            return Some(pid);
        }
        // Scan-resistant SLRU eviction: prefer probationary (single-use) leaves before protected (reused) leaves.
        let (_, nid) = self.evict_prob.pop_first().or_else(|| self.evict_prot.pop_first())?;
        self.nodes[nid].in_lru = None;
        let pid = self.nodes[nid].page;
        self.unlink_leaf(nid);
        let t = self.tick();
        let pm = &mut self.pages[pid as usize];
        pm.node_id = None;
        pm.refcount = 1;
        pm.last_access = t;
        pm.hits = 0;
        self.stats.evictions += 1;
        self.stats.allocs += 1;
        Some(pid)
    }

    fn unlink_leaf(&mut self, nid: usize) {
        self.remove_from_evict(nid);
        let (parent, key) = {
            let n = &mut self.nodes[nid];
            debug_assert!(n.children.is_empty());
            n.alive = false;
            n.children.clear();
            (n.parent, n.key)
        };
        match parent {
            None => {
                self.roots.remove(&key);
            }
            Some(p) => {
                self.nodes[p].children.remove(&key);
                self.sync_evictable(p);
            }
        }
        self.free_nodes.push(nid);
    }

    /// Lets the node use `copy`, a page in use that was computed for the same tokens, when nobody uses the node's own page,
    /// which becomes free. Otherwise it would stay taken as long as `copy`'s sequence runs: a node with children cannot be
    /// evicted, and the sequence's next pages become its children.
    fn adopt_copy(&mut self, nid: usize, copy: PageId) {
        let old = self.nodes[nid].page;
        let c = &self.pages[copy as usize];
        if copy == old || self.pages[old as usize].refcount > 0 || c.refcount == 0 || c.node_id.is_some() {
            return;
        }
        let hits = self.pages[old as usize].hits;
        self.pages[copy as usize].hits = hits;
        self.pages[copy as usize].node_id = Some(nid);
        self.nodes[nid].page = copy;
        self.pages[old as usize].node_id = None;
        self.free_list.push(old);
    }

    pub fn insert_prefix(&mut self, tokens: &[u32], pages: &[PageId]) {
        let full = (tokens.len() / PAGE_TOKENS).min(pages.len());
        let mut cur: Option<usize> = None;
        for i in 0..full {
            let key: [u32; PAGE_TOKENS] = tokens[i * PAGE_TOKENS..(i + 1) * PAGE_TOKENS].try_into().unwrap();
            let existing = match cur {
                None => self.roots.get(&key).copied(),
                Some(nid) => self.nodes[nid].children.get(&key).copied(),
            };
            if let Some(nid) = existing {
                let t = self.tick();
                self.adopt_copy(nid, pages[i]);
                let pid = self.nodes[nid].page;
                self.pages[pid as usize].last_access = t;
                self.sync_evictable(nid);
                cur = Some(nid);
                continue;
            }
            let pid = pages[i];
            if self.pages[pid as usize].refcount == 0 {
                // A freed page may already be reallocated: never bind it into the tree.
                break;
            }
            if self.pages[pid as usize].node_id.is_some() {
                // Already bound elsewhere in the tree; stop extending.
                break;
            }
            let node = Node {
                parent: cur,
                key,
                page: pid,
                children: FxHashMap::default(),
                alive: true,
                in_lru: None,
            };
            let new_nid = if let Some(slot) = self.free_nodes.pop() {
                self.nodes[slot] = node;
                slot
            } else {
                let idx = self.nodes.len();
                self.nodes.push(node);
                idx
            };
            match cur {
                None => {
                    self.roots.insert(key, new_nid);
                }
                Some(p) => {
                    self.nodes[p].children.insert(key, new_nid);
                    self.sync_evictable(p);
                }
            }
            let t = self.tick();
            let pm = &mut self.pages[pid as usize];
            pm.node_id = Some(new_nid);
            pm.last_access = t;
            self.sync_evictable(new_nid);
            cur = Some(new_nid);
        }
    }

    pub fn release(&mut self, pages: &[PageId]) {
        for &pid in pages {
            let (become_zero, nid_opt) = {
                let pm = &mut self.pages[pid as usize];
                if pm.refcount > 0 {
                    pm.refcount -= 1;
                    if pm.refcount == 0 {
                        if pm.node_id.is_none() {
                            self.free_list.push(pid);
                            (false, None)
                        } else {
                            (true, pm.node_id)
                        }
                    } else {
                        (false, None)
                    }
                } else {
                    (false, None)
                }
            };
            if become_zero {
                if let Some(nid) = nid_opt {
                    self.sync_evictable(nid);
                }
            }
        }
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn cached_pages(&self) -> usize {
        self.nodes.iter().filter(|n| n.alive).count()
    }

    pub fn node_slots(&self) -> usize {
        self.nodes.len()
    }

    pub fn stats(&self) -> PagerStats {
        self.stats
    }

    pub fn export_cached(&self) -> Vec<(Vec<u32>, PageId)> {
        let mut out = Vec::new();
        let mut path = Vec::new();
        for &nid in self.roots.values() {
            self.dfs_export(nid, &mut path, &mut out);
        }
        out
    }

    fn dfs_export(&self, nid: usize, path: &mut Vec<u32>, out: &mut Vec<(Vec<u32>, PageId)>) {
        let n = &self.nodes[nid];
        if !n.alive {
            return;
        }
        path.extend_from_slice(&n.key);
        out.push((path.clone(), n.page));
        for &child in n.children.values() {
            self.dfs_export(child, path, out);
        }
        path.truncate(path.len() - PAGE_TOKENS);
    }

    pub fn clear(&mut self) {
        let n = self.pages.len();
        *self = Self::new(n);
    }
}

/// Host-RAM Q8_0 compressed KV page store (the disk prefix cache's in-memory form).
/// Compresses each 32-float block into `[f32 scale (4B) + 32 x i8 (32B)]` = 36B (3.55x reduction).
///
/// Entries are keyed by their full token prefix (exact matching: a page can only be restored for
/// the very tokens it was computed from). Restores walk a prefix chain from depth 1 and stop at the
/// first missing depth, so eviction keeps chains intact: least recently stored first, never a
/// prefix of the entry being added, and an evicted entry takes its (now unreachable) descendants
/// with it.
#[derive(Default)]
pub struct CompressedKvStore {
    pages: FxHashMap<Vec<u32>, StoredPage>,
    max_bytes: usize,
    /// Payload plus key bytes.
    used_bytes: usize,
    tick: u64,
}

struct StoredPage {
    comp: Vec<u8>,
    /// Store order (higher = more recent).
    tick: u64,
}

fn entry_bytes(key: &[u32], comp: &[u8]) -> usize {
    comp.len() + key.len() * 4
}

impl CompressedKvStore {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            pages: FxHashMap::default(),
            max_bytes,
            used_bytes: 0,
            tick: 0,
        }
    }

    pub fn compress_f32(src: &[f32]) -> Vec<u8> {
        let nb = src.len() / 32;
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut out = vec![0u8; nb * 36];
            unsafe {
                compress_f32_avx2(src, &mut out);
            }
            return out;
        }
        Self::compress_f32_scalar(src)
    }

    fn compress_f32_scalar(src: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 36);
        for blk in src.chunks_exact(32) {
            let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for chunk in blk.chunks_exact(4) {
                m0 = m0.max(chunk[0].abs());
                m1 = m1.max(chunk[1].abs());
                m2 = m2.max(chunk[2].abs());
                m3 = m3.max(chunk[3].abs());
            }
            let amax = m0.max(m1).max(m2.max(m3));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut q = [0u8; 36];
            q[..4].copy_from_slice(&d.to_le_bytes());
            for i in 0..32 {
                let x = (blk[i] * inv).clamp(-127.0, 127.0);
                // Exact half-away-from-zero rounding in [-127, 127] without libm `roundf` calls.
                let r = if x >= 0.0 { x + 0.5 } else { x - 0.5 };
                q[4 + i] = r as i8 as u8;
            }
            out.extend_from_slice(&q);
        }
        out
    }

    pub fn decompress_f32(src: &[u8], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                decompress_f32_avx2(src, dst);
            }
            return;
        }
        Self::decompress_f32_scalar(src, dst);
    }

    fn decompress_f32_scalar(src: &[u8], dst: &mut [f32]) {
        for (blk, out) in src.chunks_exact(36).zip(dst.chunks_exact_mut(32)) {
            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            for i in 0..32 {
                out[i] = (blk[4 + i] as i8) as f32 * d;
            }
        }
    }

    pub fn put(&mut self, prefix_key: Vec<u32>, kv_f32: &[f32]) -> bool {
        if !kv_f32.len().is_multiple_of(32) {
            return false; // the block format would silently drop the tail
        }
        let comp = Self::compress_f32(kv_f32);
        self.insert_compressed(prefix_key, comp)
    }

    /// Decompresses the entry for `prefix_key` into `dst`. Returns false when the entry is missing
    /// or was stored with a different size than `dst` (a page of another model / KV layout).
    pub fn get(&self, prefix_key: &[u32], dst: &mut [f32]) -> bool {
        if let Some(e) = self.pages.get(prefix_key) {
            if !dst.len().is_multiple_of(32) || e.comp.len() != dst.len() / 32 * 36 {
                return false;
            }
            Self::decompress_f32(&e.comp, dst);
            true
        } else {
            false
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }
    pub fn len(&self) -> usize {
        self.pages.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Stores an already compressed page as the most recent entry, evicting older entries (see
    /// the type docs) to stay within the budget. Returns false when it does not fit.
    pub fn insert_compressed(&mut self, key: Vec<u32>, comp: Vec<u8>) -> bool {
        let need = entry_bytes(&key, &comp);
        if need > self.max_bytes {
            return false;
        }
        if let Some(old) = self.pages.remove(&key) {
            self.used_bytes -= entry_bytes(&key, &old.comp);
        }
        while self.used_bytes.saturating_add(need) > self.max_bytes {
            if !self.evict_one(&key) {
                return false;
            }
        }
        self.tick += 1;
        self.used_bytes += need;
        self.pages.insert(key, StoredPage { comp, tick: self.tick });
        true
    }

    /// Evicts the least recently stored entry that is not a prefix of `keep` (which is about to
    /// be added; its ancestors must stay restorable), together with its descendants.
    fn evict_one(&mut self, keep: &[u32]) -> bool {
        let victim = self
            .pages
            .iter()
            .filter(|(k, _)| !keep.starts_with(k))
            .min_by_key(|(k, e)| (e.tick, std::cmp::Reverse(k.len())))
            .map(|(k, _)| k.clone());
        let Some(victim) = victim else { return false };
        let used = &mut self.used_bytes;
        self.pages.retain(|k, e| {
            if k.starts_with(&victim) {
                *used -= entry_bytes(k, &e.comp);
                false
            } else {
                true
            }
        });
        true
    }

    /// Entries from least to most recently stored.
    fn ordered(&self) -> Vec<(&Vec<u32>, &StoredPage)> {
        let mut v: Vec<_> = self.pages.iter().collect();
        v.sort_by_key(|(_, e)| e.tick);
        v
    }
}

/// Disk-backed compressed KV prefix cache. Each entry is keyed by the token prefix whose KV it
/// holds; entries survive process restarts and can be restored instead of re-prefilling.
///
/// Binary file: magic `OCAKKV02`, u32 id length + id bytes, then per entry (least recently stored
/// first) u32 key length, key u32s, u32 payload length, payload; all little endian. A file with
/// another magic (e.g. the old JSON format) or id is ignored and replaced on the next flush.
pub struct KvFileCache {
    path: std::path::PathBuf,
    id: String,
    store: CompressedKvStore,
    dirty: bool,
}

const KV_FILE_MAGIC: &[u8; 8] = b"OCAKKV02";

/// Reads the file at `path` if it starts like a cache file: another one can be larger than the memory.
fn read_if_kv_file(path: &std::path::Path, limit: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut bytes = vec![0; KV_FILE_MAGIC.len()];
    f.read_exact(&mut bytes)?;
    if bytes != KV_FILE_MAGIC {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    if f.metadata()?.len() > limit as u64 { return Err(std::io::ErrorKind::InvalidData.into()); }
    f.take(limit.saturating_sub(7) as u64).read_to_end(&mut bytes)?;
    if bytes.len() > limit { return Err(std::io::ErrorKind::InvalidData.into()); }
    Ok(bytes)
}

/// Parses a cache file into `store` (entries in file order = least recent first).
fn read_kv_file(bytes: &[u8], id: &str, store: &mut CompressedKvStore) -> Option<()> {
    struct Rd<'a>(&'a [u8]);
    impl<'a> Rd<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            if n > self.0.len() {
                return None;
            }
            let (a, b) = self.0.split_at(n);
            self.0 = b;
            Some(a)
        }
        fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
    }
    let mut r = Rd(bytes);
    if r.take(8)? != KV_FILE_MAGIC {
        return None;
    }
    let id_len = r.u32()? as usize;
    if r.take(id_len)? != id.as_bytes() {
        return None;
    }
    while !r.0.is_empty() {
        let klen = r.u32()? as usize;
        let key: Vec<u32> = r
            .take(klen.checked_mul(4)?)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let clen = r.u32()? as usize;
        let comp = r.take(clen)?;
        if !clen.is_multiple_of(36) || comp.chunks_exact(36).any(|block| {
            let d = f32::from_le_bytes(block[..4].try_into().unwrap());
            !d.is_finite() || d < 0.0 || (d > f32::MAX / 128.0 &&
                block[4..].iter().any(|&v| !(d * (v as i8 as f32)).is_finite()))
        }) { return None; }
        if !store.insert_compressed(key, comp.to_vec()) { return None; }
    }
    Some(())
}

impl KvFileCache {
    /// Opens the cache file at `path` for the model/KV layout named by `id`. Entries written under a
    /// different `id` are discarded, so one file can never feed KV of one model into another.
    pub fn open(path: impl Into<std::path::PathBuf>, max_bytes: usize, id: &str) -> Self {
        let path = path.into();
        let mut store = CompressedKvStore::new(max_bytes);
        // Pages contain at least one 36-byte block, plus two u32 lengths.
        // Include framing, including an empty page, but bound the read even if the file grows.
        let limit = max_bytes.saturating_mul(3).saturating_add(id.len()).saturating_add(20);
        if let Ok(bytes) = read_if_kv_file(&path, limit) {
            if read_kv_file(&bytes, id, &mut store).is_none() {
                store = CompressedKvStore::new(max_bytes);
            }
        }
        Self {
            path,
            id: id.to_string(),
            store,
            dirty: false,
        }
    }

    pub fn put(&mut self, prefix: &[u32], kv_f32: &[f32]) -> bool {
        if kv_f32.iter().any(|v| !v.is_finite()) { return false; }
        if self.store.put(prefix.to_vec(), kv_f32) {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    pub fn get(&self, prefix: &[u32], dst: &mut [f32]) -> bool {
        self.store.get(prefix, dst)
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }
    pub fn used_bytes(&self) -> usize {
        self.store.used_bytes()
    }

    /// Writes the cache atomically (temp file + rename) when it has changed since the last flush.
    pub fn flush(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        if !self.dirty {
            return Ok(());
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self.path.with_extension(format!(
            "tmp{}.{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos())
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
        let file = opts.open(&tmp)?;
        let write = || -> std::io::Result<()> {
            let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
            w.write_all(KV_FILE_MAGIC)?;
            w.write_all(&(self.id.len() as u32).to_le_bytes())?;
            w.write_all(self.id.as_bytes())?;
            for (key, e) in self.store.ordered() {
                w.write_all(&(key.len() as u32).to_le_bytes())?;
                for t in key {
                    w.write_all(&t.to_le_bytes())?;
                }
                w.write_all(&(e.comp.len() as u32).to_le_bytes())?;
                w.write_all(&e.comp)?;
            }
            // On disk before the rename, so a crash leaves the old file or the complete new one.
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            std::fs::rename(&tmp, &self.path)
        };
        if let Err(e) = write() {
            // A failed write (disk full) must not leave a temp file of up to the cache budget behind.
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        self.dirty = false;
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compress_f32_avx2(src: &[f32], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let nb = src.len() / 32;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let sp = src.as_ptr();
    let op = out.as_mut_ptr();
    for b in 0..nb {
        let p = sp.add(b * 32);
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));

        let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m128, _mm_shuffle_ps::<1>(m128, m128)));

        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let vinv = _mm256_set1_ps(inv);

        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));

        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);

        let dst = op.add(b * 36);
        std::ptr::copy_nonoverlapping(d.to_le_bytes().as_ptr(), dst, 4);
        _mm256_storeu_si256(dst.add(4) as *mut __m256i, packed);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompress_f32_avx2(src: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = (src.len() / 36).min(dst.len() / 32);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for b in 0..nb {
        let blk = sp.add(b * 36);
        let d = f32::from_le_bytes(*(blk as *const [u8; 4]));
        let vd = _mm256_set1_ps(d);
        let qp = blk.add(4);
        let out = dp.add(b * 32);
        for g in 0..4 {
            let q8 = _mm_loadl_epi64(qp.add(g * 8) as *const __m128i);
            let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), vd);
            _mm256_storeu_ps(out.add(g * 8), f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(base: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| base + i).collect()
    }

    #[test]
    fn a_recomputed_prefix_does_not_take_pages_twice() {
        // 6 pages. A 4-page sequence is cached; the next one resumes after its first page and computes the others again.
        let mut p = RadixPager::new(6);
        let t = seq(100, 4 * PAGE_TOKENS);
        let first: Vec<_> = (0..4).map(|_| p.alloc_page().unwrap()).collect();
        p.insert_prefix(&t, &first);
        p.release(&first);
        let m = p.match_prefix(&t);
        p.release(&m.pages[1..]);
        let mut pages = m.pages[..1].to_vec();
        while pages.len() < 4 {
            pages.push(p.alloc_page().unwrap());
        }
        p.insert_prefix(&t, &pages);
        // Room for two pages more, and the tree points at the pages in use.
        for i in 4..6u32 {
            pages.push(p.alloc_page().expect("free page"));
            let longer: Vec<u32> = t.iter().copied().chain(seq(900, (i as usize - 3) * PAGE_TOKENS)).collect();
            p.insert_prefix(&longer, &pages);
        }
        assert!(p.alloc_page().is_none());
        let m = p.match_prefix(&t);
        assert_eq!(m.pages, pages[..4]);
        p.release(&m.pages);
        p.release(&pages);
        // A page that another sequence uses stays in the tree.
        let held = p.match_prefix(&t);
        let mut other: Vec<_> = (0..2).map(|_| p.alloc_page().unwrap()).collect();
        p.insert_prefix(&t[..2 * PAGE_TOKENS], &other);
        assert_eq!(p.match_prefix(&t).pages, held.pages);
        p.release(&other);
        other.clear();
        assert_eq!(p.free_pages(), 2);
    }

    #[test]
    fn prefix_sharing_and_lru_eviction() {
        let mut p = RadixPager::new(4);
        let t1 = seq(100, 32); // 2 full pages
        let p0 = p.alloc_page().unwrap();
        let p1 = p.alloc_page().unwrap();
        p.insert_prefix(&t1, &[p0, p1]);
        p.release(&[p0, p1]);
        assert_eq!(p.cached_pages(), 2);
        assert_eq!(p.free_pages(), 2);

        // Second sequence shares first 16 tokens, diverges on second 16
        let mut t2 = t1[..16].to_vec();
        t2.extend(seq(500, 16));
        let m = p.match_prefix(&t2);
        assert_eq!(m.matched_tokens, 16);
        assert_eq!(m.pages, vec![p0]);
        let p2 = p.alloc_page().unwrap();
        p.insert_prefix(&t2, &[p0, p2]);
        p.release(&[p0, p2]);
        assert_eq!(p.cached_pages(), 3);

        // Allocate remaining free page + trigger LRU eviction of leaf p1
        let p3 = p.alloc_page().unwrap();
        let p4 = p.alloc_page().unwrap();
        assert_eq!(p4, p1);
        assert_eq!(p.stats().evictions, 1);
        p.release(&[p3, p4]);
    }

    #[test]
    fn exhaustion_returns_none_when_all_pinned() {
        let mut p = RadixPager::new(2);
        let a = p.alloc_page().unwrap();
        let b = p.alloc_page().unwrap();
        assert!(p.alloc_page().is_none());
        p.release(&[a]);
        assert_eq!(p.alloc_page(), Some(a));
        p.release(&[a, b]);
        assert_eq!(p.free_pages(), 2);
    }

    #[test]
    fn export_cached_paths() {
        let mut p = RadixPager::new(4);
        let t = seq(1, 32);
        let a = p.alloc_page().unwrap();
        let b = p.alloc_page().unwrap();
        p.insert_prefix(&t, &[a, b]);
        let ex = p.export_cached();
        assert_eq!(ex.len(), 2);
        assert!(ex.iter().any(|(path, pid)| path == &t[..16] && *pid == a));
        assert!(ex.iter().any(|(path, pid)| path == &t[..32] && *pid == b));
        p.release(&[a, b]);
    }

    #[test]
    fn disk_cache_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ocak-kv-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.json");
        let kv: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.07).sin() * 3.0).collect();
        {
            let mut cache = KvFileCache::open(&path, 1 << 20, "m");
            assert!(cache.put(&[7, 8, 9], &kv));
            cache.flush().unwrap();
        }
        let cache = KvFileCache::open(&path, 1 << 20, "m");
        let mut out = vec![0f32; kv.len()];
        assert!(cache.get(&[7, 8, 9], &mut out));
        let err = kv.iter().zip(&out).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(err < 0.02, "roundtrip error {err}");
        // A page of a different size (other model / KV layout) is rejected, not half-copied.
        let mut wrong = vec![0f32; kv.len() * 2];
        assert!(!cache.get(&[7, 8, 9], &mut wrong));
        // A file written for another model identity is ignored.
        let other = KvFileCache::open(&path, 1 << 20, "other-model");
        assert!(other.is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn compressed_store_eviction_keeps_restore_chains_intact() {
        let page = vec![0.5f32; 64];
        let one = (64 / 32) * 36;
        let chain = |base: u32, depth: usize| -> Vec<u32> { (0..depth as u32 * 16).map(|i| base + i).collect() };
        // Budget for exactly three pages (payload + 16..48 key words).
        let mut st = CompressedKvStore::new(3 * one + (16 + 32 + 48) * 4);
        assert!(st.put(chain(1000, 1), &page));
        assert!(st.put(chain(1000, 2), &page));
        assert!(st.put(chain(5000, 1), &page));
        // New chain needs room: the oldest chain (1000) is evicted whole, never 5000's depth 1.
        assert!(st.put(chain(5000, 2), &page));
        assert!(st.put(chain(5000, 3), &page));
        let mut buf = vec![0f32; 64];
        assert!(!st.get(&chain(1000, 1), &mut buf) && !st.get(&chain(1000, 2), &mut buf));
        for d in 1..=3 {
            assert!(st.get(&chain(5000, d), &mut buf), "depth {d} of the current chain");
        }
        // A chain deeper than the budget does not evict its own ancestors.
        assert!(!st.put(chain(5000, 4), &page));
        for d in 1..=3 {
            assert!(st.get(&chain(5000, d), &mut buf));
        }
    }

    #[test]
    fn disk_cache_binary_roundtrip_keeps_store_order() {
        let dir = std::env::temp_dir().join(format!("ocak-kv-bin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.bin");
        let page = vec![0.25f32; 64];
        let one = (64 / 32) * 36 + 16 * 4;
        {
            let mut c = KvFileCache::open(&path, 2 * one, "m");
            assert!(c.put(&seq(1, 16), &page));
            assert!(c.put(&seq(100, 16), &page));
            c.flush().unwrap();
        }
        let mut c = KvFileCache::open(&path, 2 * one, "m");
        assert_eq!(c.len(), 2);
        // The reopened store keeps the order: adding one more evicts the oldest (seq 1).
        assert!(c.put(&seq(200, 16), &page));
        let mut buf = vec![0f32; 64];
        assert!(!c.get(&seq(1, 16), &mut buf));
        assert!(c.get(&seq(100, 16), &mut buf) && c.get(&seq(200, 16), &mut buf));
        // A truncated file is ignored rather than half-loaded.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        assert!(KvFileCache::open(&path, 2 * one, "m").is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn compressed_kv_q8_roundtrip_and_budget() {
        let kv: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let mut store = CompressedKvStore::new(4096);
        assert!(store.put(vec![1, 2, 3], &kv));
        assert_eq!(store.used_bytes(), (1024 / 32) * 36 + 3 * 4);
        let mut out = vec![0f32; 1024];
        assert!(store.get(&[1, 2, 3], &mut out));
        let max_err = kv.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 0.025, "max_err={max_err}");
    }

    #[test]
    fn radix_tree_reclaims_dead_nodes_bounded() {
        let mut p = RadixPager::new(8);
        for round in 0u32..500 {
            let toks = seq(round * 100 + 1, 32);
            let a = p.alloc_page().unwrap();
            let b = p.alloc_page().unwrap();
            p.insert_prefix(&toks, &[a, b]);
            p.release(&[a, b]);
        }
        assert!(p.node_slots() <= 8, "node_slots leaked: {}", p.node_slots());
        assert!(p.stats().evictions > 900);
    }

    #[test]
    fn slru_protects_reused_system_prompt_against_oneshot_scans() {
        // 16-page cache: 4-page shared system prompt + 12-page one-shot scans.
        // Pure LRU evicts the shared system prompt as soon as a 16-page scan (or two 8-page scans)
        // arrives; SLRU keeps the reused system prompt in the protected tier and evicts scan leaves first.
        let mut p = RadixPager::new(16);
        let sys_prompt = seq(10_000, 4 * PAGE_TOKENS);

        let run_req = |p: &mut RadixPager, toks: &[u32]| -> usize {
            let m = p.match_prefix(toks);
            let mut pages = m.pages;
            let need = toks.len() / PAGE_TOKENS;
            while pages.len() < need {
                pages.push(p.alloc_page().unwrap());
            }
            p.insert_prefix(toks, &pages);
            p.release(&pages);
            m.matched_tokens
        };

        // Warm and promote the shared system prompt (2 accesses -> hits >= 1 -> protected).
        assert_eq!(run_req(&mut p, &sys_prompt), 0);
        assert_eq!(run_req(&mut p, &sys_prompt), 4 * PAGE_TOKENS);

        // Now flood the cache with 10 distinct one-shot 10-page scan prompts (100 pages > 16 capacity).
        for scan_id in 0..10u32 {
            let scan = seq(100_000 + scan_id * 1_000, 10 * PAGE_TOKENS);
            assert_eq!(run_req(&mut p, &scan), 0);
        }

        // The reused system prompt must still be 100% resident in cache!
        assert_eq!(run_req(&mut p, &sys_prompt), 4 * PAGE_TOKENS);
        assert!(p.node_slots() <= 16);
    }

    #[test]
    fn slru_demotes_stale_protected_entries_beyond_cap() {
        // 8-page cache -> protected_cap = 6. Promote 8 distinct single-page prefixes;
        // the oldest 2 must be demoted to probationary so they are evicted before newer protected ones.
        let mut p = RadixPager::new(8);
        let prefixes: Vec<Vec<u32>> = (0..8u32).map(|i| seq(1_000 + i * 100, PAGE_TOKENS)).collect();
        for pref in &prefixes {
            let pg = p.alloc_page().unwrap();
            p.insert_prefix(pref, &[pg]);
            p.release(&[pg]);
            // Hit once to promote to protected.
            let m = p.match_prefix(pref);
            assert_eq!(m.matched_tokens, PAGE_TOKENS);
            p.release(&m.pages);
        }
        // Allocate 2 new pages: must evict prefixes[0] and prefixes[1] (the demoted oldest ones).
        let a = p.alloc_page().unwrap();
        let b = p.alloc_page().unwrap();
        p.release(&[a, b]);
        assert_eq!(p.match_prefix(&prefixes[0]).matched_tokens, 0);
        assert_eq!(p.match_prefix(&prefixes[1]).matched_tokens, 0);
        let m7 = p.match_prefix(&prefixes[7]);
        assert_eq!(m7.matched_tokens, PAGE_TOKENS);
        p.release(&m7.pages);
    }

    #[test]
    fn pe_page_rejects_bad_scales_and_excess_before_restore() {
        let path = std::env::temp_dir().join(format!("pe-kv-{}.bin", std::process::id()));
        let mut k = KvFileCache::open(&path, 128, "m");
        assert!(!k.put(&[1], &[f32::NAN;32]));
        assert!(k.put(&[1], &[0.5;32]));
        k.flush().unwrap();
        #[cfg(unix)] {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        }
        let mut data = std::fs::read(&path).unwrap();
        assert!(read_if_kv_file(&path, data.len()-1).is_err());
        assert_eq!(KvFileCache::open(&path, 128, "m").len(), 1);
        let at = data.len()-36;
        for v in [f32::NAN, f32::INFINITY, -1.0, f32::MAX] {
            data[at..at+4].copy_from_slice(&v.to_le_bytes());
            std::fs::write(&path, &data).unwrap();
            assert!(KvFileCache::open(&path, 128, "m").is_empty());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn kv_file_of_another_format_is_not_read() {
        let path = std::env::temp_dir().join(format!("ocak-kv-other-{}.bin", std::process::id()));
        std::fs::write(&path, b"OCAKSEQ\0 a conversation").unwrap();
        assert!(read_if_kv_file(&path, 1024).is_err());
        let mut cache = KvFileCache::open(&path, 1 << 20, "m");
        assert!(cache.is_empty());
        cache.flush().unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"OCAKSEQ\0 a conversation",
            "no page was added: the file stays"
        );
        std::fs::write(&path, b"OCAKKV02 rest").unwrap();
        assert_eq!(read_if_kv_file(&path, 1024).unwrap(), b"OCAKKV02 rest");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[ignore = "benchmark"]
    fn compress_f32_speed() {
        let src: Vec<f32> = (0..4_194_304).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let t0 = std::time::Instant::now();
        let mut bytes = 0usize;
        for _ in 0..10 {
            let c = CompressedKvStore::compress_f32(&src);
            bytes = bytes.wrapping_add(c.len());
            std::hint::black_box(c);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        eprintln!("compress_f32 (16 MiB): {:.3} ms ({:.1} GB/s), bytes={bytes}", ms, 16.0 / ms);

        let comp = CompressedKvStore::compress_f32(&src);
        let mut dst = vec![0.0f32; src.len()];
        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            CompressedKvStore::decompress_f32(&comp, &mut dst);
            std::hint::black_box(&dst);
        }
        let dms = t1.elapsed().as_secs_f64() * 1e3 / 10.0;
        eprintln!("decompress_f32 (16 MiB): {:.3} ms ({:.1} GB/s)", dms, 16.0 / dms);
    }

    #[test]
    fn compress_decompress_avx2_matches_scalar() {
        let src: Vec<f32> = (0..4096)
            .map(|i| if (i / 32) == 5 { 0.0 } else { ((i as f32) * 0.17).sin() * 3.1 })
            .collect();
        let fast = CompressedKvStore::compress_f32(&src);
        let scalar = CompressedKvStore::compress_f32_scalar(&src);
        assert_eq!(fast.len(), scalar.len());
        for b in 0..(src.len() / 32) {
            let off = b * 36;
            assert_eq!(&fast[off..off + 4], &scalar[off..off + 4]);
            for i in 0..32 {
                let a = fast[off + 4 + i] as i8 as i32;
                let s = scalar[off + 4 + i] as i8 as i32;
                assert!((a - s).abs() <= 1, "blk={b} i={i}: fast={a} scalar={s}");
            }
        }
        let mut d_fast = vec![0.0f32; src.len()];
        let mut d_scalar = vec![0.0f32; src.len()];
        CompressedKvStore::decompress_f32(&fast, &mut d_fast);
        CompressedKvStore::decompress_f32_scalar(&fast, &mut d_scalar);
        assert_eq!(d_fast, d_scalar);
    }
}
