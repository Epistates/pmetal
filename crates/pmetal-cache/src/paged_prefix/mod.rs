//! Unified block-paged RAM + SSD prefix cache backed by [`GlobalKvBlockPool`].
//!
//! Splits standard or affine-quantized KV caches into fixed-size token blocks
//! addressed by rolling SHA-256 chain hashes over `(namespace, cache_salt,
//! media_digest, H_{i-1}, block_tokens_i)`. Hot blocks live in an exact-LRU
//! [`GlobalKvBlockPool`] while cold blocks persist as
//! `<root>/blocks/<hex>.safetensors` (and periodic hybrid GDN/Mamba-2 boundary
//! snapshots as `<root>/mamba/<hex>.safetensors`) with CRC32C checksums indexed
//! by an atomic `<root>/manifest.json` surviving server restarts.

mod ssd;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;

use pmetal_runtime::compat::ops::{self, slice_axis};
use pmetal_runtime::compat::{Array, Exception};
use safetensors::tensor::Dtype as SafeDtype;
use sha2::{Digest, Sha256};

use crate::kv_cache::{CacheMode, ExportedLayerMeta, KVCache, KVCacheConfig, MambaCache};
use crate::paged_kv::{BlockKey, GlobalKvBlockPool, GlobalPoolStats, PoolSlotId};
use crate::prefix_disk::KvConfigFingerprint;
use ssd::SsdTier;

/// Default token count per paged prefix KV block.
pub const DEFAULT_PREFIX_BLOCK_SIZE: usize = 256;
/// Default bounded queue depth for background SSD block spills.
pub const DEFAULT_PAGED_SPILL_QUEUE: usize = 64;
/// Default periodic hybrid GDN/Mamba-2 boundary intervals in tokens.
pub const DEFAULT_HYBRID_BOUNDARY_INTERVALS: [usize; 3] = [64, 256, 1024];
/// Default RAM byte budget for hybrid GDN/Mamba-2 boundary snapshots (256 MiB).
pub const DEFAULT_MAX_HYBRID_SNAPSHOT_BYTES: usize = 256 << 20;

const POOL_HISTORY_ID: u64 = 1;
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub(super) struct QuantizedBlockData {
    pub(super) k_packed: Array,
    pub(super) k_scales: Array,
    pub(super) k_biases: Array,
    pub(super) v_packed: Array,
    pub(super) v_scales: Array,
    pub(super) v_biases: Array,
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub(super) enum LayerBlockData {
    Standard { k: Array, v: Array },
    Quantized(Box<QuantizedBlockData>),
}

type LayerKvList = Vec<Option<LayerBlockData>>;
type OwnedTensor = (String, SafeDtype, Vec<usize>, Vec<u8>);

/// Lookup and insertion key for [`PagedPrefixStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedPrefixKey<'a> {
    /// Model, precision, and LoRA adapter namespace.
    pub namespace: &'a str,
    /// Optional tenant isolation salt bytes.
    pub cache_salt: Option<&'a [u8]>,
    /// Optional SHA-256 content digest covering multimodal inputs.
    pub media_digest: Option<[u8; 32]>,
    /// Prompt token sequence.
    pub tokens: &'a [u32],
}

/// Configuration for [`PagedPrefixStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedPrefixConfig {
    /// Target uniform full-history KV cache layout (`Standard`, `Quantized`, or `AsymmetricQuantized`).
    pub kv_config: KVCacheConfig,
    /// Fixed number of tokens per KV block.
    pub block_size: usize,
    /// Maximum blocks resident in the RAM hot tier.
    pub ram_capacity_blocks: usize,
    /// Optional root directory for the SSD cold tier.
    pub ssd_dir: Option<PathBuf>,
    /// Byte budget for the SSD cold tier (`0` = unbounded).
    pub max_ssd_bytes: usize,
    /// Bounded queue depth for background SSD spills.
    pub spill_queue_depth: usize,
    /// Periodic token boundary intervals eligible for hybrid GDN/Mamba-2 snapshots.
    pub hybrid_boundary_intervals: Vec<usize>,
    /// RAM byte budget for hybrid GDN/Mamba-2 boundary snapshots (`0` = unbounded).
    pub max_hybrid_snapshot_bytes: usize,
}

impl PagedPrefixConfig {
    /// Create a configuration with default block size, spill queue depth, and hybrid boundaries.
    pub fn new(kv_config: KVCacheConfig, ram_capacity_blocks: usize) -> Self {
        Self {
            kv_config,
            block_size: DEFAULT_PREFIX_BLOCK_SIZE,
            ram_capacity_blocks,
            ssd_dir: None,
            max_ssd_bytes: 0,
            spill_queue_depth: DEFAULT_PAGED_SPILL_QUEUE,
            hybrid_boundary_intervals: DEFAULT_HYBRID_BOUNDARY_INTERVALS.to_vec(),
            max_hybrid_snapshot_bytes: DEFAULT_MAX_HYBRID_SNAPSHOT_BYTES,
        }
    }
    /// Override tokens per KV block.
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }
    /// Attach an SSD cold-tier root directory.
    pub fn with_ssd_dir(mut self, dir: PathBuf) -> Self {
        self.ssd_dir = Some(dir);
        self
    }
    /// Bound SSD cold-tier storage in bytes (`0` = unbounded).
    pub fn with_max_ssd_bytes(mut self, max_ssd_bytes: usize) -> Self {
        self.max_ssd_bytes = max_ssd_bytes;
        self
    }
    /// Override bounded background SSD spill queue depth.
    pub fn with_spill_queue_depth(mut self, depth: usize) -> Self {
        self.spill_queue_depth = depth;
        self
    }
    /// Override periodic hybrid GDN/Mamba-2 boundary intervals (in tokens).
    pub fn with_hybrid_boundary_intervals(mut self, intervals: Vec<usize>) -> Self {
        self.hybrid_boundary_intervals = intervals;
        self
    }
    /// Bound RAM storage for hybrid GDN/Mamba-2 boundary snapshots (`0` = unbounded).
    pub fn with_max_hybrid_snapshot_bytes(mut self, max_bytes: usize) -> Self {
        self.max_hybrid_snapshot_bytes = max_bytes;
        self
    }
}

/// Result of [`PagedPrefixStore::lookup_prefix_blocks`].
#[derive(Debug, Default)]
pub struct PagedLookupResult {
    /// Leading prompt tokens restored (`< key.tokens.len()`).
    pub matched_tokens: usize,
    /// Matched blocks served directly from RAM.
    pub ram_blocks: usize,
    /// Matched blocks promoted from SSD into RAM.
    pub ssd_promoted_blocks: usize,
    /// Reassembled [`KVCache`] covering `0..matched_tokens`, or `None` on miss.
    pub kv_cache: Option<KVCache>,
}

/// Runtime statistics snapshot for [`PagedPrefixStore`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PagedPrefixStats {
    /// Configured tokens per block.
    pub block_size: usize,
    /// Underlying exact-LRU [`GlobalKvBlockPool`] metrics.
    pub pool: GlobalPoolStats,
    /// Blocks currently resident in RAM.
    pub ram_blocks_resident: usize,
    /// Blocks currently indexed in the SSD cold tier.
    pub ssd_blocks_indexed: usize,
    /// Bytes currently indexed in the SSD cold tier (KV blocks + hybrid snapshots).
    pub ssd_bytes: usize,
    /// Cumulative matched blocks served from RAM.
    pub ram_block_hits: u64,
    /// Cumulative matched blocks promoted from SSD into RAM.
    pub ssd_promoted_blocks: u64,
    /// Cumulative blocks/snapshots spilled to SSD.
    pub ssd_spills: u64,
    /// Cumulative spills dropped because the bounded queue was full.
    pub dropped_spills: u64,
    /// Cumulative lookups matching at least one block.
    pub prefix_hits: u64,
    /// Cumulative lookups matching zero blocks.
    pub prefix_misses: u64,
    /// Hybrid GDN/Mamba-2 boundary snapshots currently resident in RAM.
    pub hybrid_snapshots_ram: usize,
    /// Hybrid GDN/Mamba-2 boundary snapshots currently indexed on SSD.
    pub hybrid_snapshots_ssd: usize,
    /// Total RAM bytes held by hybrid GDN/Mamba-2 boundary snapshots.
    pub hybrid_snapshot_ram_bytes: usize,
}

fn supports_paged_prefix(cfg: &KVCacheConfig) -> bool {
    matches!(
        cfg.mode,
        CacheMode::Standard | CacheMode::Quantized { .. } | CacheMode::AsymmetricQuantized { .. }
    ) && cfg.layer_windows().is_none()
        && cfg.layer_shapes.is_empty()
}

fn hash_key_prefix(h: &mut Sha256, key: &PagedPrefixKey<'_>) {
    h.update((key.namespace.len() as u64).to_le_bytes());
    h.update(key.namespace.as_bytes());
    let salt = key.cache_salt.unwrap_or(&[]);
    h.update([u8::from(key.cache_salt.is_some())]);
    h.update((salt.len() as u64).to_le_bytes());
    h.update(salt);
    h.update([u8::from(key.media_digest.is_some())]);
    h.update(key.media_digest.unwrap_or([0u8; 32]));
}

/// Compute rolling SHA-256 chain hashes for each full `block_size` block of `key.tokens`.
///
/// `H_i = SHA256(namespace || salt_len || cache_salt || media_flag || media_digest || H_{i-1} || block_tokens_i)`.
pub fn compute_block_chain_hashes(key: &PagedPrefixKey<'_>, block_size: usize) -> Vec<[u8; 32]> {
    if block_size == 0 || key.tokens.len() < block_size {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(key.tokens.len() / block_size);
    let mut prev = [0u8; 32];
    for blk in key.tokens.chunks_exact(block_size) {
        let mut h = Sha256::new();
        hash_key_prefix(&mut h, key);
        h.update(prev);
        for &tok in blk {
            h.update(tok.to_le_bytes());
        }
        prev = h.finalize().into();
        out.push(prev);
    }
    out
}

fn is_hybrid_boundary(token_len: usize, block_size: usize, intervals: &[usize]) -> bool {
    token_len > 0
        && ((block_size > 0 && token_len % block_size == 0)
            || intervals.iter().any(|&iv| iv > 0 && token_len % iv == 0))
}

fn compute_hybrid_boundary_hashes(
    key: &PagedPrefixKey<'_>,
    block_size: usize,
    intervals: &[usize],
) -> Vec<(usize, [u8; 32])> {
    if block_size == 0 || key.tokens.is_empty() {
        return Vec::new();
    }
    let full_hashes = compute_block_chain_hashes(key, block_size);
    let mut boundaries = Vec::new();
    for pos in 1..=key.tokens.len() {
        if !is_hybrid_boundary(pos, block_size, intervals) {
            continue;
        }
        if pos % block_size == 0 {
            let idx = (pos / block_size) - 1;
            boundaries.push((pos, full_hashes[idx]));
        } else {
            let full_count = pos / block_size;
            let prev = if full_count == 0 {
                [0u8; 32]
            } else {
                full_hashes[full_count - 1]
            };
            let tail = &key.tokens[full_count * block_size..pos];
            let mut h = Sha256::new();
            h.update(b"MB");
            hash_key_prefix(&mut h, key);
            h.update(prev);
            h.update((tail.len() as u64).to_le_bytes());
            for &tok in tail {
                h.update(tok.to_le_bytes());
            }
            boundaries.push((pos, h.finalize().into()));
        }
    }
    boundaries
}

/// Return `true` iff `hex` is strictly 64 lowercase hexadecimal ASCII bytes.
pub fn is_valid_sha256_hex(hex: &str) -> bool {
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn encode_hex(hash: &[u8; 32]) -> String {
    hash.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn decode_hex(hex: &str) -> Option<[u8; 32]> {
    if !is_valid_sha256_hex(hex) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn kv_fingerprint(cfg: &KVCacheConfig) -> KvConfigFingerprint {
    KvConfigFingerprint::from_config_with(cfg, "", None)
}

struct HybridRamEntry {
    mamba_num_layers: usize,
    bytes: usize,
    last_used: u64,
    state: MambaCache,
}

/// Unified block-paged RAM + SSD prefix cache store.
pub struct PagedPrefixStore {
    config: PagedPrefixConfig,
    kv_fp: KvConfigFingerprint,
    pool: GlobalKvBlockPool,
    ram_slots: Vec<Option<([u8; 32], LayerKvList)>>,
    hash_to_key: HashMap<[u8; 32], BlockKey>,
    next_seq: u64,
    hybrid_ram: HashMap<[u8; 32], HybridRamEntry>,
    hybrid_lru: BTreeSet<(u64, [u8; 32])>,
    hybrid_ram_bytes: usize,
    hybrid_clock: u64,
    ssd: Option<SsdTier>,
    stats: PagedPrefixStats,
}

impl std::fmt::Debug for PagedPrefixStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedPrefixStore")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl Drop for PagedPrefixStore {
    fn drop(&mut self) {
        if let Some(ssd) = self.ssd.as_mut() {
            ssd.job_tx.take();
            if let Some(h) = ssd.worker.take() {
                let _ = h.join();
            }
            self.stats.ssd_spills = self.stats.ssd_spills.saturating_add(ssd.reap());
            ssd.save_manifest(self.config.block_size, &self.kv_fp);
        }
    }
}

impl PagedPrefixStore {
    /// Open or initialize a block-paged prefix cache store.
    pub fn open(config: PagedPrefixConfig) -> io::Result<Self> {
        if config.block_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "block_size must be non-zero",
            ));
        }
        let (cap, kv_fp) = (
            config.ram_capacity_blocks.max(1),
            kv_fingerprint(&config.kv_config),
        );
        let ssd = config
            .ssd_dir
            .as_ref()
            .map(|d| {
                SsdTier::open(
                    d.clone(),
                    config.max_ssd_bytes,
                    config.spill_queue_depth,
                    config.block_size,
                    &kv_fp,
                )
            })
            .transpose()?;
        let stats = PagedPrefixStats {
            block_size: config.block_size,
            ..PagedPrefixStats::default()
        };
        Ok(Self {
            config,
            kv_fp,
            pool: GlobalKvBlockPool::new(cap),
            ram_slots: (0..cap).map(|_| None).collect(),
            hash_to_key: HashMap::new(),
            next_seq: 1,
            hybrid_ram: HashMap::new(),
            hybrid_lru: BTreeSet::new(),
            hybrid_ram_bytes: 0,
            hybrid_clock: 0,
            ssd,
            stats,
        })
    }

    /// Active store configuration.
    pub fn config(&self) -> &PagedPrefixConfig {
        &self.config
    }

    /// Current runtime statistics snapshot.
    pub fn stats(&self) -> PagedPrefixStats {
        let (ssd_blocks_indexed, ssd_bytes, dropped_spills, hybrid_snapshots_ssd) =
            self.ssd.as_ref().map_or((0, 0, 0, 0), |s| {
                (
                    s.index.len(),
                    s.current_bytes,
                    s.dropped,
                    s.hybrid_index.len(),
                )
            });
        PagedPrefixStats {
            pool: self.pool.stats(),
            ram_blocks_resident: self.hash_to_key.len(),
            ssd_blocks_indexed,
            ssd_bytes,
            dropped_spills,
            hybrid_snapshots_ram: self.hybrid_ram.len(),
            hybrid_snapshots_ssd,
            hybrid_snapshot_ram_bytes: self.hybrid_ram_bytes,
            ..self.stats
        }
    }

    /// Drain pending background SSD spills and atomically save `manifest.json`.
    pub fn flush(&mut self) {
        if let Some(ssd) = self.ssd.as_mut() {
            ssd.wait_idle();
            self.stats.ssd_spills = self.stats.ssd_spills.saturating_add(ssd.reap());
            ssd.save_manifest(self.config.block_size, &self.kv_fp);
        }
    }

    fn reap_ssd(&mut self) {
        if let Some(ssd) = self.ssd.as_mut() {
            self.stats.ssd_spills = self.stats.ssd_spills.saturating_add(ssd.reap());
        }
    }

    fn ram_slot_for(&self, hash: &[u8; 32]) -> Option<(PoolSlotId, BlockKey)> {
        let &pk = self.hash_to_key.get(hash)?;
        let slot = self.pool.peek_slot(pk)?;
        self.ram_slots[slot.0 as usize]
            .as_ref()
            .is_some_and(|(h, _)| h == hash)
            .then_some((slot, pk))
    }

    fn install_ram(
        &mut self,
        hash: [u8; 32],
        layers: LayerKvList,
    ) -> Result<PoolSlotId, Exception> {
        let key = self.hash_to_key.get(&hash).copied().unwrap_or_else(|| {
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            BlockKey {
                history_id: POOL_HISTORY_ID,
                layer_idx: (seq >> 32) as u32,
                block_id: seq as u32,
            }
        });
        let (slot, evicted) = self
            .pool
            .insert_or_touch(key, false)
            .map_err(|e| Exception::custom(e.to_string()))?;
        if let Some(ev_key) = evicted {
            if let Some((ev_hash, ev_layers)) = self.ram_slots[slot.0 as usize].take() {
                self.hash_to_key.remove(&ev_hash);
                if self.pool.peek_slot(ev_key).is_none()
                    && let Some(ssd) = self.ssd.as_mut()
                {
                    ssd.spill(ev_hash, &ev_layers);
                }
            }
        } else if let Some((prev, _)) = self.ram_slots[slot.0 as usize].as_ref()
            && *prev != hash
        {
            self.hash_to_key.remove(prev);
        }
        self.hash_to_key.insert(hash, key);
        self.ram_slots[slot.0 as usize] = Some((hash, layers));
        Ok(slot)
    }

    fn assemble_kv_cache(&self, blocks: &[LayerKvList]) -> Result<KVCache, Exception> {
        let cfg = &self.config.kv_config;
        match cfg.mode {
            CacheMode::Standard => {
                let mut cache = KVCache::new(cfg.clone());
                for l in 0..cfg.num_layers {
                    let (mut ks, mut vs) = (
                        Vec::with_capacity(blocks.len()),
                        Vec::with_capacity(blocks.len()),
                    );
                    for blk in blocks {
                        if let Some(LayerBlockData::Standard { k, v }) = &blk[l] {
                            ks.push(k);
                            vs.push(v);
                        }
                    }
                    if ks.is_empty() {
                        continue;
                    }
                    if ks.len() != blocks.len() {
                        return Err(Exception::custom(format!(
                            "paged prefix: inconsistent layer {l}"
                        )));
                    }
                    let (kf, vf) = if ks.len() == 1 {
                        (ks[0].clone(), vs[0].clone())
                    } else {
                        (ops::concatenate_axis(&ks, 2), ops::concatenate_axis(&vs, 2))
                    };
                    cache.update_and_fetch(l, &kf, &vf)?;
                }
                Ok(cache)
            }
            CacheMode::Quantized { .. } | CacheMode::AsymmetricQuantized { .. } => {
                let matched_tokens = blocks.len() * self.config.block_size;
                let mut tensors = HashMap::new();
                let mut layer_metas = Vec::with_capacity(cfg.num_layers);
                let mut token_count_layer = None;
                for l in 0..cfg.num_layers {
                    let mut kps = Vec::with_capacity(blocks.len());
                    let mut kss = Vec::with_capacity(blocks.len());
                    let mut kbs = Vec::with_capacity(blocks.len());
                    let mut vps = Vec::with_capacity(blocks.len());
                    let mut vss = Vec::with_capacity(blocks.len());
                    let mut vbs = Vec::with_capacity(blocks.len());
                    for blk in blocks {
                        if let Some(LayerBlockData::Quantized(q)) = &blk[l] {
                            kps.push(&q.k_packed);
                            kss.push(&q.k_scales);
                            kbs.push(&q.k_biases);
                            vps.push(&q.v_packed);
                            vss.push(&q.v_scales);
                            vbs.push(&q.v_biases);
                        }
                    }
                    if kps.is_empty() {
                        layer_metas.push(ExportedLayerMeta::Empty);
                        continue;
                    }
                    if kps.len() != blocks.len() {
                        return Err(Exception::custom(format!(
                            "paged prefix: inconsistent quantized layer {l}"
                        )));
                    }
                    if token_count_layer.is_none() {
                        token_count_layer = Some(l);
                    }
                    let join = |arrs: &[&Array]| -> Array {
                        if arrs.len() == 1 {
                            arrs[0].clone()
                        } else {
                            ops::concatenate_axis(arrs, 2)
                        }
                    };
                    tensors.insert(format!("kv.l{l}.k.packed"), join(&kps));
                    tensors.insert(format!("kv.l{l}.k.scales"), join(&kss));
                    tensors.insert(format!("kv.l{l}.k.biases"), join(&kbs));
                    tensors.insert(format!("kv.l{l}.v.packed"), join(&vps));
                    tensors.insert(format!("kv.l{l}.v.scales"), join(&vss));
                    tensors.insert(format!("kv.l{l}.v.biases"), join(&vbs));
                    layer_metas.push(ExportedLayerMeta::Affine {
                        offset: matched_tokens,
                        dtype_raw: cfg.dtype.as_i32(),
                    });
                }
                KVCache::import_tensors(
                    cfg.clone(),
                    matched_tokens,
                    token_count_layer,
                    &layer_metas,
                    &tensors,
                )
            }
            _ => Err(Exception::custom(
                "paged prefix: unsupported cache mode for assembly",
            )),
        }
    }

    /// Look up the longest contiguous prefix of full cached blocks for `key`,
    /// always leaving at least 1 suffix token un-matched. Promotes cold SSD blocks into RAM.
    pub fn lookup_prefix_blocks(
        &mut self,
        key: &PagedPrefixKey<'_>,
    ) -> Result<PagedLookupResult, Exception> {
        self.reap_ssd();
        let bs = self.config.block_size;
        let max_blocks = key
            .tokens
            .len()
            .saturating_sub(1)
            .min(self.config.kv_config.max_seq_len)
            / bs;
        if !supports_paged_prefix(&self.config.kv_config) || max_blocks == 0 {
            self.stats.prefix_misses = self.stats.prefix_misses.saturating_add(1);
            return Ok(PagedLookupResult::default());
        }
        enum Found {
            Ram(LayerKvList),
            Ssd([u8; 32]),
        }
        let hashes = compute_block_chain_hashes(
            &PagedPrefixKey {
                tokens: &key.tokens[..max_blocks * bs],
                ..*key
            },
            bs,
        );
        let mut found = Vec::with_capacity(hashes.len());
        for hash in hashes {
            if let Some((slot, pk)) = self.ram_slot_for(&hash) {
                let _ = self.pool.insert_or_touch(pk, false);
                if let Some((_, layers)) = self.ram_slots[slot.0 as usize].as_ref() {
                    found.push(Found::Ram(layers.clone()));
                    continue;
                }
            }
            if self.ssd.as_ref().is_some_and(|s| s.pending.contains(&hash)) {
                if let Some(ssd) = self.ssd.as_ref() {
                    ssd.wait_idle();
                }
                self.reap_ssd();
            }
            if self
                .ssd
                .as_ref()
                .is_some_and(|s| s.index.contains_key(&hash))
            {
                found.push(Found::Ssd(hash));
            } else {
                break;
            }
        }
        let (mut blocks, mut ram_blocks, mut ssd_promoted_blocks) =
            (Vec::with_capacity(found.len()), 0, 0);
        for item in found {
            match item {
                Found::Ram(layers) => {
                    ram_blocks += 1;
                    blocks.push(layers);
                }
                Found::Ssd(hash) => {
                    let Some(layers) = self
                        .ssd
                        .as_mut()
                        .and_then(|s| s.load_block(hash, &self.config.kv_config, bs))
                    else {
                        break;
                    };
                    let _ = self.install_ram(hash, layers.clone());
                    ssd_promoted_blocks += 1;
                    blocks.push(layers);
                }
            }
        }
        if blocks.is_empty() {
            self.stats.prefix_misses = self.stats.prefix_misses.saturating_add(1);
            return Ok(PagedLookupResult::default());
        }
        let kv_cache = self.assemble_kv_cache(&blocks)?;
        self.stats.ram_block_hits = self.stats.ram_block_hits.saturating_add(ram_blocks as u64);
        self.stats.ssd_promoted_blocks = self
            .stats
            .ssd_promoted_blocks
            .saturating_add(ssd_promoted_blocks as u64);
        self.stats.prefix_hits = self.stats.prefix_hits.saturating_add(1);
        Ok(PagedLookupResult {
            matched_tokens: blocks.len() * bs,
            ram_blocks,
            ssd_promoted_blocks,
            kv_cache: Some(kv_cache),
        })
    }

    /// Split `kv_cache` (standard or affine-quantized) into full `block_size` slices,
    /// deduplicating resident RAM blocks and scheduling SSD spills. Returns newly
    /// inserted block count (`0` for incompatible modes).
    pub fn insert_prefix_blocks(
        &mut self,
        key: &PagedPrefixKey<'_>,
        kv_cache: &KVCache,
    ) -> Result<usize, Exception> {
        self.reap_ssd();
        if !supports_paged_prefix(&self.config.kv_config)
            || !supports_paged_prefix(kv_cache.config())
        {
            return Ok(0);
        }
        let (cfg, exp) = (kv_cache.config(), &self.config.kv_config);
        if (
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.value_head_dim,
            cfg.dtype,
            cfg.mode,
        ) != (
            exp.num_layers,
            exp.num_kv_heads,
            exp.head_dim,
            exp.value_head_dim,
            exp.dtype,
            exp.mode,
        ) {
            return Err(Exception::custom("paged prefix insert: KV config mismatch"));
        }
        let bs = self.config.block_size;
        let needed = (key.tokens.len().min(kv_cache.total_tokens()) / bs) * bs;
        if needed == 0 {
            return Ok(0);
        }

        let source_layers: LayerKvList = match exp.mode {
            CacheMode::Standard => {
                let mut layer_kvs = Vec::with_capacity(exp.num_layers);
                for l in 0..exp.num_layers {
                    match kv_cache.get(l) {
                        Some((k, v))
                            if k.ndim() == 4
                                && v.ndim() == 4
                                && k.dim(0) == 1
                                && v.dim(0) == 1
                                && (k.dim(2) as usize) >= needed
                                && (v.dim(2) as usize) >= needed =>
                        {
                            layer_kvs.push(Some(LayerBlockData::Standard { k, v }))
                        }
                        Some((k, v)) => {
                            return Err(Exception::custom(format!(
                                "paged prefix insert: layer {l} {:?}/{:?} < {needed}",
                                k.shape(),
                                v.shape()
                            )));
                        }
                        None => layer_kvs.push(None),
                    }
                }
                layer_kvs
            }
            CacheMode::Quantized { .. } | CacheMode::AsymmetricQuantized { .. } => {
                let Some(exported) = kv_cache.export_tensors() else {
                    return Ok(0);
                };
                let map: HashMap<String, Array> = exported.tensors.into_iter().collect();
                let mut layer_kvs = Vec::with_capacity(exp.num_layers);
                for (l, meta) in exported.layers.iter().enumerate() {
                    match *meta {
                        ExportedLayerMeta::Empty => layer_kvs.push(None),
                        ExportedLayerMeta::Affine { offset, dtype_raw } => {
                            if offset < needed || dtype_raw != exp.dtype.as_i32() {
                                return Err(Exception::custom(format!(
                                    "paged prefix insert: quantized layer {l} offset={offset} < {needed}"
                                )));
                            }
                            let req = |s: &str| -> Result<Array, Exception> {
                                map.get(&format!("kv.l{l}.{s}")).cloned().ok_or_else(|| {
                                    Exception::custom(format!(
                                        "paged prefix insert: missing kv.l{l}.{s}"
                                    ))
                                })
                            };
                            layer_kvs.push(Some(LayerBlockData::Quantized(Box::new(
                                QuantizedBlockData {
                                    k_packed: req("k.packed")?,
                                    k_scales: req("k.scales")?,
                                    k_biases: req("k.biases")?,
                                    v_packed: req("v.packed")?,
                                    v_scales: req("v.scales")?,
                                    v_biases: req("v.biases")?,
                                },
                            ))));
                        }
                        ExportedLayerMeta::Dense { .. }
                        | ExportedLayerMeta::TurboUniform { .. }
                        | ExportedLayerMeta::TurboMixed { .. } => {
                            return Err(Exception::custom(
                                "paged prefix insert: non-affine metadata in quantized cache",
                            ));
                        }
                    }
                }
                layer_kvs
            }
            _ => return Ok(0),
        };

        if source_layers.iter().all(Option::is_none) {
            return Ok(0);
        }
        let hashes = compute_block_chain_hashes(
            &PagedPrefixKey {
                tokens: &key.tokens[..needed],
                ..*key
            },
            bs,
        );
        let mut pending_blocks: Vec<([u8; 32], LayerKvList)> = Vec::new();
        for (b_idx, hash) in hashes.into_iter().enumerate() {
            if let Some((_, pk)) = self.ram_slot_for(&hash) {
                let _ = self.pool.insert_or_touch(pk, false);
                continue;
            }
            let (start, end) = ((b_idx * bs) as i32, ((b_idx + 1) * bs) as i32);
            let layers: LayerKvList = source_layers
                .iter()
                .map(|layer| {
                    layer.as_ref().map(|d| match d {
                        LayerBlockData::Standard { k, v } => LayerBlockData::Standard {
                            k: slice_axis(k, 2, start, end),
                            v: slice_axis(v, 2, start, end),
                        },
                        LayerBlockData::Quantized(q) => {
                            LayerBlockData::Quantized(Box::new(QuantizedBlockData {
                                k_packed: slice_axis(&q.k_packed, 2, start, end),
                                k_scales: slice_axis(&q.k_scales, 2, start, end),
                                k_biases: slice_axis(&q.k_biases, 2, start, end),
                                v_packed: slice_axis(&q.v_packed, 2, start, end),
                                v_scales: slice_axis(&q.v_scales, 2, start, end),
                                v_biases: slice_axis(&q.v_biases, 2, start, end),
                            }))
                        }
                    })
                })
                .collect();
            pending_blocks.push((hash, layers));
        }
        if !pending_blocks.is_empty() {
            let to_eval: Vec<&Array> = pending_blocks
                .iter()
                .flat_map(|(_, layers)| {
                    layers.iter().flatten().flat_map(|d| match d {
                        LayerBlockData::Standard { k, v } => vec![k, v],
                        LayerBlockData::Quantized(q) => vec![
                            &q.k_packed,
                            &q.k_scales,
                            &q.k_biases,
                            &q.v_packed,
                            &q.v_scales,
                            &q.v_biases,
                        ],
                    })
                })
                .collect();
            pmetal_runtime::compat::eval(to_eval)?;
        }
        let mut inserted = 0usize;
        for (hash, layers) in pending_blocks {
            if let Some(ssd) = self.ssd.as_mut() {
                ssd.spill(hash, &layers);
            }
            self.install_ram(hash, layers)?;
            inserted += 1;
        }
        Ok(inserted)
    }

    fn install_hybrid_ram(&mut self, hash: [u8; 32], state: MambaCache, bytes: usize) {
        if self.config.max_hybrid_snapshot_bytes > 0
            && bytes > self.config.max_hybrid_snapshot_bytes
        {
            return;
        }
        if let Some(old) = self.hybrid_ram.remove(&hash) {
            self.hybrid_lru.remove(&(old.last_used, hash));
            self.hybrid_ram_bytes = self.hybrid_ram_bytes.saturating_sub(old.bytes);
        }
        self.hybrid_clock = self.hybrid_clock.saturating_add(1);
        let ts = self.hybrid_clock;
        self.hybrid_ram_bytes = self.hybrid_ram_bytes.saturating_add(bytes);
        self.hybrid_lru.insert((ts, hash));
        self.hybrid_ram.insert(
            hash,
            HybridRamEntry {
                mamba_num_layers: state.num_layers(),
                bytes,
                last_used: ts,
                state,
            },
        );
        while self.config.max_hybrid_snapshot_bytes > 0
            && self.hybrid_ram_bytes > self.config.max_hybrid_snapshot_bytes
        {
            let Some(&(_, oldest_hash)) = self.hybrid_lru.first() else {
                break;
            };
            self.hybrid_lru.pop_first();
            if let Some(ev) = self.hybrid_ram.remove(&oldest_hash) {
                self.hybrid_ram_bytes = self.hybrid_ram_bytes.saturating_sub(ev.bytes);
            }
        }
    }

    /// Attach a hybrid GDN/Mamba-2 [`MambaCache`] boundary snapshot keyed by
    /// the rolling block chain hash at `key.tokens.len()`.
    ///
    /// Returns `Ok(false)` when `key.tokens.len()` is not a configured boundary,
    /// `state` is empty, or `state.memory_usage()` exceeds
    /// `max_hybrid_snapshot_bytes`.
    pub fn insert_hybrid_boundary_snapshot(
        &mut self,
        key: &PagedPrefixKey<'_>,
        state: &MambaCache,
    ) -> Result<bool, Exception> {
        self.reap_ssd();
        if state.is_empty()
            || !is_hybrid_boundary(
                key.tokens.len(),
                self.config.block_size,
                &self.config.hybrid_boundary_intervals,
            )
        {
            return Ok(false);
        }
        let bytes = state.memory_usage();
        if bytes == 0
            || (self.config.max_hybrid_snapshot_bytes > 0
                && bytes > self.config.max_hybrid_snapshot_bytes)
        {
            return Ok(false);
        }
        let boundaries = compute_hybrid_boundary_hashes(
            key,
            self.config.block_size,
            &self.config.hybrid_boundary_intervals,
        );
        let Some(&(_, hash)) = boundaries.last() else {
            return Ok(false);
        };
        let cloned = state.clone();
        cloned.eval();
        if let Some(ssd) = self.ssd.as_mut() {
            ssd.spill_hybrid(hash, &cloned);
        }
        self.install_hybrid_ram(hash, cloned, bytes);
        Ok(true)
    }

    /// Look up the deepest hybrid GDN/Mamba-2 boundary snapshot covering
    /// `<= key.tokens.len()` whose layer count matches `expected_mamba_layers`.
    /// Promotes cold SSD snapshots into RAM and verifies CRC32C on load.
    pub fn lookup_hybrid_boundary_snapshot(
        &mut self,
        key: &PagedPrefixKey<'_>,
        expected_mamba_layers: usize,
    ) -> Result<Option<(usize, MambaCache)>, Exception> {
        self.reap_ssd();
        let boundaries = compute_hybrid_boundary_hashes(
            key,
            self.config.block_size,
            &self.config.hybrid_boundary_intervals,
        );
        for (pos, hash) in boundaries.into_iter().rev() {
            if let Some(entry) = self.hybrid_ram.get_mut(&hash)
                && entry.mamba_num_layers == expected_mamba_layers
            {
                self.hybrid_clock = self.hybrid_clock.saturating_add(1);
                let ts = self.hybrid_clock;
                self.hybrid_lru.remove(&(entry.last_used, hash));
                entry.last_used = ts;
                self.hybrid_lru.insert((ts, hash));
                return Ok(Some((pos, entry.state.clone())));
            }
            if self
                .ssd
                .as_ref()
                .is_some_and(|s| s.pending_hybrid.contains(&hash))
            {
                if let Some(ssd) = self.ssd.as_ref() {
                    ssd.wait_idle();
                }
                self.reap_ssd();
            }
            if let Some(state) = self
                .ssd
                .as_mut()
                .and_then(|s| s.load_hybrid(hash, expected_mamba_layers))
            {
                let bytes = state.memory_usage();
                self.install_hybrid_ram(hash, state.clone(), bytes);
                return Ok(Some((pos, state)));
            }
        }
        Ok(None)
    }
}
