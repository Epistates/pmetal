//! Cold SSD tier for [`PagedPrefixStore`](super::PagedPrefixStore).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::{fs, io};

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::inline_array::try_load_safetensors_bytes;
use pmetal_runtime::native_common::kv_cache::QuantizedTuple;
use safetensors::tensor::{Dtype as SafeDtype, TensorView, serialize};
use serde::{Deserialize, Serialize};

use super::{
    LayerBlockData, LayerKvList, OwnedTensor, QuantizedBlockData, TEMP_FILE_SEQ, decode_hex,
    encode_hex, is_valid_sha256_hex,
};
use crate::kv_cache::{CacheMode, KVCacheConfig, MambaCache};
use crate::pmkv::crc32c;
use crate::prefix_disk::{
    KvConfigFingerprint, create_dir_private, open_verified_regular_nofollow,
    write_bytes_atomic_private,
};

const MANIFEST_VERSION: u32 = 2;

pub(super) fn block_path(blocks_dir: &Path, hex: &str) -> Option<PathBuf> {
    is_valid_sha256_hex(hex).then(|| blocks_dir.join(format!("{hex}.safetensors")))
}

pub(super) fn hybrid_path(mamba_dir: &Path, hex: &str) -> Option<PathBuf> {
    is_valid_sha256_hex(hex).then(|| mamba_dir.join(format!("{hex}.safetensors")))
}

pub(super) fn dtype_to_safe(dtype: Dtype) -> Option<SafeDtype> {
    Some(match dtype {
        Dtype::Float32 => SafeDtype::F32,
        Dtype::Float16 => SafeDtype::F16,
        Dtype::Bfloat16 => SafeDtype::BF16,
        Dtype::Uint8 => SafeDtype::U8,
        Dtype::Int8 => SafeDtype::I8,
        Dtype::Uint16 => SafeDtype::U16,
        Dtype::Int16 => SafeDtype::I16,
        Dtype::Uint32 => SafeDtype::U32,
        Dtype::Int32 => SafeDtype::I32,
        Dtype::Uint64 => SafeDtype::U64,
        Dtype::Int64 => SafeDtype::I64,
        Dtype::Bool => SafeDtype::BOOL,
        _ => return None,
    })
}

fn packed_words(dim: usize, bits: u8) -> usize {
    (dim * usize::from(bits)).div_ceil(32)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SsdItemKey {
    Block([u8; 32]),
    Hybrid([u8; 32]),
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct ManifestEntry {
    hash_hex: String,
    populated_layers: Vec<usize>,
    bytes: usize,
    #[serde(default)]
    crc32c: u32,
    last_used: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct HybridManifestEntry {
    hash_hex: String,
    mamba_num_layers: usize,
    populated_slots: Vec<(usize, bool, bool)>,
    bytes: usize,
    crc32c: u32,
    last_used: u64,
}

#[derive(Serialize, Deserialize)]
struct PagedManifest {
    version: u32,
    block_size: usize,
    kv_config: KvConfigFingerprint,
    entries: Vec<ManifestEntry>,
    #[serde(default)]
    hybrid_entries: Vec<HybridManifestEntry>,
}

pub(super) enum SpillJob {
    KvBlock {
        hash: [u8; 32],
        hash_hex: String,
        populated_layers: Vec<usize>,
        tensors: Vec<OwnedTensor>,
    },
    HybridSnapshot {
        hash: [u8; 32],
        hash_hex: String,
        mamba_num_layers: usize,
        populated_slots: Vec<(usize, bool, bool)>,
        tensors: Vec<OwnedTensor>,
    },
}

pub(super) enum SpillOutcome {
    KvBlock([u8; 32], Option<ManifestEntry>),
    HybridSnapshot([u8; 32], Option<HybridManifestEntry>),
}

fn encode_and_write_safetensors(
    dir: &Path,
    hash_hex: &str,
    max_bytes: usize,
    tensors: &[OwnedTensor],
) -> Option<(usize, u32)> {
    let final_path = block_path(dir, hash_hex)?;
    let tmp = dir.join(format!("{hash_hex}.tmp.safetensors"));
    let views = tensors
        .iter()
        .map(|(n, dt, sh, b)| TensorView::new(*dt, sh.clone(), b).map(|v| (n.as_str(), v)))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    let encoded = serialize(views, None).ok()?;
    let bytes = encoded.len();
    if max_bytes > 0 && bytes > max_bytes {
        return None;
    }
    let checksum = crc32c(&encoded);
    write_bytes_atomic_private(&tmp, &final_path, &encoded).ok()?;
    Some((bytes, checksum))
}

fn run_spill_job(
    blocks_dir: &Path,
    mamba_dir: &Path,
    max_bytes: usize,
    job: SpillJob,
) -> SpillOutcome {
    match job {
        SpillJob::KvBlock {
            hash,
            hash_hex,
            populated_layers,
            tensors,
        } => {
            let entry = encode_and_write_safetensors(blocks_dir, &hash_hex, max_bytes, &tensors)
                .map(|(bytes, checksum)| ManifestEntry {
                    hash_hex,
                    populated_layers,
                    bytes,
                    crc32c: checksum,
                    last_used: 0,
                });
            SpillOutcome::KvBlock(hash, entry)
        }
        SpillJob::HybridSnapshot {
            hash,
            hash_hex,
            mamba_num_layers,
            populated_slots,
            tensors,
        } => {
            let entry = encode_and_write_safetensors(mamba_dir, &hash_hex, max_bytes, &tensors)
                .map(|(bytes, checksum)| HybridManifestEntry {
                    hash_hex,
                    mamba_num_layers,
                    populated_slots,
                    bytes,
                    crc32c: checksum,
                    last_used: 0,
                });
            SpillOutcome::HybridSnapshot(hash, entry)
        }
    }
}

pub(super) struct SsdTier {
    root_dir: PathBuf,
    blocks_dir: PathBuf,
    mamba_dir: PathBuf,
    max_bytes: usize,
    queue_depth: usize,
    pub(super) current_bytes: usize,
    clock: u64,
    pub(super) index: HashMap<[u8; 32], ManifestEntry>,
    pub(super) hybrid_index: HashMap<[u8; 32], HybridManifestEntry>,
    lru: BTreeSet<(u64, SsdItemKey)>,
    pub(super) job_tx: Option<mpsc::SyncSender<SpillJob>>,
    outcome_rx: mpsc::Receiver<SpillOutcome>,
    pub(super) worker: Option<JoinHandle<()>>,
    inflight: Arc<(Mutex<usize>, Condvar)>,
    pub(super) pending: HashSet<[u8; 32]>,
    pub(super) pending_hybrid: HashSet<[u8; 32]>,
    pub(super) dropped: u64,
    manifest_dirty: bool,
}

impl SsdTier {
    pub(super) fn open(
        root_dir: PathBuf,
        max_bytes: usize,
        queue_depth: usize,
        block_size: usize,
        kv_fp: &KvConfigFingerprint,
    ) -> io::Result<Self> {
        let blocks_dir = root_dir.join("blocks");
        let mamba_dir = root_dir.join("mamba");
        create_dir_private(&root_dir)?;
        create_dir_private(&blocks_dir)?;
        create_dir_private(&mamba_dir)?;
        for dir in [&root_dir, &blocks_dir, &mamba_dir] {
            for p in fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
            {
                if p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                    if dir == &blocks_dir || dir == &mamba_dir {
                        n.strip_suffix(".tmp.safetensors")
                            .is_some_and(is_valid_sha256_hex)
                    } else {
                        n.strip_prefix("manifest.json.tmp.")
                            .and_then(|s| s.split_once('.'))
                            .is_some_and(|(pid, seq)| {
                                pid.parse::<u32>().is_ok() && seq.parse::<u64>().is_ok()
                            })
                    }
                }) {
                    let _ = fs::remove_file(p);
                }
            }
        }
        let queue_depth = queue_depth.max(1);
        let (job_tx, job_rx) = mpsc::sync_channel::<SpillJob>(queue_depth);
        let (outcome_tx, outcome_rx) = mpsc::channel::<SpillOutcome>();
        let inflight = Arc::new((Mutex::new(0usize), Condvar::new()));
        let (w_inf, w_blocks, w_mamba) =
            (Arc::clone(&inflight), blocks_dir.clone(), mamba_dir.clone());
        let worker = std::thread::Builder::new()
            .name("paged-prefix-spill".to_owned())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let _ = outcome_tx.send(run_spill_job(&w_blocks, &w_mamba, max_bytes, job));
                    let mut g = w_inf.0.lock().unwrap_or_else(|e| e.into_inner());
                    *g = g.saturating_sub(1);
                    w_inf.1.notify_all();
                }
            })?;
        let mut tier = Self {
            root_dir,
            blocks_dir,
            mamba_dir,
            max_bytes,
            queue_depth,
            current_bytes: 0,
            clock: 0,
            index: HashMap::new(),
            hybrid_index: HashMap::new(),
            lru: BTreeSet::new(),
            job_tx: Some(job_tx),
            outcome_rx,
            worker: Some(worker),
            inflight,
            pending: HashSet::new(),
            pending_hybrid: HashSet::new(),
            dropped: 0,
            manifest_dirty: false,
        };
        if let Ok((mut file, _)) =
            open_verified_regular_nofollow(&tier.root_dir.join("manifest.json"))
        {
            let mut raw = Vec::new();
            if file.read_to_end(&mut raw).is_ok()
                && let Ok(m) = serde_json::from_slice::<PagedManifest>(&raw)
                && m.version == MANIFEST_VERSION
                && m.block_size == block_size
                && m.kv_config == *kv_fp
            {
                for mut e in m.entries {
                    if let Some(hash) = decode_hex(&e.hash_hex)
                        && !tier.index.contains_key(&hash)
                        && block_path(&tier.blocks_dir, &e.hash_hex).is_some_and(|p| {
                            open_verified_regular_nofollow(&p)
                                .is_ok_and(|(_, meta)| meta.len() == e.bytes as u64)
                        })
                        && e.populated_layers.iter().all(|&l| l < kv_fp.num_layers)
                    {
                        e.last_used = e.last_used.max(1);
                        tier.clock = tier.clock.max(e.last_used);
                        tier.current_bytes = tier.current_bytes.saturating_add(e.bytes);
                        tier.lru.insert((e.last_used, SsdItemKey::Block(hash)));
                        tier.index.insert(hash, e);
                    }
                }
                for mut e in m.hybrid_entries {
                    if let Some(hash) = decode_hex(&e.hash_hex)
                        && !tier.hybrid_index.contains_key(&hash)
                        && hybrid_path(&tier.mamba_dir, &e.hash_hex).is_some_and(|p| {
                            open_verified_regular_nofollow(&p)
                                .is_ok_and(|(_, meta)| meta.len() == e.bytes as u64)
                        })
                        && e.populated_slots
                            .iter()
                            .all(|&(l, _, _)| l < e.mamba_num_layers)
                    {
                        e.last_used = e.last_used.max(1);
                        tier.clock = tier.clock.max(e.last_used);
                        tier.current_bytes = tier.current_bytes.saturating_add(e.bytes);
                        tier.lru.insert((e.last_used, SsdItemKey::Hybrid(hash)));
                        tier.hybrid_index.insert(hash, e);
                    }
                }
            }
        }
        // Garbage-collect orphan `<sha256>.safetensors` files not referenced by manifest.
        tier.gc_orphans(&tier.blocks_dir.clone(), |h| tier.index.contains_key(h));
        tier.gc_orphans(&tier.mamba_dir.clone(), |h| {
            tier.hybrid_index.contains_key(h)
        });
        tier.evict_to_budget();
        Ok(tier)
    }

    fn gc_orphans(&self, dir: &Path, is_live: impl Fn(&[u8; 32]) -> bool) {
        if let Ok(entries) = fs::read_dir(dir) {
            for item in entries.flatten() {
                let path = item.path();
                if item.file_type().is_ok_and(|ty| ty.is_file())
                    && let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && let Some(hex) = name.strip_suffix(".safetensors")
                    && is_valid_sha256_hex(hex)
                    && decode_hex(hex).is_some_and(|h| !is_live(&h))
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }

    pub(super) fn reap(&mut self) -> u64 {
        let mut spills = 0u64;
        while let Ok(outcome) = self.outcome_rx.try_recv() {
            match outcome {
                SpillOutcome::KvBlock(hash, entry_opt) => {
                    self.pending.remove(&hash);
                    if let Some(mut e) = entry_opt {
                        if self.index.contains_key(&hash) {
                            self.remove_block(&hash, false);
                        }
                        self.clock = self.clock.saturating_add(1);
                        e.last_used = self.clock;
                        self.current_bytes = self.current_bytes.saturating_add(e.bytes);
                        self.lru.insert((e.last_used, SsdItemKey::Block(hash)));
                        self.index.insert(hash, e);
                        self.manifest_dirty = true;
                        spills = spills.saturating_add(1);
                    }
                }
                SpillOutcome::HybridSnapshot(hash, entry_opt) => {
                    self.pending_hybrid.remove(&hash);
                    if let Some(mut e) = entry_opt {
                        if self.hybrid_index.contains_key(&hash) {
                            self.remove_hybrid(&hash, false);
                        }
                        self.clock = self.clock.saturating_add(1);
                        e.last_used = self.clock;
                        self.current_bytes = self.current_bytes.saturating_add(e.bytes);
                        self.lru.insert((e.last_used, SsdItemKey::Hybrid(hash)));
                        self.hybrid_index.insert(hash, e);
                        self.manifest_dirty = true;
                        spills = spills.saturating_add(1);
                    }
                }
            }
        }
        self.evict_to_budget();
        spills
    }

    pub(super) fn spill(&mut self, hash: [u8; 32], layers: &LayerKvList) {
        if self.index.contains_key(&hash) || self.pending.contains(&hash) {
            return;
        }
        let Some(tx) = &self.job_tx else { return };
        {
            let g = self.inflight.0.lock().unwrap_or_else(|e| e.into_inner());
            if *g >= self.queue_depth {
                self.dropped = self.dropped.saturating_add(1);
                return;
            }
        }
        let mut estimated_bytes = 0usize;
        for layer in layers.iter().flatten() {
            let arrays: Vec<&Array> = match layer {
                LayerBlockData::Standard { k, v } => vec![k, v],
                LayerBlockData::Quantized(q) => vec![
                    &q.k_packed,
                    &q.k_scales,
                    &q.k_biases,
                    &q.v_packed,
                    &q.v_scales,
                    &q.v_biases,
                ],
            };
            for arr in arrays {
                if dtype_to_safe(arr.dtype()).is_none() {
                    return;
                }
                estimated_bytes = estimated_bytes.saturating_add(arr.nbytes());
            }
        }
        if estimated_bytes == 0 || (self.max_bytes > 0 && estimated_bytes > self.max_bytes) {
            return;
        }
        let (mut populated_layers, mut tensors) = (Vec::new(), Vec::new());
        for (idx, layer) in layers.iter().enumerate() {
            let Some(data) = layer else { continue };
            populated_layers.push(idx);
            let pairs: Vec<(String, &Array)> = match data {
                LayerBlockData::Standard { k, v } => {
                    vec![(format!("k.{idx}"), k), (format!("v.{idx}"), v)]
                }
                LayerBlockData::Quantized(q) => vec![
                    (format!("k.packed.{idx}"), &q.k_packed),
                    (format!("k.scales.{idx}"), &q.k_scales),
                    (format!("k.biases.{idx}"), &q.k_biases),
                    (format!("v.packed.{idx}"), &q.v_packed),
                    (format!("v.scales.{idx}"), &q.v_scales),
                    (format!("v.biases.{idx}"), &q.v_biases),
                ],
            };
            for (name, arr) in pairs {
                let (Some(dt), Ok(bytes)) = (dtype_to_safe(arr.dtype()), arr.to_raw_bytes()) else {
                    return;
                };
                tensors.push((
                    name,
                    dt,
                    arr.shape().iter().map(|&d| d.max(0) as usize).collect(),
                    bytes,
                ));
            }
        }
        if tensors.is_empty()
            || (self.max_bytes > 0
                && tensors.iter().map(|t| t.3.len()).sum::<usize>() > self.max_bytes)
        {
            return;
        }
        *self.inflight.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        if tx
            .try_send(SpillJob::KvBlock {
                hash,
                hash_hex: encode_hex(&hash),
                populated_layers,
                tensors,
            })
            .is_ok()
        {
            self.pending.insert(hash);
        } else {
            let mut g = self.inflight.0.lock().unwrap_or_else(|e| e.into_inner());
            *g = g.saturating_sub(1);
            self.inflight.1.notify_all();
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    pub(super) fn spill_hybrid(&mut self, hash: [u8; 32], state: &MambaCache) {
        if self.hybrid_index.contains_key(&hash) || self.pending_hybrid.contains(&hash) {
            return;
        }
        let Some(tx) = &self.job_tx else { return };
        {
            let g = self.inflight.0.lock().unwrap_or_else(|e| e.into_inner());
            if *g >= self.queue_depth {
                self.dropped = self.dropped.saturating_add(1);
                return;
            }
        }
        let estimated_bytes = state.memory_usage();
        if estimated_bytes == 0 || (self.max_bytes > 0 && estimated_bytes > self.max_bytes) {
            return;
        }
        let exported = state.export_tensors("m");
        let mut tensors = Vec::with_capacity(exported.len());
        for (name, arr) in exported {
            let (Some(dt), Ok(bytes)) = (dtype_to_safe(arr.dtype()), arr.to_raw_bytes()) else {
                return;
            };
            tensors.push((
                name,
                dt,
                arr.shape().iter().map(|&d| d.max(0) as usize).collect(),
                bytes,
            ));
        }
        if tensors.is_empty()
            || (self.max_bytes > 0
                && tensors.iter().map(|t| t.3.len()).sum::<usize>() > self.max_bytes)
        {
            return;
        }
        *self.inflight.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        if tx
            .try_send(SpillJob::HybridSnapshot {
                hash,
                hash_hex: encode_hex(&hash),
                mamba_num_layers: state.num_layers(),
                populated_slots: state.populated_slots(),
                tensors,
            })
            .is_ok()
        {
            self.pending_hybrid.insert(hash);
        } else {
            let mut g = self.inflight.0.lock().unwrap_or_else(|e| e.into_inner());
            *g = g.saturating_sub(1);
            self.inflight.1.notify_all();
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    pub(super) fn load_block(
        &mut self,
        hash: [u8; 32],
        cfg: &KVCacheConfig,
        block_size: usize,
    ) -> Option<LayerKvList> {
        let meta = self.index.get(&hash)?.clone();
        let path = block_path(&self.blocks_dir, &meta.hash_hex)?;
        let Ok((mut file, fmeta)) = open_verified_regular_nofollow(&path) else {
            self.remove_block(&hash, false);
            return None;
        };
        if fmeta.len() != meta.bytes as u64 {
            self.remove_block(&hash, true);
            return None;
        }
        let mut bytes = Vec::with_capacity(meta.bytes);
        if file.read_to_end(&mut bytes).is_err() || crc32c(&bytes) != meta.crc32c {
            self.remove_block(&hash, true);
            return None;
        }
        let Ok(loaded) = try_load_safetensors_bytes(&bytes) else {
            self.remove_block(&hash, true);
            return None;
        };
        let tensors: HashMap<String, Array> = loaded.into_iter().collect();
        let bs = block_size as i32;
        let mut layers: LayerKvList = (0..cfg.num_layers).map(|_| None).collect();

        match cfg.mode {
            CacheMode::Standard => {
                for idx in meta.populated_layers {
                    let pair = tensors
                        .get(&format!("k.{idx}"))
                        .zip(tensors.get(&format!("v.{idx}")))
                        .filter(|(k, v)| {
                            k.ndim() == 4
                                && v.ndim() == 4
                                && k.dim(0) == 1
                                && v.dim(0) == 1
                                && k.dim(1) == cfg.num_kv_heads as i32
                                && v.dim(1) == cfg.num_kv_heads as i32
                                && k.dim(2) == bs
                                && v.dim(2) == bs
                                && k.dim(3) == cfg.head_dim as i32
                                && v.dim(3) == cfg.value_head_dim as i32
                                && k.dtype() == cfg.dtype
                                && v.dtype() == cfg.dtype
                        });
                    let Some((k, v)) = pair else {
                        self.remove_block(&hash, true);
                        return None;
                    };
                    layers[idx] = Some(LayerBlockData::Standard {
                        k: k.clone(),
                        v: v.clone(),
                    });
                }
            }
            CacheMode::Quantized { bits, group_size } => {
                if !self.load_quantized_layers(
                    &meta.populated_layers,
                    &tensors,
                    cfg,
                    bs,
                    bits,
                    bits,
                    group_size,
                    &mut layers,
                ) {
                    self.remove_block(&hash, true);
                    return None;
                }
            }
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => {
                if !self.load_quantized_layers(
                    &meta.populated_layers,
                    &tensors,
                    cfg,
                    bs,
                    key_bits,
                    value_bits,
                    group_size,
                    &mut layers,
                ) {
                    self.remove_block(&hash, true);
                    return None;
                }
            }
            _ => {
                self.remove_block(&hash, true);
                return None;
            }
        }

        self.clock = self.clock.saturating_add(1);
        if let Some(m) = self.index.get_mut(&hash) {
            self.lru.remove(&(m.last_used, SsdItemKey::Block(hash)));
            m.last_used = self.clock;
            self.lru.insert((self.clock, SsdItemKey::Block(hash)));
            self.manifest_dirty = true;
        }
        Some(layers)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_quantized_layers(
        &self,
        populated_layers: &[usize],
        tensors: &HashMap<String, Array>,
        cfg: &KVCacheConfig,
        bs: i32,
        key_bits: u8,
        value_bits: u8,
        group_size: usize,
        layers: &mut [Option<LayerBlockData>],
    ) -> bool {
        if group_size == 0 || cfg.head_dim % group_size != 0 || cfg.value_head_dim % group_size != 0
        {
            return false;
        }
        let exp_kp = packed_words(cfg.head_dim, key_bits) as i32;
        let exp_vp = packed_words(cfg.value_head_dim, value_bits) as i32;
        let exp_kg = (cfg.head_dim / group_size) as i32;
        let exp_vg = (cfg.value_head_dim / group_size) as i32;
        let check = |arr: &Array, expected_last: i32, is_packed: bool| {
            let dt_ok = if is_packed {
                arr.dtype() == Dtype::Uint32
            } else {
                arr.dtype() == cfg.dtype
            };
            arr.ndim() == 4
                && arr.dim(0) == 1
                && arr.dim(1) == cfg.num_kv_heads as i32
                && arr.dim(2) == bs
                && arr.dim(3) == expected_last
                && dt_ok
        };
        for &idx in populated_layers {
            let (Some(kp), Some(ks), Some(kb), Some(vp), Some(vs), Some(vb)) = (
                tensors.get(&format!("k.packed.{idx}")),
                tensors.get(&format!("k.scales.{idx}")),
                tensors.get(&format!("k.biases.{idx}")),
                tensors.get(&format!("v.packed.{idx}")),
                tensors.get(&format!("v.scales.{idx}")),
                tensors.get(&format!("v.biases.{idx}")),
            ) else {
                return false;
            };
            if !(check(kp, exp_kp, true)
                && check(ks, exp_kg, false)
                && check(kb, exp_kg, false)
                && check(vp, exp_vp, true)
                && check(vs, exp_vg, false)
                && check(vb, exp_vg, false))
            {
                return false;
            }
            let _ = QuantizedTuple {
                packed: kp.clone(),
                scales: ks.clone(),
                biases: kb.clone(),
            };
            layers[idx] = Some(LayerBlockData::Quantized(Box::new(QuantizedBlockData {
                k_packed: kp.clone(),
                k_scales: ks.clone(),
                k_biases: kb.clone(),
                v_packed: vp.clone(),
                v_scales: vs.clone(),
                v_biases: vb.clone(),
            })));
        }
        true
    }

    pub(super) fn load_hybrid(
        &mut self,
        hash: [u8; 32],
        expected_mamba_layers: usize,
    ) -> Option<MambaCache> {
        let meta = self.hybrid_index.get(&hash)?.clone();
        if meta.mamba_num_layers != expected_mamba_layers {
            return None;
        }
        let path = hybrid_path(&self.mamba_dir, &meta.hash_hex)?;
        let Ok((mut file, fmeta)) = open_verified_regular_nofollow(&path) else {
            self.remove_hybrid(&hash, false);
            return None;
        };
        if fmeta.len() != meta.bytes as u64 {
            self.remove_hybrid(&hash, true);
            return None;
        }
        let mut bytes = Vec::with_capacity(meta.bytes);
        if file.read_to_end(&mut bytes).is_err() || crc32c(&bytes) != meta.crc32c {
            self.remove_hybrid(&hash, true);
            return None;
        }
        let Ok(loaded) = try_load_safetensors_bytes(&bytes) else {
            self.remove_hybrid(&hash, true);
            return None;
        };
        let tensors: HashMap<String, Array> = loaded.into_iter().collect();
        let Ok(state) = MambaCache::import_tensors_checked(
            meta.mamba_num_layers,
            "m",
            Some(&meta.populated_slots),
            &tensors,
        ) else {
            self.remove_hybrid(&hash, true);
            return None;
        };
        self.clock = self.clock.saturating_add(1);
        if let Some(m) = self.hybrid_index.get_mut(&hash) {
            self.lru.remove(&(m.last_used, SsdItemKey::Hybrid(hash)));
            m.last_used = self.clock;
            self.lru.insert((self.clock, SsdItemKey::Hybrid(hash)));
            self.manifest_dirty = true;
        }
        Some(state)
    }

    fn remove_block(&mut self, hash: &[u8; 32], delete_file: bool) {
        if let Some(m) = self.index.remove(hash) {
            self.lru.remove(&(m.last_used, SsdItemKey::Block(*hash)));
            self.current_bytes = self.current_bytes.saturating_sub(m.bytes);
            self.manifest_dirty = true;
            if delete_file && let Some(p) = block_path(&self.blocks_dir, &m.hash_hex) {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn remove_hybrid(&mut self, hash: &[u8; 32], delete_file: bool) {
        if let Some(m) = self.hybrid_index.remove(hash) {
            self.lru.remove(&(m.last_used, SsdItemKey::Hybrid(*hash)));
            self.current_bytes = self.current_bytes.saturating_sub(m.bytes);
            self.manifest_dirty = true;
            if delete_file && let Some(p) = hybrid_path(&self.mamba_dir, &m.hash_hex) {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn evict_to_budget(&mut self) {
        while self.max_bytes > 0 && self.current_bytes > self.max_bytes {
            let Some(&(_, oldest)) = self.lru.first() else {
                break;
            };
            match oldest {
                SsdItemKey::Block(hash) => self.remove_block(&hash, true),
                SsdItemKey::Hybrid(hash) => self.remove_hybrid(&hash, true),
            }
        }
    }

    pub(super) fn wait_idle(&self) {
        let mut g = self.inflight.0.lock().unwrap_or_else(|e| e.into_inner());
        while *g > 0 {
            g = self.inflight.1.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn save_manifest(&mut self, block_size: usize, kv_fp: &KvConfigFingerprint) {
        if !self.manifest_dirty {
            return;
        }
        let manifest = PagedManifest {
            version: MANIFEST_VERSION,
            block_size,
            kv_config: kv_fp.clone(),
            entries: self.index.values().cloned().collect(),
            hybrid_entries: self.hybrid_index.values().cloned().collect(),
        };
        let Ok(bytes) = serde_json::to_vec(&manifest) else {
            return;
        };
        let tmp = self.root_dir.join(format!(
            "manifest.json.tmp.{}.{}",
            std::process::id(),
            TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let final_path = self.root_dir.join("manifest.json");
        if write_bytes_atomic_private(&tmp, &final_path, &bytes).is_ok() {
            self.manifest_dirty = false;
        }
    }
}
