//! Cold SSD tier for [`PagedPrefixStore`](super::PagedPrefixStore).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::io::Read as _;
use std::{fs, io};

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::inline_array::try_load_safetensors_bytes;
use safetensors::tensor::{Dtype as SafeDtype, TensorView, serialize};
use serde::{Deserialize, Serialize};

use super::{
    LayerKvList, OwnedTensor, SpillResult, TEMP_FILE_SEQ, decode_hex, encode_hex,
    is_valid_sha256_hex,
};
use crate::kv_cache::KVCacheConfig;
use crate::prefix_disk::{
    KvConfigFingerprint, open_readonly_nofollow_nocache, write_bytes_nofollow_nocache,
};

const MANIFEST_VERSION: u32 = 1;
pub(super) fn block_path(blocks_dir: &Path, hex: &str) -> Option<PathBuf> {
    is_valid_sha256_hex(hex).then(|| blocks_dir.join(format!("{hex}.safetensors")))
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

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct ManifestEntry {
    hash_hex: String,
    populated_layers: Vec<usize>,
    bytes: usize,
    last_used: u64,
}

#[derive(Serialize, Deserialize)]
struct PagedManifest {
    version: u32,
    block_size: usize,
    kv_config: KvConfigFingerprint,
    entries: Vec<ManifestEntry>,
}

pub(super) struct SpillJob {
    hash: [u8; 32],
    hash_hex: String,
    populated_layers: Vec<usize>,
    tensors: Vec<OwnedTensor>,
}

fn write_block_file(blocks_dir: &Path, max_bytes: usize, job: SpillJob) -> SpillResult {
    let Some(final_path) = block_path(blocks_dir, &job.hash_hex) else {
        return (job.hash, None);
    };
    let tmp = blocks_dir.join(format!("{}.tmp.safetensors", job.hash_hex));
    let Ok(views) = job
        .tensors
        .iter()
        .map(|(n, dt, sh, b)| TensorView::new(*dt, sh.clone(), b).map(|v| (n.as_str(), v)))
        .collect::<Result<Vec<_>, _>>()
    else {
        return (job.hash, None);
    };
    let Ok(encoded) = serialize(views, None) else {
        return (job.hash, None);
    };
    let bytes = encoded.len();
    if max_bytes > 0 && bytes > max_bytes {
        return (job.hash, None);
    }
    if write_bytes_nofollow_nocache(&tmp, &encoded).is_err()
        || fs::rename(&tmp, &final_path).is_err()
    {
        let _ = fs::remove_file(&tmp);
        return (job.hash, None);
    }
    (
        job.hash,
        Some(ManifestEntry {
            hash_hex: job.hash_hex,
            populated_layers: job.populated_layers,
            bytes,
            last_used: 0,
        }),
    )
}

pub(super) struct SsdTier {
    root_dir: PathBuf,
    blocks_dir: PathBuf,
    max_bytes: usize,
    queue_depth: usize,
    pub(super) current_bytes: usize,
    clock: u64,
    pub(super) index: HashMap<[u8; 32], ManifestEntry>,
    lru: BTreeSet<(u64, [u8; 32])>,
    pub(super) job_tx: Option<mpsc::SyncSender<SpillJob>>,
    outcome_rx: mpsc::Receiver<SpillResult>,
    pub(super) worker: Option<JoinHandle<()>>,
    inflight: Arc<(Mutex<usize>, Condvar)>,
    pub(super) pending: HashSet<[u8; 32]>,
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
        fs::create_dir_all(&blocks_dir)?;
        for dir in [&root_dir, &blocks_dir] {
            for p in fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
            {
                if p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                    if dir == &blocks_dir {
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
        let (outcome_tx, outcome_rx) = mpsc::channel::<SpillResult>();
        let inflight = Arc::new((Mutex::new(0usize), Condvar::new()));
        let (w_inf, w_dir) = (Arc::clone(&inflight), blocks_dir.clone());
        let worker = std::thread::Builder::new()
            .name("paged-prefix-spill".to_owned())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let _ = outcome_tx.send(write_block_file(&w_dir, max_bytes, job));
                    let mut g = w_inf.0.lock().unwrap_or_else(|e| e.into_inner());
                    *g = g.saturating_sub(1);
                    w_inf.1.notify_all();
                }
            })?;
        let mut tier = Self {
            root_dir,
            blocks_dir,
            max_bytes,
            queue_depth,
            current_bytes: 0,
            clock: 0,
            index: HashMap::new(),
            lru: BTreeSet::new(),
            job_tx: Some(job_tx),
            outcome_rx,
            worker: Some(worker),
            inflight,
            pending: HashSet::new(),
            dropped: 0,
            manifest_dirty: false,
        };
        if let Ok(raw) = fs::read(tier.root_dir.join("manifest.json"))
            && let Ok(m) = serde_json::from_slice::<PagedManifest>(&raw)
            && m.version == MANIFEST_VERSION
            && m.block_size == block_size
            && m.kv_config == *kv_fp
        {
            for mut e in m.entries {
                if let Some(hash) = decode_hex(&e.hash_hex)
                    && !tier.index.contains_key(&hash)
                    && block_path(&tier.blocks_dir, &e.hash_hex).is_some_and(|p| {
                        p.symlink_metadata()
                            .is_ok_and(|m| m.is_file() && m.len() == e.bytes as u64)
                    })
                    && e.populated_layers.iter().all(|&l| l < kv_fp.num_layers)
                {
                    e.last_used = e.last_used.max(1);
                    tier.clock = tier.clock.max(e.last_used);
                    tier.current_bytes = tier.current_bytes.saturating_add(e.bytes);
                    tier.lru.insert((e.last_used, hash));
                    tier.index.insert(hash, e);
                }
            }
        }
        // Garbage-collect orphan `<sha256>.safetensors` files not referenced by manifest.
        if let Ok(entries) = fs::read_dir(&tier.blocks_dir) {
            for item in entries.flatten() {
                let path = item.path();
                if item.file_type().is_ok_and(|ty| ty.is_file())
                    && let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && let Some(hex) = name.strip_suffix(".safetensors")
                    && is_valid_sha256_hex(hex)
                    && decode_hex(hex).is_some_and(|h| !tier.index.contains_key(&h))
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        tier.evict_to_budget();
        Ok(tier)
    }

    pub(super) fn reap(&mut self) -> u64 {
        let mut spills = 0u64;
        while let Ok((hash, entry_opt)) = self.outcome_rx.try_recv() {
            self.pending.remove(&hash);
            if let Some(mut e) = entry_opt {
                if self.index.contains_key(&hash) {
                    self.remove(&hash, false);
                }
                self.clock = self.clock.saturating_add(1);
                e.last_used = self.clock;
                self.current_bytes = self.current_bytes.saturating_add(e.bytes);
                self.lru.insert((e.last_used, hash));
                self.index.insert(hash, e);
                self.manifest_dirty = true;
                spills = spills.saturating_add(1);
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
        // Check bounded queue capacity and budget estimate BEFORE calling the
        // synchronous `to_raw_bytes()` GPU->CPU transfer.
        {
            let g = self.inflight.0.lock().unwrap_or_else(|e| e.into_inner());
            if *g >= self.queue_depth {
                self.dropped = self.dropped.saturating_add(1);
                return;
            }
        }
        let mut estimated_bytes = 0usize;
        for kv in layers.iter().flatten() {
            let (k, v) = kv;
            if dtype_to_safe(k.dtype()).is_none() || dtype_to_safe(v.dtype()).is_none() {
                return;
            }
            estimated_bytes = estimated_bytes
                .saturating_add(k.nbytes())
                .saturating_add(v.nbytes());
        }
        if estimated_bytes == 0 || (self.max_bytes > 0 && estimated_bytes > self.max_bytes) {
            return;
        }
        let (mut populated_layers, mut tensors) = (Vec::new(), Vec::new());
        for (idx, kv) in layers.iter().enumerate() {
            let Some((k, v)) = kv else { continue };
            populated_layers.push(idx);
            for (tag, arr) in [("k", k), ("v", v)] {
                let (Some(dt), Ok(bytes)) = (dtype_to_safe(arr.dtype()), arr.to_raw_bytes()) else {
                    return;
                };
                tensors.push((
                    format!("{tag}.{idx}"),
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
            .try_send(SpillJob {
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

    pub(super) fn load_block(
        &mut self,
        hash: [u8; 32],
        cfg: &KVCacheConfig,
        block_size: usize,
    ) -> Option<LayerKvList> {
        let meta = self.index.get(&hash)?.clone();
        let path = block_path(&self.blocks_dir, &meta.hash_hex)?;
        // Enforce O_NOFOLLOW + F_NOCACHE on the descriptor and read directly
        // from the opened handle so we preserve F_NOCACHE and avoid reopen TOCTOU.
        let Ok(mut file) = open_readonly_nofollow_nocache(&path) else {
            self.remove(&hash, true);
            return None;
        };
        if !file.metadata().is_ok_and(|m| m.is_file()) {
            self.remove(&hash, true);
            return None;
        }
        let mut bytes = Vec::new();
        if file.read_to_end(&mut bytes).is_err() {
            self.remove(&hash, true);
            return None;
        }
        let Ok(loaded) = try_load_safetensors_bytes(&bytes) else {
            self.remove(&hash, true);
            return None;
        };
        let tensors: HashMap<String, Array> = loaded.into_iter().collect();
        let bs = block_size as i32;
        let mut layers: LayerKvList = (0..cfg.num_layers).map(|_| None).collect();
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
                self.remove(&hash, true);
                return None;
            };
            layers[idx] = Some((k.clone(), v.clone()));
        }
        self.clock = self.clock.saturating_add(1);
        if let Some(m) = self.index.get_mut(&hash) {
            self.lru.remove(&(m.last_used, hash));
            m.last_used = self.clock;
            self.lru.insert((self.clock, hash));
            self.manifest_dirty = true;
        }
        Some(layers)
    }

    fn remove(&mut self, hash: &[u8; 32], delete_file: bool) {
        if let Some(m) = self.index.remove(hash) {
            self.lru.remove(&(m.last_used, *hash));
            self.current_bytes = self.current_bytes.saturating_sub(m.bytes);
            self.manifest_dirty = true;
            if delete_file && let Some(p) = block_path(&self.blocks_dir, &m.hash_hex) {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn evict_to_budget(&mut self) {
        while self.max_bytes > 0 && self.current_bytes > self.max_bytes {
            let Some(&(_, oldest)) = self.lru.first() else {
                break;
            };
            self.remove(&oldest, true);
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
        };
        let Ok(bytes) = serde_json::to_vec(&manifest) else {
            return;
        };
        let tmp = self.root_dir.join(format!(
            "manifest.json.tmp.{}.{}",
            std::process::id(),
            TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if write_bytes_nofollow_nocache(&tmp, &bytes).is_ok()
            && fs::rename(&tmp, self.root_dir.join("manifest.json")).is_ok()
        {
            self.manifest_dirty = false;
        } else {
            let _ = fs::remove_file(&tmp);
        }
    }
}
