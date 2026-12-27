//! SSD-backed tier for [`PrefixCache`](crate::prefix_cache::PrefixCache).
//!
//! Spills evicted RAM prefixes to `.safetensors` + `.json` files in a cache
//! directory and reloads them across memory-pressure evictions or server
//! restarts. Only the lightweight token index lives in RAM while entries reside
//! on disk.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::inline_array::try_load_safetensors_shard;
use safetensors::tensor::{Dtype as SafeDtype, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::{CacheMode, ExportedLayerMeta, KVCache, KVCacheConfig, MambaCache};

/// Default bounded queue depth for background SSD prefix-cache spills.
pub const DEFAULT_MAX_INFLIGHT_WRITES: usize = 4;

/// Serializable mirror of [`CacheMode`] for disk sidecar compatibility checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub(crate) enum ModeFingerprint {
    Standard,
    LayerWindows {
        windows: Vec<Option<usize>>,
    },
    SlidingWindow {
        window_size: usize,
    },
    Rotating {
        max_size: usize,
        keep: usize,
    },
    Quantized {
        bits: u8,
        group_size: usize,
    },
    AsymmetricQuantized {
        key_bits: u8,
        value_bits: u8,
        group_size: usize,
    },
    TurboQuant,
}

/// Serializable mirror of [`KVCacheConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct KvConfigFingerprint {
    #[serde(default)]
    pub(crate) model_namespace: String,
    #[serde(default)]
    pub(crate) mamba_num_layers: Option<usize>,
    pub(crate) num_layers: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) value_head_dim: usize,
    pub(crate) dtype_raw: i32,
    pub(crate) mode: ModeFingerprint,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) layer_shapes: Vec<(usize, usize, usize)>,
}

impl KvConfigFingerprint {
    pub(crate) fn from_config_with(
        cfg: &KVCacheConfig,
        model_namespace: &str,
        mamba_num_layers: Option<usize>,
    ) -> Self {
        let mode = match cfg.mode {
            CacheMode::Standard => match cfg.layer_windows() {
                Some(windows) => ModeFingerprint::LayerWindows {
                    windows: windows.to_vec(),
                },
                None => ModeFingerprint::Standard,
            },
            CacheMode::SlidingWindow { window_size } => {
                ModeFingerprint::SlidingWindow { window_size }
            }
            CacheMode::Rotating { max_size, keep } => ModeFingerprint::Rotating { max_size, keep },
            CacheMode::Quantized { bits, group_size } => {
                ModeFingerprint::Quantized { bits, group_size }
            }
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => ModeFingerprint::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            },
            CacheMode::TurboQuant { .. } => ModeFingerprint::TurboQuant,
        };
        Self {
            model_namespace: model_namespace.to_owned(),
            mamba_num_layers,
            num_layers: cfg.num_layers,
            max_seq_len: cfg.max_seq_len,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            value_head_dim: cfg.value_head_dim,
            dtype_raw: cfg.dtype.as_i32(),
            layer_shapes: cfg.layer_shapes.clone(),
            mode,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskSidecar {
    version: u32,
    digest: String,
    tokens: Vec<u32>,
    kv_config: KvConfigFingerprint,
    total_tokens: usize,
    token_count_layer: Option<usize>,
    layer_metas: Vec<ExportedLayerMeta>,
    mamba_num_layers: usize,
    mark_positions: Vec<usize>,
    #[serde(default)]
    mark_slots: Vec<Vec<(usize, bool, bool)>>,
    bytes: usize,
    last_used: u64,
}

const SIDECAR_VERSION: u32 = 2;

/// Shared metadata descriptor for radix tree lookups (RAM and SSD tiers).
pub(crate) trait RadixEntryMeta {
    fn tokens_slice(&self) -> &[u32];
    fn mark_positions(&self) -> &[usize];

    fn is_stateless(&self) -> bool {
        self.mark_positions().is_empty()
    }

    fn usable_for(&self, limit: usize) -> usize {
        let marks = self.mark_positions();
        if marks.is_empty() {
            return limit;
        }
        // Largest recorded recurrent mark <= limit.
        let idx = marks.partition_point(|&pos| pos <= limit);
        if idx > 0 { marks[idx - 1] } else { 0 }
    }
}

#[derive(Debug)]
struct RadixEdge {
    tokens: Vec<u32>,
    child: RadixNode,
}

/// Compressed Patricia radix tree shared between RAM and SSD prefix tiers.
///
/// Stores a `Vec<u64>` of entry IDs per terminal token node so entries with the
/// same token sequence under distinct model/adapter/KV fingerprints coexist
/// without overwriting each other or corrupting `prefix_eligible_count`.
#[derive(Debug, Default)]
pub(crate) struct RadixNode {
    edges: HashMap<u32, RadixEdge>,
    entries: Vec<u64>,
    /// Stateless or multi-mark entries in this subtree (eligible for partial-prefix reuse).
    prefix_eligible_count: usize,
}

pub(crate) fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl RadixNode {
    pub(crate) fn entries_at(&self, mut tokens: &[u32]) -> &[u64] {
        let mut node = self;
        while let Some(&first) = tokens.first() {
            let Some(edge) = node.edges.get(&first) else {
                return &[];
            };
            if tokens.len() < edge.tokens.len() || !tokens.starts_with(&edge.tokens) {
                return &[];
            }
            tokens = &tokens[edge.tokens.len()..];
            node = &edge.child;
        }
        &node.entries
    }

    pub(crate) fn insert(&mut self, tokens: &[u32], id: u64, prefix_eligible: bool) {
        if prefix_eligible {
            self.prefix_eligible_count += 1;
        }
        let Some(&first) = tokens.first() else {
            self.entries.push(id);
            return;
        };
        let Some(mut edge) = self.edges.remove(&first) else {
            let leaf = RadixNode {
                edges: HashMap::new(),
                entries: vec![id],
                prefix_eligible_count: usize::from(prefix_eligible),
            };
            self.edges.insert(
                first,
                RadixEdge {
                    tokens: tokens.to_vec(),
                    child: leaf,
                },
            );
            return;
        };

        let shared = common_prefix(&edge.tokens, tokens);
        if shared == edge.tokens.len() {
            edge.child.insert(&tokens[shared..], id, prefix_eligible);
            self.edges.insert(first, edge);
            return;
        }

        let old_tail = edge.tokens.split_off(shared);
        let old_first = old_tail[0];
        let old_eligible = edge.child.prefix_eligible_count;
        let old_child = edge.child;

        let mut mid = RadixNode {
            edges: HashMap::new(),
            entries: Vec::new(),
            prefix_eligible_count: old_eligible + usize::from(prefix_eligible),
        };
        mid.edges.insert(
            old_first,
            RadixEdge {
                tokens: old_tail,
                child: old_child,
            },
        );
        if shared == tokens.len() {
            mid.entries.push(id);
        } else {
            let new_tail = tokens[shared..].to_vec();
            let new_first = new_tail[0];
            mid.edges.insert(
                new_first,
                RadixEdge {
                    tokens: new_tail,
                    child: RadixNode {
                        edges: HashMap::new(),
                        entries: vec![id],
                        prefix_eligible_count: usize::from(prefix_eligible),
                    },
                },
            );
        }
        self.edges.insert(
            first,
            RadixEdge {
                tokens: edge.tokens,
                child: mid,
            },
        );
    }

    pub(crate) fn remove(&mut self, tokens: &[u32], id: u64, prefix_eligible: bool) -> bool {
        let Some(&first) = tokens.first() else {
            if let Some(pos) = self.entries.iter().position(|&x| x == id) {
                self.entries.swap_remove(pos);
                if prefix_eligible {
                    self.prefix_eligible_count = self.prefix_eligible_count.saturating_sub(1);
                }
                return true;
            }
            return false;
        };
        let Some(mut edge) = self.edges.remove(&first) else {
            return false;
        };
        if tokens.len() < edge.tokens.len() || !tokens.starts_with(&edge.tokens) {
            self.edges.insert(first, edge);
            return false;
        }
        let removed = edge
            .child
            .remove(&tokens[edge.tokens.len()..], id, prefix_eligible);
        if removed && prefix_eligible {
            self.prefix_eligible_count = self.prefix_eligible_count.saturating_sub(1);
        }

        if edge.child.entries.is_empty() && edge.child.edges.is_empty() {
            return removed;
        }
        if edge.child.entries.is_empty() && edge.child.edges.len() == 1 {
            let (_, grand) = edge.child.edges.drain().next().expect("len == 1");
            edge.tokens.extend_from_slice(&grand.tokens);
            edge.child = grand.child;
        }
        self.edges.insert(first, edge);
        removed
    }

    fn collect_eligible_ids<M: RadixEntryMeta>(
        &self,
        entries: &HashMap<u64, M>,
        out: &mut Vec<u64>,
    ) {
        if self.prefix_eligible_count == 0 {
            return;
        }
        for &id in &self.entries {
            if entries.get(&id).is_some_and(|e| {
                e.is_stateless()
                    || e.mark_positions().len() > 1
                    || e.mark_positions()
                        .first()
                        .is_some_and(|&p| p < e.tokens_slice().len())
            }) {
                out.push(id);
            }
        }
        for edge in self.edges.values() {
            if edge.child.prefix_eligible_count > 0 {
                edge.child.collect_eligible_ids(entries, out);
            }
        }
    }

    /// Return candidate `(usable_len, entry_id)` pairs ordered longest-usable first,
    /// breaking ties by shortest stored token sequence (minimum rollback).
    pub(crate) fn find_candidates<M: RadixEntryMeta>(
        &self,
        incoming: &[u32],
        entries: &HashMap<u64, M>,
    ) -> Vec<(usize, u64)> {
        if incoming.len() < 2 || entries.is_empty() {
            return Vec::new();
        }
        let max_usable = incoming.len() - 1;
        let mut path: Vec<(usize, &RadixNode)> = Vec::new();
        let mut div_branch: Option<(usize, &RadixNode)> = None;
        let mut depth = 0usize;
        let mut node = self;

        loop {
            path.push((depth, node));
            if depth >= incoming.len() {
                break;
            }
            let Some(edge) = node.edges.get(&incoming[depth]) else {
                break;
            };
            let m = common_prefix(&edge.tokens, &incoming[depth..]);
            if m < edge.tokens.len() {
                let div_usable = (depth + m).min(max_usable);
                if div_usable > 0 && edge.child.prefix_eligible_count > 0 {
                    div_branch = Some((div_usable, &edge.child));
                }
                break;
            }
            depth += m;
            node = &edge.child;
        }

        let mut flat: Vec<(usize, u64)> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();

        if let Some((div_usable, branch)) = div_branch {
            let mut ids = Vec::new();
            branch.collect_eligible_ids(entries, &mut ids);
            for id in ids {
                if seen.insert(id) {
                    let e = &entries[&id];
                    let u = e.usable_for(div_usable);
                    if u > 0 {
                        flat.push((u, id));
                    }
                }
            }
        }

        for &(node_depth, node) in path.iter().rev() {
            if node_depth == 0 {
                break;
            }
            for &id in &node.entries {
                if seen.insert(id) {
                    let e = &entries[&id];
                    let u = e.usable_for(node_depth.min(max_usable));
                    if u > 0 {
                        flat.push((u, id));
                    }
                }
            }
            let eligible_usable = node_depth.min(max_usable);
            if eligible_usable > 0 && node.prefix_eligible_count > 0 {
                let mut ids = Vec::new();
                node.collect_eligible_ids(entries, &mut ids);
                for id in ids {
                    if seen.insert(id) {
                        let e = &entries[&id];
                        let u = e.usable_for(eligible_usable);
                        if u > 0 {
                            flat.push((u, id));
                        }
                    }
                }
            }
        }

        flat.sort_by_key(|&(u, id)| (std::cmp::Reverse(u), entries[&id].tokens_slice().len()));
        flat
    }
}

#[derive(Debug)]
struct DiskEntry {
    sidecar: DiskSidecar,
    weights_path: PathBuf,
    sidecar_path: PathBuf,
}

impl RadixEntryMeta for DiskEntry {
    fn tokens_slice(&self) -> &[u32] {
        &self.sidecar.tokens
    }

    fn mark_positions(&self) -> &[usize] {
        &self.sidecar.mark_positions
    }
}

/// Decoded full entry loaded from SSD for promotion into RAM and rollback to `usable_len`.
pub(crate) struct LoadedDiskEntry {
    pub(crate) tokens: Vec<u32>,
    pub(crate) cache: KVCache,
    pub(crate) recurrent_marks: Vec<(usize, MambaCache)>,
    pub(crate) usable_len: usize,
}

struct OwnedTensorBlob {
    name: String,
    dtype: SafeDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

struct WriteJob {
    dir: PathBuf,
    digest: String,
    tokens: Vec<u32>,
    kv_fp: KvConfigFingerprint,
    total_tokens: usize,
    token_count_layer: Option<usize>,
    layer_metas: Vec<ExportedLayerMeta>,
    mamba_num_layers: usize,
    mark_positions: Vec<usize>,
    mark_slots: Vec<Vec<(usize, bool, bool)>>,
    max_bytes: usize,
    last_used: u64,
    blobs: Vec<OwnedTensorBlob>,
}

enum WriteOutcome {
    Stored {
        digest: String,
        sidecar: Box<DiskSidecar>,
        weights_path: PathBuf,
        sidecar_path: PathBuf,
    },
    Skipped {
        digest: String,
    },
}

struct AsyncDiskWriter {
    job_tx: Option<mpsc::SyncSender<WriteJob>>,
    outcome_rx: mpsc::Receiver<WriteOutcome>,
    worker: Option<JoinHandle<()>>,
    inflight_state: Arc<(Mutex<usize>, Condvar)>,
    pending_digests: HashSet<String>,
    dropped_writes: u64,
}

impl std::fmt::Debug for AsyncDiskWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncDiskWriter")
            .field("pending", &self.pending_count())
            .field("dropped_writes", &self.dropped_writes)
            .finish_non_exhaustive()
    }
}

fn dtype_to_safetensors(dtype: Dtype) -> Option<SafeDtype> {
    match dtype {
        Dtype::Float32 => Some(SafeDtype::F32),
        Dtype::Float16 => Some(SafeDtype::F16),
        Dtype::Bfloat16 => Some(SafeDtype::BF16),
        Dtype::Uint8 => Some(SafeDtype::U8),
        Dtype::Int8 => Some(SafeDtype::I8),
        Dtype::Uint16 => Some(SafeDtype::U16),
        Dtype::Int16 => Some(SafeDtype::I16),
        Dtype::Uint32 => Some(SafeDtype::U32),
        Dtype::Int32 => Some(SafeDtype::I32),
        Dtype::Uint64 => Some(SafeDtype::U64),
        Dtype::Int64 => Some(SafeDtype::I64),
        Dtype::Bool => Some(SafeDtype::BOOL),
        Dtype::Complex64 | _ => None,
    }
}

fn snapshot_tensors(tensors: Vec<(String, Array)>) -> Option<Vec<OwnedTensorBlob>> {
    let mut blobs = Vec::with_capacity(tensors.len());
    for (name, arr) in tensors {
        let dtype = dtype_to_safetensors(arr.dtype())?;
        let shape: Vec<usize> = arr.shape().iter().map(|&d| d.max(0) as usize).collect();
        let bytes = match arr.to_raw_bytes() {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    tensor = %name,
                    error = %e,
                    "failed snapshotting tensor bytes for disk spill"
                );
                return None;
            }
        };
        blobs.push(OwnedTensorBlob {
            name,
            dtype,
            shape,
            bytes,
        });
    }
    Some(blobs)
}

fn execute_write_job(job: WriteJob) -> WriteOutcome {
    let tmp_weights = job.dir.join(format!("{}.tmp.safetensors", job.digest));
    let final_weights = job.dir.join(format!("{}.safetensors", job.digest));
    let tmp_sidecar = job.dir.join(format!("{}.tmp.json", job.digest));
    let final_sidecar = job.dir.join(format!("{}.json", job.digest));

    let views: Vec<(&str, TensorView<'_>)> = match job
        .blobs
        .iter()
        .map(|b| {
            TensorView::new(b.dtype, b.shape.clone(), &b.bytes).map(|view| (b.name.as_str(), view))
        })
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                digest = %job.digest,
                error = %e,
                "failed building safetensors tensor views"
            );
            return WriteOutcome::Skipped { digest: job.digest };
        }
    };

    if let Err(e) = serialize_to_file(views, None, &tmp_weights) {
        tracing::warn!(
            target: "pmetal_cache::prefix_disk",
            path = %tmp_weights.display(),
            error = %e,
            "failed writing async prefix cache safetensors shard"
        );
        let _ = fs::remove_file(&tmp_weights);
        return WriteOutcome::Skipped { digest: job.digest };
    }
    if let Err(e) = fs::rename(&tmp_weights, &final_weights) {
        tracing::warn!(
            target: "pmetal_cache::prefix_disk",
            path = %final_weights.display(),
            error = %e,
            "failed renaming async prefix cache shard"
        );
        let _ = fs::remove_file(&tmp_weights);
        return WriteOutcome::Skipped { digest: job.digest };
    }

    let disk_bytes = fs::metadata(&final_weights).map_or(0, |m| m.len() as usize);
    if job.max_bytes > 0 && disk_bytes > job.max_bytes {
        let _ = fs::remove_file(&final_weights);
        return WriteOutcome::Skipped { digest: job.digest };
    }

    let sidecar = DiskSidecar {
        version: SIDECAR_VERSION,
        digest: job.digest.clone(),
        tokens: job.tokens,
        kv_config: job.kv_fp,
        total_tokens: job.total_tokens,
        token_count_layer: job.token_count_layer,
        layer_metas: job.layer_metas,
        mamba_num_layers: job.mamba_num_layers,
        mark_positions: job.mark_positions,
        mark_slots: job.mark_slots,
        bytes: disk_bytes,
        last_used: job.last_used,
    };

    let json_bytes = match serde_json::to_vec(&sidecar) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                error = %e,
                "failed serializing async prefix cache sidecar"
            );
            let _ = fs::remove_file(&final_weights);
            return WriteOutcome::Skipped { digest: job.digest };
        }
    };
    if let Err(e) = fs::write(&tmp_sidecar, &json_bytes) {
        tracing::warn!(
            target: "pmetal_cache::prefix_disk",
            path = %tmp_sidecar.display(),
            error = %e,
            "failed writing async prefix sidecar"
        );
        let _ = fs::remove_file(&tmp_sidecar);
        let _ = fs::remove_file(&final_weights);
        return WriteOutcome::Skipped { digest: job.digest };
    }
    if let Err(e) = fs::rename(&tmp_sidecar, &final_sidecar) {
        tracing::warn!(
            target: "pmetal_cache::prefix_disk",
            path = %final_sidecar.display(),
            error = %e,
            "failed renaming async prefix sidecar"
        );
        let _ = fs::remove_file(&tmp_sidecar);
        let _ = fs::remove_file(&final_weights);
        return WriteOutcome::Skipped { digest: job.digest };
    }

    WriteOutcome::Stored {
        digest: job.digest,
        sidecar: Box::new(sidecar),
        weights_path: final_weights,
        sidecar_path: final_sidecar,
    }
}

impl AsyncDiskWriter {
    fn spawn(max_inflight: usize) -> std::io::Result<Self> {
        let (job_tx, job_rx) = mpsc::sync_channel::<WriteJob>(max_inflight.max(1));
        let (outcome_tx, outcome_rx) = mpsc::channel::<WriteOutcome>();
        let inflight_state = Arc::new((Mutex::new(0usize), Condvar::new()));
        let inflight_worker = Arc::clone(&inflight_state);

        let worker = std::thread::Builder::new()
            .name("prefix-disk-writer".to_owned())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                {
                    // SAFETY: Setting QoS on the current background worker thread
                    // has no memory safety preconditions and isolates SSD spills
                    // from latency-critical decode/read paths.
                    #[allow(unsafe_code)]
                    unsafe {
                        libc::pthread_set_qos_class_self_np(
                            libc::qos_class_t::QOS_CLASS_UTILITY,
                            0,
                        );
                    }
                }
                while let Ok(job) = job_rx.recv() {
                    let outcome = execute_write_job(job);
                    let _ = outcome_tx.send(outcome);
                    let (lock, cvar) = &*inflight_worker;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = guard.saturating_sub(1);
                    cvar.notify_all();
                }
            })?;

        Ok(Self {
            job_tx: Some(job_tx),
            outcome_rx,
            worker: Some(worker),
            inflight_state,
            pending_digests: HashSet::new(),
            dropped_writes: 0,
        })
    }

    fn pending_count(&self) -> usize {
        let (lock, _) = &*self.inflight_state;
        *lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn try_submit(&mut self, job: WriteJob) {
        let Some(tx) = &self.job_tx else {
            return;
        };
        let digest = job.digest.clone();
        {
            let (lock, _) = &*self.inflight_state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            *guard += 1;
        }
        match tx.try_send(job) {
            Ok(()) => {
                self.pending_digests.insert(digest);
            }
            Err(mpsc::TrySendError::Full(_)) | Err(mpsc::TrySendError::Disconnected(_)) => {
                let (lock, cvar) = &*self.inflight_state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                *guard = guard.saturating_sub(1);
                cvar.notify_all();
                self.dropped_writes = self.dropped_writes.saturating_add(1);
                tracing::debug!(
                    target: "pmetal_cache::prefix_disk",
                    digest = %digest,
                    dropped_writes = self.dropped_writes,
                    "prefix disk spill queue full; dropping write to protect decode latency"
                );
            }
        }
    }

    fn wait_idle(&self) {
        let (lock, cvar) = &*self.inflight_state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *guard > 0 {
            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn shutdown(&mut self) {
        self.job_tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Persistent SSD-backed tier for evicted prefix-cache entries.
#[derive(Debug)]
pub struct PrefixDiskTier {
    dir: PathBuf,
    max_bytes: usize,
    current_bytes: usize,
    clock: u64,
    next_id: u64,
    entries: HashMap<u64, DiskEntry>,
    digest_to_id: HashMap<String, u64>,
    radix: RadixNode,
    lru: BTreeSet<(u64, u64)>,
    async_writer: Option<AsyncDiskWriter>,
}

impl Drop for PrefixDiskTier {
    fn drop(&mut self) {
        if let Some(writer) = &mut self.async_writer {
            writer.shutdown();
        }
        self.reap_completed();
    }
}

impl PrefixDiskTier {
    /// Open or initialize an SSD prefix-cache directory bounded by `max_bytes`
    /// (`0` disables byte eviction).
    pub fn open(dir: PathBuf, max_bytes: usize) -> std::io::Result<Self> {
        fs::create_dir_all(&dir)?;
        let mut tier = Self {
            dir,
            max_bytes,
            current_bytes: 0,
            clock: 0,
            next_id: 1,
            entries: HashMap::new(),
            digest_to_id: HashMap::new(),
            radix: RadixNode::default(),
            lru: BTreeSet::new(),
            async_writer: None,
        };
        tier.scan_existing();
        tier.evict_to_budget();
        Ok(tier)
    }

    /// Open or initialize an SSD prefix-cache directory with a bounded
    /// background utility-QoS writer thread.
    pub fn open_async(
        dir: PathBuf,
        max_bytes: usize,
        max_inflight: usize,
    ) -> std::io::Result<Self> {
        let mut tier = Self::open(dir, max_bytes)?;
        tier.async_writer = Some(AsyncDiskWriter::spawn(max_inflight)?);
        Ok(tier)
    }

    /// Number of background spills currently queued or being written.
    pub fn pending_writes(&self) -> usize {
        self.async_writer
            .as_ref()
            .map_or(0, AsyncDiskWriter::pending_count)
    }

    /// Total number of background spills dropped because the bounded queue was full.
    pub fn dropped_writes(&self) -> u64 {
        self.async_writer.as_ref().map_or(0, |w| w.dropped_writes)
    }

    /// Drain completed background writes into the disk index.
    pub(crate) fn reap_completed(&mut self) {
        let mut outcomes = Vec::new();
        if let Some(writer) = &mut self.async_writer {
            while let Ok(outcome) = writer.outcome_rx.try_recv() {
                match &outcome {
                    WriteOutcome::Stored { digest, .. } | WriteOutcome::Skipped { digest } => {
                        writer.pending_digests.remove(digest);
                    }
                }
                outcomes.push(outcome);
            }
        }
        for outcome in outcomes {
            if let WriteOutcome::Stored {
                digest,
                mut sidecar,
                weights_path,
                sidecar_path,
            } = outcome
            {
                if let Some(&old_id) = self.digest_to_id.get(&digest) {
                    // The worker has already atomically renamed the new shard and sidecar onto
                    // the digest paths, so keep those files and only retire the stale index row.
                    self.remove_entry_from_index(old_id, false);
                }
                if self.max_bytes > 0 && sidecar.bytes > self.max_bytes {
                    let _ = fs::remove_file(&weights_path);
                    let _ = fs::remove_file(&sidecar_path);
                    continue;
                }
                let last_used = sidecar.last_used.max(1);
                self.clock = self.clock.max(last_used);
                sidecar.last_used = last_used;
                let id = self.alloc_id();
                self.current_bytes = self.current_bytes.saturating_add(sidecar.bytes);
                self.digest_to_id.insert(digest, id);
                self.lru.insert((last_used, id));
                let eligible = is_prefix_eligible(&sidecar.tokens, &sidecar.mark_positions);
                self.radix.insert(&sidecar.tokens, id, eligible);
                self.entries.insert(
                    id,
                    DiskEntry {
                        sidecar: *sidecar,
                        weights_path,
                        sidecar_path,
                    },
                );
            }
        }
        self.evict_to_budget();
    }

    /// Wait for all queued background spills to finish and register them.
    pub fn flush(&mut self) {
        if let Some(writer) = &self.async_writer {
            writer.wait_idle();
        }
        self.reap_completed();
    }

    /// Directory where prefix shards live on disk.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Total bytes stored in the SSD tier.
    pub fn bytes(&self) -> usize {
        self.current_bytes
    }

    /// Number of entries indexed on disk.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entries exist on disk.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Maximum byte budget for disk storage (`0` = unbounded).
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    fn scan_existing(&mut self) {
        let Ok(read_dir) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut valid_digests = HashSet::new();
        let mut safetensors_files = Vec::new();
        for item in read_dir.flatten() {
            let path = item.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // This may be a shared directory. Only manage files with cache
            // names, and never follow a sidecar or shard symlink.
            let Some((digest, ext)) = fname.split_once('.') else {
                continue;
            };
            if !crate::paged_prefix::is_valid_sha256_hex(digest)
                || !item.file_type().is_ok_and(|ty| ty.is_file())
            {
                continue;
            }
            match ext {
                "tmp.safetensors" | "tmp.json" | "partial" => {
                    let _ = fs::remove_file(&path);
                }
                "safetensors" => {
                    safetensors_files.push(path);
                }
                "json" => {
                    let raw = match fs::read(&path) {
                        Ok(r) => r,
                        Err(e) => {
                            tracing::warn!(
                                target: "pmetal_cache::prefix_disk",
                                path = %path.display(),
                                error = %e,
                                "removing unreadable prefix sidecar"
                            );
                            let _ = fs::remove_file(&path);
                            continue;
                        }
                    };
                    let sidecar = match serde_json::from_slice::<DiskSidecar>(&raw) {
                        Ok(s)
                            if s.version == SIDECAR_VERSION
                                && !s.tokens.is_empty()
                                && s.digest == digest
                                && Self::entry_digest(&s.tokens, &s.kv_config)
                                    .is_ok_and(|d| d == digest) =>
                        {
                            s
                        }
                        Ok(s) => {
                            tracing::debug!(
                                target: "pmetal_cache::prefix_disk",
                                path = %path.display(),
                                version = s.version,
                                "removing obsolete or inconsistent prefix sidecar"
                            );
                            let _ = fs::remove_file(&path);
                            continue;
                        }
                        Err(e) => {
                            tracing::warn!(
                                target: "pmetal_cache::prefix_disk",
                                path = %path.display(),
                                error = %e,
                                "removing corrupt prefix sidecar"
                            );
                            let _ = fs::remove_file(&path);
                            continue;
                        }
                    };
                    let weights_path = path.with_extension("safetensors");
                    if !weights_path
                        .symlink_metadata()
                        .is_ok_and(|m| m.is_file() && m.len() == sidecar.bytes as u64)
                    {
                        tracing::warn!(
                            target: "pmetal_cache::prefix_disk",
                            path = %path.display(),
                            "removing prefix sidecar with missing or inconsistent shard"
                        );
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    valid_digests.insert(sidecar.digest.clone());
                    let id = self.alloc_id();
                    self.clock = self.clock.max(sidecar.last_used);
                    self.current_bytes = self.current_bytes.saturating_add(sidecar.bytes);
                    self.digest_to_id.insert(sidecar.digest.clone(), id);
                    self.lru.insert((sidecar.last_used, id));
                    let eligible = is_prefix_eligible(&sidecar.tokens, &sidecar.mark_positions);
                    self.radix.insert(&sidecar.tokens, id, eligible);
                    self.entries.insert(
                        id,
                        DiskEntry {
                            sidecar,
                            weights_path,
                            sidecar_path: path,
                        },
                    );
                }
                _ => {}
            }
        }
        for path in safetensors_files {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && !valid_digests.contains(stem)
            {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %path.display(),
                    "removing orphan prefix .safetensors shard without sidecar"
                );
                let _ = fs::remove_file(&path);
            }
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    pub(crate) fn remove_entry(&mut self, id: u64) {
        self.remove_entry_from_index(id, true);
    }

    fn remove_entry_from_index(&mut self, id: u64, delete_files: bool) {
        if let Some(old) = self.entries.remove(&id) {
            self.lru.remove(&(old.sidecar.last_used, id));
            self.digest_to_id.remove(&old.sidecar.digest);
            self.current_bytes = self.current_bytes.saturating_sub(old.sidecar.bytes);
            let eligible = is_prefix_eligible(&old.sidecar.tokens, &old.sidecar.mark_positions);
            self.radix.remove(&old.sidecar.tokens, id, eligible);
            if delete_files {
                let _ = fs::remove_file(&old.weights_path);
                let _ = fs::remove_file(&old.sidecar_path);
            }
        }
    }

    fn evict_to_budget(&mut self) {
        if self.max_bytes == 0 {
            return;
        }
        while self.current_bytes > self.max_bytes {
            let Some(&(_, oldest_id)) = self.lru.first() else {
                break;
            };
            self.remove_entry(oldest_id);
        }
    }

    /// Remove every entry and its files from disk.
    pub fn clear(&mut self) {
        self.flush();
        let ids: Vec<u64> = self.entries.keys().copied().collect();
        for id in ids {
            self.remove_entry(id);
        }
        self.radix = RadixNode::default();
        self.lru.clear();
        self.current_bytes = 0;
    }

    /// Compute a length-prefixed SHA-256 digest over `tokens` and the JSON
    /// encoding of `kv_fp`. Fails closed if `kv_fp` cannot be serialized.
    pub(crate) fn entry_digest(
        tokens: &[u32],
        kv_fp: &KvConfigFingerprint,
    ) -> Result<String, serde_json::Error> {
        let cfg_bytes = serde_json::to_vec(kv_fp)?;
        let mut hasher = Sha256::new();
        hasher.update((tokens.len() as u64).to_le_bytes());
        for &tok in tokens {
            hasher.update(tok.to_le_bytes());
        }
        hasher.update((cfg_bytes.len() as u64).to_le_bytes());
        hasher.update(&cfg_bytes);
        let sum = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in sum {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex)
    }

    /// Persist a RAM entry onto disk when evicted. Fails softly on unsupported cache
    /// modes (e.g. TurboQuant) or if the entry alone exceeds `max_bytes`.
    pub(crate) fn store(
        &mut self,
        tokens: &[u32],
        cache: &KVCache,
        recurrent_marks: &[(usize, MambaCache)],
        model_namespace: &str,
    ) {
        if tokens.is_empty() {
            return;
        }
        self.reap_completed();

        let mamba_layers_opt = recurrent_marks.first().map(|(_, m)| m.num_layers());
        let kv_fp = KvConfigFingerprint::from_config_with(
            cache.config(),
            model_namespace,
            mamba_layers_opt,
        );
        let Ok(digest) = Self::entry_digest(tokens, &kv_fp) else {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                "skipping disk prefix store: failed to serialize KvConfigFingerprint"
            );
            return;
        };
        if self
            .async_writer
            .as_ref()
            .is_some_and(|w| w.pending_digests.contains(&digest))
        {
            return;
        }
        if let Some(&existing_id) = self.digest_to_id.get(&digest) {
            let new_positions: Vec<usize> = recurrent_marks.iter().map(|(p, _)| *p).collect();
            let is_richer = self.entries.get(&existing_id).is_some_and(|e| {
                new_positions.len() > e.sidecar.mark_positions.len()
                    || (new_positions.len() == e.sidecar.mark_positions.len()
                        && new_positions != e.sidecar.mark_positions)
            });
            if is_richer {
                if self.async_writer.is_none() {
                    self.remove_entry(existing_id);
                }
            } else {
                self.touch(existing_id);
                return;
            }
        }

        let Some(exported) = cache.export_tensors() else {
            return;
        };
        if exported.tensors.is_empty() && recurrent_marks.is_empty() {
            return;
        }

        let mut all_tensors: Vec<(String, Array)> = exported.tensors;
        let mut mark_positions = Vec::with_capacity(recurrent_marks.len());
        let mut mark_slots = Vec::with_capacity(recurrent_marks.len());
        let mut mamba_num_layers = 0usize;
        for (pos, mamba) in recurrent_marks {
            mark_positions.push(*pos);
            mark_slots.push(mamba.populated_slots());
            mamba_num_layers = mamba_num_layers.max(mamba.num_layers());
            all_tensors.extend(mamba.export_tensors(&format!("m{pos}")));
        }
        if all_tensors.is_empty() {
            return;
        }

        if self.async_writer.is_some() {
            let Some(blobs) = snapshot_tensors(all_tensors) else {
                return;
            };
            let estimated_bytes: usize = blobs.iter().map(|b| b.bytes.len()).sum();
            if self.max_bytes > 0 && estimated_bytes > self.max_bytes {
                return;
            }
            let last_used = self.tick();
            let job = WriteJob {
                dir: self.dir.clone(),
                digest,
                tokens: tokens.to_vec(),
                kv_fp,
                total_tokens: exported.total_tokens,
                token_count_layer: exported.token_count_layer,
                layer_metas: exported.layers,
                mamba_num_layers,
                mark_positions,
                mark_slots,
                max_bytes: self.max_bytes,
                last_used,
                blobs,
            };
            if let Some(writer) = &mut self.async_writer {
                writer.try_submit(job);
            }
            return;
        }

        let tmp_weights = self.dir.join(format!("{digest}.tmp.safetensors"));
        let final_weights = self.dir.join(format!("{digest}.safetensors"));
        let Some(tmp_str) = tmp_weights.to_str() else {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                path = %tmp_weights.display(),
                "non-UTF8 path for disk prefix cache shard"
            );
            return;
        };
        let refs: Vec<(&str, &Array)> = all_tensors
            .iter()
            .map(|(name, arr)| (name.as_str(), arr))
            .collect();
        if let Err(e) = Array::save_safetensors(tmp_str, &refs) {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                path = %tmp_weights.display(),
                error = %e,
                "failed saving prefix cache safetensors shard"
            );
            let _ = fs::remove_file(&tmp_weights);
            return;
        }
        if let Err(e) = fs::rename(&tmp_weights, &final_weights) {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                path = %final_weights.display(),
                error = %e,
                "failed renaming temporary prefix cache shard"
            );
            let _ = fs::remove_file(&tmp_weights);
            return;
        }

        let disk_bytes = fs::metadata(&final_weights).map_or(0, |m| m.len() as usize);
        if self.max_bytes > 0 && disk_bytes > self.max_bytes {
            let _ = fs::remove_file(&final_weights);
            return;
        }

        let last_used = self.tick();
        let sidecar = DiskSidecar {
            version: SIDECAR_VERSION,
            digest: digest.clone(),
            tokens: tokens.to_vec(),
            kv_config: kv_fp,
            total_tokens: exported.total_tokens,
            token_count_layer: exported.token_count_layer,
            layer_metas: exported.layers,
            mamba_num_layers,
            mark_positions: mark_positions.clone(),
            mark_slots,
            bytes: disk_bytes,
            last_used,
        };

        let tmp_sidecar = self.dir.join(format!("{digest}.tmp.json"));
        let final_sidecar = self.dir.join(format!("{digest}.json"));
        let json_bytes = match serde_json::to_vec(&sidecar) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    error = %e,
                    "failed serializing prefix cache sidecar"
                );
                let _ = fs::remove_file(&final_weights);
                return;
            }
        };
        if let Err(e) = fs::write(&tmp_sidecar, &json_bytes) {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                path = %tmp_sidecar.display(),
                error = %e,
                "failed writing temporary prefix sidecar"
            );
            let _ = fs::remove_file(&tmp_sidecar);
            let _ = fs::remove_file(&final_weights);
            return;
        }
        if let Err(e) = fs::rename(&tmp_sidecar, &final_sidecar) {
            tracing::warn!(
                target: "pmetal_cache::prefix_disk",
                path = %final_sidecar.display(),
                error = %e,
                "failed renaming prefix sidecar"
            );
            let _ = fs::remove_file(&tmp_sidecar);
            let _ = fs::remove_file(&final_weights);
            return;
        }

        let id = self.alloc_id();
        self.current_bytes = self.current_bytes.saturating_add(disk_bytes);
        self.digest_to_id.insert(digest, id);
        self.lru.insert((last_used, id));
        let eligible = is_prefix_eligible(tokens, &mark_positions);
        self.radix.insert(tokens, id, eligible);
        self.entries.insert(
            id,
            DiskEntry {
                sidecar,
                weights_path: final_weights,
                sidecar_path: final_sidecar,
            },
        );
        self.evict_to_budget();
    }

    fn touch(&mut self, id: u64) {
        let now = self.tick();
        if let Some(entry) = self.entries.get_mut(&id) {
            let old = entry.sidecar.last_used;
            entry.sidecar.last_used = now;
            self.lru.remove(&(old, id));
            self.lru.insert((now, id));
        }
    }

    /// Ranked usable matches on disk for `incoming` (without loading tensors yet).
    ///
    /// When `expected_mamba_layers` is `Some(Some(n))`, only hybrid entries with `n` layers match;
    /// `Some(None)` restricts to non-hybrid entries; `None` matches any mamba layer count.
    pub(crate) fn find_candidates(
        &self,
        incoming: &[u32],
        kv_config: &KVCacheConfig,
        model_namespace: &str,
        expected_mamba_layers: Option<Option<usize>>,
    ) -> Vec<(usize, u64)> {
        self.radix
            .find_candidates(incoming, &self.entries)
            .into_iter()
            .filter(|&(_, id)| {
                let fp = &self.entries[&id].sidecar.kv_config;
                let base_want = KvConfigFingerprint::from_config_with(
                    kv_config,
                    model_namespace,
                    fp.mamba_num_layers,
                );
                fp == &base_want
                    && match expected_mamba_layers {
                        Some(want_mamba) => fp.mamba_num_layers == want_mamba,
                        None => true,
                    }
            })
            .collect()
    }

    /// Load an indexed entry by `id` as its full stored state, ready to promote
    /// into RAM and fork/rollback to `usable_len`. Corrupt or invalid shards are
    /// removed from disk and return `Ok(None)`.
    pub(crate) fn load_candidate(
        &mut self,
        id: u64,
        usable_len: usize,
        kv_config: &KVCacheConfig,
        model_namespace: &str,
        expected_mamba_layers: Option<Option<usize>>,
    ) -> Option<LoadedDiskEntry> {
        let (sidecar, weights_path) = {
            let entry = self.entries.get(&id)?;
            (entry.sidecar.clone(), entry.weights_path.clone())
        };
        let fp = &sidecar.kv_config;
        let base_want =
            KvConfigFingerprint::from_config_with(kv_config, model_namespace, fp.mamba_num_layers);
        if fp != &base_want || matches!(expected_mamba_layers, Some(w) if fp.mamba_num_layers != w)
        {
            return None;
        }
        let path_str = weights_path.to_str()?;
        let loaded_vec = match try_load_safetensors_shard(path_str) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %weights_path.display(),
                    error = %e,
                    "evicting unreadable prefix cache shard"
                );
                self.remove_entry(id);
                return None;
            }
        };
        let tensors: HashMap<String, Array> = loaded_vec.into_iter().collect();
        let cache = match KVCache::import_tensors(
            kv_config.clone(),
            sidecar.total_tokens,
            sidecar.token_count_layer,
            &sidecar.layer_metas,
            &tensors,
        ) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(
                    target: "pmetal_cache::prefix_disk",
                    path = %weights_path.display(),
                    error = %e,
                    "evicting corrupt KV prefix shard on import validation error"
                );
                self.remove_entry(id);
                return None;
            }
        };
        let mut marks = Vec::with_capacity(sidecar.mark_positions.len());
        for (idx, &pos) in sidecar.mark_positions.iter().enumerate() {
            let expected_slots = sidecar.mark_slots.get(idx).map(Vec::as_slice);
            match MambaCache::import_tensors_checked(
                sidecar.mamba_num_layers,
                &format!("m{pos}"),
                expected_slots,
                &tensors,
            ) {
                Ok(mc) => marks.push((pos, mc)),
                Err(e) => {
                    tracing::warn!(
                        target: "pmetal_cache::prefix_disk",
                        path = %weights_path.display(),
                        error = %e,
                        "evicting corrupt Mamba prefix shard on import validation error"
                    );
                    self.remove_entry(id);
                    return None;
                }
            }
        }
        self.touch(id);
        Some(LoadedDiskEntry {
            tokens: sidecar.tokens,
            cache,
            recurrent_marks: marks,
            usable_len,
        })
    }
}

pub(crate) fn is_prefix_eligible(tokens: &[u32], mark_positions: &[usize]) -> bool {
    mark_positions.is_empty()
        || mark_positions.len() > 1
        || mark_positions
            .first()
            .is_some_and(|&pos| pos < tokens.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_digest_is_length_prefixed_and_deterministic() {
        let cfg_a = crate::kv_cache::KVCacheConfig::new(2, 128, 2, 16);
        let cfg_b = crate::kv_cache::KVCacheConfig::new(2, 256, 2, 16);
        let fp_a = KvConfigFingerprint::from_config_with(&cfg_a, "model-a", None);
        let fp_b = KvConfigFingerprint::from_config_with(&cfg_b, "model-a", None);

        let d1 = PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_a).unwrap();
        let d2 = PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_a).unwrap();
        let d_tok = PrefixDiskTier::entry_digest(&[1, 2, 3, 4], &fp_a).unwrap();
        let d_fp = PrefixDiskTier::entry_digest(&[1, 2, 3], &fp_b).unwrap();

        assert_eq!(d1.len(), 64);
        assert_eq!(d1, d2);
        assert_ne!(d1, d_tok);
        assert_ne!(d1, d_fp);
    }
}
