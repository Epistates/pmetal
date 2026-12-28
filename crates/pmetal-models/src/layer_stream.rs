//! Zero-duplication direct-safetensors hybrid layer streaming engine.
//!
//! Enables running 70B–671B+ dense and hybrid models on 8 GB–32 GB Apple
//! Silicon Macs without duplicating the checkpoint into split per-layer files
//! on disk:
//!
//! 1. **Direct safetensors header indexing**: parses `model.safetensors.index.json`
//!    (or a single `model.safetensors`) once at startup to map every decoder
//!    layer `0..num_layers` to its exact `(shard_file, byte_offset, byte_len,
//!    dtype, shape)` descriptors — **zero disk duplication**.
//! 2. **Hybrid resident + streamed residency planner** ([`LayerResidencyPlan`]):
//!    unlike naive all-disk layer streamers that evict every layer even when
//!    unified memory is available, pins as many layers resident in GPU memory
//!    as fit within the working-set budget and streams only the overflow tail
//!    from NVMe SSD.
//! 3. **Zero-copy 16 KB page-aligned slabs + double-buffered async prefetch**:
//!    streams each layer via `pread(2)` directly into page-aligned memory
//!    wrapped zero-copy into MLX via [`Array::from_external`], prefetching
//!    layer `i + 1` on a dedicated I/O worker while layer `i` runs on Metal.

use std::alloc::{Layout, dealloc};
use std::collections::BTreeMap;
use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use pmetal_runtime::compat::{Array, Dtype, Exception};
use serde::{Deserialize, Serialize};

/// Apple Silicon page size for zero-copy `Array::from_external` wrapping.
const PAGE_SIZE: usize = 16_384;

/// Default unified-memory headroom fraction reserved for OS + MLX scratch.
pub const DEFAULT_STREAM_HEADROOM: f64 = 0.20;

/// Location and metadata of a single tensor inside a safetensors shard file.
#[derive(Debug, Clone)]
pub struct TensorSliceSpec {
    /// Full safetensors key (e.g. `"model.layers.0.self_attn.q_proj.weight"`).
    pub name: String,
    /// Index into the streamer's open shard file table.
    pub shard_idx: usize,
    /// Absolute byte offset of the raw tensor payload inside the shard file.
    pub file_offset: u64,
    /// Payload size in bytes.
    pub byte_len: usize,
    /// Tensor dimensions.
    pub shape: Vec<i32>,
    /// MLX dtype corresponding to the safetensors dtype tag.
    pub dtype: Dtype,
}

/// All tensors belonging to a single decoder layer.
#[derive(Debug, Clone)]
pub struct LayerManifest {
    /// Decoder layer index (`0..num_layers`).
    pub layer_idx: usize,
    /// Tensors belonging to this layer, sorted deterministically by name.
    pub tensors: Vec<TensorSliceSpec>,
    /// Sum of raw payload bytes for this layer.
    pub total_bytes: usize,
}

/// Residency split between permanently GPU-resident layers and NVMe-streamed
/// layers under a unified-memory budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerResidencyPlan {
    /// Total decoder layers in the model.
    pub num_layers: usize,
    /// Number of prefix layers pinned permanently in GPU memory (`0..resident_layers`).
    pub resident_layers: usize,
    /// Number of overflow layers streamed from NVMe SSD (`resident_layers..num_layers`).
    pub streamed_layers: usize,
    /// Estimated GPU memory used by non-layer weights + KV cache + resident layers.
    pub resident_bytes: u64,
    /// Peak working-set bytes including double-buffered streaming slabs (2 × largest streamed layer).
    pub peak_working_set_bytes: u64,
    /// Usable GPU memory budget after headroom.
    pub usable_budget_bytes: u64,
    /// Bytes read from NVMe per forward pass (`0` when fully resident).
    pub ssd_bytes_per_pass: u64,
}

impl LayerResidencyPlan {
    /// Compute the optimal hybrid resident/streamed split for `layer_bytes`
    /// given `non_layer_bytes` (embeddings + lm_head + final norm),
    /// `kv_cache_bytes`, and total device `memory_budget_bytes`.
    pub fn plan(
        layer_bytes: &[u64],
        non_layer_bytes: u64,
        kv_cache_bytes: u64,
        memory_budget_bytes: u64,
        headroom: f64,
    ) -> Self {
        Self::plan_with_slabs(
            layer_bytes,
            layer_bytes,
            non_layer_bytes,
            kv_cache_bytes,
            memory_budget_bytes,
            headroom,
        )
    }

    fn plan_with_slabs(
        weights: &[u64],
        slabs: &[u64],
        fixed: u64,
        kv: u64,
        budget: u64,
        headroom: f64,
    ) -> Self {
        let reserved = if headroom.is_finite() {
            headroom.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let usable = budget.saturating_sub((budget as f64 * reserved).ceil() as u64);
        let total = weights.iter().map(|&v| u128::from(v)).sum::<u128>();
        let mut streamed = 0u128;
        let mut largest = 0u64;
        let bounded = |n: u128| u64::try_from(n).unwrap_or(u64::MAX);
        let mut smallest = None;
        // Scan from fully resident toward fully streamed. The footprint is
        // not monotone: moving a large layer to SSD can grow both slabs.
        for prefix in (0..=weights.len()).rev() {
            if prefix < weights.len() {
                streamed += u128::from(weights[prefix]);
                largest = largest.max(slabs[prefix]);
            }
            let resident = u128::from(fixed) + u128::from(kv) + (total - streamed);
            let peak = resident + 2 * u128::from(largest);
            let plan = Self {
                num_layers: weights.len(),
                resident_layers: prefix,
                streamed_layers: weights.len() - prefix,
                resident_bytes: bounded(resident),
                peak_working_set_bytes: bounded(peak),
                usable_budget_bytes: usable,
                ssd_bytes_per_pass: bounded(streamed),
            };
            if peak <= u128::from(usable) {
                return plan;
            }
            if smallest
                .as_ref()
                .is_none_or(|p: &Self| p.peak_working_set_bytes > plan.peak_working_set_bytes)
            {
                smallest = Some(plan);
            }
        }
        // There is always a candidate, even for an empty decoder.
        smallest.expect("inclusive prefix range contains zero")
    }

    /// False if even the least expensive split exceeds the usable budget.
    pub fn fits(&self) -> bool {
        self.peak_working_set_bytes <= self.usable_budget_bytes
    }
}

/// Cumulative I/O statistics across streamed layer reads.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LayerStreamStats {
    /// Total layers read from NVMe/page cache.
    pub layers_read: u64,
    /// Total tensor bytes transferred into zero-copy slabs.
    pub bytes_read: u64,
    /// Total wall-clock microseconds spent in `pread` I/O.
    pub io_us: u64,
}

impl LayerStreamStats {
    /// Effective read throughput in GB/s, if any reads have completed.
    pub fn throughput_gbps(&self) -> f64 {
        if self.io_us == 0 {
            0.0
        } else {
            (self.bytes_read as f64 / (self.io_us as f64 / 1e6)) / 1e9
        }
    }
}

/// Page-aligned memory backing one streamed layer's tensors.
///
/// Shared via `Arc` by every `Array::from_external` view created over this
/// layer; returns cleanly to the OS only after Metal finishes reading every
/// tensor in the layer.
struct PageAlignedSlab {
    ptr: NonNull<u8>,
    capacity: usize,
}

// SAFETY: Plain page-aligned heap allocation; filled exclusively by the I/O
// thread before being handed immutably to MLX via `Array::from_external`.
#[allow(unsafe_code)]
unsafe impl Send for PageAlignedSlab {}
#[allow(unsafe_code)]
unsafe impl Sync for PageAlignedSlab {}

impl PageAlignedSlab {
    fn allocate(min_bytes: usize) -> std::io::Result<Self> {
        let capacity = min_bytes.max(PAGE_SIZE).next_multiple_of(PAGE_SIZE);
        let layout = Layout::from_size_align(capacity, PAGE_SIZE)
            .map_err(|e| std::io::Error::other(format!("slab layout: {e}")))?;
        // Zero-initialize the entire slab (including inter-tensor 16 KB
        // alignment padding) so `&mut [u8]` over the slab is always initialized.
        #[allow(unsafe_code)]
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| std::io::Error::other(format!("slab OOM ({capacity} bytes)")))?;
        Ok(Self { ptr, capacity })
    }

    #[allow(unsafe_code)]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity) }
    }
}

impl Drop for PageAlignedSlab {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.capacity, PAGE_SIZE).expect("valid slab layout");
        #[allow(unsafe_code)]
        unsafe {
            dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

/// Zero-copy materialized tensors for one streamed decoder layer.
pub struct StreamedLayerWeights {
    /// Decoder layer index.
    pub layer_idx: usize,
    /// Map of tensor key → zero-copy MLX `Array` view over the layer's slab.
    pub tensors: BTreeMap<String, Array>,
    /// Elapsed microseconds spent reading this layer from disk.
    pub io_us: u64,
}

fn parse_safetensors_dtype(tag: &str) -> Option<Dtype> {
    match tag {
        "F32" => Some(Dtype::Float32),
        "F16" => Some(Dtype::Float16),
        "BF16" => Some(Dtype::Bfloat16),
        "F8_E4M3" | "F8_E5M2" => Some(Dtype::Uint8),
        "I8" => Some(Dtype::Int8),
        "U8" => Some(Dtype::Uint8),
        "I16" => Some(Dtype::Int16),
        "U16" => Some(Dtype::Uint16),
        "I32" => Some(Dtype::Int32),
        "U32" => Some(Dtype::Uint32),
        "I64" => Some(Dtype::Int64),
        "U64" => Some(Dtype::Uint64),
        "BOOL" => Some(Dtype::Bool),
        _ => None,
    }
}

/// Extract decoder layer index from standard HF tensor key patterns
/// (`model.layers.<N>.*`, `layers.<N>.*`, `transformer.h.<N>.*`,
/// `language_model.model.layers.<N>.*`), excluding vision/audio/MTP towers.
pub fn extract_layer_index(key: &str) -> Option<usize> {
    const NON_DECODER_PREFIXES: [&str; 9] = [
        "visual.",
        "model.visual.",
        "vision_tower.",
        "model.vision_tower.",
        "vision_model.",
        "audio_tower.",
        "model.audio_tower.",
        "mtp.",
        "model.mtp.",
    ];
    if NON_DECODER_PREFIXES.iter().any(|p| key.starts_with(p)) {
        return None;
    }
    for marker in [".layers.", "layers.", ".h.", "blocks."] {
        if let Some(pos) = key.find(marker) {
            let rest = &key[pos + marker.len()..];
            let digits = rest.split('.').next()?;
            if let Ok(idx) = digits.parse::<usize>() {
                return Some(idx);
            }
        }
    }
    None
}

struct PrefetchRequest {
    manifest_idx: usize,
    cancelled: Arc<AtomicBool>,
    reply_tx: mpsc::Sender<Result<StreamedLayerWeights, Exception>>,
}

/// Reusable pool of page-aligned slabs so streamed layer reads avoid calling
/// `alloc_zeroed` on every layer transition.
#[derive(Default)]
struct LayerSlabPool {
    free: Mutex<Vec<PageAlignedSlab>>,
}

impl LayerSlabPool {
    fn acquire(&self, min_bytes: usize) -> std::io::Result<PageAlignedSlab> {
        let capacity = min_bytes.max(PAGE_SIZE).next_multiple_of(PAGE_SIZE);
        let reused = {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            let best = free
                .iter()
                .enumerate()
                .filter(|(_, s)| s.capacity >= capacity)
                .min_by_key(|(_, s)| s.capacity)
                .map(|(i, _)| i);
            best.map(|i| free.swap_remove(i))
        };
        match reused {
            Some(slab) => Ok(slab),
            None => PageAlignedSlab::allocate(capacity),
        }
    }

    fn release(&self, slab: PageAlignedSlab) {
        const MAX_RETAINED: usize = 4;
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.push(slab);
        if free.len() > MAX_RETAINED {
            free.sort_by_key(|s| std::cmp::Reverse(s.capacity));
            free.truncate(MAX_RETAINED);
        }
    }
}

/// Direct-safetensors layer streamer with reusable 16 KB page-aligned zero-copy
/// slabs and a persistent background prefetcher thread.
pub struct SafetensorsLayerStreamer {
    shards: Arc<Vec<Arc<File>>>,
    layers: Arc<[LayerManifest]>,
    non_layer_specs: BTreeMap<String, TensorSliceSpec>,
    non_layer_bytes: u64,
    io_layers: Arc<AtomicU64>,
    io_bytes: Arc<AtomicU64>,
    io_us: Arc<AtomicU64>,
    io_pool: Arc<crate::expert_io::ExpertIoPool>,
    slab_pool: Arc<LayerSlabPool>,
    shutdown: Arc<AtomicBool>,
    prefetch_tx: mpsc::SyncSender<PrefetchRequest>,
    worker: Option<JoinHandle<()>>,
}

/// Header-only view shared by whole-layer and routed expert streams.
pub(crate) struct StreamShard {
    pub file: Arc<File>,
    pub data_offset: u64,
    pub tensors: Vec<(String, safetensors::tensor::TensorInfo)>,
}

pub(crate) fn stream_shards(dir: &Path) -> std::io::Result<Vec<StreamShard>> {
    use pmetal_core::safetensors_index::{INDEX_FILE, ShardIndex};
    use std::io::{Error, ErrorKind};
    let single = "model.safetensors";
    let index = if dir.join(single).is_file() {
        None
    } else if dir.join(INDEX_FILE).is_file() {
        Some(
            ShardIndex::read(&dir.join(INDEX_FILE))
                .map_err(|e| Error::new(ErrorKind::InvalidData, e))?,
        )
    } else {
        return Err(Error::new(
            ErrorKind::NotFound,
            format!("no {single} or {INDEX_FILE} in {}", dir.display()),
        ));
    };
    let files = index
        .as_ref()
        .map_or_else(|| vec![single], ShardIndex::shards);
    let mut shards = Vec::with_capacity(files.len());
    let mut found = 0;
    for name in files {
        let path = crate::loader::validate_shard_path(dir, name)
            .map_err(|e| Error::new(ErrorKind::InvalidData, e.to_string()))?;
        let mut file = File::open(&path)?;
        // Avoid evicting active KV/model weights from unified memory via page-cache churn.
        crate::expert_io::set_file_nocache(&file);
        let (data_offset, header) = pmetal_runtime::safetensors_header::read(&mut file)
            .map_err(|e| Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let tensors: Vec<_> = header
            .tensors()
            .into_iter()
            .filter(|(key, _)| {
                index
                    .as_ref()
                    .is_none_or(|idx| idx.shard_of(key) == Some(name))
            })
            .map(|(key, info)| (key, info.clone()))
            .collect();
        found += tensors.len();
        shards.push(StreamShard {
            file: Arc::new(file),
            data_offset,
            tensors,
        });
    }
    if let Some(idx) = index
        && found != idx.weight_map.len()
    {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!(
                "found {found} of {} tensors in their indexed shards",
                idx.weight_map.len()
            ),
        ));
    }
    Ok(shards)
}

impl SafetensorsLayerStreamer {
    /// Open a HuggingFace checkpoint directory (`model.safetensors.index.json`
    /// or single `model.safetensors`) and index all decoder layers without
    /// duplicating any shard on disk.
    pub fn open(model_dir: &Path) -> std::io::Result<Self> {
        Self::open_filtered(model_dir, |_| true)
    }

    pub(crate) fn open_filtered(
        model_dir: &Path,
        keep: impl Fn(&str) -> bool,
    ) -> std::io::Result<Self> {
        Self::open_indexed(model_dir, keep, extract_layer_index)
    }

    pub(crate) fn open_indexed(
        model_dir: &Path,
        keep: impl Fn(&str) -> bool,
        layer_index: impl Fn(&str) -> Option<usize>,
    ) -> std::io::Result<Self> {
        let headers = stream_shards(model_dir)?;
        let mut shards = Vec::with_capacity(headers.len());
        let mut by_layer: BTreeMap<usize, Vec<TensorSliceSpec>> = BTreeMap::new();
        let mut non_layer_specs: BTreeMap<String, TensorSliceSpec> = BTreeMap::new();
        let mut non_layer_bytes = 0u64;

        for (shard_idx, shard) in headers.into_iter().enumerate() {
            shards.push(shard.file);
            let base_offset = shard.data_offset;
            for (name, hdr) in shard.tensors {
                if !keep(&name) {
                    continue;
                }
                let Some(dtype) = parse_safetensors_dtype(&hdr.dtype.to_string()) else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("unsupported safetensors dtype {:?} for {name}", hdr.dtype),
                    ));
                };
                let file_offset = base_offset + hdr.data_offsets.0 as u64;
                let byte_len = hdr.data_offsets.1 - hdr.data_offsets.0;
                let shape = hdr
                    .shape
                    .iter()
                    .map(|&d| {
                        i32::try_from(d).map_err(|_| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!("tensor {name} dimension {d} exceeds i32::MAX"),
                            )
                        })
                    })
                    .collect::<std::io::Result<Vec<_>>>()?;
                if let Some(layer_idx) = layer_index(&name) {
                    by_layer
                        .entry(layer_idx)
                        .or_default()
                        .push(TensorSliceSpec {
                            name,
                            shard_idx,
                            file_offset,
                            byte_len,
                            shape,
                            dtype,
                        });
                } else {
                    non_layer_bytes = non_layer_bytes.saturating_add(byte_len as u64);
                    non_layer_specs.insert(
                        name.clone(),
                        TensorSliceSpec {
                            name,
                            shard_idx,
                            file_offset,
                            byte_len,
                            shape,
                            dtype,
                        },
                    );
                }
            }
        }

        let layers: Arc<[LayerManifest]> = by_layer
            .into_iter()
            .map(|(layer_idx, mut tensors)| {
                tensors.sort_by(|a, b| a.name.cmp(&b.name));
                let total_bytes = tensors.iter().map(|t| t.byte_len).sum();
                LayerManifest {
                    layer_idx,
                    tensors,
                    total_bytes,
                }
            })
            .collect();

        let shards = Arc::new(shards);
        let io_layers = Arc::new(AtomicU64::new(0));
        let io_bytes = Arc::new(AtomicU64::new(0));
        let io_us = Arc::new(AtomicU64::new(0));
        let io_pool = Arc::new(crate::expert_io::ExpertIoPool::new());
        let slab_pool = Arc::new(LayerSlabPool::default());

        let shutdown = Arc::new(AtomicBool::new(false));
        let (prefetch_tx, prefetch_rx) = mpsc::sync_channel::<PrefetchRequest>(2);
        // Immutable manifests stay shared across prefetches. Only the slot
        // travels through the channel, avoiding copies of every name and shape.
        let worker_manifests = Arc::clone(&layers);
        let worker_shards = Arc::clone(&shards);
        let worker_layers = Arc::clone(&io_layers);
        let worker_bytes = Arc::clone(&io_bytes);
        let worker_us = Arc::clone(&io_us);
        let worker_io_pool = Arc::clone(&io_pool);
        let worker_slab_pool = Arc::clone(&slab_pool);
        let worker_shutdown = Arc::clone(&shutdown);

        let worker = std::thread::Builder::new()
            .name("pmetal-layer-prefetch".into())
            .spawn(move || {
                // Alternate two scratch slabs. MLX or a caller can retain an
                // older view, so the loader must recover exclusive ownership
                // before writing the next layer.
                let mut slots = [None, None];
                let mut slot = 0;
                while let Ok(req) = prefetch_rx.recv() {
                    if worker_shutdown.load(Ordering::Acquire)
                        || req.cancelled.load(Ordering::Acquire)
                    {
                        let _ = req
                            .reply_tx
                            .send(Err(Exception::custom("layer prefetch cancelled")));
                        continue;
                    }
                    slot ^= 1;
                    let res = load_layer_zero_copy(
                        &worker_shards,
                        &worker_manifests[req.manifest_idx],
                        &worker_layers,
                        &worker_bytes,
                        &worker_us,
                        &worker_io_pool,
                        &worker_slab_pool,
                        &mut slots[slot],
                        Some(&req.cancelled),
                        Some(&worker_shutdown),
                        crate::expert_io::IoPriority::Prefetch,
                    );
                    let _ = req.reply_tx.send(res);
                }
            })?;

        Ok(Self {
            shards,
            layers,
            non_layer_specs,
            non_layer_bytes,
            io_layers,
            io_bytes,
            io_us,
            io_pool,
            slab_pool,
            shutdown,
            prefetch_tx,
            worker: Some(worker),
        })
    }

    /// Number of indexed decoder layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Raw byte size of non-layer tensors (embeddings, lm_head, final norm).
    pub fn non_layer_bytes(&self) -> u64 {
        self.non_layer_bytes
    }

    /// Per-layer manifests.
    pub fn layers(&self) -> &[LayerManifest] {
        &self.layers
    }

    fn slab_bytes(layer: &LayerManifest) -> u64 {
        layer.tensors.iter().fold(0u64, |acc, t| {
            let bytes = t
                .byte_len
                .max(1)
                .checked_next_multiple_of(PAGE_SIZE)
                .unwrap_or(usize::MAX);
            acc.saturating_add(bytes as u64)
        })
    }

    /// Fixed tensors plus either the whole stack or the two read slabs.
    pub(crate) fn stack_bytes(&self, stream: bool) -> u64 {
        let stack = if stream {
            self.layers
                .iter()
                .map(Self::slab_bytes)
                .max()
                .unwrap_or(0)
                .saturating_mul(2)
        } else {
            self.layers
                .iter()
                .fold(0u64, |bytes, l| bytes.saturating_add(l.total_bytes as u64))
        };
        self.non_layer_bytes.saturating_add(stack)
    }

    pub(crate) fn fixed_tensors(&self) -> impl Iterator<Item = &TensorSliceSpec> {
        self.non_layer_specs.values()
    }

    /// Compute the optimal hybrid resident/streamed plan for this checkpoint
    /// under `memory_budget_bytes`.
    pub fn plan_residency(
        &self,
        kv_cache_bytes: u64,
        memory_budget_bytes: u64,
    ) -> LayerResidencyPlan {
        let sizes: Vec<u64> = self.layers.iter().map(|l| l.total_bytes as u64).collect();
        let slabs: Vec<_> = self.layers.iter().map(Self::slab_bytes).collect();
        LayerResidencyPlan::plan_with_slabs(
            &sizes,
            &slabs,
            self.non_layer_bytes,
            kv_cache_bytes,
            memory_budget_bytes,
            DEFAULT_STREAM_HEADROOM,
        )
    }

    /// Non-layer tensor descriptors indexed by tensor name.
    pub fn has_non_layer_tensor(&self, key: &str) -> bool {
        self.non_layer_specs.contains_key(key)
    }

    /// Inspect a non-decoder tensor without reading its data.
    pub fn non_layer_spec(&self, key: &str) -> Option<&TensorSliceSpec> {
        self.non_layer_specs.get(key)
    }

    /// Zero-copy load a selected subset of non-decoder tensors (e.g.
    /// `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`).
    pub fn load_non_layer_tensors(
        &self,
        keys: &[&str],
    ) -> Result<BTreeMap<String, Array>, Exception> {
        let mut selected = Vec::new();
        let mut total_bytes = 0usize;
        for &key in keys {
            if let Some(spec) = self.non_layer_specs.get(key) {
                total_bytes += spec.byte_len;
                selected.push(spec.clone());
            }
        }
        if selected.is_empty() {
            return Ok(BTreeMap::new());
        }
        let manifest = LayerManifest {
            layer_idx: 0,
            tensors: selected,
            total_bytes,
        };
        load_layer_zero_copy(
            &self.shards,
            &manifest,
            &self.io_layers,
            &self.io_bytes,
            &self.io_us,
            &self.io_pool,
            &self.slab_pool,
            &mut None,
            None,
            None,
            crate::expert_io::IoPriority::Demand,
        )
        .map(|w| w.tensors)
    }

    fn manifest_index(&self, layer_idx: usize) -> Result<usize, Exception> {
        // BTreeMap iteration sorted the manifests. Sparse layer indices are valid.
        self.layers
            .binary_search_by_key(&layer_idx, |m| m.layer_idx)
            .map_err(|_| {
                Exception::custom(format!(
                    "layer_idx {layer_idx} not found (num_layers={})",
                    self.layers.len()
                ))
            })
    }

    /// Synchronously stream `layer_idx` into a zero-copy page-aligned MLX slab.
    pub fn load_layer(&self, layer_idx: usize) -> Result<StreamedLayerWeights, Exception> {
        let manifest = &self.layers[self.manifest_index(layer_idx)?];
        load_layer_zero_copy(
            &self.shards,
            manifest,
            &self.io_layers,
            &self.io_bytes,
            &self.io_us,
            &self.io_pool,
            &self.slab_pool,
            &mut None,
            None,
            None,
            crate::expert_io::IoPriority::Demand,
        )
    }

    /// Schedule `layer_idx` to be pre-read on the background I/O thread while
    /// the GPU computes the current layer. Call [`PrefetchedLayer::wait`] when
    /// ready to execute `layer_idx`.
    pub fn prefetch_layer(&self, layer_idx: usize) -> Result<PrefetchedLayer, Exception> {
        let manifest_idx = self.manifest_index(layer_idx)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let (reply_tx, reply_rx) = mpsc::channel();
        self.prefetch_tx
            .send(PrefetchRequest {
                manifest_idx,
                cancelled: Arc::clone(&cancelled),
                reply_tx,
            })
            .map_err(|_| Exception::custom("layer prefetch worker stopped"))?;
        Ok(PrefetchedLayer {
            cancelled,
            reply_rx: Mutex::new(reply_rx),
        })
    }

    /// Cumulative streaming I/O counters.
    pub fn stats(&self) -> LayerStreamStats {
        LayerStreamStats {
            layers_read: self.io_layers.load(Ordering::Relaxed),
            bytes_read: self.io_bytes.load(Ordering::Relaxed),
            io_us: self.io_us.load(Ordering::Relaxed),
        }
    }
}

impl Drop for SafetensorsLayerStreamer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        // Close sender so the worker exits cleanly before joining.
        let (dummy_tx, _) = mpsc::sync_channel(0);
        let _ = std::mem::replace(&mut self.prefetch_tx, dummy_tx);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Handle for an in-flight asynchronous layer prefetch.
pub struct PrefetchedLayer {
    cancelled: Arc<AtomicBool>,
    reply_rx: Mutex<mpsc::Receiver<Result<StreamedLayerWeights, Exception>>>,
}

impl PrefetchedLayer {
    /// Cooperatively cancel this prefetch if it has not finished yet.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Block until the prefetched layer's zero-copy MLX arrays are ready.
    pub fn wait(self) -> Result<StreamedLayerWeights, Exception> {
        let rx = self
            .reply_rx
            .lock()
            .map_err(|_| Exception::custom("prefetch receiver poisoned"))?;
        rx.recv()
            .map_err(|_| Exception::custom("prefetch worker dropped reply"))?
    }
}

impl Drop for PrefetchedLayer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

fn read_exact_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(dst, offset)
    }
    #[cfg(not(unix))]
    {
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(dst)
    }
}

#[allow(clippy::too_many_arguments)]
fn load_layer_zero_copy(
    shards: &[Arc<File>],
    manifest: &LayerManifest,
    io_layers: &AtomicU64,
    io_bytes: &AtomicU64,
    io_us_counter: &AtomicU64,
    io_pool: &crate::expert_io::ExpertIoPool,
    slab_pool: &LayerSlabPool,
    slot: &mut Option<Arc<PageAlignedSlab>>,
    cancelled: Option<&AtomicBool>,
    shutdown: Option<&AtomicBool>,
    priority: crate::expert_io::IoPriority,
) -> Result<StreamedLayerWeights, Exception> {
    let is_cancelled = || {
        cancelled.is_some_and(|c| c.load(Ordering::Acquire))
            || shutdown.is_some_and(|s| s.load(Ordering::Acquire))
    };
    let started = Instant::now();
    // Place each tensor at its own 16 KB page boundary inside one slab so
    // every tensor can be wrapped directly by `Array::from_external` with zero
    // copies and strict Metal page alignment.
    let mut offsets = Vec::with_capacity(manifest.tensors.len());
    let mut cursor = 0usize;
    for t in &manifest.tensors {
        offsets.push(cursor);
        cursor = t
            .byte_len
            .max(1)
            .checked_next_multiple_of(PAGE_SIZE)
            .and_then(|n| cursor.checked_add(n))
            .ok_or_else(|| Exception::custom("layer slab size overflow"))?;
    }

    let mut slab = match slot
        .take()
        .and_then(Arc::into_inner)
        .filter(|s| s.capacity >= cursor)
    {
        Some(s) => s,
        None => slab_pool
            .acquire(cursor)
            .map_err(|e| Exception::custom(format!("allocate layer slab: {e}")))?,
    };

    if is_cancelled() {
        slab_pool.release(slab);
        return Err(Exception::custom("layer prefetch cancelled"));
    }

    let mut bytes_read = 0usize;
    if manifest.tensors.len() > 1 {
        let base_addr = slab.ptr.as_ptr() as usize;
        let mut requests = Vec::with_capacity(manifest.tensors.len());
        for (t, &dst_offset) in manifest.tensors.iter().zip(&offsets) {
            let dst_addr = base_addr
                .checked_add(dst_offset)
                .ok_or_else(|| Exception::custom("layer slab address overflow"))?;
            requests.push(crate::expert_io::IoReadRequest {
                file: Arc::clone(&shards[t.shard_idx]),
                offset: t.file_offset,
                dst_addr,
                size: t.byte_len,
            });
            bytes_read = bytes_read.saturating_add(t.byte_len);
        }
        // SAFETY: each tensor sits at a disjoint 16 KB page-aligned offset within
        // `slab.capacity`, and `finish()` completes before `slab` is wrapped or returned.
        #[allow(unsafe_code)]
        let handle = unsafe { io_pool.submit_scatter_reads_with_priority(&requests, priority) }
            .map_err(|e| Exception::custom(format!("submit layer preads: {e}")))?;
        handle
            .finish()
            .map_err(|e| Exception::custom(format!("parallel layer pread failed: {e}")))?;
    } else if let Some((t, &dst_offset)) = manifest.tensors.iter().zip(&offsets).next() {
        let dst = &mut slab.as_mut_slice()[dst_offset..dst_offset + t.byte_len];
        read_exact_at(&shards[t.shard_idx], dst, t.file_offset).map_err(|e| {
            Exception::custom(format!(
                "pread {} (offset {}, len {}): {e}",
                t.name, t.file_offset, t.byte_len
            ))
        })?;
        bytes_read = t.byte_len;
    }

    let slab = Arc::new(slab);
    *slot = Some(slab.clone());
    let mut tensors = BTreeMap::new();
    for (t, &dst_offset) in manifest.tensors.iter().zip(&offsets) {
        let owner = Arc::clone(&slab);
        // SAFETY: `dst_offset` is 16 KB page-aligned within `slab.capacity`,
        // `t.byte_len` fits inside `[dst_offset, slab.capacity)`, and `owner`
        // keeps the allocation alive until Metal finishes reading the array.
        #[allow(unsafe_code)]
        let arr = unsafe {
            let ptr = slab.ptr.as_ptr().add(dst_offset);
            Array::from_external(ptr, &t.shape, t.dtype, owner)
        };
        tensors.insert(t.name.clone(), arr);
    }

    let elapsed_us = started.elapsed().as_micros() as u64;
    io_layers.fetch_add(1, Ordering::Relaxed);
    io_bytes.fetch_add(bytes_read as u64, Ordering::Relaxed);
    io_us_counter.fetch_add(elapsed_us, Ordering::Relaxed);

    Ok(StreamedLayerWeights {
        layer_idx: manifest.layer_idx,
        tensors,
        io_us: elapsed_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_safetensors_shard(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, shape, values) in tensors {
            let start = payload.len();
            for &v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(path).unwrap();
        std::io::Write::write_all(&mut file, &(header_bytes.len() as u64).to_le_bytes()).unwrap();
        std::io::Write::write_all(&mut file, &header_bytes).unwrap();
        std::io::Write::write_all(&mut file, &payload).unwrap();
    }

    #[test]
    fn stream_only_indexed_tensors_and_reject_missing_entries() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors_shard(
            &dir.path().join("a.safetensors"),
            &[
                ("layers.0.weight", &[1], &[1.0]),
                ("layers.7.weight", &[1], &[3.0]),
            ],
        );
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &index,
            r#"{"weight_map":{"layers.0.weight":"a.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(
            SafetensorsLayerStreamer::open(dir.path())
                .unwrap()
                .num_layers(),
            1
        );
        std::fs::write(
            &index,
            r#"{"weight_map":{"layers.1.weight":"a.safetensors"}}"#,
        )
        .unwrap();
        assert!(SafetensorsLayerStreamer::open(dir.path()).is_err());
    }

    #[test]
    fn prefetch_never_overwrites_live_views_on_slot_reuse() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors_shard(
            &dir.path().join("model.safetensors"),
            &[
                ("layers.0.weight", &[1], &[7.0]),
                ("layers.1.weight", &[1], &[2.0]),
            ],
        );
        let reader = SafetensorsLayerStreamer::open(dir.path()).unwrap();
        let first = reader.prefetch_layer(0).unwrap().wait().unwrap();
        let mut held = first.tensors["layers.0.weight"].clone();
        drop(first);
        for _ in 0..5 {
            let mut layer = reader.prefetch_layer(1).unwrap().wait().unwrap();
            assert_eq!(
                layer
                    .tensors
                    .get_mut("layers.1.weight")
                    .unwrap()
                    .to_f32_vec(1)
                    .unwrap(),
                vec![2.0]
            );
        }
        assert_eq!(held.to_f32_vec(1).unwrap(), vec![7.0]);
    }

    #[test]
    fn single_file_takes_precedence_over_a_stale_index() {
        let dir = tempfile::tempdir().unwrap();
        write_safetensors_shard(
            &dir.path().join("model.safetensors"),
            &[("layers.7.weight", &[1], &[3.0])],
        );
        std::fs::write(dir.path().join("model.safetensors.index.json"), b"stale").unwrap();
        let streamer = SafetensorsLayerStreamer::open(dir.path()).unwrap();
        assert_eq!(streamer.num_layers(), 1);
        assert_eq!(streamer.manifest_index(7).unwrap(), 0);
        assert!(streamer.prefetch_layer(0).is_err());
    }

    #[test]
    fn residency_uses_only_tail_slabs_and_reports_infeasible_plans() {
        let sizes = [100, 10, 10, 10, 10, 10];
        let p = LayerResidencyPlan::plan(&sizes, 0, 0, 130, 0.0);
        assert_eq!(
            (
                p.resident_layers,
                p.peak_working_set_bytes,
                p.ssd_bytes_per_pass
            ),
            (2, 130, 40)
        );
        let padded =
            LayerResidencyPlan::plan_with_slabs(&sizes, &[112, 15, 15, 15, 15, 15], 0, 0, 130, 0.0);
        assert_eq!(padded.resident_layers, 1);
        let impossible = LayerResidencyPlan::plan(&sizes, 0, 0, 119, 0.0);
        assert!(!impossible.fits());
        assert_eq!(impossible.peak_working_set_bytes, 120);
        assert!(!LayerResidencyPlan::plan(&[u64::MAX, 100], 1, 1, 100, 0.0).fits());
        assert!(LayerResidencyPlan::plan(&[], 0, 0, 0, 0.2).fits());
    }

    #[test]
    fn residency_planner_pins_hot_layers_and_streams_overflow_only() {
        // 80 layers x 500 MiB = 40 GiB (Llama-70B Q4 scale) + 2 GiB fixed + 2 GiB KV.
        let layers = vec![500u64 << 20; 80];
        let fixed = 2u64 << 30;
        let kv = 2u64 << 30;

        // On a 64 GiB Mac: everything fits resident with 0 SSD reads!
        let fits_all = LayerResidencyPlan::plan(&layers, fixed, kv, 64u64 << 30, 0.20);
        assert_eq!(fits_all.resident_layers, 80);
        assert_eq!(fits_all.streamed_layers, 0);
        assert_eq!(fits_all.ssd_bytes_per_pass, 0);

        // On a 16 GiB Mac (~12.8 GiB usable): pins ~15 layers resident, streams 65.
        let hybrid = LayerResidencyPlan::plan(&layers, fixed, kv, 16u64 << 30, 0.20);
        assert!(hybrid.resident_layers > 0 && hybrid.resident_layers < 80);
        assert_eq!(hybrid.resident_layers + hybrid.streamed_layers, 80);
        assert!(hybrid.peak_working_set_bytes <= hybrid.usable_budget_bytes);

        // On an 8 GiB Mac (~6.4 GiB usable): 5 GiB base+slabs leaves 1.4 GiB -> pins 2 layers!
        let small = LayerResidencyPlan::plan(&layers, fixed, kv, 8u64 << 30, 0.20);
        assert_eq!(small.resident_layers, 2);
        assert_eq!(small.streamed_layers, 78);

        // Under a 6 GiB budget (~4.8 GiB usable): streams all 80 layers cleanly.
        let tiny = LayerResidencyPlan::plan(&layers, fixed, kv, 6u64 << 30, 0.20);
        assert_eq!(tiny.resident_layers, 0);
        assert_eq!(tiny.streamed_layers, 80);
    }

    #[test]
    fn direct_sharded_safetensors_streams_and_prefetches_bit_identically() {
        let dir = tempfile::tempdir().unwrap();
        let l0_q: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 - 4.0).collect();
        let l0_k: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.5).collect();
        let l1_q: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
        let embed: Vec<f32> = vec![1.0; 128];

        write_safetensors_shard(
            &dir.path().join("model-00001-of-00002.safetensors"),
            &[
                ("model.embed_tokens.weight", &[16, 8], &embed),
                ("model.layers.0.self_attn.q_proj.weight", &[8, 8], &l0_q),
                ("model.layers.0.self_attn.k_proj.weight", &[4, 8], &l0_k),
            ],
        );
        write_safetensors_shard(
            &dir.path().join("model-00002-of-00002.safetensors"),
            &[("model.layers.1.self_attn.q_proj.weight", &[8, 8], &l1_q)],
        );
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::json!({
                "metadata": {},
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
                }
            })
            .to_string(),
        )
        .unwrap();

        let streamer = SafetensorsLayerStreamer::open(dir.path()).unwrap();
        assert_eq!(streamer.num_layers(), 2);
        assert_eq!(streamer.non_layer_bytes(), 128 * 4);

        // Stream layer 0 synchronously while prefetching layer 1 asynchronously!
        let next = streamer.prefetch_layer(1).unwrap();
        let mut layer0 = streamer.load_layer(0).unwrap();
        let mut layer1 = next.wait().unwrap();

        let got_l0_q = layer0
            .tensors
            .get_mut("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .to_f32_vec(64)
            .unwrap();
        let got_l0_k = layer0
            .tensors
            .get_mut("model.layers.0.self_attn.k_proj.weight")
            .unwrap()
            .to_f32_vec(32)
            .unwrap();
        let got_l1_q = layer1
            .tensors
            .get_mut("model.layers.1.self_attn.q_proj.weight")
            .unwrap()
            .to_f32_vec(64)
            .unwrap();

        assert_eq!(got_l0_q, l0_q);
        assert_eq!(got_l0_k, l0_k);
        assert_eq!(got_l1_q, l1_q);
        assert_eq!(streamer.stats().layers_read, 2);
        assert_eq!(streamer.stats().bytes_read, (64 + 32 + 64) * 4);
    }
}
