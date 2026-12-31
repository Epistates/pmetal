//! Shared loader primitives for the `*_native.rs` model modules.
//!
//! Each native-architecture file previously open-coded the same ~65 LOC
//! shard-discovery + bulk-load block (look for `model.safetensors`, fall
//! back to `model.safetensors.index.json`, read every shard into one
//! keyed map). Bug fixes to error handling had to land in four places.
//!
//! This module hosts the I/O-only portion of the pipeline: parsing
//! `config.json`, resolving shard paths, and merging shards into a
//! `HashMap<String, InlineArray>`. Model-specific weight sanitization,
//! key normalization, and per-layer slicing still live in each arch's
//! own `load_model`.
//!
//! Error-message shape is preserved byte-for-byte from the original
//! callers so tests asserting on `.to_string()` output keep working.

use crate::InlineArray;
use crate::compat::Dtype;
use crate::disk_embedding::is_safe_relative_path;
use crate::error::{check_last_error, check_unobserved_error};
use crate::inline_array as bridge;
use crate::native_weight::MlxQuantization;
use crate::{RuntimeError, RuntimeResult};
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Chunk size (16 MiB) for host-fenced `madvise(MADV_WILLNEED)` pre-faulting.
pub const PREFAULT_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Host virtual-memory page stride used when pre-faulting mapped shard ranges.
///
/// Apple Silicon uses 16 KiB VM pages; other targets default to 4 KiB.
pub const PREFAULT_PAGE_STRIDE: usize = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    16 * 1024
} else {
    4 * 1024
};

/// Default per-chunk duration threshold above which pre-faulting logs a slow-disk warning.
pub const DEFAULT_SLOW_CHUNK_THRESHOLD: Duration = Duration::from_millis(500);

/// Default minimum sustained chunk throughput (MiB/s) below which pre-faulting logs a slow-disk warning.
pub const DEFAULT_MIN_THROUGHPUT_MB_S: f64 = 64.0;

/// Configuration for chunked `madvise(MADV_WILLNEED)` page-stride pre-faulting.
#[derive(Debug, Clone, Copy)]
pub struct PrefaultConfig {
    /// Bytes processed per `madvise(MADV_WILLNEED)` + host-fenced page-touch chunk.
    pub chunk_bytes: usize,
    /// Byte stride between touched pages within each chunk.
    pub page_stride: usize,
    /// Emit a slow-disk warning if any single chunk takes at least this long.
    pub slow_chunk_threshold: Duration,
    /// Emit a slow-disk warning if chunk throughput falls below this MiB/s rate.
    pub min_throughput_mb_s: f64,
    /// Minimum chunk size (bytes) required before evaluating `min_throughput_mb_s`,
    /// avoiding false positives on tiny metadata shards.
    pub min_bytes_for_throughput_check: usize,
}

impl Default for PrefaultConfig {
    fn default() -> Self {
        Self {
            chunk_bytes: PREFAULT_CHUNK_BYTES,
            page_stride: PREFAULT_PAGE_STRIDE,
            slow_chunk_threshold: DEFAULT_SLOW_CHUNK_THRESHOLD,
            min_throughput_mb_s: DEFAULT_MIN_THROUGHPUT_MB_S,
            min_bytes_for_throughput_check: 1024 * 1024,
        }
    }
}

/// Summary statistics from a pre-fault pass over a memory-mapped shard range.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefaultStats {
    /// Total bytes covered by completed chunks.
    pub bytes_prefaulted: usize,
    /// Total page-stride touches issued across completed chunks.
    pub pages_touched: usize,
    /// Number of 16 MiB (or configured) chunks completed.
    pub chunks_completed: usize,
    /// Number of chunks that triggered a slow-disk warning.
    pub slow_disk_warnings: usize,
    /// Whether pre-faulting terminated early due to cancellation.
    pub cancelled: bool,
    /// Wall-clock duration of the pre-fault pass.
    pub elapsed: Duration,
}

#[allow(unsafe_code)]
fn map_readonly(file: &std::fs::File) -> std::io::Result<memmap2::Mmap> {
    // SAFETY: Checkpoint shards are opened read-only and treated as immutable
    // files during model load; no in-process writer mutates or truncates the
    // shard while this temporary mapping is live.
    unsafe { memmap2::Mmap::map(file) }
}

/// Pre-fault `range` of `mmap` in 16 MiB host-fenced chunks using
/// `madvise(MADV_WILLNEED)` and page-stride reads.
///
/// Checks `cancel` at every chunk boundary so callers can abort large model
/// loads promptly without waiting for the entire shard to fault in.
pub fn prefault_mmap_range(
    mmap: &memmap2::Mmap,
    range: Range<usize>,
    cancel: Option<&AtomicBool>,
) -> PrefaultStats {
    prefault_mmap_range_with_config(mmap, range, cancel, &PrefaultConfig::default(), None)
}

/// Configurable variant of [`prefault_mmap_range`].
pub fn prefault_mmap_range_with_config(
    mmap: &memmap2::Mmap,
    range: Range<usize>,
    cancel: Option<&AtomicBool>,
    config: &PrefaultConfig,
    label: Option<&str>,
) -> PrefaultStats {
    let total_len = mmap.len();
    let start = range.start.min(total_len);
    let end = range.end.min(total_len);
    if start >= end {
        return PrefaultStats::default();
    }

    let chunk_bytes = config.chunk_bytes.max(1);
    let page_stride = config.page_stride.max(1);
    let bytes: &[u8] = mmap.as_ref();
    let mut stats = PrefaultStats::default();
    let total_start = Instant::now();
    let mut offset = start;

    while offset < end {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            stats.cancelled = true;
            break;
        }

        let chunk_end = offset.saturating_add(chunk_bytes).min(end);
        let chunk_len = chunk_end - offset;
        let chunk_start_time = Instant::now();

        #[cfg(unix)]
        {
            let aligned_start = offset - (offset % page_stride);
            let aligned_len = chunk_end - aligned_start;
            if let Err(err) =
                mmap.advise_range(memmap2::Advice::WillNeed, aligned_start, aligned_len)
            {
                tracing::debug!(
                    path = label.unwrap_or("<mmap>"),
                    offset = aligned_start,
                    len = aligned_len,
                    error = %err,
                    "madvise(MADV_WILLNEED) failed during shard prefault"
                );
            }
        }

        // Touch one byte per VM page so the OS populates page tables and reads
        // backing pages in sequential 16 MiB windows before GPU mapping.
        let mut checksum: u8 = 0;
        let mut pos = offset;
        while pos < chunk_end {
            checksum ^= std::hint::black_box(bytes[pos]);
            stats.pages_touched += 1;
            match pos.checked_add(page_stride) {
                Some(next) => pos = next,
                None => break,
            }
        }
        let last_idx = chunk_end - 1;
        if !(last_idx - offset).is_multiple_of(page_stride) {
            checksum ^= std::hint::black_box(bytes[last_idx]);
        }
        std::hint::black_box(checksum);

        // Host fence: ensure page-fault loads for this chunk complete before
        // advancing to the next chunk or handing off to MLX/Metal.
        std::sync::atomic::fence(Ordering::SeqCst);

        let chunk_elapsed = chunk_start_time.elapsed();
        stats.bytes_prefaulted += chunk_len;
        stats.chunks_completed += 1;

        let secs = chunk_elapsed.as_secs_f64();
        let throughput_mb_s = if secs > 0.0 {
            (chunk_len as f64 / (1024.0 * 1024.0)) / secs
        } else {
            f64::INFINITY
        };
        let slow_duration = chunk_elapsed >= config.slow_chunk_threshold;
        let slow_throughput = config.min_throughput_mb_s > 0.0
            && chunk_len >= config.min_bytes_for_throughput_check
            && throughput_mb_s < config.min_throughput_mb_s;

        if slow_duration || slow_throughput {
            stats.slow_disk_warnings += 1;
            tracing::warn!(
                path = label.unwrap_or("<mmap>"),
                chunk_index = stats.chunks_completed - 1,
                chunk_bytes = chunk_len,
                elapsed_ms = chunk_elapsed.as_millis() as u64,
                throughput_mb_s = format_args!("{throughput_mb_s:.1}"),
                "slow disk detected during shard prefault"
            );
        }

        offset = chunk_end;
    }

    stats.elapsed = total_start.elapsed();
    stats
}

/// Memory-map `path` read-only and pre-fault its full range in host-fenced
/// chunks. Empty files return zeroed [`PrefaultStats`] without mapping.
pub fn prefault_shard(
    path: &Path,
    cancel: Option<&AtomicBool>,
    config: &PrefaultConfig,
) -> std::io::Result<PrefaultStats> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Ok(PrefaultStats {
            cancelled: true,
            ..PrefaultStats::default()
        });
    }
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len() as usize;
    if len == 0 {
        return Ok(PrefaultStats::default());
    }
    let mmap = map_readonly(&file)?;
    let label = path.to_string_lossy();
    Ok(prefault_mmap_range_with_config(
        &mmap,
        0..mmap.len(),
        cancel,
        config,
        Some(label.as_ref()),
    ))
}

/// Read `model_dir/config.json` as text.
///
/// Error format matches what the native loaders produced before
/// extraction: `"failed to read {path}: {io-error}"`.
pub fn read_config_json(model_dir: &Path) -> RuntimeResult<String> {
    let path = model_dir.join("config.json");
    std::fs::read_to_string(&path)
        .map_err(|e| RuntimeError::Weights(format!("failed to read {}: {e}", path.display())))
}

/// The quantization block of a parsed `config.json`, or `None` when the
/// weights are dense.
///
/// ⚠️ MLX's converter writes the block **twice**, under `quantization` (MLX's
/// own key, which is where per-module overrides live) and `quantization_config`
/// (the HF key), with identical contents. MLX's key wins. HF's multimodal
/// exports also park it inside `text_config`, which is checked last.
pub fn quantization_block(config: &serde_json::Value) -> Option<&serde_json::Value> {
    ["quantization", "quantization_config"]
        .iter()
        .find_map(|key| {
            config
                .get(key)
                .or_else(|| config.get("text_config").and_then(|tc| tc.get(key)))
        })
}

/// The `quantization` block from a checkpoint's `config.json`, or `None` when
/// the weights are dense; see [`quantization_block`] for where it is looked
/// for.
///
/// `normalize` maps the checkpoint's module paths onto the caller's key
/// namespace; see [`MlxQuantization::from_json`].
pub fn load_mlx_quantization(
    model_dir: &Path,
    normalize: impl Fn(&str) -> Option<String>,
) -> RuntimeResult<Option<MlxQuantization>> {
    let text = read_config_json(model_dir)?;
    let json: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| RuntimeError::Weights(format!("failed to parse config.json: {e}")))?;

    let Some(block) = quantization_block(&json) else {
        return Ok(None);
    };
    MlxQuantization::from_json(block, normalize)
        .map(Some)
        .ok_or_else(|| {
            RuntimeError::Weights(format!(
                "unsupported quantization block in {}: {block}",
                model_dir.join("config.json").display()
            ))
        })
}

/// Resolve the set of `.safetensors` shard paths under `model_dir`,
/// using the same fallback order as every pre-existing native loader:
///
/// 1. `model.safetensors` (single-file checkpoint).
/// 2. `model.safetensors.index.json` — parse `weight_map` and collect
///    unique shard filenames. Rejects entries containing `..` or a
///    leading `/` to prevent path traversal.
/// 3. Otherwise, returns an error that matches the legacy wording so
///    callers' user-facing messages do not regress.
pub fn discover_safetensors_shards(model_dir: &Path) -> RuntimeResult<Vec<PathBuf>> {
    let single_path = model_dir.join("model.safetensors");
    let index_path = model_dir.join("model.safetensors.index.json");

    if single_path.exists() {
        return Ok(vec![single_path]);
    }
    if !index_path.exists() {
        return Err(RuntimeError::Weights(format!(
            "no model.safetensors or model.safetensors.index.json in {}",
            model_dir.display()
        )));
    }

    let content = std::fs::read_to_string(&index_path)
        .map_err(|e| RuntimeError::Weights(format!("failed to read index JSON: {e}")))?;
    let index: serde_json::Value = serde_json::from_str(&content)
        .map_err(|e| RuntimeError::Weights(format!("failed to parse index JSON: {e}")))?;
    let weight_map = index
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| RuntimeError::Weights("index JSON missing weight_map".to_string()))?;

    let mut seen = std::collections::HashSet::new();
    let mut paths = Vec::new();
    for shard_file in weight_map.values() {
        let name = shard_file
            .as_str()
            .ok_or_else(|| RuntimeError::Weights("shard filename is not a string".to_string()))?;
        if seen.insert(name.to_string()) {
            if !is_safe_relative_path(name) {
                return Err(RuntimeError::Weights(format!(
                    "shard filename contains path traversal: {name}"
                )));
            }
            paths.push(model_dir.join(name));
        }
    }
    paths.sort();
    Ok(paths)
}

const SAFETENSORS_EVAL_MAX_BYTES: usize = 256 * 1024 * 1024;
const SAFETENSORS_EVAL_MAX_ARRAYS: usize = 64;

/// Materialize raw safetensors `Load` arrays in bounded batches on MLX's CPU
/// stream so slow external storage never stalls a Metal GPU command buffer.
pub fn eval_loaded_safetensors<'a>(
    arrays: impl IntoIterator<Item = &'a InlineArray>,
) -> RuntimeResult<()> {
    let mut batch: Vec<&'a InlineArray> = Vec::with_capacity(SAFETENSORS_EVAL_MAX_ARRAYS);
    let mut batch_bytes = 0usize;
    for arr in arrays {
        let arr_bytes = arr.nbytes();
        if !batch.is_empty()
            && (batch.len() >= SAFETENSORS_EVAL_MAX_ARRAYS
                || batch_bytes.saturating_add(arr_bytes) > SAFETENSORS_EVAL_MAX_BYTES)
        {
            InlineArray::try_eval_many(batch.iter().copied())?;
            batch.clear();
            batch_bytes = 0;
        }
        batch.push(arr);
        batch_bytes = batch_bytes.saturating_add(arr_bytes);
    }
    if !batch.is_empty() {
        InlineArray::try_eval_many(batch.iter().copied())?;
    }
    Ok(())
}

/// Load every tensor from each shard in `shard_paths`, merging into one
/// keyed map. On key collisions across shards, later shards win — this
/// matches the behavior of the previous inline loaders, which all used
/// `HashMap::insert` in shard-iteration order.
///
/// Each shard is pre-faulted in host-fenced 16 MiB `madvise(MADV_WILLNEED)`
/// chunks before safetensors deserialization, then materialized in bounded CPU
/// batches before advancing to the next shard.
///
/// `model_dir` is only used in the "no weights loaded" error message.
pub fn load_shards_into_map(
    shard_paths: &[PathBuf],
    model_dir: &Path,
) -> RuntimeResult<HashMap<String, InlineArray>> {
    load_shards_into_map_cancellable(shard_paths, model_dir, None)
}

/// Like [`load_shards_into_map`], with cooperative cancellation checked before
/// each shard and at every 16 MiB pre-fault chunk boundary.
pub fn load_shards_into_map_cancellable(
    shard_paths: &[PathBuf],
    model_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> RuntimeResult<HashMap<String, InlineArray>> {
    let prefault_config = PrefaultConfig::default();
    let mut raw: HashMap<String, InlineArray> = HashMap::new();
    for shard_path in shard_paths {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(RuntimeError::Weights("shard loading cancelled".to_string()));
        }
        let path_str = shard_path.to_str().ok_or_else(|| {
            RuntimeError::Weights(format!("non-UTF-8 shard path: {:?}", shard_path))
        })?;
        match prefault_shard(shard_path, cancel, &prefault_config) {
            Ok(stats) if stats.cancelled => {
                return Err(RuntimeError::Weights(format!(
                    "shard loading cancelled during prefault: {path_str}"
                )));
            }
            Ok(_) => {}
            Err(err) => {
                // Fall through so bridge::load_safetensors_shard produces the
                // canonical error message if the shard is missing or unreadable.
                tracing::debug!(
                    path = path_str,
                    error = %err,
                    "skipping shard prefault before safetensors load"
                );
            }
        }
        let entries = bridge::load_safetensors_shard(path_str)
            .ok_or_else(|| RuntimeError::Weights(format!("failed to load shard: {path_str}")))?;
        eval_loaded_safetensors(entries.iter().map(|(_, arr)| arr))?;
        for (key, arr) in entries {
            raw.insert(key, arr);
        }
    }
    if raw.is_empty() {
        return Err(RuntimeError::Weights(format!(
            "no weights loaded from {}",
            model_dir.display()
        )));
    }
    Ok(raw)
}

/// Stream only the shards containing keys accepted by `keep`, reading shards in
/// sorted order, pre-faulting each kept shard, and materializing raw CPU
/// `Load` ops in bounded batches before invoking `on_shard`.
///
/// `keep` is called on every key in the checkpoint (either `model.safetensors`'s
/// header or every entry of `model.safetensors.index.json`'s `weight_map`) so
/// predicates that observe key presence (such as detecting bundled `mtp.*`
/// tensors) see the full checkpoint.
pub fn for_each_shard_filtered_cancellable(
    model_dir: &Path,
    cancel: Option<&AtomicBool>,
    mut keep: impl FnMut(&str) -> bool,
    mut on_shard: impl FnMut(Vec<(String, InlineArray)>) -> RuntimeResult<()>,
) -> RuntimeResult<()> {
    let prefault_config = PrefaultConfig::default();
    let single_path = model_dir.join("model.safetensors");
    let index_path = model_dir.join("model.safetensors.index.json");

    if single_path.exists() {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(RuntimeError::Weights("shard loading cancelled".to_string()));
        }
        let path_str = single_path.to_str().ok_or_else(|| {
            RuntimeError::Weights(format!("non-UTF-8 shard path: {:?}", single_path))
        })?;
        match prefault_shard(&single_path, cancel, &prefault_config) {
            Ok(stats) if stats.cancelled => {
                return Err(RuntimeError::Weights(format!(
                    "shard loading cancelled during prefault: {path_str}"
                )));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(
                    path = path_str,
                    error = %err,
                    "skipping shard prefault before safetensors load"
                );
            }
        }
        let entries = bridge::try_load_safetensors_filtered(path_str, &mut keep)?;
        eval_loaded_safetensors(entries.iter().map(|(_, arr)| arr))?;
        if !entries.is_empty() {
            on_shard(entries)?;
        }
        return Ok(());
    }
    if !index_path.exists() {
        return Err(RuntimeError::Weights(format!(
            "no model.safetensors or model.safetensors.index.json in {}",
            model_dir.display()
        )));
    }

    let content = std::fs::read_to_string(&index_path)
        .map_err(|e| RuntimeError::Weights(format!("failed to read index JSON: {e}")))?;
    let index: serde_json::Value = serde_json::from_str(&content)
        .map_err(|e| RuntimeError::Weights(format!("failed to parse index JSON: {e}")))?;
    let weight_map = index
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| RuntimeError::Weights("index JSON missing weight_map".to_string()))?;

    let mut wanted = std::collections::HashSet::new();
    let mut seen_shards = std::collections::HashSet::new();
    let mut shards: Vec<&str> = Vec::new();
    for (key, shard_file) in weight_map {
        let name = shard_file
            .as_str()
            .ok_or_else(|| RuntimeError::Weights("shard filename is not a string".to_string()))?;
        if !is_safe_relative_path(name) {
            return Err(RuntimeError::Weights(format!(
                "shard filename contains path traversal: {name}"
            )));
        }
        if keep(key) {
            wanted.insert(key.as_str());
            if seen_shards.insert(name) {
                shards.push(name);
            }
        }
    }
    shards.sort_unstable();

    for shard_name in shards {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(RuntimeError::Weights("shard loading cancelled".to_string()));
        }
        let shard_path = model_dir.join(shard_name);
        let path_str = shard_path.to_str().ok_or_else(|| {
            RuntimeError::Weights(format!("non-UTF-8 shard path: {:?}", shard_path))
        })?;
        match prefault_shard(&shard_path, cancel, &prefault_config) {
            Ok(stats) if stats.cancelled => {
                return Err(RuntimeError::Weights(format!(
                    "shard loading cancelled during prefault: {path_str}"
                )));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(
                    path = path_str,
                    error = %err,
                    "skipping shard prefault before safetensors load"
                );
            }
        }
        let entries = bridge::try_load_safetensors_filtered(path_str, |k| {
            wanted.contains(k)
                && weight_map.get(k).and_then(serde_json::Value::as_str) == Some(shard_name)
        })?;
        eval_loaded_safetensors(entries.iter().map(|(_, arr)| arr))?;
        if !entries.is_empty() {
            on_shard(entries)?;
        }
    }
    Ok(())
}

/// Load only the tensors accepted by `keep` into a single keyed map, skipping
/// shards that contain no wanted tensors and materializing raw CPU `Load` ops
/// shard-by-shard in sorted order.
pub fn load_shards_filtered_into_map(
    model_dir: &Path,
    keep: impl FnMut(&str) -> bool,
) -> RuntimeResult<HashMap<String, InlineArray>> {
    let mut raw: HashMap<String, InlineArray> = HashMap::new();
    for_each_shard_filtered_cancellable(model_dir, None, keep, |entries| {
        for (key, arr) in entries {
            raw.insert(key, arr);
        }
        Ok(())
    })?;
    if raw.is_empty() {
        return Err(RuntimeError::Weights(format!(
            "no weights loaded from {}",
            model_dir.display()
        )));
    }
    Ok(raw)
}

/// Dequantize a safetensors FP8 E4M3 weight with its `*_scale_inv` tensor.
///
/// Most HF FP8 checkpoints store weights as E4M3 and scales as block-wise
/// inverse scales with shape `[ceil(out/128), ceil(in/128)]`. A few exporters
/// use scalar, row, column, or directly-broadcastable scales; those are handled
/// here too so native loaders can normalize all variants into ordinary dense
/// weights before building their hot-path structs.
pub fn dequantize_fp8_e4m3_scaled_weight(
    weight: &InlineArray,
    scale_inv: &InlineArray,
    target_dtype: i32,
) -> RuntimeResult<InlineArray> {
    if weight.ndim() != 2 {
        return Err(RuntimeError::Weights(format!(
            "FP8 dequant expected a 2D weight, got shape {:?}",
            weight.shape()
        )));
    }

    let w_f = fp8_e4m3_to_dtype(weight, target_dtype)?;
    let m = w_f.dim(0);
    let n = w_f.dim(1);
    let bs = 128i32;
    let block_m = div_ceil_i32(m, bs);
    let block_n = div_ceil_i32(n, bs);

    match scale_inv.ndim() {
        2 if scale_inv.dim(0) == block_m && scale_inv.dim(1) == block_n => {
            dequantize_fp8_e4m3_block_scaled(&w_f, scale_inv, target_dtype, block_m, block_n)
        }
        2 if broadcasts_to_2d(scale_inv.dim(0), scale_inv.dim(1), m, n) => {
            multiply_by_scale_inv(&w_f, scale_inv, None, target_dtype)
        }
        1 if scale_inv.dim(0) == m => {
            multiply_by_scale_inv(&w_f, scale_inv, Some(&[m, 1]), target_dtype)
        }
        1 if scale_inv.dim(0) == n => {
            multiply_by_scale_inv(&w_f, scale_inv, Some(&[1, n]), target_dtype)
        }
        1 if scale_inv.dim(0) == 1 => multiply_by_scale_inv(&w_f, scale_inv, None, target_dtype),
        0 => multiply_by_scale_inv(&w_f, scale_inv, None, target_dtype),
        _ => Err(RuntimeError::Weights(format!(
            "unsupported FP8 scale_inv shape {:?} for weight shape {:?}",
            scale_inv.shape(),
            weight.shape()
        ))),
    }
}

/// One NVIDIA ModelOpt quantized tensor, lifted out of a checkpoint.
///
/// ModelOpt writes two schemes, told apart by their sidecars:
///
/// - nvfp4: `weight` is `uint8` holding two e2m1 values per byte, low nibble
///   first, with an e4m3 `weight_scale` per 16 and an fp32 `weight_scale_2`.
///   Those bytes read as `uint32` are MLX's own nvfp4 layout.
/// - per-tensor fp8: `weight` is e4m3 with an fp32 `weight_scale`.
///
/// In both, the fp32 factor multiplies the whole dequantized tensor. `input_scale`
/// calibrates quantized activations, which pmetal does not do, and is dropped.
/// A checkpoint with `kv_cache_scheme` also ships `k_proj.k_scale` and
/// `v_proj.v_scale`, which calibrate an fp8 KV cache and touch no weight;
/// pmetal quantizes its cache itself, so loaders leave them unmatched.
#[non_exhaustive]
pub enum ModelOptWeight {
    /// Packed in MLX's nvfp4 layout (`uint32`), its e4m3 scale per 16 values,
    /// and the per-tensor factor as an fp32 scalar.
    Nvfp4 {
        packed: InlineArray,
        scales: InlineArray,
        tensor_scale: InlineArray,
    },
    /// The e4m3 bytes as `uint8`, and the per-tensor factor as an fp32 scalar.
    Fp8 {
        weight: InlineArray,
        tensor_scale: InlineArray,
    },
}

impl ModelOptWeight {
    /// Unpack to a dense `[out, in]` weight in `dtype`.
    ///
    /// Rounds once. An fp4 value carries at most two significant bits and an
    /// e4m3 scale four, so their product is exact in bfloat16, and the only
    /// rounding is the fp32 multiply by the tensor scale.
    pub fn to_dense(&self, dtype: i32) -> RuntimeResult<InlineArray> {
        let f32_dtype = Dtype::Float32.as_i32();
        let dense = match self {
            Self::Nvfp4 {
                packed,
                scales,
                tensor_scale,
            } => packed
                .dequantize_mode(scales, None, 16, 4, crate::QuantizedMode::Nvfp4)
                .as_dtype(f32_dtype)
                .multiply(tensor_scale),
            Self::Fp8 {
                weight,
                tensor_scale,
            } => fp8_e4m3_to_dtype(weight, f32_dtype)?.multiply(tensor_scale),
        };
        let dense = dense.as_dtype(dtype);
        check_unobserved_error()
            .map_err(|e| RuntimeError::Weights(format!("ModelOpt dequantize: {e}")))?;
        Ok(dense)
    }
}

/// How a native engine holds one ModelOpt tensor. See
/// [`ModelOptWeight::into_native`].
#[allow(clippy::large_enum_variant)]
pub enum NativeModelOpt {
    /// On a packed MLX kernel, with the per-tensor factor applied to the
    /// product.
    Packed {
        weight: InlineArray,
        scales: InlineArray,
        tensor_scale: InlineArray,
        params: crate::QuantParams,
    },
    /// Unpacked to `[out, in]`, for a shape no packed kernel can tile.
    Dense(InlineArray),
}

impl NativeModelOpt {
    pub fn into_layer_weight(self) -> crate::native_weight::LayerWeight {
        match self {
            Self::Packed {
                weight,
                scales,
                tensor_scale,
                params,
            } => crate::native_weight::LayerWeight::new_scaled(
                weight,
                Some(scales),
                None,
                Some(tensor_scale),
                params,
            ),
            // Pre-transposed to `[in, out]`, like every dense projection.
            Self::Dense(weight) => crate::native_weight::LayerWeight::Dense(weight.t()),
        }
    }
}

impl ModelOptWeight {
    /// Put this tensor on a packed kernel where one can take it.
    ///
    /// nvfp4 is a bitcast: ModelOpt's bytes are MLX's layout. Per-tensor fp8
    /// keeps its e4m3 bytes unchanged on MLX's mxfp8 kernel with every block
    /// scale at 2^0, so the product is exact where re-quantizing to mxfp8
    /// would round each element a second time. A width the mxfp8 kernel cannot
    /// tile goes dense.
    pub fn into_native(self, dtype: i32) -> RuntimeResult<NativeModelOpt> {
        const MXFP8_GROUP: i32 = 32;
        /// The e8m0 byte for 2^0: an mxfp8 block scale that leaves a value alone.
        const E8M0_ONE: f32 = 127.0;
        match self {
            Self::Nvfp4 {
                packed,
                scales,
                tensor_scale,
            } => Ok(NativeModelOpt::Packed {
                weight: packed,
                scales,
                tensor_scale,
                params: crate::QuantParams::defaults_for(crate::QuantizedMode::Nvfp4),
            }),
            Self::Fp8 {
                weight,
                tensor_scale,
            } if weight.dim(1) % MXFP8_GROUP == 0 => {
                let blocks = [weight.dim(0), weight.dim(1) / MXFP8_GROUP];
                Ok(NativeModelOpt::Packed {
                    scales: InlineArray::full(&blocks, E8M0_ONE, crate::dtype::U8),
                    weight: weight.view(crate::dtype::U32),
                    tensor_scale,
                    params: crate::QuantParams::defaults_for(crate::QuantizedMode::Mxfp8),
                })
            }
            fp8 => fp8.to_dense(dtype).map(NativeModelOpt::Dense),
        }
    }
}

/// Lift every ModelOpt quantized tensor out of `raw`, keyed by module path.
///
/// Removes each one's `weight`, `weight_scale`, `weight_scale_2` and
/// `input_scale`, so what is left in `raw` is the checkpoint's dense tensors.
/// Shapes are checked here, once, for every loader.
pub fn take_modelopt_weights(
    raw: &mut HashMap<String, InlineArray>,
) -> RuntimeResult<Vec<(String, ModelOptWeight)>> {
    const U8: i32 = 1;
    const U32: i32 = 3;
    let f32_dtype = Dtype::Float32.as_i32();

    let bases: Vec<String> = raw
        .keys()
        .filter_map(|k| k.strip_suffix(".weight_scale"))
        .map(ToOwned::to_owned)
        .collect();

    let mut taken = Vec::with_capacity(bases.len());
    for base in bases {
        let weight_key = format!("{base}.weight");
        let scale = raw.remove(&format!("{base}.weight_scale")).ok_or_else(|| {
            RuntimeError::Weights(format!("ModelOpt sidecar disappeared during load: {base}"))
        })?;
        let weight = raw.remove(&weight_key).ok_or_else(|| {
            RuntimeError::Weights(format!("ModelOpt scale {base}.weight_scale has no weight"))
        })?;
        raw.remove(&format!("{base}.input_scale"));

        if weight.dtype_raw() != U8 || weight.ndim() != 2 {
            return Err(RuntimeError::Weights(format!(
                "{weight_key}: expected a 2D uint8 ModelOpt weight, got dtype {} shape {:?}",
                weight.dtype_raw(),
                weight.shape()
            )));
        }

        let entry = if let Some(scale_2) = raw.remove(&format!("{base}.weight_scale_2")) {
            // Two fp4 values per byte, one e4m3 scale per 16 values.
            let in_dim = weight.dim(1) * 2;
            if scale.dtype_raw() != U8 || scale.dim(1) * 16 != in_dim || in_dim % 8 != 0 {
                return Err(RuntimeError::Weights(format!(
                    "{weight_key}: nvfp4 scales {:?} do not match weight {:?}",
                    scale.shape(),
                    weight.shape()
                )));
            }
            ModelOptWeight::Nvfp4 {
                packed: weight.view(U32),
                scales: scale,
                tensor_scale: scale_2.as_dtype(f32_dtype).reshape(&[]),
            }
        } else {
            if scale.size() != 1 {
                return Err(RuntimeError::Weights(format!(
                    "{weight_key}: only per-tensor ModelOpt fp8 is supported, got weight_scale {:?}",
                    scale.shape()
                )));
            }
            ModelOptWeight::Fp8 {
                weight,
                tensor_scale: scale.as_dtype(f32_dtype).reshape(&[]),
            }
        };
        taken.push((base, entry));
    }
    Ok(taken)
}

/// The module a per-tensor quantization sidecar belongs to, or `None` when the
/// key is not one. `"model.layers.0.mlp.down_proj.weight_scale_2"` gives
/// `"model.layers.0.mlp.down_proj"`.
///
/// ⚠️ A loader that finishes with one of these still in hand has read its
/// weight as dense bytes. The model loads, runs, and decodes noise, so a
/// leftover has to be an error rather than an "unmatched key" warning.
pub fn quant_sidecar_base(key: &str) -> Option<&str> {
    [
        ".weight_scale",
        ".weight_scale_2",
        ".weight_scale_inv",
        ".input_scale",
    ]
    .iter()
    .find_map(|suffix| key.strip_suffix(suffix))
}

fn fp8_e4m3_to_dtype(weight: &InlineArray, target_dtype: i32) -> RuntimeResult<InlineArray> {
    if weight.dtype_raw() == Dtype::Uint8.as_i32() {
        return weight.try_from_fp8(target_dtype).map_err(|e| {
            RuntimeError::Weights(format!("failed to dequantize uint8 E4M3 payload: {e}"))
        });
    }

    let out = weight.as_dtype(target_dtype);
    check_last_error()
        .map_err(|e| RuntimeError::Weights(format!("failed to cast FP8 E4M3 weight: {e}")))?;
    Ok(out)
}

fn dequantize_fp8_e4m3_block_scaled(
    weight: &InlineArray,
    scale_inv: &InlineArray,
    target_dtype: i32,
    block_m: i32,
    block_n: i32,
) -> RuntimeResult<InlineArray> {
    let m = weight.dim(0);
    let n = weight.dim(1);
    let bs = 128i32;
    let m_pad = block_m * bs;
    let n_pad = block_n * bs;

    let w_padded = if m != m_pad || n != n_pad {
        let padded = InlineArray::zeros(&[m_pad, n_pad], target_dtype);
        let out = padded.slice_set(weight, &[0, 0], &[m, n]);
        check_last_error()
            .map_err(|e| RuntimeError::Weights(format!("failed to pad FP8 weight: {e}")))?;
        out
    } else {
        weight.clone()
    };

    let reshaped = w_padded
        .try_reshape(&[block_m, bs, block_n, bs])
        .map_err(|e| RuntimeError::Weights(format!("failed to reshape FP8 weight blocks: {e}")))?;
    let scale = scale_inv
        .try_reshape(&[block_m, 1, block_n, 1])
        .map_err(|e| {
            RuntimeError::Weights(format!("failed to reshape FP8 scale_inv blocks: {e}"))
        })?;
    let scale = cast_scale_inv(&scale, target_dtype)?;
    let scaled = reshaped.multiply(&scale);
    check_last_error()
        .map_err(|e| RuntimeError::Weights(format!("failed to apply FP8 scale_inv: {e}")))?;

    let back = scaled.try_reshape(&[m_pad, n_pad]).map_err(|e| {
        RuntimeError::Weights(format!(
            "failed to restore FP8 dequantized weight shape: {e}"
        ))
    })?;
    if m != m_pad || n != n_pad {
        let out = back.slice(&[0, 0], &[m, n]);
        check_last_error()
            .map_err(|e| RuntimeError::Weights(format!("failed to unpad FP8 weight: {e}")))?;
        Ok(out)
    } else {
        Ok(back)
    }
}

fn multiply_by_scale_inv(
    weight: &InlineArray,
    scale_inv: &InlineArray,
    reshape: Option<&[i32]>,
    target_dtype: i32,
) -> RuntimeResult<InlineArray> {
    let scale = if let Some(shape) = reshape {
        scale_inv
            .try_reshape(shape)
            .map_err(|e| RuntimeError::Weights(format!("failed to reshape FP8 scale_inv: {e}")))?
    } else {
        scale_inv.clone()
    };
    let scale = cast_scale_inv(&scale, target_dtype)?;
    let out = weight.multiply(&scale);
    check_last_error()
        .map_err(|e| RuntimeError::Weights(format!("failed to apply FP8 scale_inv: {e}")))?;
    Ok(out)
}

fn cast_scale_inv(scale_inv: &InlineArray, target_dtype: i32) -> RuntimeResult<InlineArray> {
    let out = scale_inv.as_dtype(target_dtype);
    check_last_error()
        .map_err(|e| RuntimeError::Weights(format!("failed to cast FP8 scale_inv: {e}")))?;
    Ok(out)
}

fn div_ceil_i32(value: i32, divisor: i32) -> i32 {
    (value + divisor - 1) / divisor
}

fn broadcasts_to_2d(scale_m: i32, scale_n: i32, weight_m: i32, weight_n: i32) -> bool {
    (scale_m == 1 || scale_m == weight_m) && (scale_n == 1 || scale_n == weight_n)
}

#[cfg(test)]
mod tests {
    use super::{discover_safetensors_shards, quantization_block};
    use std::fs;

    #[test]
    fn the_quantization_block_is_found_under_either_key_and_in_text_config() {
        let find = |json: &str| {
            let config: serde_json::Value = serde_json::from_str(json).unwrap();
            quantization_block(&config).map(|b| b["bits"].as_i64().unwrap())
        };
        // MLX's key wins over the HF spelling of the same block.
        assert_eq!(
            find(r#"{"quantization": {"bits": 4}, "quantization_config": {"bits": 8}}"#),
            Some(4)
        );
        assert_eq!(find(r#"{"quantization_config": {"bits": 8}}"#), Some(8));
        assert_eq!(
            find(r#"{"text_config": {"quantization": {"bits": 3}}}"#),
            Some(3)
        );
        assert_eq!(find(r#"{"hidden_size": 8}"#), None);
    }

    /// e2m1 by code: sign bit high, then two exponent bits and one mantissa.
    const E2M1: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    /// e4m3fn: bias 7, subnormal when the exponent field is zero.
    fn e4m3(byte: u8) -> f64 {
        let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((byte >> 3) & 0x0f);
        let man = f64::from(byte & 0x07);
        if exp == 0 {
            sign * (man / 8.0) * 2f64.powi(-6)
        } else {
            sign * (1.0 + man / 8.0) * 2f64.powi(exp - 7)
        }
    }

    /// Bytes laid out the way NVIDIA ModelOpt writes nvfp4, packed by hand from
    /// the format rather than by MLX's quantizer, so a nibble-order or scale
    /// disagreement with the loader cannot cancel out. Adjacent codes always
    /// differ, which makes a swapped nibble change the answer.
    ///
    /// The layout was first confirmed against nvidia/Qwen3.8-27B-NVFP4 itself;
    /// checkpoint slices can't live in the repo, so this pins the same format.
    #[test]
    fn modelopt_nvfp4_matches_a_decode_from_the_format() {
        use crate::InlineArray;
        use std::collections::HashMap;

        let (out, in_dim) = (2usize, 32usize);
        // Pseudo-random codes and inputs. ⚠️ An arithmetic sequence of codes
        // meets every value beside its negation (code + 8) and, against a
        // linear `x`, a swapped nibble order cancels to exactly the right sum.
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            state >> 16
        };
        let mut codes = vec![0u8; out * in_dim];
        for i in 0..codes.len() {
            let mut c = (next() & 0x0f) as u8;
            if i % 2 == 1 && c == codes[i - 1] {
                c = (c + 5) & 0x0f;
            }
            codes[i] = c;
        }
        let x: Vec<f32> = (0..in_dim)
            .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let code = |r: usize, c: usize| codes[r * in_dim + c];
        let packed: Vec<u8> = (0..out)
            .flat_map(|r| (0..in_dim / 2).map(move |j| code(r, 2 * j) | (code(r, 2 * j + 1) << 4)))
            .collect();
        // 1.0, 2.0 / 0.5, 1.5: one e4m3 scale per 16 values.
        let scale_bytes = [0x38u8, 0x40, 0x30, 0x3c];
        let tensor_scale = 0.37f64;

        let base = "model.layers.0.mlp.down_proj";
        let mut raw = HashMap::from([
            (
                format!("{base}.weight"),
                InlineArray::from_u8_slice(&packed, &[out as i32, (in_dim / 2) as i32]),
            ),
            (
                format!("{base}.weight_scale"),
                InlineArray::from_u8_slice(&scale_bytes, &[out as i32, (in_dim / 16) as i32]),
            ),
            (
                format!("{base}.weight_scale_2"),
                InlineArray::from_f32_slice(&[tensor_scale as f32], &[]),
            ),
        ]);

        let (_, weight) = super::take_modelopt_weights(&mut raw)
            .expect("classify")
            .pop()
            .expect("one ModelOpt tensor");
        let projection = weight
            .into_native(crate::dtype::F32)
            .expect("pack")
            .into_layer_weight();

        let mut got = projection.matmul_from(&InlineArray::from_f32_slice(&x, &[1, in_dim as i32]));
        crate::check_unobserved_error().expect("nvfp4 matmul");
        let got = got.to_f32_vec(out).expect("read product");

        for (r, got) in got.iter().enumerate() {
            let want: f64 = (0..in_dim)
                .map(|c| {
                    let w = E2M1[code(r, c) as usize]
                        * e4m3(scale_bytes[r * (in_dim / 16) + c / 16])
                        * tensor_scale;
                    w * f64::from(x[c])
                })
                .sum();
            assert!(
                (f64::from(*got) - want).abs() < 1e-4,
                "row {r}: loader gives {got}, the format gives {want}"
            );
        }
    }

    /// This crate's path rule and the shared index module's agree on every
    /// name, and an index that names a path out of the directory is refused
    /// by this loader as it is by `pmetal_core::safetensors_index`.
    #[test]
    fn the_loader_refuses_what_the_shared_index_module_refuses() {
        use pmetal_core::safetensors_index::{ShardIndex, is_safe_relative_path as shared};
        for name in [
            "model.safetensors",
            "text/model-00001.safetensors",
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "a//b",
            "./a",
            "a/.",
            "a\\b",
            "a\0b",
            "..model",
            "a..b",
        ] {
            assert_eq!(super::is_safe_relative_path(name), shared(name), "{name:?}");
        }
        let tmp = tempfile::tempdir().unwrap();
        for shard in ["../../victim", "/etc/passwd", "a/../b"] {
            let index = format!(r#"{{"weight_map":{{"t":{shard:?}}}}}"#);
            fs::write(tmp.path().join("model.safetensors.index.json"), &index).unwrap();
            assert!(discover_safetensors_shards(tmp.path()).is_err(), "{shard}");
            assert!(ShardIndex::parse(index.as_bytes()).is_err(), "{shard}");
        }
    }

    /// macOS writes an AppleDouble sidecar named `._<file>` beside every file
    /// on a volume without native extended attributes, which is every external
    /// or network drive people keep checkpoints on. A directory glob picks
    /// those up and the loader dies on "Invalid json header length"; the index
    /// names only the real shards.
    #[test]
    fn apple_double_sidecars_are_not_mistaken_for_shards() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        for name in [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "._model-00001-of-00002.safetensors",
            "._model-00002-of-00002.safetensors",
        ] {
            fs::write(dir.join(name), b"not really a shard").unwrap();
        }
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors"
            }}"#,
        )
        .unwrap();

        let mut shards = discover_safetensors_shards(dir).unwrap();
        shards.sort();
        let names: Vec<String> = shards
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "model-00001-of-00002.safetensors".to_string(),
                "model-00002-of-00002.safetensors".to_string(),
            ]
        );
    }

    #[test]
    fn prefault_mmap_range_covers_chunks_subranges_and_empty_inputs() {
        use super::{
            PrefaultConfig, prefault_mmap_range, prefault_mmap_range_with_config, prefault_shard,
        };
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let tmp = tempfile::tempdir().unwrap();

        // Empty file returns default zero stats without attempting to mmap.
        let empty_path = tmp.path().join("empty.safetensors");
        fs::write(&empty_path, []).unwrap();
        let empty_stats = prefault_shard(&empty_path, None, &PrefaultConfig::default()).unwrap();
        assert_eq!(empty_stats.bytes_prefaulted, 0);
        assert_eq!(empty_stats.chunks_completed, 0);
        assert!(!empty_stats.cancelled);

        // Non-empty file split across multiple chunks with a custom page stride.
        let payload_len = 128 * 1024 + 317;
        let payload: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();
        let shard_path = tmp.path().join("weights.safetensors");
        fs::write(&shard_path, &payload).unwrap();

        let cfg = PrefaultConfig {
            chunk_bytes: 32 * 1024,
            page_stride: 4096,
            slow_chunk_threshold: Duration::from_secs(60),
            min_throughput_mb_s: 0.0,
            min_bytes_for_throughput_check: usize::MAX,
        };
        let stats = prefault_shard(&shard_path, None, &cfg).unwrap();
        assert_eq!(stats.bytes_prefaulted, payload_len);
        assert_eq!(stats.chunks_completed, 5);
        assert!(stats.pages_touched >= payload_len / cfg.page_stride);
        assert_eq!(stats.slow_disk_warnings, 0);
        assert!(!stats.cancelled);

        // Sub-range and out-of-bounds clamping via prefault_mmap_range directly.
        let file = fs::File::open(&shard_path).unwrap();
        let mmap = super::map_readonly(&file).unwrap();
        let sub = prefault_mmap_range(&mmap, 5000..70_000, None);
        assert_eq!(sub.bytes_prefaulted, 65_000);
        assert_eq!(sub.chunks_completed, 1);
        assert!(!sub.cancelled);

        let clamped = prefault_mmap_range_with_config(
            &mmap,
            10_000..payload_len + 9999,
            None,
            &cfg,
            Some("test"),
        );
        assert_eq!(clamped.bytes_prefaulted, payload_len - 10_000);

        let empty_range = prefault_mmap_range(&mmap, 500..500, None);
        assert_eq!(empty_range.bytes_prefaulted, 0);
        assert_eq!(empty_range.chunks_completed, 0);

        // Pre-cancelled flag stops immediately before touching any chunk.
        let cancel = AtomicBool::new(true);
        let cancelled_stats = prefault_mmap_range(&mmap, 0..mmap.len(), Some(&cancel));
        assert!(cancelled_stats.cancelled);
        assert_eq!(cancelled_stats.bytes_prefaulted, 0);
        assert_eq!(cancelled_stats.chunks_completed, 0);

        let cancelled_shard = prefault_shard(&shard_path, Some(&cancel), &cfg).unwrap();
        assert!(cancelled_shard.cancelled);
        assert_eq!(cancelled_shard.bytes_prefaulted, 0);
    }

    #[test]
    fn prefault_logs_slow_disk_warning_when_threshold_exceeded() {
        use super::{PrefaultConfig, prefault_shard};
        use std::time::Duration;

        let tmp = tempfile::tempdir().unwrap();
        let shard_path = tmp.path().join("slow.safetensors");
        fs::write(&shard_path, vec![0xA5u8; 64 * 1024]).unwrap();

        let cfg = PrefaultConfig {
            chunk_bytes: 32 * 1024,
            page_stride: 4096,
            // Zero threshold guarantees every completed chunk triggers a warning.
            slow_chunk_threshold: Duration::ZERO,
            min_throughput_mb_s: 0.0,
            min_bytes_for_throughput_check: usize::MAX,
        };
        let stats = prefault_shard(&shard_path, None, &cfg).unwrap();
        assert_eq!(stats.chunks_completed, 2);
        assert_eq!(stats.slow_disk_warnings, 2);
        assert!(!stats.cancelled);
    }

    #[test]
    fn load_shards_into_map_cancellable_aborts_when_cancelled() {
        use super::load_shards_into_map_cancellable;
        use std::sync::atomic::AtomicBool;

        let tmp = tempfile::tempdir().unwrap();
        let shard = tmp.path().join("model.safetensors");
        fs::write(&shard, b"placeholder").unwrap();

        let cancel = AtomicBool::new(true);
        let err = load_shards_into_map_cancellable(&[shard], tmp.path(), Some(&cancel))
            .expect_err("cancelled load must return Err");
        assert!(
            err.to_string().contains("cancelled"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn discover_safetensors_shards_returns_sorted_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{
                "z_tensor": "model-00002-of-00002.safetensors",
                "a_tensor": "model-00001-of-00002.safetensors"
            }}"#,
        )
        .unwrap();

        let shards = discover_safetensors_shards(dir).unwrap();
        let names: Vec<String> = shards
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "model-00001-of-00002.safetensors".to_string(),
                "model-00002-of-00002.safetensors".to_string(),
            ]
        );
    }

    #[test]
    fn load_shards_into_map_materializes_raw_load_arrays() {
        use super::load_shards_into_map;
        use crate::InlineArray;

        let tmp = tempfile::tempdir().unwrap();
        let shard = tmp.path().join("model.safetensors");
        let t = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        InlineArray::save_safetensors(shard.to_str().unwrap(), &[("model.norm.weight", &t)])
            .unwrap();

        let loaded = load_shards_into_map(&[shard], tmp.path()).unwrap();
        assert_eq!(loaded.len(), 1);
        let arr = &loaded["model.norm.weight"];
        assert!(
            arr.external_buffer_view().is_some(),
            "expected raw Load array to be materialized immediately"
        );
        assert_eq!(arr.as_slice::<f32>(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn load_shards_filtered_skips_unused_shards_and_materializes_loads() {
        use super::load_shards_filtered_into_map;
        use crate::InlineArray;

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let shard1 = dir.join("model-00001-of-00002.safetensors");
        let shard2 = dir.join("model-00002-of-00002.safetensors");
        let t = InlineArray::from_f32_slice(&[5.0, 6.0, 7.0], &[3]);
        InlineArray::save_safetensors(shard1.to_str().unwrap(), &[("llm.model.norm.weight", &t)])
            .unwrap();
        // Unused shard contains invalid bytes; test fails if opened or parsed.
        fs::write(&shard2, b"not safetensors").unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{
                "llm.model.norm.weight": "model-00001-of-00002.safetensors",
                "vpm.embeddings.weight": "model-00002-of-00002.safetensors"
            }}"#,
        )
        .unwrap();

        let mut saw_vpm = false;
        let loaded = load_shards_filtered_into_map(dir, |key| {
            if key.starts_with("vpm.") {
                saw_vpm = true;
                return false;
            }
            true
        })
        .unwrap();
        assert!(saw_vpm, "keep predicate must visit every key in weight_map");
        assert_eq!(loaded.len(), 1);
        let arr = &loaded["llm.model.norm.weight"];
        assert!(
            arr.external_buffer_view().is_some(),
            "expected filtered Load array to be materialized immediately"
        );
        assert_eq!(arr.as_slice::<f32>(), &[5.0, 6.0, 7.0]);
    }
}
