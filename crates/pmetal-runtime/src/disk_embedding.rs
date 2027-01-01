//! SSD/NVMe disk-backed embedding and n-gram table lookups.
//!
//! Serves large token-indexed embedding tables (such as Gemma 4 E2B/E4B's
//! `embed_tokens_per_layer` up to 5.64 GB in BF16 and Qwen4-Exp's 51B
//! n-gram PLE tables) directly from safetensors shards on SSD/NVMe via
//! positional reads (`pread`), without pinning the full table in unified memory
//! or GPU memory.
//!
//! Supported storage encodings:
//! - Dense `BF16`, `F16`, `F32`
//! - Scalar-scaled `F8_E4M3` (`{table}.weight_scale`)
//! - MLX-quantized packed `U32` weights with `.scales` and optional `.biases`
//!   at any MLX bit-width (`2`, `3`, `4`, `5`, `6`, `8`) and mode
//!   (`Affine`, `Mxfp4`, `Nvfp4`, `Mxfp8`).

use std::collections::HashMap;
use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use safetensors::tensor::{Metadata, TensorInfo};

use crate::compat::Dtype;
use crate::native_weight::{MlxQuantization, QuantParams};
use crate::{InlineArray, QuantizedMode, RuntimeError, RuntimeResult};

/// Default table-size threshold (2 GiB) above which [`PleOffloadMode::Auto`]
/// serves large per-layer embedding tables from NVMe/SSD instead of pinning
/// them in unified memory.
pub const DEFAULT_PLE_OFFLOAD_LIMIT_BYTES: u64 = 2 << 30;

/// Minimum number of unique rows in a lookup batch before reads fan out across
/// scoped worker threads.
const PARALLEL_GATHER_MIN_ROWS: usize = 64;
const PARALLEL_GATHER_THREADS: usize = 4;

/// Policy controlling whether large PLE / n-gram embedding tables are loaded
/// resident in memory or streamed on demand from SSD/NVMe.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PleOffloadMode {
    /// Stream from SSD when the table exceeds the architecture's residency
    /// limit (`DEFAULT_PLE_OFFLOAD_LIMIT_BYTES` for Gemma 4, 4 GiB for Qwen4-Exp).
    #[default]
    Auto,
    /// Always stream PLE / n-gram embedding rows from SSD on demand.
    On,
    /// Always load PLE / n-gram embedding tables into memory.
    Off,
    /// Disable PLE / n-gram table loading and evaluation (for table-free distilled checkpoints
    /// or saving RAM/SSD I/O at the cost of pure factual recall).
    Disable,
}

impl PleOffloadMode {
    /// Parse a CLI / config string (`"auto"`, `"on"`, `"off"`, `"disable"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "disable" | "none" => Ok(Self::Disable),
            other => Err(format!(
                "invalid PLE offload mode {other:?}; expected one of: auto, on, off, disable"
            )),
        }
    }

    /// Canonical lowercase representation matching CLI / JobSpec options.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
            Self::Disable => "disable",
        }
    }
}

/// How a disk-served embedding table's rows are encoded on disk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowEncoding {
    /// Uncompressed 16-bit bfloat.
    Bf16,
    /// Uncompressed 16-bit IEEE float.
    F16,
    /// Uncompressed 32-bit float.
    F32,
    /// E4M3 bytes multiplied by a per-tensor scalar scale.
    Fp8E4m3 { scale: f32 },
    /// MLX-quantized packed U32 words with per-group scales (and optional biases).
    MlxQuantized {
        bits: i32,
        group_size: i32,
        mode: QuantizedMode,
    },
    /// Raw rows decoded by an external callback (e.g. GGUF block-quantized rows).
    External { row_bytes: usize },
}

impl RowEncoding {
    fn bytes_per_value(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::Fp8E4m3 { .. } => 1,
            Self::MlxQuantized { .. } | Self::External { .. } => 0,
        }
    }
}

/// Callback decoding `row_count` tightly packed rows into a `[row_count, dim]` array.
pub type ExternalRowDecoder = Arc<dyn Fn(&[u8], usize) -> RuntimeResult<InlineArray> + Send + Sync>;

/// Companion tensor location for an MLX-quantized shard (`scales` or `biases`).
#[derive(Debug, Clone)]
pub struct AuxRowSource {
    pub file: Arc<File>,
    pub start: u64,
    pub cols: usize,
    pub dtype: String,
}

/// One file region holding consecutive rows of an embedding table.
#[derive(Debug, Clone)]
pub struct DiskRowRange {
    pub file: Arc<File>,
    /// Absolute byte offset of the range's first row.
    pub start: u64,
    /// Number of rows stored in this range.
    pub rows: u64,
    /// Optional companion scales source for MLX-quantized rows.
    pub scales: Option<AuxRowSource>,
    /// Optional companion biases source for affine MLX-quantized rows.
    pub biases: Option<AuxRowSource>,
}

/// Cumulative I/O statistics for a [`DiskEmbeddingTable`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DiskEmbeddingStats {
    /// Total rows requested across gather calls (including deduplicated hits).
    pub rows: u64,
    /// Total raw bytes read from disk.
    pub bytes: u64,
    /// Total microseconds spent reading and decoding from disk.
    pub read_us: u64,
}

#[derive(Debug, Default)]
struct StatsCounters {
    rows: AtomicU64,
    bytes: AtomicU64,
    read_us: AtomicU64,
}

/// An embedding table streamed row by row from safetensors shards on SSD/NVMe.
///
/// Supports arbitrary sharding across one or more contiguous row ranges, row
/// deduplication across prompt tokens during prefill, parallel positional reads
/// for large batches, and dense, MLX-quantized, or externally decoded row encodings.
/// Handle for an in-flight asynchronous index evaluation started by
/// [`DiskEmbeddingTable::gather_array_async`].
#[derive(Debug)]
pub struct PendingDiskGather {
    flat_ids: Option<InlineArray>,
    out_shape: Vec<i32>,
}

pub struct DiskEmbeddingTable {
    pub ranges: Vec<DiskRowRange>,
    pub dim: usize,
    pub encoding: RowEncoding,
    pub out_dtype: Dtype,
    external_decoder: Option<ExternalRowDecoder>,
    ple_cache: Option<Arc<crate::ple_cache::PleRowCache>>,
    row_starts: Vec<u64>,
    total_rows: u64,
    stats: StatsCounters,
}

impl std::fmt::Debug for DiskEmbeddingTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskEmbeddingTable")
            .field("ranges", &self.ranges)
            .field("dim", &self.dim)
            .field("encoding", &self.encoding)
            .field("out_dtype", &self.out_dtype)
            .field("has_external_decoder", &self.external_decoder.is_some())
            .field("total_rows", &self.total_rows)
            .finish()
    }
}

/// Process-wide default MiB budget for [`crate::ple_cache::PleRowCache`]
/// attached to newly constructed [`DiskEmbeddingTable`] instances.
static DEFAULT_PLE_CACHE_MB: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Set the default MiB budget for bounded direct-mapped PLE/Engram row caches
/// (`0` disables caching unless `PMETAL_PLE_CACHE_MB` is set).
pub fn set_default_ple_cache_mb(mb: usize) {
    DEFAULT_PLE_CACHE_MB.store(mb, std::sync::atomic::Ordering::Relaxed);
}

/// Active default PLE row cache budget in MiB (`0` = disabled).
pub fn default_ple_cache_mb() -> usize {
    let explicit = DEFAULT_PLE_CACHE_MB.load(std::sync::atomic::Ordering::Relaxed);
    if explicit > 0 {
        return explicit;
    }
    std::env::var("PMETAL_PLE_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0)
}

impl DiskEmbeddingTable {
    /// Construct a new [`DiskEmbeddingTable`] over ordered row ranges.
    pub fn new(
        ranges: Vec<DiskRowRange>,
        dim: usize,
        encoding: RowEncoding,
        out_dtype: Dtype,
    ) -> Self {
        let mut row_starts = Vec::with_capacity(ranges.len());
        let mut total = 0u64;
        for range in &ranges {
            row_starts.push(total);
            total = total.saturating_add(range.rows);
        }
        let row_bytes = match encoding {
            RowEncoding::External { row_bytes } => row_bytes,
            other => dim.saturating_mul(other.bytes_per_value()),
        };
        let mb = default_ple_cache_mb();
        let ple_cache = (mb > 0 && row_bytes > 0).then(|| {
            Arc::new(crate::ple_cache::PleRowCache::new(
                crate::ple_cache::PleRowCacheConfig::from_mb(mb, row_bytes)
                    .with_max_rows(total as usize),
            ))
        });
        Self {
            ranges,
            dim,
            encoding,
            out_dtype,
            external_decoder: None,
            ple_cache,
            row_starts,
            total_rows: total,
            stats: StatsCounters::default(),
        }
    }

    /// Attach a bounded direct-mapped [`crate::ple_cache::PleRowCache`] for
    /// raw row caching on dense/external tables.
    pub fn with_ple_cache(mut self, cache: Arc<crate::ple_cache::PleRowCache>) -> Self {
        self.ple_cache = Some(cache);
        self
    }

    /// Replace or clear the attached [`crate::ple_cache::PleRowCache`].
    pub fn set_ple_cache(&mut self, cache: Option<Arc<crate::ple_cache::PleRowCache>>) {
        self.ple_cache = cache;
    }

    /// Return the attached PLE row cache, if any.
    pub fn ple_cache(&self) -> Option<&Arc<crate::ple_cache::PleRowCache>> {
        self.ple_cache.as_ref()
    }

    /// Construct a [`DiskEmbeddingTable`] whose rows are decoded from raw
    /// fixed-width byte records (`row_bytes` per row) by `decoder`.
    pub fn with_external_decoder(
        ranges: Vec<DiskRowRange>,
        dim: usize,
        row_bytes: usize,
        out_dtype: Dtype,
        decoder: ExternalRowDecoder,
    ) -> Self {
        let mut table = Self::new(ranges, dim, RowEncoding::External { row_bytes }, out_dtype);
        table.external_decoder = Some(decoder);
        table
    }

    /// Total number of rows addressable across all ranges.
    pub fn rows(&self) -> u64 {
        self.total_rows
    }

    /// Cumulative I/O statistics since construction or the last [`Self::reset_stats`].
    pub fn stats(&self) -> DiskEmbeddingStats {
        DiskEmbeddingStats {
            rows: self.stats.rows.load(Ordering::Relaxed),
            bytes: self.stats.bytes.load(Ordering::Relaxed),
            read_us: self.stats.read_us.load(Ordering::Relaxed),
        }
    }

    /// Zero all cumulative I/O statistics.
    pub fn reset_stats(&self) {
        self.stats.rows.store(0, Ordering::Relaxed);
        self.stats.bytes.store(0, Ordering::Relaxed);
        self.stats.read_us.store(0, Ordering::Relaxed);
    }

    /// Estimate the total on-disk byte footprint of the first matching
    /// `{candidate}.weight` (+ optional `.scales` and `.biases`) in `model_dir`
    /// by reading only the safetensors headers.
    pub fn estimate_safetensors_single_bytes(
        model_dir: &Path,
        key_candidates: &[String],
    ) -> RuntimeResult<Option<u64>> {
        let Some(files) = SafetensorsIndexView::open(model_dir)? else {
            return Ok(None);
        };
        let mut files = files;
        for base in key_candidates {
            let weight_key = format!("{base}.weight");
            if !files.contains_key(&weight_key) {
                continue;
            }
            let (_, _, w_hdr) = files.locate(&weight_key)?;
            let mut total = w_hdr.data_offsets.1.saturating_sub(w_hdr.data_offsets.0);
            for suffix in ["scales", "biases"] {
                let aux_key = format!("{base}.{suffix}");
                if files.contains_key(&aux_key) {
                    let (_, _, a_hdr) = files.locate(&aux_key)?;
                    total = total
                        .saturating_add(a_hdr.data_offsets.1.saturating_sub(a_hdr.data_offsets.0));
                }
            }
            return Ok(Some(total as u64));
        }
        Ok(None)
    }

    /// Open a single-tensor embedding table (e.g. Gemma 4's
    /// `embed_tokens_per_layer`) from `model_dir` by reading only headers.
    ///
    /// Returns `Ok(None)` if none of `key_candidates` is present.
    pub fn open_safetensors_single(
        model_dir: &Path,
        key_candidates: &[String],
        out_dtype: Dtype,
        normalize_quant_key: impl Fn(&str) -> Option<String>,
    ) -> RuntimeResult<Option<Self>> {
        let Some(mut files) = SafetensorsIndexView::open(model_dir)? else {
            return Ok(None);
        };
        let Some(base) = key_candidates
            .iter()
            .find(|cand| files.contains_key(&format!("{cand}.weight")))
            .cloned()
        else {
            return Ok(None);
        };

        let weight_key = format!("{base}.weight");
        let scales_key = format!("{base}.scales");
        let biases_key = format!("{base}.biases");
        let fp8_scale_key = format!("{base}.weight_scale");

        let (w_path, w_start, w_hdr) = files.locate(&weight_key)?;
        if w_hdr.shape.len() != 2 {
            return Err(RuntimeError::Weights(format!(
                "{weight_key}: expected 2D embedding table, got shape {:?}",
                w_hdr.shape
            )));
        }
        let rows = w_hdr.shape[0] as u64;
        if rows == 0 || w_hdr.shape[1] == 0 || w_hdr.shape[1] > i32::MAX as usize {
            return Err(RuntimeError::Weights(format!(
                "{weight_key}: invalid embedding shape {:?}",
                w_hdr.shape
            )));
        }
        let mut opened: HashMap<std::path::PathBuf, Arc<File>> = HashMap::new();
        let mut open_file = |path: &Path| -> RuntimeResult<Arc<File>> {
            if let Some(f) = opened.get(path) {
                return Ok(f.clone());
            }
            let f = Arc::new(File::open(path).map_err(|e| {
                RuntimeError::Weights(format!("failed to open {}: {e}", path.display()))
            })?);
            opened.insert(path.to_path_buf(), f.clone());
            Ok(f)
        };

        if files.contains_key(&scales_key) {
            let has_biases = files.contains_key(&biases_key);
            let qcfg =
                load_mlx_quantization_loose(model_dir, &normalize_quant_key)?.ok_or_else(|| {
                    RuntimeError::Weights(format!(
                        "{scales_key} is present, but config.json has no quantization block"
                    ))
                })?;
            let params = resolve_quant_params(&qcfg, &base, &normalize_quant_key)
                .ok_or_else(|| {
                    RuntimeError::Weights(format!(
                        "{weight_key} has scales, but config.json marks it as not quantized"
                    ))
                })?
                .for_tensors(&weight_key, has_biases)?;
            if w_hdr.dtype != safetensors::Dtype::U32 {
                return Err(RuntimeError::Weights(format!(
                    "{weight_key}: expected U32 packed MLX weights, got {}",
                    w_hdr.dtype
                )));
            }
            let packed_cols = w_hdr.shape[1] as u64;
            let bit_width = u64::try_from(params.bits).unwrap_or(0);
            if bit_width == 0 || (packed_cols * 32) % bit_width != 0 {
                return Err(RuntimeError::Weights(format!(
                    "{weight_key}: invalid packed width {packed_cols} for {}-bit quantization",
                    params.bits
                )));
            }
            let dim = ((packed_cols * 32) / bit_width) as usize;
            let (s_path, s_start, s_hdr) = files.locate(&scales_key)?;
            let group = params.group_size as usize;
            if dim > i32::MAX as usize
                || group == 0
                || !dim.is_multiple_of(group)
                || s_hdr.shape != [rows as usize, dim / group]
            {
                return Err(RuntimeError::Weights(format!(
                    "{scales_key}: invalid scales shape for {rows} rows, width {dim} and group size {group}: {:?}",
                    s_hdr.shape
                )));
            }
            let _ = dtype_byte_width(&s_hdr.dtype.to_string())?;
            let scales_src = Some(AuxRowSource {
                file: open_file(&s_path)?,
                start: s_start,
                cols: s_hdr.shape[1],
                dtype: s_hdr.dtype.to_string(),
            });
            let biases_src = if has_biases {
                let (b_path, b_start, b_hdr) = files.locate(&biases_key)?;
                if b_hdr.shape != s_hdr.shape {
                    return Err(RuntimeError::Weights(format!(
                        "{biases_key}: expected shape {:?}, got {:?}",
                        s_hdr.shape, b_hdr.shape
                    )));
                }
                let _ = dtype_byte_width(&b_hdr.dtype.to_string())?;
                Some(AuxRowSource {
                    file: open_file(&b_path)?,
                    start: b_start,
                    cols: b_hdr.shape[1],
                    dtype: b_hdr.dtype.to_string(),
                })
            } else {
                None
            };
            let range = DiskRowRange {
                file: open_file(&w_path)?,
                start: w_start,
                rows,
                scales: scales_src,
                biases: biases_src,
            };
            return Ok(Some(Self::new(
                vec![range],
                dim,
                RowEncoding::MlxQuantized {
                    bits: params.bits,
                    group_size: params.group_size,
                    mode: params.mode,
                },
                out_dtype,
            )));
        }

        let dim = w_hdr.shape[1];
        let encoding = match w_hdr.dtype.to_string().as_str() {
            "BF16" => RowEncoding::Bf16,
            "F16" => RowEncoding::F16,
            "F32" => RowEncoding::F32,
            "F8_E4M3" => {
                let scale = if files.contains_key(&fp8_scale_key) {
                    files.read_scalar_f32(&fp8_scale_key)?
                } else {
                    return Err(RuntimeError::Weights(format!(
                        "{weight_key}: F8_E4M3 table is missing {fp8_scale_key}"
                    )));
                };
                RowEncoding::Fp8E4m3 { scale }
            }
            other => {
                return Err(RuntimeError::Weights(format!(
                    "{weight_key}: unsupported disk embedding dtype {other}"
                )));
            }
        };
        let range = DiskRowRange {
            file: open_file(&w_path)?,
            start: w_start,
            rows,
            scales: None,
            biases: None,
        };
        Ok(Some(Self::new(vec![range], dim, encoding, out_dtype)))
    }

    /// Gather rows `ids` from disk, returning `[ids.len(), dim]` in
    /// `self.out_dtype`.
    ///
    /// Deduplicates repeated row IDs within `ids` (common during prefill for
    /// repeated tokens) and fans out large batches across scoped worker threads.
    pub fn gather(&self, ids: &[i32]) -> RuntimeResult<InlineArray> {
        if ids.is_empty() {
            return Ok(InlineArray::zeros(
                &[0, self.dim as i32],
                self.out_dtype.as_i32(),
            ));
        }

        let start_time = Instant::now();
        // Validate every index eagerly and deduplicate repeated rows when
        // gathering more than 1 token/row so prefill does not re-read hot rows.
        let mut unique_ids: Vec<u64> = Vec::with_capacity(ids.len());
        let mut remap: Option<Vec<i32>> = None;
        if ids.len() > 1 {
            let mut seen: HashMap<u64, i32> = HashMap::with_capacity(ids.len());
            let mut map_vec: Vec<i32> = Vec::with_capacity(ids.len());
            for &raw_id in ids {
                let uid = self.validate_id(raw_id)?;
                let slot = *seen.entry(uid).or_insert_with(|| {
                    let next = unique_ids.len() as i32;
                    unique_ids.push(uid);
                    next
                });
                map_vec.push(slot);
            }
            if unique_ids.len() < ids.len() {
                remap = Some(map_vec);
            }
        } else {
            unique_ids.push(self.validate_id(ids[0])?);
        }

        let (rows, bytes_read) = self.gather_unique(&unique_ids)?;
        let result = if let Some(remap) = remap {
            let remap_arr = InlineArray::from_i32_slice(&remap);
            rows.take_axis(&remap_arr, 0)
        } else {
            rows
        };

        let elapsed_us = start_time.elapsed().as_micros() as u64;
        self.stats
            .rows
            .fetch_add(ids.len() as u64, Ordering::Relaxed);
        self.stats.bytes.fetch_add(bytes_read, Ordering::Relaxed);
        self.stats.read_us.fetch_add(elapsed_us, Ordering::Relaxed);

        Ok(result)
    }

    /// Gather rows indexed by an `InlineArray` of integer token IDs, preserving
    /// any leading shape dimensions: `[..shape] -> [..shape, dim]`.
    pub fn gather_array(&self, ids: &InlineArray) -> RuntimeResult<InlineArray> {
        let (pending, out_shape) = self.submit_gather_array(ids)?;
        let Some(flat) = pending else {
            return Ok(InlineArray::zeros(&out_shape, self.out_dtype.as_i32()));
        };
        let host_ids = flat.as_slice::<i32>();
        let rows = self.gather(host_ids)?;
        Ok(rows.reshape(&out_shape))
    }

    /// Pipelined counterpart to [`Self::gather_array`]: submits the index
    /// computation asynchronously (`async_eval_ref`) so callers can overlap
    /// unrelated host/GPU work before calling [`Self::finish_gather_array`].
    pub fn gather_array_async(&self, ids: &InlineArray) -> RuntimeResult<PendingDiskGather> {
        let (pending, out_shape) = self.submit_gather_array(ids)?;
        Ok(PendingDiskGather {
            flat_ids: pending,
            out_shape,
        })
    }

    /// Complete a gather previously queued by [`Self::gather_array_async`].
    pub fn finish_gather_array(&self, pending: PendingDiskGather) -> RuntimeResult<InlineArray> {
        let Some(flat) = pending.flat_ids else {
            return Ok(InlineArray::zeros(
                &pending.out_shape,
                self.out_dtype.as_i32(),
            ));
        };
        let host_ids = flat.as_slice::<i32>();
        let rows = self.gather(host_ids)?;
        Ok(rows.reshape(&pending.out_shape))
    }

    fn submit_gather_array(
        &self,
        ids: &InlineArray,
    ) -> RuntimeResult<(Option<InlineArray>, Vec<i32>)> {
        let mut out_shape: Vec<i32> = ids.shape().to_vec();
        out_shape.push(self.dim as i32);

        let ids_i32 = if ids.dtype_raw() == Dtype::Int32.as_i32() {
            ids.clone()
        } else {
            ids.as_dtype(Dtype::Int32.as_i32())
        };
        let n: usize = ids_i32.size();
        if n == 0 {
            return Ok((None, out_shape));
        }
        let flat = ids_i32.reshape(&[n as i32]);
        flat.try_async_eval_ref()?;
        Ok((Some(flat), out_shape))
    }

    fn validate_id(&self, raw_id: i32) -> RuntimeResult<u64> {
        if raw_id < 0 {
            return Err(RuntimeError::Weights(format!(
                "disk embedding index {raw_id} cannot be negative"
            )));
        }
        let id = raw_id as u64;
        if id >= self.total_rows {
            return Err(RuntimeError::Weights(format!(
                "disk embedding row {id} is past the table's {} rows",
                self.total_rows
            )));
        }
        Ok(id)
    }

    fn locate_row(&self, id: u64) -> RuntimeResult<(usize, u64)> {
        let range_idx = self.row_starts.partition_point(|&s| s <= id) - 1;
        let local = id - self.row_starts[range_idx];
        let range = &self.ranges[range_idx];
        if local >= range.rows {
            return Err(RuntimeError::Weights(format!(
                "disk embedding row {id} is past range {range_idx} ({} rows)",
                range.rows
            )));
        }
        Ok((range_idx, local))
    }

    fn read_slots<F>(
        &self,
        unique_ids: &[u64],
        dst: &mut [u8],
        width: usize,
        source_for: F,
    ) -> RuntimeResult<()>
    where
        F: Fn(&DiskRowRange) -> RuntimeResult<(&File, u64)> + Sync,
    {
        if width == 0 || unique_ids.is_empty() {
            return Ok(());
        }

        let read_chunk = |chunk_ids: &[u64], chunk_dst: &mut [u8]| -> RuntimeResult<()> {
            for (slot, &id) in chunk_ids.iter().enumerate() {
                let (range_idx, local) = self.locate_row(id)?;
                let range = &self.ranges[range_idx];
                let (file, base) = source_for(range)?;
                let offset = local
                    .checked_mul(width as u64)
                    .and_then(|delta| base.checked_add(delta))
                    .ok_or_else(|| {
                        RuntimeError::Weights(format!("disk embedding row {id} offset overflow"))
                    })?;
                let dst_slice = &mut chunk_dst[slot * width..(slot + 1) * width];
                read_exact_at_compat(file, dst_slice, offset).map_err(|e| {
                    RuntimeError::Weights(format!("disk embedding pread row {id}: {e}"))
                })?;
            }
            Ok(())
        };

        #[cfg(unix)]
        if unique_ids.len() >= PARALLEL_GATHER_MIN_ROWS {
            let chunk_rows = unique_ids.len().div_ceil(PARALLEL_GATHER_THREADS);
            let chunk_bytes = chunk_rows * width;
            return std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (ids_chunk, dst_chunk) in unique_ids
                    .chunks(chunk_rows)
                    .zip(dst.chunks_mut(chunk_bytes))
                {
                    let read = &read_chunk;
                    handles.push(scope.spawn(move || read(ids_chunk, dst_chunk)));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        RuntimeError::Weights("disk embedding reader thread panicked".to_string())
                    })??;
                }
                Ok(())
            });
        }

        read_chunk(unique_ids, dst)
    }

    fn gather_unique(&self, unique_ids: &[u64]) -> RuntimeResult<(InlineArray, u64)> {
        if self.ranges.is_empty() {
            return Err(RuntimeError::Weights(
                "disk embedding table has no ranges".to_string(),
            ));
        }
        if let RowEncoding::MlxQuantized {
            bits,
            group_size,
            mode,
        } = self.encoding
        {
            let bit_prod = self
                .dim
                .checked_mul(bits as usize)
                .ok_or_else(|| RuntimeError::Weights("disk embedding dim overflow".to_string()))?;
            if bit_prod % 32 != 0 {
                return Err(RuntimeError::Weights(format!(
                    "disk embedding dim {} is not packed to whole U32 words for {bits}-bit quantization",
                    self.dim
                )));
            }
            let weight_cols = bit_prod / 32;
            let weight_width = weight_cols * 4;
            let first_scales = self.ranges[0].scales.as_ref().ok_or_else(|| {
                RuntimeError::Weights("MLX-quantized disk embedding shard is missing scales".into())
            })?;
            let scale_cols = first_scales.cols;
            let scale_dtype = first_scales.dtype.clone();
            let scale_elem_bytes = dtype_byte_width(&scale_dtype)?;
            let scale_width = scale_cols * scale_elem_bytes;

            let bias_meta = self.ranges[0]
                .biases
                .as_ref()
                .map(|b| -> RuntimeResult<(usize, String, usize)> {
                    let elem = dtype_byte_width(&b.dtype)?;
                    Ok((b.cols, b.dtype.clone(), b.cols * elem))
                })
                .transpose()?;

            let mut w_bytes = vec![0u8; unique_ids.len() * weight_width];
            let mut s_bytes = vec![0u8; unique_ids.len() * scale_width];
            let mut b_bytes = bias_meta
                .as_ref()
                .map(|(_, _, bw)| vec![0u8; unique_ids.len() * *bw]);

            self.read_slots(unique_ids, &mut w_bytes, weight_width, |r| {
                Ok((r.file.as_ref(), r.start))
            })?;
            self.read_slots(unique_ids, &mut s_bytes, scale_width, |r| {
                let s = r.scales.as_ref().ok_or_else(|| {
                    RuntimeError::Weights(
                        "MLX-quantized disk embedding shard is missing scales".into(),
                    )
                })?;
                Ok((s.file.as_ref(), s.start))
            })?;
            if let (Some(b_dst), Some((_, _, bw))) = (b_bytes.as_mut(), bias_meta.as_ref()) {
                self.read_slots(unique_ids, b_dst, *bw, |r| {
                    let b = r.biases.as_ref().ok_or_else(|| {
                        RuntimeError::Weights(
                            "MLX-quantized disk embedding shard is missing biases".into(),
                        )
                    })?;
                    Ok((b.file.as_ref(), b.start))
                })?;
            }

            let n = unique_ids.len() as i32;
            let words: Vec<u32> = w_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let w_arr = InlineArray::from_u32_slice(&words, &[n, weight_cols as i32]);
            let s_arr = decode_aux_array(&s_bytes, n, scale_cols as i32, &scale_dtype)?;
            let b_arr = match (b_bytes.as_ref(), bias_meta.as_ref()) {
                (Some(bytes), Some((cols, dt, _))) => {
                    Some(decode_aux_array(bytes, n, *cols as i32, dt)?)
                }
                _ => None,
            };
            let rows = w_arr.dequantize_mode(&s_arr, b_arr.as_ref(), group_size, bits, mode);
            let out = if rows.dtype_raw() == self.out_dtype.as_i32() {
                rows
            } else {
                rows.as_dtype(self.out_dtype.as_i32())
            };
            let total_bytes =
                (w_bytes.len() + s_bytes.len() + b_bytes.as_ref().map_or(0, Vec::len)) as u64;
            return Ok((out, total_bytes));
        }

        if let RowEncoding::External { row_bytes } = self.encoding {
            let decoder = self.external_decoder.as_ref().ok_or_else(|| {
                RuntimeError::Weights(
                    "external disk embedding encoding has no decoder callback".to_string(),
                )
            })?;
            let mut bytes = vec![0u8; unique_ids.len() * row_bytes];
            let bytes_read = if let Some(cache) = self
                .ple_cache
                .as_ref()
                .filter(|c| c.is_enabled() && c.row_bytes() == row_bytes)
            {
                cache.get_or_load_batch(unique_ids, &mut bytes, |misses, out| {
                    self.read_slots(misses, out, row_bytes, |r| Ok((r.file.as_ref(), r.start)))
                })?
            } else {
                self.read_slots(unique_ids, &mut bytes, row_bytes, |r| {
                    Ok((r.file.as_ref(), r.start))
                })?;
                bytes.len() as u64
            };
            let rows = decoder(&bytes, unique_ids.len())?;
            let out = if rows.dtype_raw() == self.out_dtype.as_i32() {
                rows
            } else {
                rows.as_dtype(self.out_dtype.as_i32())
            };
            return Ok((out, bytes_read));
        }

        let width = self.dim * self.encoding.bytes_per_value();
        let mut bytes = vec![0u8; unique_ids.len() * width];
        let bytes_read = if let Some(cache) = self
            .ple_cache
            .as_ref()
            .filter(|c| c.is_enabled() && c.row_bytes() == width)
        {
            cache.get_or_load_batch(unique_ids, &mut bytes, |misses, out| {
                self.read_slots(misses, out, width, |r| Ok((r.file.as_ref(), r.start)))
            })?
        } else {
            self.read_slots(unique_ids, &mut bytes, width, |r| {
                Ok((r.file.as_ref(), r.start))
            })?;
            bytes.len() as u64
        };
        let shape = [unique_ids.len() as i32, self.dim as i32];
        let rows = match self.encoding {
            RowEncoding::Bf16 | RowEncoding::F16 => {
                let bits: Vec<u16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                let dtype = if self.encoding == RowEncoding::Bf16 {
                    Dtype::Bfloat16
                } else {
                    Dtype::Float16
                };
                InlineArray::from_u16_bits_slice(&bits, &shape, dtype.as_i32())
            }
            RowEncoding::F32 => {
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                InlineArray::from_f32_slice(&values, &shape)
            }
            RowEncoding::Fp8E4m3 { scale } => InlineArray::from_u8_slice(&bytes, &shape)
                .from_fp8(Dtype::Float32.as_i32())
                .multiply(&InlineArray::from_f32(scale)),
            RowEncoding::MlxQuantized { .. } | RowEncoding::External { .. } => {
                unreachable!("handled above")
            }
        };
        let out = if rows.dtype_raw() == self.out_dtype.as_i32() {
            rows
        } else {
            rows.as_dtype(self.out_dtype.as_i32())
        };
        Ok((out, bytes_read))
    }
}

/// Byte width of one element for a safetensors dtype tag used in aux tensors.
pub fn dtype_byte_width(dtype: &str) -> RuntimeResult<usize> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" | "U32" => Ok(4),
        "U8" | "F8_E4M3" => Ok(1),
        other => Err(RuntimeError::Weights(format!(
            "unsupported disk embedding tensor dtype {other}"
        ))),
    }
}

/// Decode raw little-endian bytes for an aux tensor (`scales` or `biases`).
pub fn decode_aux_array(
    bytes: &[u8],
    rows: i32,
    cols: i32,
    dtype: &str,
) -> RuntimeResult<InlineArray> {
    let shape = [rows, cols];
    match dtype {
        "BF16" | "F16" => {
            let bits: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            let dt = if dtype == "BF16" {
                Dtype::Bfloat16
            } else {
                Dtype::Float16
            };
            Ok(InlineArray::from_u16_bits_slice(&bits, &shape, dt.as_i32()))
        }
        "F32" => {
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            Ok(InlineArray::from_f32_slice(&values, &shape))
        }
        "U8" => Ok(InlineArray::from_u8_slice(bytes, &shape)),
        other => Err(RuntimeError::Weights(format!(
            "unsupported disk embedding aux dtype {other}"
        ))),
    }
}

fn read_exact_at_compat(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

pub(crate) fn is_safe_relative_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains(['\\', '\0'])
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn quantization_block(config: &serde_json::Value) -> Option<&serde_json::Value> {
    ["quantization", "quantization_config"]
        .iter()
        .find_map(|key| {
            config
                .get(key)
                .or_else(|| config.get("text_config").and_then(|tc| tc.get(key)))
        })
}

fn load_mlx_quantization_loose(
    model_dir: &Path,
    normalize: &impl Fn(&str) -> Option<String>,
) -> RuntimeResult<Option<MlxQuantization>> {
    let config_path = model_dir.join("config.json");
    if !config_path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&config_path).map_err(|e| {
        RuntimeError::Weights(format!("failed to read {}: {e}", config_path.display()))
    })?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        RuntimeError::Weights(format!("failed to parse {}: {e}", config_path.display()))
    })?;
    let Some(block) = quantization_block(&json) else {
        return Ok(None);
    };
    MlxQuantization::from_json(block, normalize)
        .map(Some)
        .ok_or_else(|| {
            RuntimeError::Weights(format!(
                "unsupported quantization block in {}: {block}",
                config_path.display()
            ))
        })
}

fn resolve_quant_params(
    qcfg: &MlxQuantization,
    module_base: &str,
    normalize_quant_key: &impl Fn(&str) -> Option<String>,
) -> Option<QuantParams> {
    qcfg.params_for(module_base).or_else(|| {
        normalize_quant_key(module_base)
            .and_then(|norm| qcfg.params_for(&norm))
            .or_else(|| qcfg.default_params())
    })
}

struct SafetensorsIndexView {
    dir: std::path::PathBuf,
    key_to_file: HashMap<String, String>,
    headers: HashMap<String, (u64, Metadata)>,
}

impl SafetensorsIndexView {
    fn open(dir: &Path) -> RuntimeResult<Option<Self>> {
        let single_path = dir.join("model.safetensors");
        let index_path = dir.join("model.safetensors.index.json");
        if single_path.exists() {
            let (data_start, tensors) = read_safetensors_header(&single_path)?;
            let key_to_file = tensors
                .tensors()
                .into_keys()
                .map(|k| (k, "model.safetensors".to_string()))
                .collect();
            let mut headers = HashMap::new();
            headers.insert("model.safetensors".to_string(), (data_start, tensors));
            return Ok(Some(Self {
                dir: dir.to_path_buf(),
                key_to_file,
                headers,
            }));
        }
        if index_path.exists() {
            let content = std::fs::read_to_string(&index_path).map_err(|e| {
                RuntimeError::Weights(format!("failed to read {}: {e}", index_path.display()))
            })?;
            let parsed: serde_json::Value = serde_json::from_str(&content).map_err(|e| {
                RuntimeError::Weights(format!("failed to parse {}: {e}", index_path.display()))
            })?;
            let weight_map = parsed
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| RuntimeError::Weights("index JSON missing weight_map".into()))?;
            let mut key_to_file = HashMap::with_capacity(weight_map.len());
            for (k, v) in weight_map {
                let fname = v.as_str().ok_or_else(|| {
                    RuntimeError::Weights(format!("index entry for `{k}` is not a string"))
                })?;
                if !is_safe_relative_path(fname) {
                    return Err(RuntimeError::Weights(format!(
                        "shard filename contains path traversal: {fname}"
                    )));
                }
                key_to_file.insert(k.clone(), fname.to_string());
            }
            return Ok(Some(Self {
                dir: dir.to_path_buf(),
                key_to_file,
                headers: HashMap::new(),
            }));
        }
        Ok(None)
    }

    fn contains_key(&self, key: &str) -> bool {
        self.key_to_file.contains_key(key)
    }

    fn locate(&mut self, key: &str) -> RuntimeResult<(std::path::PathBuf, u64, TensorInfo)> {
        let file = self
            .key_to_file
            .get(key)
            .ok_or_else(|| RuntimeError::Weights(format!("missing tensor `{key}`")))?
            .clone();
        let path = self.dir.join(&file);
        if !self.headers.contains_key(&file) {
            let hdr = read_safetensors_header(&path)?;
            self.headers.insert(file.clone(), hdr);
        }
        let (data_start, tensors) = &self.headers[&file];
        let hdr = tensors
            .info(key)
            .ok_or_else(|| RuntimeError::Weights(format!("tensor `{key}` missing from {file}")))?
            .clone();
        Ok((path, *data_start + hdr.data_offsets.0 as u64, hdr))
    }

    fn read_scalar_f32(&mut self, key: &str) -> RuntimeResult<f32> {
        let (path, start, hdr) = self.locate(key)?;
        if hdr.shape.iter().any(|&d| d != 1) {
            return Err(RuntimeError::Weights(format!(
                "{key}: expected a scalar scale, got {:?}",
                hdr.shape
            )));
        }
        let len = hdr.data_offsets.1 - hdr.data_offsets.0;
        let mut storage = [0u8; 4];
        let bytes = storage.get_mut(..len).ok_or_else(|| {
            RuntimeError::Weights(format!("{key}: unsupported scalar dtype {}", hdr.dtype))
        })?;
        let f = File::open(&path).map_err(|e| {
            RuntimeError::Weights(format!("failed to open {}: {e}", path.display()))
        })?;
        read_exact_at_compat(&f, bytes, start)
            .map_err(|e| RuntimeError::Weights(format!("failed to read `{key}`: {e}")))?;
        match hdr.dtype.to_string().as_str() {
            "BF16" if bytes.len() >= 2 => Ok(f32::from_bits(
                u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16,
            )),
            "F16" if bytes.len() >= 2 => {
                Ok(half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            }
            "F32" if bytes.len() >= 4 => {
                Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
            other => Err(RuntimeError::Weights(format!(
                "{key}: unsupported scalar dtype {other} ({} bytes)",
                bytes.len()
            ))),
        }
    }
}

fn read_safetensors_header(path: &Path) -> RuntimeResult<(u64, Metadata)> {
    File::open(path)
        .and_then(|mut f| crate::safetensors_header::read(&mut f))
        .map_err(|e| {
            RuntimeError::Weights(format!("failed to read header in {}: {e}", path.display()))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype as StDtype, TensorView, serialize};

    fn max_abs_diff(a: &InlineArray, b: &InlineArray) -> f32 {
        let a32 = a.as_dtype(Dtype::Float32.as_i32());
        let b32 = b.as_dtype(Dtype::Float32.as_i32());
        a32.eval();
        b32.eval();
        let av = a32.as_slice::<f32>();
        let bv = b32.as_slice::<f32>();
        assert_eq!(av.len(), bv.len());
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn reject_per_channel_scales_for_scalar_fp8_embeddings() {
        let dir = tempfile::tempdir().unwrap();
        let weight = TensorView::new(StDtype::F8_E4M3, vec![2, 2], &[0; 4]).unwrap();
        let scale = TensorView::new(StDtype::F32, vec![2], &[0; 8]).unwrap();
        std::fs::write(
            dir.path().join("model.safetensors"),
            serialize([("e.weight", weight), ("e.weight_scale", scale)], None).unwrap(),
        )
        .unwrap();
        let err = DiskEmbeddingTable::open_safetensors_single(
            dir.path(),
            &["e".into()],
            Dtype::Float32,
            |_| None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("scalar scale"));
    }

    #[test]
    fn disk_embedding_bf16_f16_f32_roundtrip_and_dedup() {
        let dir = tempfile::tempdir().unwrap();
        let rows = 80usize;
        let dim = 64usize;
        let dense_vals: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) / 32.0)
            .collect();

        for (st_dtype, raw_bytes, out_dtype) in [
            (
                StDtype::BF16,
                dense_vals
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
                Dtype::Bfloat16,
            ),
            (
                StDtype::F16,
                dense_vals
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
                Dtype::Float16,
            ),
            (
                StDtype::F32,
                dense_vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
                Dtype::Float32,
            ),
        ] {
            let sub = dir.path().join(format!("{st_dtype:?}"));
            std::fs::create_dir_all(&sub).unwrap();
            let tv = TensorView::new(st_dtype, vec![rows, dim], &raw_bytes).unwrap();
            std::fs::write(
                sub.join("model.safetensors"),
                serialize([("model.embed_tokens_per_layer.weight", tv)], None).unwrap(),
            )
            .unwrap();

            let table = DiskEmbeddingTable::open_safetensors_single(
                &sub,
                &["model.embed_tokens_per_layer".to_string()],
                out_dtype,
                |p| Some(p.to_string()),
            )
            .unwrap()
            .expect("table exists");

            // Includes duplicates and >= 64 unique rows to exercise both dedup and parallel pread.
            let mut ids: Vec<i32> = (0..rows as i32).collect();
            ids.extend([3, 7, 3, 7, 15, 79, 0]);
            let ids_arr = InlineArray::from_i32_slice(&ids);
            let got = table.gather_array(&ids_arr).unwrap();
            let dense_arr = InlineArray::from_f32_slice(&dense_vals, &[rows as i32, dim as i32])
                .as_dtype(out_dtype.as_i32());
            let want = dense_arr.take_axis(&ids_arr, 0);
            assert!(
                max_abs_diff(&got, &want) < 2e-2,
                "{st_dtype:?} mismatch vs take_axis"
            );
            let stats = table.stats();
            assert_eq!(stats.rows, ids.len() as u64);
            assert!(stats.bytes > 0);
        }
    }

    #[test]
    fn disk_embedding_mlx_quantized_4bit_and_8bit_roundtrip() {
        for bits in [4i32, 8i32] {
            let dir = tempfile::tempdir().unwrap();
            let rows = 32usize;
            let dim = 128usize;
            let group_size = 64i32;
            let vals: Vec<f32> = (0..rows * dim)
                .map(|i| (((i * 23 + 3) % 89) as f32 - 44.0) / 40.0)
                .collect();
            let dense = InlineArray::from_f32_slice(&vals, &[rows as i32, dim as i32])
                .as_dtype(Dtype::Bfloat16.as_i32());
            let (packed, scales, biases) = dense.quantize_weights(group_size, bits);
            let entries = [
                ("model.embed_tokens_per_layer.weight", &packed),
                ("model.embed_tokens_per_layer.scales", &scales),
                ("model.embed_tokens_per_layer.biases", &biases),
            ];
            let safetensors_path = dir.path().join("model.safetensors");
            InlineArray::save_safetensors(safetensors_path.to_str().unwrap(), &entries).unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::json!({
                    "quantization": {
                        "group_size": group_size,
                        "bits": 4,
                        "model.embed_tokens_per_layer": {
                            "group_size": group_size,
                            "bits": bits,
                        }
                    }
                })
                .to_string(),
            )
            .unwrap();

            let table = DiskEmbeddingTable::open_safetensors_single(
                dir.path(),
                &["model.embed_tokens_per_layer".to_string()],
                Dtype::Bfloat16,
                |p| Some(p.to_string()),
            )
            .unwrap()
            .expect("quantized table opens");

            let ids = [0i32, 5, 19, 5, 31];
            let ids_arr = InlineArray::from_i32_slice(&ids);
            let got = table.gather(&ids).unwrap();
            let dequant = packed.dequantize_mode(
                &scales,
                Some(&biases),
                group_size,
                bits,
                QuantizedMode::Affine,
            );
            let want = dequant.take_axis(&ids_arr, 0);
            assert_eq!(got.dtype_raw(), Dtype::Bfloat16.as_i32());
            assert!(max_abs_diff(&got, &want) < 1e-4);
        }
    }

    #[test]
    fn disk_embedding_external_decoder_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let rows = 8usize;
        let dim = 4usize;
        let vals: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.25 - 1.5).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = dir.path().join("external.bin");
        std::fs::write(&path, &raw).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let range = DiskRowRange {
            file,
            start: 0,
            rows: rows as u64,
            scales: None,
            biases: None,
        };
        let decoder: ExternalRowDecoder = Arc::new(move |bytes, row_count| {
            let floats: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            Ok(InlineArray::from_f32_slice(
                &floats,
                &[row_count as i32, dim as i32],
            ))
        });
        let table = DiskEmbeddingTable::with_external_decoder(
            vec![range],
            dim,
            dim * 4,
            Dtype::Bfloat16,
            decoder,
        );
        let ids = [5i32, 2, 5, 7];
        let got = table.gather(&ids).unwrap();
        let full = InlineArray::from_f32_slice(&vals, &[rows as i32, dim as i32])
            .as_dtype(Dtype::Bfloat16.as_i32());
        let want = full.take_axis(&InlineArray::from_i32_slice(&ids), 0);
        assert_eq!(got.dtype_raw(), Dtype::Bfloat16.as_i32());
        assert!(max_abs_diff(&got, &want) < 1e-4);
    }

    #[test]
    fn disk_embedding_with_ple_cache_hits_on_repeat_gather() {
        let dir = tempfile::tempdir().unwrap();
        let rows = 8usize;
        let dim = 4usize;
        let vals: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.5 - 2.0).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = dir.path().join("ple.bin");
        std::fs::write(&path, &raw).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let range = DiskRowRange {
            file,
            start: 0,
            rows: rows as u64,
            scales: None,
            biases: None,
        };
        let row_bytes = dim * 4;
        let cache = Arc::new(crate::ple_cache::PleRowCache::new(
            crate::ple_cache::PleRowCacheConfig {
                budget_bytes: 1024,
                row_bytes,
                max_rows: Some(rows),
            },
        ));
        let table = DiskEmbeddingTable::new(vec![range], dim, RowEncoding::F32, Dtype::Float32)
            .with_ple_cache(Arc::clone(&cache));

        let first = table.gather(&[1, 3, 1, 5]).unwrap();
        assert_eq!(cache.stats().queries, 3);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().payload_bytes_read, (3 * row_bytes) as u64);

        let second = table.gather(&[1, 3, 5]).unwrap();
        assert_eq!(cache.stats().queries, 6);
        assert_eq!(cache.stats().hits, 3);
        assert_eq!(cache.stats().payload_bytes_read, (3 * row_bytes) as u64);
        assert!(
            max_abs_diff(&first, &{
                let full = InlineArray::from_f32_slice(&vals, &[rows as i32, dim as i32]);
                full.take_axis(&InlineArray::from_i32_slice(&[1, 3, 1, 5]), 0)
            }) < 1e-6
        );
        assert!(
            max_abs_diff(&second, &{
                let full = InlineArray::from_f32_slice(&vals, &[rows as i32, dim as i32]);
                full.take_axis(&InlineArray::from_i32_slice(&[1, 3, 5]), 0)
            }) < 1e-6
        );
    }
}
