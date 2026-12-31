//! Zero-duplication direct GGUF MoE expert streaming (stacked 3D & per-expert 2D).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufReader;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use pmetal_gguf::{GgmlType, GgufContent, GgufPathResolution, GgufReadError, TensorInfo};
use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::{Array, Dtype, Exception};
use pmetal_runtime::native_moe::{GateUp, switch_glu, switch_glu_gated_input};
use pmetal_runtime::native_weight::{LayerWeight, QuantParams};

/// Errors produced while indexing or streaming experts from a GGUF file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GgufExpertStreamError {
    #[error("GGUF expert stream I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("GGUF header error: {0}")]
    Gguf(#[from] GgufReadError),
    #[error("GGUF dequantization error: {0}")]
    Dequant(#[from] pmetal_gguf::dequant::DequantError),
    #[error("unsupported GGUF dtype {dtype:?} for tensor '{tensor}'")]
    UnsupportedDtype { tensor: String, dtype: GgmlType },
    #[error("tensor '{tensor}' row {row_len} not aligned to block size {block_size}")]
    BlockAlignment {
        tensor: String,
        row_len: u64,
        block_size: usize,
    },
    #[error("integer overflow in GGUF expert span calculation: {0}")]
    Overflow(String),
    #[error("GGUF expert span [{offset}..+{byte_len}] exceeds file size {file_len}")]
    OutOfBounds {
        offset: u64,
        byte_len: usize,
        file_len: u64,
    },
    #[error("invalid GGUF MoE layout: {0}")]
    InvalidLayout(String),
    #[error("GGUF file has no MoE experts indexed for layer {0}")]
    LayerNotFound(usize),
    #[error("expert {expert} out of range for layer {layer} (num_experts={num_experts})")]
    ExpertOutOfRange {
        layer: usize,
        expert: usize,
        num_experts: usize,
    },
}

/// Exact byte span and metadata of one 2D expert projection inside a `.gguf` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufExpertTensorSpan {
    pub offset: u64,
    pub byte_len: usize,
    pub dtype: GgmlType,
    pub dims: Vec<u64>,
}

/// On-disk storage layout for one MoE projection (`gate`, `up`, or `down`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertStorageLayout {
    /// Stacked 3D tensor (`blk.{L}.ffn_{gate,up,down}_exps.weight`).
    Stacked3D {
        base_offset: u64,
        num_experts: usize,
        expert_stride_bytes: usize,
        dtype: GgmlType,
        expert_dims: [u64; 2],
    },
    /// Individual 2D tensors (`blk.{L}.ffn_{gate,up,down}.{E}.weight`).
    PerExpert2D { experts: Vec<GgufExpertTensorSpan> },
}

impl ExpertStorageLayout {
    pub fn num_experts(&self) -> usize {
        match self {
            Self::Stacked3D { num_experts, .. } => *num_experts,
            Self::PerExpert2D { experts } => experts.len(),
        }
    }

    pub fn expert_dims(&self) -> Option<[u64; 2]> {
        match self {
            Self::Stacked3D { expert_dims, .. } => Some(*expert_dims),
            Self::PerExpert2D { experts } => experts
                .first()
                .and_then(|s| (s.dims.len() == 2).then(|| [s.dims[0], s.dims[1]])),
        }
    }

    /// Resolve the checked file byte span for `expert_idx`.
    pub fn expert_span(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<GgufExpertTensorSpan, GgufExpertStreamError> {
        match self {
            Self::Stacked3D {
                base_offset,
                num_experts,
                expert_stride_bytes,
                dtype,
                expert_dims,
            } => {
                if expert_idx >= *num_experts {
                    return Err(GgufExpertStreamError::ExpertOutOfRange {
                        layer,
                        expert: expert_idx,
                        num_experts: *num_experts,
                    });
                }
                let stride = u64::try_from(*expert_stride_bytes)
                    .map_err(|_| GgufExpertStreamError::Overflow("stride".into()))?;
                let rel = (expert_idx as u64)
                    .checked_mul(stride)
                    .ok_or_else(|| GgufExpertStreamError::Overflow("idx*stride".into()))?;
                let offset = base_offset
                    .checked_add(rel)
                    .ok_or_else(|| GgufExpertStreamError::Overflow("base+rel".into()))?;
                offset
                    .checked_add(stride)
                    .ok_or_else(|| GgufExpertStreamError::Overflow("offset+stride".into()))?;
                Ok(GgufExpertTensorSpan {
                    offset,
                    byte_len: *expert_stride_bytes,
                    dtype: *dtype,
                    dims: expert_dims.to_vec(),
                })
            }
            Self::PerExpert2D { experts } => {
                experts
                    .get(expert_idx)
                    .cloned()
                    .ok_or(GgufExpertStreamError::ExpertOutOfRange {
                        layer,
                        expert: expert_idx,
                        num_experts: experts.len(),
                    })
            }
        }
    }
}

/// Complete indexed MoE projection metadata for one transformer layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufExpertLayerIndex {
    pub layer: usize,
    pub gate: ExpertStorageLayout,
    pub up: ExpertStorageLayout,
    pub down: ExpertStorageLayout,
}

impl GgufExpertLayerIndex {
    pub fn num_experts(&self) -> usize {
        self.gate.num_experts()
    }
}

/// Dequantized active expert stacks `[slots, out_dim, in_dim]` materialized on demand.
pub struct StreamedGgufExperts {
    pub layer: usize,
    pub expert_ids: Vec<usize>,
    pub gate: Array,
    pub up: Array,
    pub down: Array,
    pub bytes_read: u64,
}

impl std::fmt::Debug for StreamedGgufExperts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamedGgufExperts")
            .field("layer", &self.layer)
            .field("bytes_read", &self.bytes_read)
            .finish()
    }
}

impl StreamedGgufExperts {
    /// Convert `[slots, out, in]` arrays into `(gate, up, down)` [`LayerWeight`]s for `switch_glu`.
    pub fn into_layer_weights(
        &self,
        quantize_bits: Option<i32>,
    ) -> (LayerWeight, LayerWeight, LayerWeight) {
        (
            to_layer_weight(&self.gate, quantize_bits),
            to_layer_weight(&self.up, quantize_bits),
            to_layer_weight(&self.down, quantize_bits),
        )
    }
}

fn to_layer_weight(arr: &Array, quantize_bits: Option<i32>) -> LayerWeight {
    if let Some(bits) = quantize_bits
        && matches!(bits, 2 | 4 | 8)
        && arr.shape().last().is_some_and(|&d| d > 0 && d % 64 == 0)
    {
        let bf16 = if arr.dtype() == Dtype::Bfloat16 {
            arr.clone()
        } else {
            arr.as_dtype(Dtype::Bfloat16.as_i32())
        };
        let (weight, scales, biases) = bf16.quantize_weights(64, bits);
        return LayerWeight::Quantized {
            weight,
            scales,
            biases: Some(biases),
            tensor_scale: None,
            params: QuantParams {
                group_size: 64,
                bits,
                mode: QuantizedMode::Affine,
            },
        };
    }
    LayerWeight::Dense(arr.transpose_axes(&[0, 2, 1]))
}

/// On-demand GGUF MoE expert streamer reading only active expert spans via `pread`.
#[derive(Debug)]
pub struct GgufExpertStreamSource {
    path: PathBuf,
    file: Arc<File>,
    file_len: u64,
    architecture: Option<String>,
    layers: BTreeMap<usize, GgufExpertLayerIndex>,
    experts_read: AtomicU64,
    bytes_read: AtomicU64,
}

impl GgufExpertStreamSource {
    /// Open a `.gguf` file, parse only its header/metadata, and index MoE layers.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufExpertStreamError> {
        let resolved = resolve_single_gguf_path(path.as_ref())?;
        let file = File::open(&resolved)?;
        let file_len = file.metadata()?.len();
        let content = GgufContent::read(&mut BufReader::new(&file))?;
        let architecture = content.architecture().map(str::to_string);
        let layers = index_gguf_moe_layers(&content, file_len)?;
        Ok(Self {
            path: resolved,
            file: Arc::new(file),
            file_len,
            architecture,
            layers,
            experts_read: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
    pub fn architecture(&self) -> Option<&str> {
        self.architecture.as_deref()
    }
    pub fn layers(&self) -> &BTreeMap<usize, GgufExpertLayerIndex> {
        &self.layers
    }
    pub fn layer_index(&self, layer: usize) -> Option<&GgufExpertLayerIndex> {
        self.layers.get(&layer)
    }
    pub fn has_streamable_experts(&self) -> bool {
        !self.layers.is_empty()
    }
    pub fn read_totals(&self) -> (u64, u64) {
        (
            self.experts_read.load(Ordering::Relaxed),
            self.bytes_read.load(Ordering::Relaxed),
        )
    }

    /// Bounds-checked positional `pread` of a single [`GgufExpertTensorSpan`].
    pub fn read_span_bytes(
        &self,
        span: &GgufExpertTensorSpan,
    ) -> Result<Vec<u8>, GgufExpertStreamError> {
        checked_span_end(span.offset, span.byte_len, self.file_len)?;
        let mut buf = vec![0u8; span.byte_len];
        read_exact_at(&self.file, &mut buf, span.offset)?;
        self.bytes_read
            .fetch_add(span.byte_len as u64, Ordering::Relaxed);
        Ok(buf)
    }

    /// Read and dequantize one expert projection span into `f32` values.
    pub fn read_expert_f32(
        &self,
        span: &GgufExpertTensorSpan,
    ) -> Result<Vec<f32>, GgufExpertStreamError> {
        let raw = self.read_span_bytes(span)?;
        let shape: Vec<i32> = span
            .dims
            .iter()
            .map(|&d| {
                i32::try_from(d).map_err(|_| GgufExpertStreamError::Overflow(format!("dim {d}")))
            })
            .collect::<Result<_, _>>()?;
        Ok(pmetal_gguf::dequant::dequantize(&raw, span.dtype, &shape)?)
    }

    /// Read raw packed GGUF bytes for one expert projection span without CPU
    /// dequantization (ready for native zero-dequant `gguf_quant` Metal kernels).
    pub fn read_expert_packed(
        &self,
        span: &GgufExpertTensorSpan,
    ) -> Result<crate::weight_format::GgufPackedTensor, GgufExpertStreamError> {
        let raw = self.read_span_bytes(span)?;
        let shape: Vec<i32> = span
            .dims
            .iter()
            .map(|&d| {
                i32::try_from(d).map_err(|_| GgufExpertStreamError::Overflow(format!("dim {d}")))
            })
            .collect::<Result<_, _>>()?;
        Ok(crate::weight_format::GgufPackedTensor::from_owned(
            format!("expert@{:#x}", span.offset),
            span.dtype,
            shape,
            raw,
        ))
    }

    /// Stream raw packed `(gate, up, down)` buffers for `active_experts` with
    /// zero CPU dequantization and zero BF16 downcast.
    pub fn load_active_packed_experts(
        &self,
        layer: usize,
        active_experts: &[usize],
    ) -> Result<Vec<[crate::weight_format::GgufPackedTensor; 3]>, GgufExpertStreamError> {
        if active_experts.is_empty() {
            return Err(GgufExpertStreamError::InvalidLayout(
                "active_experts empty".into(),
            ));
        }
        let idx = self
            .layers
            .get(&layer)
            .ok_or(GgufExpertStreamError::LayerNotFound(layer))?;
        let mut out = Vec::with_capacity(active_experts.len());
        for &e in active_experts {
            let g = self.read_expert_packed(&idx.gate.expert_span(layer, e)?)?;
            let u = self.read_expert_packed(&idx.up.expert_span(layer, e)?)?;
            let d = self.read_expert_packed(&idx.down.expert_span(layer, e)?)?;
            out.push([g, u, d]);
        }
        self.experts_read
            .fetch_add(active_experts.len() as u64, Ordering::Relaxed);
        Ok(out)
    }

    /// Stream and dequantize ONLY `active_experts` for `layer` into stacked arrays.
    pub fn load_active_experts(
        &self,
        layer: usize,
        active_experts: &[usize],
        target_dtype: Dtype,
    ) -> Result<StreamedGgufExperts, GgufExpertStreamError> {
        if active_experts.is_empty() {
            return Err(GgufExpertStreamError::InvalidLayout(
                "active_experts empty".into(),
            ));
        }
        let idx = self
            .layers
            .get(&layer)
            .ok_or(GgufExpertStreamError::LayerNotFound(layer))?;
        let (gate, gb) = self.load_proj(layer, &idx.gate, active_experts, target_dtype)?;
        let (up, ub) = self.load_proj(layer, &idx.up, active_experts, target_dtype)?;
        let (down, db) = self.load_proj(layer, &idx.down, active_experts, target_dtype)?;
        self.experts_read
            .fetch_add(active_experts.len() as u64, Ordering::Relaxed);
        Ok(StreamedGgufExperts {
            layer,
            expert_ids: active_experts.to_vec(),
            gate,
            up,
            down,
            bytes_read: gb.saturating_add(ub).saturating_add(db),
        })
    }

    /// Stream active experts and convert directly into `(gate, up, down)` [`LayerWeight`]s.
    pub fn load_active_layer_weights(
        &self,
        layer: usize,
        active_experts: &[usize],
        target_dtype: Dtype,
        quantize_bits: Option<i32>,
    ) -> Result<(LayerWeight, LayerWeight, LayerWeight), GgufExpertStreamError> {
        Ok(self
            .load_active_experts(layer, active_experts, target_dtype)?
            .into_layer_weights(quantize_bits))
    }

    /// Execute routed MoE forward (`switch_glu`) by streaming only active experts.
    pub fn routed_with<F: Fn(&Array, &Array) -> Array>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        target_dtype: Dtype,
        activate: F,
    ) -> Result<(Array, Vec<usize>, u64), Exception> {
        self.routed_inner(
            layer_idx,
            x_flat,
            inds,
            weights,
            target_dtype,
            false,
            activate,
        )
    }

    /// Execute input-gated routed MoE forward (`experts(x * score)`) on active experts.
    pub fn routed_gated_input_with<F: Fn(&Array, &Array) -> Array>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        target_dtype: Dtype,
        activate: F,
    ) -> Result<(Array, Vec<usize>, u64), Exception> {
        self.routed_inner(
            layer_idx,
            x_flat,
            inds,
            weights,
            target_dtype,
            true,
            activate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_inner<F: Fn(&Array, &Array) -> Array>(
        &self,
        layer_idx: usize,
        x_flat: &Array,
        inds: &Array,
        weights: &Array,
        target_dtype: Dtype,
        gated_input: bool,
        activate: F,
    ) -> Result<(Array, Vec<usize>, u64), Exception> {
        let (tokens, top_k) = (x_flat.dim(0) as usize, inds.dim(1) as usize);
        let inds_u32 = inds.as_dtype(Dtype::Uint32.as_i32());
        inds_u32.eval();
        let chosen: Vec<u32> = inds_u32.as_slice::<u32>().to_vec();
        if chosen.len() != tokens * top_k {
            return Err(Exception::custom("GGUF routing index length mismatch"));
        }
        let (mut active, mut slot_of) = (Vec::new(), HashMap::new());
        for &e in &chosen {
            slot_of.entry(e).or_insert_with(|| {
                active.push(e as usize);
                (active.len() - 1) as u32
            });
        }
        let streamed = self
            .load_active_experts(layer_idx, &active, target_dtype)
            .map_err(|e| Exception::custom(format!("GGUF expert stream layer {layer_idx}: {e}")))?;
        let (gate, up, down) = streamed.into_layer_weights(None);
        let remapped: Vec<u32> = chosen.iter().map(|e| slot_of[e]).collect();
        let slots = Array::from_slice(&remapped, &[tokens as i32, top_k as i32]);
        let out = if gated_input {
            switch_glu_gated_input(
                x_flat,
                GateUp::Split {
                    gate: &gate,
                    up: &up,
                },
                &down,
                &slots,
                weights,
                &activate,
            )
        } else {
            switch_glu(x_flat, &gate, &up, &down, &slots, weights, &activate)
        };
        Ok((out, active, streamed.bytes_read))
    }

    fn load_proj(
        &self,
        layer: usize,
        layout: &ExpertStorageLayout,
        active: &[usize],
        target_dtype: Dtype,
    ) -> Result<(Array, u64), GgufExpertStreamError> {
        let [out_dim, in_dim] = layout.expert_dims().ok_or_else(|| {
            GgufExpertStreamError::InvalidLayout(format!("layer {layer} no dims"))
        })?;
        let elems = usize::try_from(
            out_dim
                .checked_mul(in_dim)
                .ok_or_else(|| GgufExpertStreamError::Overflow("out*in".into()))?,
        )
        .map_err(|_| GgufExpertStreamError::Overflow("elems".into()))?;
        let total = active
            .len()
            .checked_mul(elems)
            .ok_or_else(|| GgufExpertStreamError::Overflow("slots*elems".into()))?;
        let (mut merged, mut bytes) = (Vec::with_capacity(total), 0u64);
        for &e in active {
            let span = layout.expert_span(layer, e)?;
            bytes = bytes.saturating_add(span.byte_len as u64);
            merged.extend_from_slice(&self.read_expert_f32(&span)?);
        }
        let shape = [
            i32::try_from(active.len())
                .map_err(|_| GgufExpertStreamError::Overflow("slots".into()))?,
            i32::try_from(out_dim).map_err(|_| GgufExpertStreamError::Overflow("out".into()))?,
            i32::try_from(in_dim).map_err(|_| GgufExpertStreamError::Overflow("in".into()))?,
        ];
        let arr = Array::from_slice(&merged, &shape);
        let out = if target_dtype == Dtype::Float32 {
            arr
        } else {
            let dst = if matches!(target_dtype, Dtype::Float16 | Dtype::Bfloat16) {
                target_dtype
            } else {
                Dtype::Bfloat16
            };
            let c = arr.as_dtype(dst.as_i32());
            c.eval();
            c
        };
        Ok((out, bytes))
    }
}

/// Check whether `path` (a `.gguf` file or single-GGUF directory) has streamable MoE experts.
pub fn gguf_file_has_streamable_experts(path: &Path) -> bool {
    let Ok(resolved) = resolve_single_gguf_path(path) else {
        return false;
    };
    let Ok(file) = File::open(&resolved) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let Ok(content) = GgufContent::read(&mut BufReader::new(&file)) else {
        return false;
    };
    index_gguf_moe_layers(&content, meta.len()).is_ok_and(|layers| !layers.is_empty())
}

/// Validate `offset + byte_len <= file_len` with checked arithmetic.
pub fn checked_span_end(
    offset: u64,
    byte_len: usize,
    file_len: u64,
) -> Result<u64, GgufExpertStreamError> {
    let len_u64 =
        u64::try_from(byte_len).map_err(|_| GgufExpertStreamError::Overflow("byte_len".into()))?;
    let end = offset
        .checked_add(len_u64)
        .ok_or_else(|| GgufExpertStreamError::Overflow("offset+len".into()))?;
    if end > file_len {
        return Err(GgufExpertStreamError::OutOfBounds {
            offset,
            byte_len,
            file_len,
        });
    }
    Ok(end)
}

fn validate_dtype_alignment(
    name: &str,
    dtype: GgmlType,
    in_dim: u64,
) -> Result<(), GgufExpertStreamError> {
    if !pmetal_gguf::dequant::is_supported(dtype) {
        return Err(GgufExpertStreamError::UnsupportedDtype {
            tensor: name.into(),
            dtype,
        });
    }
    let bs = dtype.block_size();
    if bs > 1 && in_dim % (bs as u64) != 0 {
        return Err(GgufExpertStreamError::BlockAlignment {
            tensor: name.into(),
            row_len: in_dim,
            block_size: bs,
        });
    }
    Ok(())
}

/// Compute `(num_experts, expert_stride_bytes, [out_dim, in_dim])` for a stacked 3D tensor.
pub fn compute_stacked_expert_stride(
    dims: &[u64],
    dtype: GgmlType,
    tensor_name: &str,
) -> Result<(usize, usize, [u64; 2]), GgufExpertStreamError> {
    if dims.len() != 3 || dims.contains(&0) {
        return Err(GgufExpertStreamError::InvalidLayout(format!(
            "bad 3D dims {dims:?} for '{tensor_name}'"
        )));
    }
    let [n_exp, out_dim, in_dim] = [dims[0], dims[1], dims[2]];
    validate_dtype_alignment(tensor_name, dtype, in_dim)?;
    let row_bytes = (in_dim / dtype.block_size() as u64)
        .checked_mul(dtype.type_size() as u64)
        .ok_or_else(|| GgufExpertStreamError::Overflow("row_bytes".into()))?;
    let stride_u64 = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| GgufExpertStreamError::Overflow("stride".into()))?;
    n_exp
        .checked_mul(stride_u64)
        .ok_or_else(|| GgufExpertStreamError::Overflow("total".into()))?;
    Ok((
        usize::try_from(n_exp)
            .map_err(|_| GgufExpertStreamError::Overflow("num_experts".into()))?,
        usize::try_from(stride_u64)
            .map_err(|_| GgufExpertStreamError::Overflow("stride".into()))?,
        [out_dim, in_dim],
    ))
}

#[derive(Default)]
struct LayerBuilder {
    stacked: [Option<ExpertStorageLayout>; 3],
    per_expert: [BTreeMap<usize, GgufExpertTensorSpan>; 3],
}

fn parse_expert_tensor_name(name: &str) -> Option<(usize, usize, Option<usize>)> {
    let (layer_str, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer = layer_str.parse::<usize>().ok()?;
    match suffix {
        "ffn_gate_exps.weight" => return Some((layer, 0, None)),
        "ffn_up_exps.weight" => return Some((layer, 1, None)),
        "ffn_down_exps.weight" => return Some((layer, 2, None)),
        _ => {}
    }
    let (proj_str, exp_str) = suffix.strip_suffix(".weight")?.split_once('.')?;
    let slot = match proj_str {
        "ffn_gate" => 0,
        "ffn_up" => 1,
        "ffn_down" => 2,
        _ => return None,
    };
    Some((layer, slot, Some(exp_str.parse::<usize>().ok()?)))
}

fn index_gguf_moe_layers(
    content: &GgufContent,
    file_len: u64,
) -> Result<BTreeMap<usize, GgufExpertLayerIndex>, GgufExpertStreamError> {
    let mut builders: BTreeMap<usize, LayerBuilder> = BTreeMap::new();
    for info in content.tensor_infos.values() {
        let Some((layer, slot, expert_opt)) = parse_expert_tensor_name(&info.name) else {
            continue;
        };
        let entry = builders.entry(layer).or_default();
        match expert_opt {
            None => entry.stacked[slot] = Some(build_stacked_layout(content, info, file_len)?),
            Some(e) => {
                entry.per_expert[slot].insert(e, build_2d_span(content, info, file_len)?);
            }
        }
    }
    let mut indexed = BTreeMap::new();
    for (layer, mut b) in builders {
        let (Some(gate), Some(up), Some(down)) = (
            finalize_proj(layer, "gate", b.stacked[0].take(), &mut b.per_expert[0])?,
            finalize_proj(layer, "up", b.stacked[1].take(), &mut b.per_expert[1])?,
            finalize_proj(layer, "down", b.stacked[2].take(), &mut b.per_expert[2])?,
        ) else {
            continue;
        };
        let n = gate.num_experts();
        if n == 0 || up.num_experts() != n || down.num_experts() != n {
            return Err(GgufExpertStreamError::InvalidLayout(format!(
                "layer {layer} expert count mismatch"
            )));
        }
        indexed.insert(
            layer,
            GgufExpertLayerIndex {
                layer,
                gate,
                up,
                down,
            },
        );
    }
    Ok(indexed)
}

fn build_stacked_layout(
    content: &GgufContent,
    info: &TensorInfo,
    file_len: u64,
) -> Result<ExpertStorageLayout, GgufExpertStreamError> {
    let (num_experts, expert_stride_bytes, expert_dims) =
        compute_stacked_expert_stride(&info.dimensions, info.dtype, &info.name)?;
    let range = content.tensor_data_range(&info.name)?;
    let total = num_experts
        .checked_mul(expert_stride_bytes)
        .ok_or_else(|| GgufExpertStreamError::Overflow(info.name.clone()))?;
    checked_span_end(range.start, total, file_len)?;
    if range.end.saturating_sub(range.start) != total as u64 {
        return Err(GgufExpertStreamError::InvalidLayout(format!(
            "'{}' size mismatch",
            info.name
        )));
    }
    Ok(ExpertStorageLayout::Stacked3D {
        base_offset: range.start,
        num_experts,
        expert_stride_bytes,
        dtype: info.dtype,
        expert_dims,
    })
}

fn build_2d_span(
    content: &GgufContent,
    info: &TensorInfo,
    file_len: u64,
) -> Result<GgufExpertTensorSpan, GgufExpertStreamError> {
    if info.dimensions.len() != 2 || info.dimensions.contains(&0) {
        return Err(GgufExpertStreamError::InvalidLayout(format!(
            "'{}' must be non-empty 2D",
            info.name
        )));
    }
    validate_dtype_alignment(&info.name, info.dtype, info.dimensions[1])?;
    let range = content.tensor_data_range(&info.name)?;
    let byte_len = usize::try_from(range.end.saturating_sub(range.start))
        .map_err(|_| GgufExpertStreamError::Overflow(info.name.clone()))?;
    checked_span_end(range.start, byte_len, file_len)?;
    Ok(GgufExpertTensorSpan {
        offset: range.start,
        byte_len,
        dtype: info.dtype,
        dims: info.dimensions.clone(),
    })
}

fn finalize_proj(
    layer: usize,
    label: &str,
    stacked: Option<ExpertStorageLayout>,
    per_expert: &mut BTreeMap<usize, GgufExpertTensorSpan>,
) -> Result<Option<ExpertStorageLayout>, GgufExpertStreamError> {
    if stacked.is_some() || per_expert.is_empty() {
        return Ok(stacked);
    }
    let mut experts = Vec::with_capacity(per_expert.len());
    let mut expected_dims: Option<Vec<u64>> = None;
    for idx in 0..per_expert.len() {
        let span = per_expert.remove(&idx).ok_or_else(|| {
            GgufExpertStreamError::InvalidLayout(format!("layer {layer} {label} missing {idx}"))
        })?;
        if expected_dims.as_ref().is_some_and(|d| d != &span.dims) {
            return Err(GgufExpertStreamError::InvalidLayout(format!(
                "layer {layer} {label} shape mismatch"
            )));
        }
        expected_dims.get_or_insert_with(|| span.dims.clone());
        experts.push(span);
    }
    Ok(Some(ExpertStorageLayout::PerExpert2D { experts }))
}

fn resolve_single_gguf_path(path: &Path) -> Result<PathBuf, GgufExpertStreamError> {
    match pmetal_gguf::resolve_gguf_path(path)? {
        GgufPathResolution::Found(p) => Ok(p),
        GgufPathResolution::None => Err(GgufExpertStreamError::InvalidLayout(
            "no .gguf found".into(),
        )),
        GgufPathResolution::Multiple(_) => Err(GgufExpertStreamError::InvalidLayout(
            "multiple .gguf files".into(),
        )),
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

#[cfg(test)]
mod tests;
