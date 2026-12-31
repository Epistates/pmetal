//! GGUF weight loading and the format detection that routes to it.
//!
//! Safetensors checkpoints are read by [`crate::loader`]; this module owns the
//! GGUF side: tensor-name mapping, dequantization and the model config GGUF
//! carries in its metadata.

use pmetal_runtime::compat::{Array, Dtype};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Error type for weight loading.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WeightFormatError {
    /// IO error.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// Safetensors loading error.
    #[error("Safetensors error: {0}")]
    Safetensors(String),
    /// GGUF loading error.
    #[error("GGUF error: {0}")]
    Gguf(String),
    /// Dequantization error.
    #[error("Dequantization error: {0}")]
    Dequant(String),
    /// Unsupported format.
    #[error("Unsupported weight format: {0}")]
    UnsupportedFormat(String),
    /// Missing weight.
    #[error("Missing weight: {0}")]
    MissingWeight(String),
    /// MLX error.
    #[error("MLX error: {0}")]
    Mlx(#[from] pmetal_runtime::compat::Exception),
    /// MLX IO error.
    #[error("MLX IO error: {0}")]
    MlxIo(#[from] pmetal_runtime::compat::IoError),
    /// A config that did not parse as JSON. The parser's error is the
    /// error's `source()`; its type is not part of this API.
    #[error("JSON error: {0}")]
    Json(#[source] Box<dyn std::error::Error + Send + Sync>),
}

impl From<pmetal_gguf::config::GgufConfigError> for WeightFormatError {
    fn from(e: pmetal_gguf::config::GgufConfigError) -> Self {
        Self::Gguf(e.to_string())
    }
}

/// Detected weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WeightFormat {
    /// Safetensors format (HuggingFace).
    Safetensors,
    /// GGUF format.
    Gguf,
}

impl WeightFormat {
    /// Detect format from a path.
    ///
    /// Checks file extension and directory contents.
    pub fn detect(path: impl AsRef<Path>) -> Option<Self> {
        let path = path.as_ref();

        // Check if path is a file with .gguf extension
        if path.is_file() {
            if let Some(ext) = path.extension() {
                if ext.to_string_lossy().to_lowercase() == "gguf" {
                    return Some(Self::Gguf);
                }
                if ext.to_string_lossy().to_lowercase() == "safetensors" {
                    return Some(Self::Safetensors);
                }
            }
        }

        // Check if path is a directory
        if path.is_dir() {
            // Prefer canonical HuggingFace safetensors directories when both
            // formats are present; auxiliary GGUF exports are common in model
            // workspaces and should not shadow the primary checkpoint.
            if has_safetensors_weights(path) {
                return Some(Self::Safetensors);
            }
            if find_gguf_file_in_dir(path).is_ok() {
                return Some(Self::Gguf);
            }
        }

        None
    }
}

fn has_safetensors_weights(path: &Path) -> bool {
    path.join("model.safetensors").exists() || path.join("model.safetensors.index.json").exists()
}

fn find_gguf_file_in_dir(path: &Path) -> Result<PathBuf, WeightFormatError> {
    match pmetal_gguf::resolve_gguf_path(path)? {
        pmetal_gguf::GgufPathResolution::Found(p) => Ok(p),
        pmetal_gguf::GgufPathResolution::None => Err(WeightFormatError::UnsupportedFormat(
            format!("No .gguf file found in: {}", path.display()),
        )),
        pmetal_gguf::GgufPathResolution::Multiple(_) => {
            Err(WeightFormatError::UnsupportedFormat(format!(
                "Multiple .gguf files found in {}; pass the file path explicitly",
                path.display()
            )))
        }
    }
}

pub(crate) fn resolve_gguf_path(path: &Path) -> Result<PathBuf, WeightFormatError> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    find_gguf_file_in_dir(path)
}

pub(crate) fn gguf_shape_to_i32(
    dimensions: &[u64],
    tensor_name: &str,
) -> Result<Vec<i32>, WeightFormatError> {
    dimensions
        .iter()
        .map(|&dim| {
            i32::try_from(dim).map_err(|_| {
                WeightFormatError::Gguf(format!(
                    "Tensor {tensor_name} dimension {dim} exceeds MLX i32 shape limits"
                ))
            })
        })
        .collect()
}

/// Which Gemma layout a GGUF `general.architecture` writes.
///
/// Gemma 1 to 3 store every norm weight with the 1 that their `x * (1 + w)`
/// adds already applied, so the checkpoint's own `w` is the file's value less
/// one. Gemma 4's norm is `x * w`, and its weights are stored as they are. The
/// block differs too: Gemma 1 has the Llama layout (two norms), Gemma 2, 3 and 4
/// have four, named by what they wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GemmaGguf {
    /// `gemma`: the Llama tensor names.
    Gemma,
    /// `gemma2` and `gemma3`: [`WeightLoader::gguf_to_hf_name_gemma`].
    PrePostNorm,
    /// `gemma4`: the same names, and norms stored as they are.
    Gemma4,
}

impl GemmaGguf {
    fn of(architecture: Option<&str>) -> Option<Self> {
        match architecture? {
            "gemma" => Some(Self::Gemma),
            "gemma2" | "gemma3" => Some(Self::PrePostNorm),
            "gemma4" => Some(Self::Gemma4),
            _ => None,
        }
    }

    /// Whether the file's norm weights carry the 1 the model adds.
    fn norms_include_the_offset(self) -> bool {
        !matches!(self, Self::Gemma4)
    }
}

/// Classification of a GGUF tensor quantization type with respect to PMetal's
/// native execution backends (preventing silent BF16 downcast of block-float,
/// ternary, and 1-bit formats).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GgufQuantKind {
    /// Unquantized floating-point tensor (`F32`, `F16`, `Bf16`, `F64`).
    Float,
    /// Integer k-quant / i-quant / legacy Q-type representable by MLX affine repacking.
    AffineCompatible,
    /// Block-floating `MXFP4` (`E2M1`, `group_size = 32`, `UE8M0` scale).
    Mxfp4,
    /// Two-level block-floating `NVFP4` (`E2M1`, `group_size = 16`, `E4M3` + global scale).
    Nvfp4,
    /// Ternary quantization (`Tq1_0`, `Tq2_0`) — MUST NOT be silently downcast to BF16.
    Ternary,
    /// 1-bit quantization (`Q1_0`) — MUST NOT be silently downcast to BF16.
    OneBit,
    /// Tile-repacked CPU formats (`Q4_0_4_4`, `Iq4Nl_4_4`, etc.).
    TileRepacked,
}

impl GgufQuantKind {
    /// Whether this format is eligible for lossless zero-dequant storage inside
    /// [`GgufPackedTensor`] rather than silent BF16 downcast.
    #[inline]
    pub const fn preserve_raw_packed(self) -> bool {
        matches!(
            self,
            Self::Mxfp4 | Self::Nvfp4 | Self::Ternary | Self::OneBit | Self::TileRepacked
        )
    }
}

/// Raw zero-dequant packed GGUF tensor buffer abstraction.
///
/// Retains the exact on-disk GGML block bytes and geometry so native Metal
/// `gguf_quant` kernels can execute directly over packed weights without CPU
/// F32 dequantization or silent BF16 downcast of `Mxfp4`/`Nvfp4`/`Tq*`/`Q1_0`.
#[derive(Debug, Clone)]
pub struct GgufPackedTensor {
    /// Original GGUF or mapped HuggingFace tensor name.
    pub name: String,
    /// On-disk GGML tensor quantization type.
    pub ggml_type: pmetal_gguf::GgmlType,
    /// Logical tensor shape in row-major order.
    pub shape: Vec<i32>,
    /// Elements per GGML quantization block.
    pub block_size: usize,
    /// Bytes per GGML quantization block.
    pub type_size: usize,
    /// Byte stride of one row (`(cols / block_size) * type_size`).
    pub row_bytes: usize,
    /// Verbatim packed bytes copied/sliced from the GGUF source.
    pub raw_bytes: Vec<u8>,
}

impl GgufPackedTensor {
    /// Construct a [`GgufPackedTensor`] from verbatim GGML-encoded bytes.
    pub fn from_owned(
        name: impl Into<String>,
        ggml_type: pmetal_gguf::GgmlType,
        shape: Vec<i32>,
        raw_bytes: Vec<u8>,
    ) -> Self {
        let block_size = ggml_type.block_size().max(1);
        let type_size = ggml_type.type_size();
        let cols = shape.last().copied().unwrap_or(0).max(0) as usize;
        let row_bytes = (cols / block_size).saturating_mul(type_size);
        Self {
            name: name.into(),
            ggml_type,
            shape,
            block_size,
            type_size,
            row_bytes,
            raw_bytes,
        }
    }

    /// Classification of this tensor's GGML format.
    pub fn quant_kind(&self) -> GgufQuantKind {
        WeightLoader::classify_gguf_quant(self.ggml_type)
    }

    /// Byte size of the raw packed representation.
    pub fn byte_len(&self) -> usize {
        self.raw_bytes.len()
    }

    /// Returns `true` when this tensor uses a non-float GGML packed encoding.
    pub fn is_native_gguf_quant(&self) -> bool {
        self.quant_kind() != GgufQuantKind::Float
    }

    /// Explicitly dequantize this packed buffer to `f32` (for CPU fallback or tests).
    pub fn dequantize_f32(&self) -> Result<Vec<f32>, WeightFormatError> {
        pmetal_gguf::dequant::dequantize(&self.raw_bytes, self.ggml_type, &self.shape)
            .map_err(|e| WeightFormatError::Dequant(e.to_string()))
    }
}

/// Output of [`WeightLoader::load_gguf_with_packed_tensors`].
#[derive(Debug)]
pub struct GgufLoadedWeights {
    /// Dense and affine-compatible HuggingFace-named tensors ready for model assignment.
    pub weights: HashMap<String, Array>,
    /// Verbatim raw packed tensors preserved WITHOUT silent BF16 downcast
    /// (`Mxfp4`, `Nvfp4`, `Tq1_0`, `Tq2_0`, `Q1_0`, and tile-repacked formats).
    pub packed: HashMap<String, GgufPackedTensor>,
    /// Original [`pmetal_gguf::GgmlType`] of each quantized 2D tensor loaded in `weights`.
    pub quantized_dtypes: HashMap<String, pmetal_gguf::GgmlType>,
}

/// Unified weight loader supporting multiple formats.
pub struct WeightLoader;

impl WeightLoader {
    /// Classify a [`pmetal_gguf::GgmlType`] so callers never silently downcast
    /// `Mxfp4`, `Nvfp4`, `Tq1_0`, `Tq2_0`, or `Q1_0` to BF16.
    pub fn classify_gguf_quant(dtype: pmetal_gguf::GgmlType) -> GgufQuantKind {
        use pmetal_gguf::GgmlType;
        match dtype {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::F64 => GgufQuantKind::Float,
            GgmlType::Mxfp4 => GgufQuantKind::Mxfp4,
            GgmlType::Nvfp4 => GgufQuantKind::Nvfp4,
            GgmlType::Tq1_0 | GgmlType::Tq2_0 => GgufQuantKind::Ternary,
            GgmlType::Q1_0 => GgufQuantKind::OneBit,
            GgmlType::Q4_0_4_4
            | GgmlType::Q4_0_4_8
            | GgmlType::Q4_0_8_8
            | GgmlType::Iq4Nl_4_4
            | GgmlType::Iq4Nl_4_8
            | GgmlType::Iq4Nl_8_8 => GgufQuantKind::TileRepacked,
            _ => GgufQuantKind::AffineCompatible,
        }
    }

    /// Load weights from GGUF format.
    ///
    /// Map a GGUF tensor quantization type to matching MLX quantization
    /// parameters (`Affine`, `Mxfp4`, or `Nvfp4`) so native GGUF bit precision
    /// and block-float formats are preserved without silent BF16 downcast.
    pub fn gguf_to_mlx_quant_params(
        dtype: pmetal_gguf::GgmlType,
        in_dim: i32,
    ) -> Option<pmetal_runtime::native_weight::QuantParams> {
        use pmetal_gguf::GgmlType;
        if dtype == GgmlType::Mxfp4 {
            return (in_dim > 0 && in_dim % 32 == 0).then(|| {
                pmetal_runtime::native_weight::QuantParams::defaults_for(
                    pmetal_runtime::QuantizedMode::Mxfp4,
                )
            });
        }
        if dtype == GgmlType::Nvfp4 {
            return (in_dim > 0 && in_dim % 16 == 0).then(|| {
                pmetal_runtime::native_weight::QuantParams::defaults_for(
                    pmetal_runtime::QuantizedMode::Nvfp4,
                )
            });
        }
        let bits = match dtype {
            GgmlType::Q2K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq1S
            | GgmlType::Iq1M => 2,
            GgmlType::Q3K | GgmlType::Iq3Xxs | GgmlType::Iq3S => 3,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4K | GgmlType::Iq4Nl | GgmlType::Iq4Xs => {
                4
            }
            GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q5K => 5,
            GgmlType::Q6K => 6,
            GgmlType::Q8_0 | GgmlType::Q8_1 | GgmlType::Q8K => 8,
            _ => return None,
        };
        let group_size = if in_dim > 0 && in_dim % 64 == 0 {
            64
        } else if in_dim > 0 && in_dim % 32 == 0 {
            32
        } else {
            return None;
        };
        Some(pmetal_runtime::native_weight::QuantParams {
            group_size,
            bits,
            mode: pmetal_runtime::QuantizedMode::Affine,
        })
    }

    /// Load a GGUF checkpoint preserving verbatim [`GgufPackedTensor`] buffers
    /// for `Mxfp4`, `Nvfp4`, `Tq1_0`, `Tq2_0`, `Q1_0`, and tile-repacked tensors
    /// instead of silently downcasting them to BF16.
    pub fn load_gguf_with_packed_tensors(
        path: impl AsRef<Path>,
    ) -> Result<GgufLoadedWeights, WeightFormatError> {
        let gguf_path = resolve_gguf_path(path.as_ref())?;
        let model = pmetal_gguf::GgufModel::open(&gguf_path)
            .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;
        let gemma = GemmaGguf::of(model.architecture());

        let mut weights = HashMap::new();
        let mut packed = HashMap::new();
        let mut quantized_dtypes = HashMap::new();

        let tensor_names: Vec<String> = model
            .tensors_in_disk_order()
            .into_iter()
            .map(|info| info.name.clone())
            .collect();

        for tensor_name in tensor_names {
            let tensor_info = model.tensor_info(&tensor_name).ok_or_else(|| {
                WeightFormatError::Gguf(format!("Tensor not found: {}", tensor_name))
            })?;
            let shape = gguf_shape_to_i32(&tensor_info.dimensions, &tensor_name)?;
            let data = model
                .tensor_data(&tensor_name)
                .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;
            let hf_name = if model.architecture() == Some("lfm3") {
                Self::gguf_to_hf_name_lfm3(&tensor_name)
            } else {
                match gemma {
                    Some(GemmaGguf::PrePostNorm | GemmaGguf::Gemma4) => {
                        Self::gguf_to_hf_name_gemma(&tensor_name)
                    }
                    _ => Self::gguf_to_hf_name(&tensor_name),
                }
            };
            let kind = Self::classify_gguf_quant(tensor_info.dtype);
            if kind.preserve_raw_packed() {
                let raw = GgufPackedTensor::from_owned(
                    hf_name.clone(),
                    tensor_info.dtype,
                    shape.clone(),
                    data.to_vec(),
                );
                if shape.len() == 2 {
                    quantized_dtypes.insert(hf_name.clone(), tensor_info.dtype);
                }
                packed.insert(hf_name, raw);
                continue;
            }
            if !pmetal_gguf::dequant::is_supported(tensor_info.dtype) {
                tracing::warn!(
                    "Skipping tensor {} with unsupported dtype {:?}",
                    tensor_name,
                    tensor_info.dtype
                );
                continue;
            }
            let mut floats = pmetal_gguf::dequant::dequantize(data, tensor_info.dtype, &shape)
                .map_err(|e| WeightFormatError::Dequant(e.to_string()))?;
            if gemma.is_some_and(GemmaGguf::norms_include_the_offset)
                && hf_name.ends_with("norm.weight")
            {
                for value in &mut floats {
                    *value -= 1.0;
                }
            }
            let array = match tensor_info.dtype {
                pmetal_gguf::GgmlType::F32 => Array::from_slice(&floats, &shape),
                pmetal_gguf::GgmlType::F16 => {
                    let arr = Array::from_slice(&floats, &shape).as_dtype(Dtype::Float16.as_i32());
                    arr.eval();
                    arr
                }
                pmetal_gguf::GgmlType::Bf16 => {
                    let arr = Array::from_slice(&floats, &shape).as_dtype(Dtype::Bfloat16.as_i32());
                    arr.eval();
                    arr
                }
                _ if shape.len() == 2 || shape.len() == 3 => {
                    let arr = Array::from_slice(&floats, &shape).as_dtype(Dtype::Bfloat16.as_i32());
                    arr.eval();
                    if shape.len() == 2 {
                        quantized_dtypes.insert(hf_name.clone(), tensor_info.dtype);
                    }
                    arr
                }
                _ => Array::from_slice(&floats, &shape),
            };
            weights.insert(hf_name, array);
        }

        Ok(GgufLoadedWeights {
            weights,
            packed,
            quantized_dtypes,
        })
    }

    /// Load a GGUF checkpoint into HuggingFace-named tensors, preserving native
    /// precision (`F32`/`F16`/`BF16`) and returning the original [`pmetal_gguf::GgmlType`]
    /// of each quantized 2D tensor so callers can repack at matching bit-width.
    #[allow(clippy::type_complexity)]
    pub fn load_gguf_with_quant_dtypes(
        path: impl AsRef<Path>,
    ) -> Result<
        (
            HashMap<String, Array>,
            HashMap<String, pmetal_gguf::GgmlType>,
        ),
        WeightFormatError,
    > {
        let path = path.as_ref();

        let gguf_path = resolve_gguf_path(path)?;

        // Map the model (any shard of a split set opens the whole set); tensor
        // bytes are borrowed from the mapping rather than read into buffers.
        let model = pmetal_gguf::GgufModel::open(&gguf_path)
            .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;
        let gemma = GemmaGguf::of(model.architecture());

        let mut weights = HashMap::new();
        let mut quantized_tensors = HashMap::new();

        // Load and dequantize each tensor, in on-disk order
        let tensor_names: Vec<String> = model
            .tensors_in_disk_order()
            .into_iter()
            .map(|info| info.name.clone())
            .collect();

        for tensor_name in tensor_names {
            let tensor_info = model.tensor_info(&tensor_name).ok_or_else(|| {
                WeightFormatError::Gguf(format!("Tensor not found: {}", tensor_name))
            })?;

            // Check if dequantization is supported
            if !pmetal_gguf::dequant::is_supported(tensor_info.dtype) {
                tracing::warn!(
                    "Skipping tensor {} with unsupported dtype {:?}",
                    tensor_name,
                    tensor_info.dtype
                );
                continue;
            }

            // Get shape for dequantization
            let shape = gguf_shape_to_i32(&tensor_info.dimensions, &tensor_name)?;

            let data = model
                .tensor_data(&tensor_name)
                .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;

            // Dequantize to f32
            let mut floats = pmetal_gguf::dequant::dequantize(data, tensor_info.dtype, &shape)
                .map_err(|e| WeightFormatError::Dequant(e.to_string()))?;

            // Map GGUF tensor name to HuggingFace format
            let hf_name = if model.architecture() == Some("lfm3") {
                Self::gguf_to_hf_name_lfm3(&tensor_name)
            } else {
                match gemma {
                    Some(GemmaGguf::PrePostNorm | GemmaGguf::Gemma4) => {
                        Self::gguf_to_hf_name_gemma(&tensor_name)
                    }
                    _ => Self::gguf_to_hf_name(&tensor_name),
                }
            };
            if gemma.is_some_and(GemmaGguf::norms_include_the_offset)
                && hf_name.ends_with("norm.weight")
            {
                for value in &mut floats {
                    *value -= 1.0;
                }
            }

            // Preserve native float precision and downcast quantized 2D weights
            // to BF16 (evaluated eagerly so temporary F32 arrays free immediately).
            let array = match tensor_info.dtype {
                pmetal_gguf::GgmlType::F32 => Array::from_slice(&floats, &shape),
                pmetal_gguf::GgmlType::F16 => {
                    let arr = Array::from_slice(&floats, &shape).as_dtype(Dtype::Float16.as_i32());
                    arr.eval();
                    arr
                }
                pmetal_gguf::GgmlType::Bf16 => {
                    let arr = Array::from_slice(&floats, &shape).as_dtype(Dtype::Bfloat16.as_i32());
                    arr.eval();
                    arr
                }
                _ if shape.len() == 2 || shape.len() == 3 => {
                    let arr = Array::from_slice(&floats, &shape).as_dtype(Dtype::Bfloat16.as_i32());
                    arr.eval();
                    if shape.len() == 2 {
                        quantized_tensors.insert(hf_name.clone(), tensor_info.dtype);
                    }
                    arr
                }
                _ => Array::from_slice(&floats, &shape),
            };
            weights.insert(hf_name, array);
        }

        Ok((weights, quantized_tensors))
    }

    /// Load a GGUF checkpoint into HuggingFace-named tensors, preserving native
    /// precision (`F32`/`F16`/`BF16`) and converting quantized 2D weights to
    /// `BF16` instead of keeping everything as `F32`.
    ///
    /// Returns `(weights, quantized_tensor_names)` where `quantized_tensor_names`
    /// records the 2D quantized weights eligible for packed inference.
    pub fn load_gguf_with_quantized_set(
        path: impl AsRef<Path>,
    ) -> Result<(HashMap<String, Array>, HashSet<String>), WeightFormatError> {
        let (weights, dtypes) = Self::load_gguf_with_quant_dtypes(path)?;
        Ok((weights, dtypes.into_keys().collect()))
    }

    /// Load a GGUF checkpoint and map tensor names to HuggingFace format.
    ///
    /// The tensors come out as the Hugging Face checkpoint of the same model
    /// holds them, so the conventions the GGUF architecture writes differently
    /// are undone here: Gemma's tensor names for Gemma 2 and 3 and its norm
    /// weights, which a GGUF stores with the 1 the model adds already applied.
    pub fn load_gguf(path: impl AsRef<Path>) -> Result<HashMap<String, Array>, WeightFormatError> {
        Self::load_gguf_with_quantized_set(path).map(|(weights, _)| weights)
    }

    /// Map GGUF tensor name to HuggingFace format.
    ///
    /// GGUF uses names like `blk.0.attn_q.weight`
    /// HuggingFace uses names like `model.layers.0.self_attn.q_proj.weight`
    ///
    /// See [`crate::gguf_key_map::gguf_to_hf_name`].
    pub fn gguf_to_hf_name(gguf_name: &str) -> String {
        crate::gguf_key_map::gguf_to_hf_name(gguf_name)
    }

    /// Map a Gemma 2 / Gemma 3 / Gemma 4 GGUF tensor name to HuggingFace
    /// format, where `ffn_norm` is the *pre*-feedforward norm.
    ///
    /// See [`crate::gguf_key_map::gguf_to_hf_name_gemma`].
    pub fn gguf_to_hf_name_gemma(gguf_name: &str) -> String {
        crate::gguf_key_map::gguf_to_hf_name_gemma(gguf_name)
    }

    /// Map an LFM3 GGUF tensor name to `Lfm3ForCausalLM` HuggingFace format.
    ///
    /// See [`crate::gguf_key_map::gguf_to_hf_name_lfm3`].
    pub fn gguf_to_hf_name_lfm3(gguf_name: &str) -> String {
        crate::gguf_key_map::gguf_to_hf_name_lfm3(gguf_name)
    }

    /// Map HuggingFace tensor names to GGUF naming.
    ///
    /// HuggingFace uses names like `model.layers.0.self_attn.q_proj.weight`;
    /// GGUF uses names like `blk.0.attn_q.weight`.
    ///
    /// See [`crate::gguf_key_map::hf_to_gguf_name`].
    pub fn hf_to_gguf_name(hf_name: &str) -> String {
        crate::gguf_key_map::hf_to_gguf_name(hf_name)
    }

    /// [`hf_to_gguf_name`](Self::hf_to_gguf_name) for Gemma 2, 3 and 4, the
    /// inverse of [`gguf_to_hf_name_gemma`](Self::gguf_to_hf_name_gemma).
    ///
    /// See [`crate::gguf_key_map::hf_to_gguf_name_gemma`].
    pub fn hf_to_gguf_name_gemma(hf_name: &str) -> String {
        crate::gguf_key_map::hf_to_gguf_name_gemma(hf_name)
    }
}

/// Configuration extracted from GGUF metadata.
///
/// GGUF stores model config in metadata with architecture prefix, e.g.,
/// `llama.embedding_length`, `llama.block_count`, etc.
#[derive(Debug, Clone, Default)]
pub struct GgufModelConfig {
    /// Model architecture (e.g., "llama", "qwen2", "mistral")
    pub architecture: String,
    /// Hidden size / embedding dimension
    pub hidden_size: i32,
    /// Number of transformer layers
    pub num_hidden_layers: i32,
    /// Number of attention heads
    pub num_attention_heads: i32,
    /// Number of key-value heads (for GQA)
    pub num_kv_heads: Option<i32>,
    /// Intermediate (FFN) size
    pub intermediate_size: i32,
    /// Vocabulary size
    pub vocab_size: i32,
    /// RMS norm epsilon
    pub rms_norm_eps: f32,
    /// RoPE theta (frequency base)
    pub rope_theta: f32,
    /// Maximum sequence length
    pub max_position_embeddings: i32,
    /// Head dimension (if specified)
    pub head_dim: Option<i32>,
    /// Channels the rotation spans (`rope.dimension_count`): the head for a
    /// full-rotary model, a fraction of it for Phi-4-mini's partial one.
    pub rope_dimension_count: Option<i32>,
    /// The pretraining context the scaled frequencies are defined against
    /// (`rope.scaling.original_context_length`).
    pub original_context_length: Option<i32>,
    /// RoPE scaling in the `rope_scaling` dict form a `config.json` states it:
    /// from the file's `rope.scaling.*` metadata, or the `rope_freqs` tensor
    /// ([`set_rope_frequency_factors`](Self::set_rope_frequency_factors)).
    pub rope_scaling: Option<serde_json::Value>,
    /// Sliding-window width of the local-attention layers (Gemma 2 and 3).
    pub sliding_window: Option<i32>,
    /// RoPE base of the sliding-window layers (Gemma 3).
    pub rope_local_base_freq: Option<f32>,
    /// `tanh` cap on the attention scores (Gemma 2).
    pub attn_logit_softcapping: Option<f32>,
    /// `tanh` cap on the output logits (Gemma 2).
    pub final_logit_softcapping: Option<f32>,
    /// Number of routed experts per MoE layer (`expert_count`).
    pub num_experts: Option<i32>,
    /// Active experts routed per token (`expert_used_count`).
    pub num_experts_per_tok: Option<i32>,
    /// Per-expert FFN width (`expert_feed_forward_length`).
    pub moe_intermediate_size: Option<i32>,
    /// Number of always-active shared experts (`expert_shared_count`).
    pub n_shared_experts: Option<i32>,
    /// Shared expert FFN width (`expert_shared_feed_forward_length`).
    pub shared_expert_intermediate_size: Option<i32>,
    /// Leading dense layers before MoE begins (`leading_dense_block_count`).
    pub first_k_dense_replace: Option<i32>,
    /// Routed expert scaling factor (`expert_weights_scale`).
    pub routed_scaling_factor: Option<f32>,
    /// Whether top-k expert probabilities are normalized (`expert_weights_norm`).
    pub norm_topk_prob: Option<bool>,
    /// MLA query LoRA rank (`attention.q_lora_rank`).
    pub q_lora_rank: Option<i32>,
    /// MLA KV LoRA rank (`attention.kv_lora_rank`).
    pub kv_lora_rank: Option<i32>,
    /// MLA key/value head dims (`attention.key_length_mla`, `attention.value_length_mla`).
    pub key_length_mla: Option<i32>,
    pub value_length_mla: Option<i32>,
    /// Full-attention layer interval for hybrid GDN models.
    pub full_attention_interval: Option<i32>,
    /// GDN / SSM parameters.
    pub ssm_conv_kernel: Option<i32>,
    pub ssm_state_size: Option<i32>,
    pub ssm_group_count: Option<i32>,
    pub ssm_time_step_rank: Option<i32>,
    pub ssm_inner_size: Option<i32>,
    /// Per-layer KV head count (`attention.head_count_kv` array; e.g. LFM3/Gemma 4).
    pub num_kv_heads_per_layer: Option<Vec<i32>>,
    /// Per-layer sliding-window boolean pattern (`attention.sliding_window_pattern`).
    pub sliding_window_pattern: Option<Vec<bool>>,
    /// LFM3 short-conv kernel width (`shortconv.l_cache`).
    pub shortconv_l_cache: Option<i32>,
}

impl GgufModelConfig {
    /// Apply the GGUF `rope_freqs` tensor, the per-frequency divisors a
    /// converter precomputes for Llama 3.x's banded scaling.
    ///
    /// The tensor replaces what the file's scaling metadata says; a file that
    /// states a scaling of its own as well would have two to apply, and gets an
    /// error rather than one of them.
    pub fn set_rope_frequency_factors(&mut self, factors: &[f32]) -> Result<(), WeightFormatError> {
        self.rope_scaling = Some(pmetal_gguf::config::frequency_factors_scaling(
            self.rope_scaling.as_ref(),
            factors,
        )?);
        Ok(())
    }

    /// Resolve a GGUF path (file or directory) and extract its model config
    /// from metadata. Keeps GGUF path resolution encapsulated in this module
    /// so callers (e.g. the inference dispatcher) need only a path.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, WeightFormatError> {
        let gguf_path = resolve_gguf_path(path.as_ref())?;
        let model = pmetal_gguf::GgufModel::open(&gguf_path)
            .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;
        Self::from_gguf(model.metadata_content())
    }

    /// Extract config from GGUF metadata.
    ///
    /// The parameters are read by [`pmetal_gguf::config::GgufArchConfig`], which
    /// the generated `config.json` is written from as well; this adds what
    /// loading a model needs on top: the parameters every architecture has to
    /// state (an error when the file leaves one out), and a default for the
    /// ones with a conventional value. The vocabulary has none: a file that
    /// does not say how large it is cannot be loaded as a guess.
    pub fn from_gguf(content: &pmetal_gguf::GgufContent) -> Result<Self, WeightFormatError> {
        let arch = pmetal_gguf::config::GgufArchConfig::from_gguf(content)?;
        let required = |value: Option<u32>, key: &str| -> Result<i32, WeightFormatError> {
            value.and_then(|v| i32::try_from(v).ok()).ok_or_else(|| {
                WeightFormatError::Gguf(format!("{}.{key} not found", arch.architecture))
            })
        };
        let as_i32 = |value: Option<u32>| value.and_then(|v| i32::try_from(v).ok());

        let intermediate_size = arch
            .intermediate_size
            .or(arch.expert_feed_forward_length)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| {
                WeightFormatError::Gguf(format!(
                    "{}.feed_forward_length not found",
                    arch.architecture
                ))
            })?;

        Ok(Self {
            hidden_size: required(arch.hidden_size, "embedding_length")?,
            num_hidden_layers: required(arch.num_hidden_layers, "block_count")?,
            num_attention_heads: required(arch.num_attention_heads, "attention.head_count")?,
            intermediate_size,
            // No tokenizer, no `vocab_size`, no embedding to count rows of: the
            // size is unknown, and 32000 would be somebody else's.
            vocab_size: required(arch.vocab_size, "vocab_size")?,
            num_kv_heads: as_i32(arch.num_key_value_heads),
            rms_norm_eps: arch.rms_norm_eps.map_or(1e-5, |v| v as f32),
            rope_theta: arch.rope_theta.map_or(10000.0, |v| v as f32),
            max_position_embeddings: as_i32(arch.max_position_embeddings).unwrap_or(4096),
            head_dim: as_i32(arch.head_dim),
            rope_dimension_count: as_i32(arch.rope_dimension_count),
            original_context_length: as_i32(arch.original_context_length),
            rope_scaling: arch.rope_scaling,
            sliding_window: as_i32(arch.sliding_window),
            rope_local_base_freq: arch.rope_theta_swa.map(|v| v as f32),
            attn_logit_softcapping: arch.attn_logit_softcapping.map(|v| v as f32),
            final_logit_softcapping: arch.final_logit_softcapping.map(|v| v as f32),
            num_experts: as_i32(arch.num_experts),
            num_experts_per_tok: as_i32(arch.num_experts_per_tok),
            moe_intermediate_size: as_i32(arch.expert_feed_forward_length),
            n_shared_experts: as_i32(arch.expert_shared_count),
            shared_expert_intermediate_size: as_i32(arch.expert_shared_feed_forward_length),
            first_k_dense_replace: as_i32(arch.leading_dense_block_count),
            routed_scaling_factor: arch.expert_weights_scale.map(|v| v as f32),
            norm_topk_prob: arch.expert_weights_norm,
            q_lora_rank: as_i32(arch.attention_q_lora_rank),
            kv_lora_rank: as_i32(arch.attention_kv_lora_rank),
            key_length_mla: as_i32(arch.attention_key_length_mla),
            value_length_mla: as_i32(arch.attention_value_length_mla),
            full_attention_interval: as_i32(arch.full_attention_interval),
            ssm_conv_kernel: as_i32(arch.ssm_conv_kernel),
            ssm_state_size: as_i32(arch.ssm_state_size),
            ssm_group_count: as_i32(arch.ssm_group_count),
            ssm_time_step_rank: as_i32(arch.ssm_time_step_rank),
            ssm_inner_size: as_i32(arch.ssm_inner_size),
            num_kv_heads_per_layer: arch.num_key_value_heads_per_layer.map(|vals| {
                vals.into_iter()
                    .filter_map(|v| i32::try_from(v).ok())
                    .collect()
            }),
            sliding_window_pattern: arch.sliding_window_pattern,
            shortconv_l_cache: as_i32(arch.shortconv_l_cache),
            architecture: arch.architecture,
        })
    }

    /// Convert to Llama config.
    pub fn to_llama_config(&self) -> crate::architectures::llama::LlamaConfig {
        crate::architectures::llama::LlamaConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to Qwen3 config.
    pub fn to_qwen3_config(&self) -> crate::architectures::qwen3::Qwen3Config {
        // Qwen3 requires head_dim as i32, compute if not provided
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads);
        crate::architectures::qwen3::Qwen3Config {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to Qwen2 config.
    pub fn to_qwen2_config(&self) -> crate::architectures::qwen2::Qwen2Config {
        crate::architectures::qwen2::Qwen2Config {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            // Passed through rather than derived here: `Qwen2Config` resolves
            // an absent `head_dim` the same way, and one owner of that rule is
            // enough.
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Complete a Phi-3 LongRoPE scaling with the `rope_factors_short` and
    /// `rope_factors_long` tensors the converter writes beside the weights.
    ///
    /// A model with neither has no scaling to complete; one tensor without the
    /// other is an error.
    pub fn set_longrope_factors(
        &mut self,
        short: Option<&[f32]>,
        long: Option<&[f32]>,
    ) -> Result<(), WeightFormatError> {
        let original = self
            .original_context_length
            .and_then(|v| u32::try_from(v).ok());
        if let Some(scaling) = pmetal_gguf::config::longrope_scaling(short, long, original)? {
            self.rope_scaling = Some(scaling);
        }
        Ok(())
    }

    /// Convert to Phi-3 / Phi-4-mini config.
    ///
    /// `rope.dimension_count` is the rotated width, so the head is
    /// `hidden / heads` and the partial rotary factor their ratio.
    pub fn to_phi_config(&self) -> crate::architectures::phi::PhiConfig {
        let head_dim = (self.hidden_size / self.num_attention_heads.max(1)).max(1);
        let rope_dim = self.rope_dimension_count.unwrap_or(head_dim);
        crate::architectures::phi::PhiConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads.unwrap_or(self.num_attention_heads),
            max_position_embeddings: self.max_position_embeddings,
            rope_theta: self.rope_theta,
            partial_rotary_factor: rope_dim as f32 / head_dim as f32,
            rms_norm_eps: self.rms_norm_eps,
            original_max_position_embeddings: self.original_context_length,
            rope_scaling: self.rope_scaling.clone(),
            ..crate::architectures::phi::PhiConfig::phi3_mini()
        }
    }

    /// Convert to a Gemma 1, 2 or 3 config.
    ///
    /// The generation is the file's `general.architecture`. The attention
    /// scale is the one thing a GGUF leaves out: `query_pre_attn_scalar` is
    /// the head width, except for the two 27B models, which use
    /// `hidden / heads` (the engines that read GGUF infer it from the layer
    /// count the same way, since the file does not say).
    pub fn to_gemma_config(&self) -> crate::architectures::gemma::GemmaConfig {
        let is_gemma2 = self.architecture == "gemma2";
        let is_gemma3 = self.architecture == "gemma3";
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1));
        let wide_attention = (is_gemma2 && self.num_hidden_layers == 46)
            || (is_gemma3 && self.num_hidden_layers == 62);
        let query_pre_attn_scalar = (is_gemma2 || is_gemma3).then(|| {
            if wide_attention {
                self.hidden_size / self.num_attention_heads.max(1)
            } else {
                head_dim
            }
        });
        crate::architectures::gemma::GemmaConfig {
            model_type: self.architecture.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: Some(head_dim),
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            hidden_act: "gelu_pytorch_tanh".to_string(),
            attn_logit_softcapping: self.attn_logit_softcapping,
            final_logit_softcapping: self.final_logit_softcapping,
            query_pre_attn_scalar,
            sliding_window: self.sliding_window,
            rope_local_base_freq: self.rope_local_base_freq,
            is_gemma2,
            is_gemma3,
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to Mistral config.
    pub fn to_mistral_config(&self) -> crate::architectures::mistral::MistralConfig {
        crate::architectures::mistral::MistralConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to Mixtral MoE config.
    pub fn to_mixtral_config(&self) -> crate::architectures::mixtral::MixtralConfig {
        crate::architectures::mixtral::MixtralConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_intermediate_size.unwrap_or(self.intermediate_size),
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            sliding_window: self.sliding_window,
            num_local_experts: self.num_experts.unwrap_or(8),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(2),
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to OLMoE config.
    pub fn to_olmoe_config(&self) -> crate::architectures::olmoe::OlmoeConfig {
        crate::architectures::olmoe::OlmoeConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_intermediate_size.unwrap_or(self.intermediate_size),
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            num_experts: self.num_experts.unwrap_or(64),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(8),
            norm_topk_prob: self.norm_topk_prob.unwrap_or(false),
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to Qwen3-MoE config.
    pub fn to_qwen3_moe_config(&self) -> crate::architectures::qwen3_moe::Qwen3MoEConfig {
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1));
        crate::architectures::qwen3_moe::Qwen3MoEConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            num_experts: self.num_experts.unwrap_or(128),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(8),
            norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to GLM-4.5 MoE config.
    pub fn to_glm4_moe_config(&self) -> crate::architectures::glm4_moe::Glm4MoeConfig {
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1));
        let partial_rotary_factor = self
            .rope_dimension_count
            .map(|r| r as f32 / head_dim.max(1) as f32)
            .unwrap_or(0.5);
        crate::architectures::glm4_moe::Glm4MoeConfig {
            model_type: self.architecture.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: Some(head_dim),
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            partial_rotary_factor,
            n_routed_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(8),
            n_shared_experts: self.n_shared_experts,
            first_k_dense_replace: self.first_k_dense_replace.unwrap_or(1),
            norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
            routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to DeepSeek V2/V3 config.
    pub fn to_deepseek_config(&self) -> crate::architectures::deepseek::DeepSeekConfig {
        let qk_rope_head_dim = self.rope_dimension_count.unwrap_or(64);
        let key_len = self.key_length_mla.unwrap_or(192);
        let qk_nope_head_dim = (key_len - qk_rope_head_dim).max(0);
        let v_head_dim = self.value_length_mla.unwrap_or(128);
        crate::architectures::deepseek::DeepSeekConfig {
            model_type: if self.q_lora_rank.is_some() {
                "deepseek_v3".to_string()
            } else {
                "deepseek_v2".to_string()
            },
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size.unwrap_or(self.intermediate_size),
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            n_shared_experts: self.n_shared_experts,
            n_routed_experts: self.num_experts,
            routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
            kv_lora_rank: self.kv_lora_rank.unwrap_or(512),
            q_lora_rank: self.q_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            qk_nope_head_dim,
            norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(6),
            first_k_dense_replace: self.first_k_dense_replace.unwrap_or(1),
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            ..Default::default()
        }
    }

    /// Convert to Qwen 3.5 / 3.6 (`qwen3_next`) hybrid config.
    pub fn to_qwen3_next_config(&self) -> crate::architectures::qwen3_next::Qwen3NextConfig {
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1));
        let partial_rotary_factor = self
            .rope_dimension_count
            .map(|r| r as f32 / head_dim.max(1) as f32)
            .unwrap_or(0.25);
        let linear_num_key_heads = self.ssm_group_count.unwrap_or(4);
        let linear_num_value_heads = self.ssm_time_step_rank.unwrap_or(8);
        let linear_key_head_dim = self.ssm_state_size.unwrap_or(128);
        let linear_value_head_dim = self
            .ssm_inner_size
            .map(|inner| inner / linear_num_value_heads.max(1))
            .unwrap_or(128);
        crate::architectures::qwen3_next::Qwen3NextConfig {
            model_type: self.architecture.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: Some(head_dim),
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            linear_num_value_heads,
            linear_num_key_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim: self.ssm_conv_kernel.unwrap_or(4),
            full_attention_interval: self.full_attention_interval.unwrap_or(4),
            num_experts: self.num_experts.unwrap_or(0),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(0),
            moe_intermediate_size: self.moe_intermediate_size.unwrap_or(0),
            shared_expert_intermediate_size: self.shared_expert_intermediate_size.unwrap_or(0),
            norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
            partial_rotary_factor,
            ..Default::default()
        }
    }

    /// Convert to LFM3 hybrid short-conv + attention config.
    pub fn to_lfm3_config(&self) -> crate::architectures::lfm3::Lfm3Config {
        let num_layers = self.num_hidden_layers.max(0) as usize;
        let layer_types = self
            .num_kv_heads_per_layer
            .as_ref()
            .filter(|kvs| kvs.len() == num_layers)
            .map(|kvs| {
                kvs.iter()
                    .enumerate()
                    .map(|(i, &kv)| {
                        if kv == 0 {
                            "conv".to_string()
                        } else if self
                            .sliding_window_pattern
                            .as_ref()
                            .and_then(|p| p.get(i))
                            .copied()
                            .unwrap_or(false)
                        {
                            "sliding_attention".to_string()
                        } else {
                            "full_attention".to_string()
                        }
                    })
                    .collect()
            });
        let num_key_value_heads = self.num_kv_heads.or_else(|| {
            self.num_kv_heads_per_layer
                .as_ref()
                .and_then(|v| v.iter().copied().find(|&k| k > 0))
        });
        let full_entry = match &self.rope_scaling {
            Some(rs)
                if rs.get("rope_type").and_then(|v| v.as_str()) == Some("frequency_factors") =>
            {
                let mut obj = rs.clone();
                if let Some(map) = obj.as_object_mut() {
                    map.insert("rope_theta".to_string(), serde_json::json!(self.rope_theta));
                }
                obj
            }
            Some(rs) => {
                let mut obj = rs.clone();
                if let Some(map) = obj.as_object_mut() {
                    map.entry("rope_theta")
                        .or_insert_with(|| serde_json::json!(self.rope_theta));
                    map.entry("partial_rotary_factor")
                        .or_insert_with(|| serde_json::json!(0.5));
                }
                obj
            }
            None => serde_json::json!({
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": 0.5,
            }),
        };
        let swa_entry = serde_json::json!({
            "rope_type": "default",
            "rope_theta": self.rope_local_base_freq.unwrap_or(10_000.0),
            "partial_rotary_factor": 1.0,
        });
        let rope_parameters = serde_json::json!({
            "full_attention": full_entry,
            "sliding_attention": swa_entry,
        });
        crate::architectures::lfm3::Lfm3Config {
            model_type: "lfm3".to_string(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            norm_eps: self.rms_norm_eps,
            tie_word_embeddings: true,
            conv_bias: false,
            conv_l_cache: self.shortconv_l_cache.or(self.ssm_conv_kernel).unwrap_or(7),
            layer_types,
            sliding_window: self.sliding_window,
            use_sandwich_norm: true,
            rope_parameters: Some(rope_parameters),
            rope_theta: Some(self.rope_theta),
        }
    }

    /// Convert to LFM2 / LFM2-MoE hybrid short-conv + attention config.
    pub fn to_lfm2_moe_config(&self) -> crate::architectures::lfm2_moe::Lfm2MoeConfig {
        crate::architectures::lfm2_moe::Lfm2MoeConfig {
            model_type: self.architecture.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size.unwrap_or(self.intermediate_size),
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            rope_parameters: None,
            conv_bias: false,
            conv_l_cache: self.ssm_conv_kernel.unwrap_or(3),
            layer_types: None,
            full_attn_idxs: None,
            sliding_window: self.sliding_window,
            num_experts: self.num_experts.unwrap_or(0),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(0),
            num_dense_layers: self.first_k_dense_replace.unwrap_or(0),
            use_expert_bias: true,
            norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
            routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
            use_qk_norm: true,
            tie_word_embeddings: true,
        }
    }

    /// Convert to Nemotron-H Mamba-2/Attention/MoE hybrid config.
    pub fn to_nemotron_h_config(&self) -> crate::architectures::nemotron_h::NemotronHConfig {
        let mamba_num_heads = self.ssm_time_step_rank.unwrap_or(64);
        let mamba_head_dim = self
            .ssm_inner_size
            .map(|inner| (inner / mamba_num_heads.max(1)).max(1))
            .unwrap_or(64);
        crate::architectures::nemotron_h::NemotronHConfig {
            model_type: "nemotron_h".to_string(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            max_position_embeddings: self.max_position_embeddings,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads.unwrap_or(self.num_attention_heads),
            attention_bias: false,
            head_dim: self.head_dim,
            legacy_head_dim: None,
            mamba_num_heads,
            mamba_head_dim,
            ssm_state_size: self.ssm_state_size.unwrap_or(128),
            conv_kernel: self.ssm_conv_kernel.unwrap_or(4),
            n_groups: self.ssm_group_count.unwrap_or(8),
            chunk_size: 128,
            time_step_limit: (0.0, f32::INFINITY),
            time_step_min: None,
            time_step_max: None,
            mlp_bias: false,
            mlp_hidden_act: "relu2".to_string(),
            layer_norm_epsilon: Some(self.rms_norm_eps),
            norm_eps: Some(self.rms_norm_eps),
            use_bias: false,
            use_conv_bias: true,
            tie_word_embeddings: false,
            hybrid_override_pattern: None,
            layers_block_type: None,
            moe_intermediate_size: self.moe_intermediate_size,
            moe_shared_expert_intermediate_size: self.shared_expert_intermediate_size,
            moe_latent_size: None,
            n_group: None,
            n_routed_experts: self.num_experts,
            n_shared_experts: self.n_shared_experts,
            topk_group: None,
            num_experts_per_tok: self.num_experts_per_tok,
            norm_topk_prob: self.norm_topk_prob,
            routed_scaling_factor: self.routed_scaling_factor,
            rope_theta: self.rope_theta,
        }
    }

    /// Convert to IBM Granite (dense / MoE / hybrid) config.
    pub fn to_granite_config(&self) -> crate::architectures::granite::GraniteConfig {
        let model_type = if self.ssm_state_size.is_some() {
            "granitemoehybrid"
        } else if self.num_experts.unwrap_or(0) > 0 {
            if self.n_shared_experts.unwrap_or(0) > 0 {
                "granitemoeshared"
            } else {
                "granitemoe"
            }
        } else {
            "granite"
        };
        crate::architectures::granite::GraniteConfig {
            model_type: model_type.to_string(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads.unwrap_or(self.num_attention_heads),
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rope_theta: self.rope_theta,
            rope_parameters: None,
            rope_scaling: self.rope_scaling.clone(),
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: false,
            hidden_act: "silu".to_string(),
            attention_bias: false,
            mlp_bias: false,
            attention_multiplier: None,
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            logits_scaling: 1.0,
            num_local_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            shared_intermediate_size: self.shared_expert_intermediate_size,
            position_embedding_type: None,
            layer_types: None,
            mamba_n_heads: self.ssm_time_step_rank.unwrap_or(128),
            mamba_n_groups: self.ssm_group_count.unwrap_or(1),
            mamba_d_state: self.ssm_state_size.unwrap_or(256),
            mamba_d_head: None,
            mamba_d_conv: self.ssm_conv_kernel.unwrap_or(4),
            mamba_expand: 2,
            mamba_chunk_size: 256,
            mamba_conv_bias: true,
            mamba_proj_bias: false,
            time_step_limit: None,
        }
    }

    /// Convert to Cohere Command R / Command R+ / Cohere2 config.
    pub fn to_cohere_config(&self) -> crate::architectures::cohere::CohereConfig {
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1));
        crate::architectures::cohere::CohereConfig {
            model_type: if self.architecture == "cohere2" {
                "cohere2".to_string()
            } else {
                "cohere".to_string()
            },
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rope_theta: self.rope_theta,
            layer_norm_eps: self.rms_norm_eps,
            logit_scale: 0.0625,
            tie_word_embeddings: true,
            use_qk_norm: false,
            sliding_window: self.sliding_window,
            layer_types: Vec::new(),
            rope_scaling: self.rope_scaling.clone(),
            rope_parameters: None,
        }
    }

    /// Convert to Llama 4 text MoE config.
    pub fn to_llama4_config(&self) -> crate::architectures::llama4::Llama4TextConfig {
        let head_dim = self
            .head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1));
        crate::architectures::llama4::Llama4TextConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_intermediate_size.unwrap_or(self.intermediate_size),
            intermediate_size_mlp: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            max_position_embeddings: self.max_position_embeddings,
            tie_word_embeddings: false,
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(1),
            num_local_experts: self.num_experts.unwrap_or(16),
            interleave_moe_layer_step: 1,
            moe_layers: None,
            no_rope_layer_interval: 4,
            no_rope_layers: None,
            attention_chunk_size: 8192,
            use_qk_norm: true,
            attn_temperature_tuning: true,
            floor_scale: 8192,
            attn_scale: 0.1,
            router_aux_loss_coef: 0.001,
            rope_scaling: self.rope_scaling.clone(),
            rope_parameters: None,
        }
    }

    /// Convert to Kimi-Linear hybrid KDA/MLA/MoE config.
    pub fn to_kimi_linear_config(
        &self,
    ) -> Result<crate::architectures::kimi_linear::KimiLinearConfig, WeightFormatError> {
        let val = serde_json::json!({
            "model_type": "kimi_linear",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "moe_intermediate_size": self.moe_intermediate_size.unwrap_or(self.intermediate_size),
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_kv_heads,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "kv_lora_rank": self.kv_lora_rank.unwrap_or(512),
            "q_lora_rank": self.q_lora_rank,
            "qk_rope_head_dim": self.rope_dimension_count.unwrap_or(64),
            "n_routed_experts": self.num_experts,
            "n_shared_experts": self.n_shared_experts,
            "num_experts_per_tok": self.num_experts_per_tok.unwrap_or(1),
            "routed_scaling_factor": self.routed_scaling_factor.unwrap_or(1.0),
            "norm_topk_prob": self.norm_topk_prob.unwrap_or(true),
            "first_k_dense_replace": self.first_k_dense_replace.unwrap_or(0),
            "full_attention_interval": self.full_attention_interval.unwrap_or(4).max(1) as usize,
        });
        serde_json::from_value(val).map_err(|e| WeightFormatError::Json(Box::new(e)))
    }

    /// Convert to MiniMax-M3 hybrid lightning/GQA MoE config.
    pub fn to_minimax_m3_config(
        &self,
    ) -> Result<crate::architectures::minimax_m3::MiniMaxM3Config, WeightFormatError> {
        let val = serde_json::json!({
            "model_type": "minimax_m3",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "num_local_experts": self.num_experts.unwrap_or(8),
            "num_experts_per_tok": self.num_experts_per_tok.unwrap_or(2),
            "n_shared_experts": self.n_shared_experts.unwrap_or(0),
            "first_k_dense_replace": self.first_k_dense_replace.unwrap_or(0),
            "norm_topk_prob": self.norm_topk_prob.unwrap_or(true),
            "routed_scaling_factor": self.routed_scaling_factor.unwrap_or(1.0),
        });
        serde_json::from_value(val).map_err(|e| WeightFormatError::Json(Box::new(e)))
    }
}

/// Remap GGUF-mapped MoE tensor names (`mlp.experts.*` / `mlp.shared_expert.*`)
/// into the `switch_mlp` / `block_sparse_moe` / `shared_experts` names expected
/// by PMetal's MoE architectures.
pub fn remap_gguf_moe_weights(
    arch: crate::dispatcher::ModelArchitecture,
    weights: &mut HashMap<String, Array>,
) {
    use crate::dispatcher::ModelArchitecture;
    let is_mixtral = arch == ModelArchitecture::Mixtral;
    let plural_shared = matches!(
        arch,
        ModelArchitecture::Glm4Moe | ModelArchitecture::DeepSeek
    );
    let renames: Vec<(String, String)> = weights
        .keys()
        .filter_map(|k| {
            let (prefix, rest) = k.split_once(".mlp.")?;
            let mapped = match rest {
                "experts.gate_proj.weight" => {
                    if is_mixtral {
                        format!("{prefix}.block_sparse_moe.switch_mlp.gate_proj.weight")
                    } else {
                        format!("{prefix}.mlp.switch_mlp.gate_proj.weight")
                    }
                }
                "experts.up_proj.weight" => {
                    if is_mixtral {
                        format!("{prefix}.block_sparse_moe.switch_mlp.up_proj.weight")
                    } else {
                        format!("{prefix}.mlp.switch_mlp.up_proj.weight")
                    }
                }
                "experts.down_proj.weight" => {
                    if is_mixtral {
                        format!("{prefix}.block_sparse_moe.switch_mlp.down_proj.weight")
                    } else {
                        format!("{prefix}.mlp.switch_mlp.down_proj.weight")
                    }
                }
                "gate.weight" if is_mixtral => {
                    format!("{prefix}.block_sparse_moe.gate.weight")
                }
                other if plural_shared && other.starts_with("shared_expert.") => {
                    format!(
                        "{prefix}.mlp.shared_experts.{}",
                        &other["shared_expert.".len()..]
                    )
                }
                _ => return None,
            };
            Some((k.clone(), mapped))
        })
        .collect();

    for (from, to) in renames {
        if let Some(arr) = weights.remove(&from) {
            weights.insert(to, arr);
        }
    }
}

/// Remap GGUF Gated DeltaNet (`ssm_*` / `attn_qkv_gate`) tensors for
/// [`Qwen3NextForCausalLM`](crate::architectures::qwen3_next::Qwen3NextForCausalLM),
/// reusing [`crate::architectures::qwen4_exp::gguf`] V-head unpermutation helpers.
pub fn remap_gguf_qwen3_next_gdn_weights(
    config: &crate::architectures::qwen3_next::Qwen3NextConfig,
    weights: &mut HashMap<String, Array>,
) -> Result<(), WeightFormatError> {
    use crate::architectures::qwen4_exp::gguf::{
        unpermute_v_1d, unpermute_v_cols, unpermute_v_rows,
    };
    use pmetal_runtime::compat::ops;

    let nk = config.linear_num_key_heads;
    let nv = config.linear_num_value_heads;
    if nk <= 0 || nv <= 0 || nv % nk != 0 {
        return Ok(());
    }
    let ratio = nv / nk;
    let kd = config.linear_key_head_dim;
    let vd = config.linear_value_head_dim;

    let keys: Vec<String> = weights.keys().cloned().collect();
    for key in keys {
        let Some((prefix, suffix)) = key.rsplit_once('.') else {
            continue;
        };
        let (layer_prefix, rest) = if let Some(p) = prefix.strip_suffix(".ssm_dt") {
            (p.to_string(), format!("ssm_dt.{suffix}"))
        } else if let Some((p, tail)) = key.split_once(".ssm_") {
            (p.to_string(), format!("ssm_{tail}"))
        } else if let Some(p) = key.strip_suffix(".attn_qkv_gate.weight") {
            (p.to_string(), "attn_qkv_gate.weight".to_string())
        } else if let Some(p) = key.strip_suffix(".attn_qkv.weight") {
            (p.to_string(), "attn_qkv.weight".to_string())
        } else if let Some(p) = key.strip_suffix(".attn_gate.weight") {
            (p.to_string(), "attn_gate.weight".to_string())
        } else {
            continue;
        };

        let Some(arr) = weights.remove(&key) else {
            continue;
        };
        match rest.as_str() {
            "attn_qkv_gate.weight" => {
                let cols = arr.dim(1);
                let qk_dim = 2 * nk * kd;
                let v_dim = nv * vd;
                let qk = arr.slice(&[0, 0], &[qk_dim, cols]);
                let v_gguf = arr.slice(&[qk_dim, 0], &[qk_dim + v_dim, cols]);
                let v = unpermute_v_rows(&v_gguf, nk, ratio, vd);
                let qkv = ops::concatenate_axis(&[&qk, &v], 0);
                let z_gguf = arr.slice(&[qk_dim + v_dim, 0], &[qk_dim + 2 * v_dim, cols]);
                let z = unpermute_v_rows(&z_gguf, nk, ratio, vd);
                weights.insert(
                    format!("{layer_prefix}.linear_attn.in_proj_qkv.weight"),
                    qkv,
                );
                weights.insert(format!("{layer_prefix}.linear_attn.in_proj_z.weight"), z);
            }
            "attn_qkv.weight" => {
                let cols = arr.dim(1);
                let qk_dim = 2 * nk * kd;
                let v_dim = nv * vd;
                let qk = arr.slice(&[0, 0], &[qk_dim, cols]);
                let v_gguf = arr.slice(&[qk_dim, 0], &[qk_dim + v_dim, cols]);
                let v = unpermute_v_rows(&v_gguf, nk, ratio, vd);
                let qkv = ops::concatenate_axis(&[&qk, &v], 0);
                weights.insert(
                    format!("{layer_prefix}.linear_attn.in_proj_qkv.weight"),
                    qkv,
                );
            }
            "attn_gate.weight" => {
                let z = unpermute_v_rows(&arr, nk, ratio, vd);
                weights.insert(format!("{layer_prefix}.linear_attn.in_proj_z.weight"), z);
            }
            "ssm_beta_alpha.weight" => {
                let cols = arr.dim(1);
                let b_gguf = arr.slice(&[0, 0], &[nv, cols]);
                let a_gguf = arr.slice(&[nv, 0], &[2 * nv, cols]);
                weights.insert(
                    format!("{layer_prefix}.linear_attn.in_proj_b.weight"),
                    unpermute_v_rows(&b_gguf, nk, ratio, 1),
                );
                weights.insert(
                    format!("{layer_prefix}.linear_attn.in_proj_a.weight"),
                    unpermute_v_rows(&a_gguf, nk, ratio, 1),
                );
            }
            "ssm_beta.weight" => {
                weights.insert(
                    format!("{layer_prefix}.linear_attn.in_proj_b.weight"),
                    unpermute_v_rows(&arr, nk, ratio, 1),
                );
            }
            "ssm_alpha.weight" => {
                weights.insert(
                    format!("{layer_prefix}.linear_attn.in_proj_a.weight"),
                    unpermute_v_rows(&arr, nk, ratio, 1),
                );
            }
            "ssm_out.weight" => {
                weights.insert(
                    format!("{layer_prefix}.linear_attn.out_proj.weight"),
                    unpermute_v_cols(&arr, nk, ratio, vd),
                );
            }
            "ssm_conv1d.weight" => {
                let qk_dim = 2 * nk * kd;
                let v_dim = nv * vd;
                let k_len = arr.dim(1);
                let qk = arr.slice(&[0, 0], &[qk_dim, k_len]);
                let v_gguf = arr.slice(&[qk_dim, 0], &[qk_dim + v_dim, k_len]);
                let v = unpermute_v_rows(&v_gguf, nk, ratio, vd);
                let conv =
                    ops::concatenate_axis(&[&qk, &v], 0).reshape(&[qk_dim + v_dim, k_len, 1]);
                weights.insert(format!("{layer_prefix}.linear_attn.conv1d.weight"), conv);
            }
            "ssm_a" => {
                let unperm = unpermute_v_1d(&arr, nk, ratio).as_dtype(Dtype::Float32.as_i32());
                let a_log = ops::log(&unperm.mul_scalar(-1.0));
                weights.insert(format!("{layer_prefix}.linear_attn.a_log"), a_log);
            }
            "ssm_dt.bias" => {
                let dt = unpermute_v_1d(&arr, nk, ratio).as_dtype(Dtype::Float32.as_i32());
                weights.insert(format!("{layer_prefix}.linear_attn.dt_bias"), dt);
            }
            "ssm_norm.weight" => {
                weights.insert(format!("{layer_prefix}.linear_attn.norm.weight"), arr);
            }
            _ => {
                weights.insert(key, arr);
            }
        }
    }
    Ok(())
}

/// Name a Phi-3 GGUF's fused tensors as the model holds them.
///
/// Phi-3 keeps the attention projections in one `attn_qkv` (rows q, k, v) and
/// the SwiGLU gate and up projections in one `ffn_up` (rows gate, up), where
/// the generic name map treats `ffn_up` as the up projection alone. They become
/// `self_attn.qkv_proj` (split into three by
/// [`split_phi_fused_qkv`](crate::loader::split_phi_fused_qkv)) and
/// `mlp.gate_up_proj`, the names of the Hugging Face checkpoint.
pub fn name_phi3_fused_tensors(weights: &mut HashMap<String, Array>) {
    let renames: Vec<(String, String)> = weights
        .keys()
        .filter_map(|key| {
            if let Some(layer) = key.strip_suffix(".attn_qkv.weight") {
                return Some((key.clone(), format!("{layer}.self_attn.qkv_proj.weight")));
            }
            let layer = key.strip_suffix(".mlp.up_proj.weight")?;
            // Only a layer with no gate of its own fuses it into the up
            // projection.
            (!weights.contains_key(&format!("{layer}.mlp.gate_proj.weight")))
                .then(|| (key.clone(), format!("{layer}.mlp.gate_up_proj.weight")))
        })
        .collect();
    for (from, to) in renames {
        if let Some(tensor) = weights.remove(&from) {
            weights.insert(to, tensor);
        }
    }
}

/// Undo the GGUF converter's row permutation of a Llama-architecture
/// checkpoint's query and key projections, in place.
///
/// GGUF runtimes rotate the `llama` architecture's heads in *interleaved* pairs
/// `(2i, 2i+1)`, where Hugging Face rotates `(i, i + head_dim/2)`. The
/// converter reorders every head's rows so the two conventions
/// agree: `reshape(n_head, 2, head_dim/2, ..).swapaxes(1, 2)`, which sends row
/// `a·head_dim/2 + b` of a head to row `2b + a`. The permutation touches
/// `q_proj` and `k_proj`, weights and biases, and nothing else, and it is only
/// done for the `llama` architecture: the Qwen and Phi families rotate in the
/// Hugging Face convention already.
///
/// Loading such a file without undoing it feeds the HF-convention rotation rows
/// in the wrong order: finite, plausibly shaped logits from attention that
/// attends to the wrong positions.
///
/// `num_heads` is the query head count and `num_kv_heads` the key head count
/// (the same for MHA).
pub fn unpermute_llama_qk(
    weights: &mut HashMap<String, Array>,
    num_heads: i32,
    num_kv_heads: i32,
) -> Result<(), WeightFormatError> {
    let heads_of = |name: &str| -> Option<i32> {
        if name.ends_with(".self_attn.q_proj.weight") || name.ends_with(".self_attn.q_proj.bias") {
            Some(num_heads)
        } else if name.ends_with(".self_attn.k_proj.weight")
            || name.ends_with(".self_attn.k_proj.bias")
        {
            Some(num_kv_heads)
        } else {
            None
        }
    };
    for (name, tensor) in weights.iter_mut() {
        let Some(heads) = heads_of(name) else {
            continue;
        };
        let shape = tensor.shape().to_vec();
        let rows = shape[0];
        if heads <= 0 || rows % (2 * heads) != 0 {
            return Err(WeightFormatError::Gguf(format!(
                "{name} has {rows} rows, which {heads} heads cannot split into rotary pairs"
            )));
        }
        let rest: Vec<i32> = shape[1..].to_vec();
        let mut grouped = vec![heads, rows / heads / 2, 2];
        grouped.extend(&rest);
        // The inverse of `[heads, 2, d/2] -> [heads, d/2, 2]`.
        *tensor = tensor.reshape(&grouped).swap_axes(1, 2).reshape(&shape);
    }
    Ok(())
}

/// The Gemma 4 text model a `gemma4` GGUF describes.
///
/// A Gemma 4 states per-layer facts as arrays (which layers slide, how many
/// key/value heads each has) and in tensors (the rotated share of a full-attention
/// head is the prefix of `rope_freqs` that is not `1e30`, and a layer with no
/// `attn_v` takes its values from its keys), so this reads the file's tensor
/// list as well as its metadata. Only the dense text model loads: per-layer input
/// embeddings (the E2B and E4B models), experts and per-layer feed-forward
/// widths are refused by name, not run without.
///
/// # Errors
///
/// A key the model needs is missing, or the file is of a Gemma 4 this loader does
/// not run.
pub fn gemma4_config_from_path(
    path: impl AsRef<Path>,
) -> Result<crate::architectures::gemma4::Gemma4Config, WeightFormatError> {
    let model = pmetal_gguf::GgufModel::open(resolve_gguf_path(path.as_ref())?)
        .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;
    let arch = pmetal_gguf::config::GgufArchConfig::from_model(&model)?;
    let missing = |key: &str| WeightFormatError::Gguf(format!("gemma4.{key} not found"));
    let unsupported = |what: &str| {
        WeightFormatError::UnsupportedFormat(format!(
            "this Gemma 4 GGUF has {what}, which is not loaded from GGUF; load the model from its \
             safetensors weights"
        ))
    };

    if arch.embedding_length_per_layer_input.unwrap_or(0) > 0 {
        return Err(unsupported("per-layer input embeddings"));
    }
    if model
        .tensor_names()
        .any(|name| name.contains("ffn_gate_inp") || name.contains("_exps"))
    {
        return Err(unsupported("mixture-of-experts layers"));
    }
    let layers = arch
        .num_hidden_layers
        .ok_or_else(|| missing("block_count"))? as usize;
    let intermediate_size = match (arch.intermediate_size, &arch.intermediate_size_per_layer) {
        (Some(width), _) => width,
        (None, Some(widths)) if widths.windows(2).all(|w| w[0] == w[1]) && !widths.is_empty() => {
            widths[0]
        }
        _ => return Err(unsupported("a feed-forward width that differs by layer")),
    };
    let sliding = arch
        .sliding_window_pattern
        .filter(|pattern| pattern.len() == layers)
        .ok_or_else(|| missing("attention.sliding_window_pattern"))?;
    let kv_heads: Vec<u32> = match (
        &arch.num_key_value_heads_per_layer,
        arch.num_key_value_heads,
    ) {
        (Some(per_layer), _) if per_layer.len() == layers => per_layer.clone(),
        (None, Some(heads)) => vec![heads; layers],
        _ => return Err(missing("attention.head_count_kv")),
    };
    let first = |sliding_layer: bool| sliding.iter().position(|s| *s == sliding_layer);
    let head_dim = arch
        .head_dim_swa
        .ok_or_else(|| missing("attention.key_length_swa"))?;
    let global_head_dim = arch
        .head_dim
        .ok_or_else(|| missing("attention.key_length"))?;

    // A full-attention layer without a value projection takes its values from
    // its keys; the model states that for all of its full-attention layers or
    // none.
    let has_values = |layer: usize| {
        model
            .tensor_info(&format!("blk.{layer}.attn_v.weight"))
            .is_some()
    };
    let full_layers: Vec<usize> = (0..layers).filter(|&l| !sliding[l]).collect();
    let k_eq_v = full_layers.iter().any(|&l| !has_values(l));
    if k_eq_v && full_layers.iter().any(|&l| has_values(l)) {
        return Err(unsupported(
            "full-attention layers that differ in whether they have a value projection",
        ));
    }
    if (0..layers).any(|l| sliding[l] && !has_values(l)) {
        return Err(unsupported(
            "a sliding-window layer with no value projection",
        ));
    }
    let kv_of = |sliding_layer: bool| first(sliding_layer).map(|layer| kv_heads[layer]);
    if (0..layers).any(|l| Some(kv_heads[l]) != kv_of(sliding[l])) {
        return Err(unsupported(
            "key/value head counts that differ within a kind of layer",
        ));
    }
    let num_key_value_heads = kv_of(true)
        .or(kv_of(false))
        .ok_or_else(|| missing("block_count"))?;
    if !k_eq_v && kv_of(false).is_some_and(|heads| heads != num_key_value_heads) {
        return Err(unsupported(
            "full-attention layers with their own key/value head count and a value projection",
        ));
    }

    // Proportional RoPE rotates the leading pairs of a full-attention head and
    // leaves the rest (their frequency factors are 1e30, which divides the
    // angle to nothing).
    let partial_rotary_factor = match arch.rope_scaling.as_ref().and_then(|s| s.get("factors")) {
        Some(factors) => {
            let factors: Vec<f64> = factors
                .as_array()
                .map(|a| a.iter().filter_map(serde_json::Value::as_f64).collect())
                .unwrap_or_default();
            let rotated = factors.iter().take_while(|f| **f == 1.0).count();
            if factors.is_empty()
                || factors.len() * 2 != global_head_dim as usize
                || factors[rotated..].iter().any(|f| *f < 1e20)
            {
                return Err(unsupported(
                    "rope_freqs that are not a rotated prefix followed by unrotated pairs",
                ));
            }
            (2 * rotated) as f64 / f64::from(global_head_dim)
        }
        None => 1.0,
    };
    let rope_theta = arch.rope_theta.unwrap_or(1_000_000.0);
    let rope_type = if partial_rotary_factor < 1.0 {
        "proportional"
    } else {
        "default"
    };
    let config = serde_json::json!({
        "model_type": "gemma4_text",
        "vocab_size": arch.vocab_size.ok_or_else(|| missing("vocab_size"))?,
        "hidden_size": arch.hidden_size.ok_or_else(|| missing("embedding_length"))?,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": layers,
        "num_attention_heads": arch
            .num_attention_heads
            .ok_or_else(|| missing("attention.head_count"))?,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "num_global_key_value_heads": kv_of(false),
        "attention_k_eq_v": k_eq_v,
        "max_position_embeddings": arch.max_position_embeddings.unwrap_or(131_072),
        "rms_norm_eps": arch.rms_norm_eps.unwrap_or(1e-6),
        "tie_word_embeddings": model.tensor_info("output.weight").is_none(),
        "sliding_window": arch.sliding_window.ok_or_else(|| missing("attention.sliding_window"))?,
        "final_logit_softcapping": arch.final_logit_softcapping,
        "layer_types": sliding
            .iter()
            .map(|s| if *s { "sliding_attention" } else { "full_attention" })
            .collect::<Vec<_>>(),
        "rope_parameters": {
            "full_attention": {
                "rope_type": rope_type,
                "rope_theta": rope_theta,
                "partial_rotary_factor": partial_rotary_factor,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": arch.rope_theta_swa.unwrap_or(10_000.0),
            },
        },
        "hidden_activation": "gelu_pytorch_tanh",
        "num_kv_shared_layers": arch.shared_kv_layers.unwrap_or(0),
    });
    serde_json::from_value(config).map_err(|e| WeightFormatError::Json(Box::new(e)))
}

/// Get the detected model architecture from a GGUF file.
pub fn get_gguf_architecture(path: impl AsRef<Path>) -> Result<Option<String>, WeightFormatError> {
    let path = path.as_ref();

    let gguf_path = resolve_gguf_path(path)?;

    let model = pmetal_gguf::GgufModel::open(&gguf_path)
        .map_err(|e| WeightFormatError::Gguf(e.to_string()))?;

    Ok(model.architecture().map(String::from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_json_failure_is_the_source() {
        use std::error::Error as _;

        let cause = serde_json::from_str::<u32>("{").unwrap_err();
        let message = cause.to_string();
        let error = WeightFormatError::Json(Box::new(cause));
        let source = error.source().expect("the parser's error is the source");
        assert!(source.downcast_ref::<serde_json::Error>().is_some());
        assert_eq!(error.to_string(), format!("JSON error: {message}"));
    }

    #[test]
    fn test_gguf_to_hf_name_embeddings() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name("token_embd.weight"),
            "model.embed_tokens.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("output_norm.weight"),
            "model.norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("output.weight"),
            "lm_head.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_attention() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.attn_q.weight"),
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.15.attn_k.weight"),
            "model.layers.15.self_attn.k_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.7.attn_v.weight"),
            "model.layers.7.self_attn.v_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.attn_output.weight"),
            "model.layers.0.self_attn.o_proj.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_ffn() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.ffn_gate.weight"),
            "model.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.ffn_up.weight"),
            "model.layers.0.mlp.up_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.ffn_down.weight"),
            "model.layers.0.mlp.down_proj.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_norms() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.attn_norm.weight"),
            "model.layers.0.input_layernorm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.ffn_norm.weight"),
            "model.layers.0.post_attention_layernorm.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_qwen3() {
        // Qwen3-specific Q/K norms
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.attn_q_norm.weight"),
            "model.layers.0.self_attn.q_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.attn_k_norm.weight"),
            "model.layers.0.self_attn.k_norm.weight"
        );
    }

    #[test]
    fn test_hf_to_gguf_name_round_trip_core_tensors() {
        let names = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.self_attn.k_proj.weight",
            "model.layers.2.self_attn.v_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.4.input_layernorm.weight",
            "model.layers.5.post_attention_layernorm.weight",
            "model.layers.6.mlp.gate_proj.weight",
            "model.layers.7.mlp.up_proj.weight",
            "model.layers.8.mlp.down_proj.weight",
            "model.layers.9.self_attn.q_norm.weight",
            "model.layers.10.self_attn.k_norm.weight",
        ];

        for name in names {
            let gguf = WeightLoader::hf_to_gguf_name(name);
            assert_eq!(WeightLoader::gguf_to_hf_name(&gguf), name);
        }
    }

    /// A bias is named as the weight beside it, both ways: Qwen 2 has query,
    /// key and value biases, and a file that names them `blk.N.self_attn.q_proj.bias`
    /// has tensors no engine looks for.
    #[test]
    fn test_biases_follow_their_weights() {
        for (hf, gguf) in [
            ("model.layers.3.self_attn.q_proj.bias", "blk.3.attn_q.bias"),
            ("model.layers.3.self_attn.k_proj.bias", "blk.3.attn_k.bias"),
            ("model.layers.3.self_attn.v_proj.bias", "blk.3.attn_v.bias"),
        ] {
            assert_eq!(WeightLoader::hf_to_gguf_name(hf), gguf);
            assert_eq!(WeightLoader::gguf_to_hf_name(gguf), hf);
        }
        // A bias outside the layers, with no weight of that name, is left as it is.
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.mystery.bias"),
            "model.mystery.bias"
        );
    }

    /// Gemma 2 and 3 name their four norms by what they wrap, and the reader
    /// maps the names back.
    #[test]
    fn test_hf_to_gguf_name_gemma_round_trips_with_the_reader() {
        for (hf, gguf) in [
            (
                "model.layers.4.post_attention_layernorm.weight",
                "blk.4.post_attention_norm.weight",
            ),
            (
                "model.layers.4.pre_feedforward_layernorm.weight",
                "blk.4.ffn_norm.weight",
            ),
            (
                "model.layers.4.post_feedforward_layernorm.weight",
                "blk.4.post_ffw_norm.weight",
            ),
            (
                "model.layers.4.input_layernorm.weight",
                "blk.4.attn_norm.weight",
            ),
            (
                "model.layers.4.self_attn.q_norm.weight",
                "blk.4.attn_q_norm.weight",
            ),
            ("model.layers.4.mlp.up_proj.weight", "blk.4.ffn_up.weight"),
        ] {
            assert_eq!(WeightLoader::hf_to_gguf_name_gemma(hf), gguf);
            assert_eq!(WeightLoader::gguf_to_hf_name_gemma(gguf), hf);
        }
    }

    fn gemma_config(architecture: &str, layers: i32, hidden: i32, heads: i32) -> GgufModelConfig {
        GgufModelConfig {
            architecture: architecture.to_string(),
            hidden_size: hidden,
            num_hidden_layers: layers,
            num_attention_heads: heads,
            num_kv_heads: Some(heads / 2),
            intermediate_size: hidden * 4,
            vocab_size: 262_144,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 32_768,
            head_dim: Some(128),
            rope_dimension_count: Some(128),
            sliding_window: Some(1024),
            rope_local_base_freq: Some(10_000.0),
            ..Default::default()
        }
    }

    /// A GGUF does not state `query_pre_attn_scalar`: it is the head width,
    /// except for the two 27B models, where it is `hidden / heads`.
    #[test]
    fn the_gemma_attention_scale_is_inferred_the_way_the_converter_does() {
        // Gemma 3 1B / 4B / 12B: the head width.
        let small = gemma_config("gemma3", 34, 2560, 8).to_gemma_config();
        assert_eq!(small.query_pre_attn_scalar, Some(128));
        assert!(small.is_gemma3 && !small.is_gemma2);
        // Gemma 3 27B: 5376 / 32.
        let large = gemma_config("gemma3", 62, 5376, 32).to_gemma_config();
        assert_eq!(large.query_pre_attn_scalar, Some(168));
        // Gemma 2 27B: 4608 / 32.
        let large = gemma_config("gemma2", 46, 4608, 32).to_gemma_config();
        assert_eq!(large.query_pre_attn_scalar, Some(144));
        assert!(large.is_gemma2 && !large.is_gemma3);
        // Gemma 1 has no such scalar: the scale is the head width's.
        let one = gemma_config("gemma", 28, 3072, 16).to_gemma_config();
        assert_eq!(one.query_pre_attn_scalar, None);
        assert!(!one.is_gemma2 && !one.is_gemma3);
    }

    #[test]
    fn test_hf_to_gguf_name_moe_tensors() {
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.mlp.gate.weight"),
            "blk.0.ffn_gate_inp.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.mlp.experts.gate_proj.weight"),
            "blk.0.ffn_gate_exps.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.mlp.shared_expert.up_proj.weight"),
            "blk.0.ffn_up_shexp.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_gemma_norm_layout() {
        // The Gemma-specific norm layout is the whole reason this map exists:
        // ffn_norm is the PRE-feedforward norm, post_attention_norm and
        // post_ffw_norm are separate.
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.0.attn_norm.weight"),
            "model.layers.0.input_layernorm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.3.post_attention_norm.weight"),
            "model.layers.3.post_attention_layernorm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.3.ffn_norm.weight"),
            "model.layers.3.pre_feedforward_layernorm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.3.post_ffw_norm.weight"),
            "model.layers.3.post_feedforward_layernorm.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_gemma_attention_and_qk_norm() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.1.attn_q.weight"),
            "model.layers.1.self_attn.q_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.1.attn_output.weight"),
            "model.layers.1.self_attn.o_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.2.attn_q_norm.weight"),
            "model.layers.2.self_attn.q_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.2.attn_k_norm.weight"),
            "model.layers.2.self_attn.k_norm.weight"
        );
    }

    #[test]
    fn test_gguf_to_hf_name_gemma_embeddings_and_ffn() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("token_embd.weight"),
            "model.embed_tokens.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("output_norm.weight"),
            "model.norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.0.ffn_gate.weight"),
            "model.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_gemma("blk.0.ffn_down.weight"),
            "model.layers.0.mlp.down_proj.weight"
        );
    }

    #[test]
    fn test_format_detection_safetensors() {
        // Test with existing test paths (non-existent paths return None)
        assert_eq!(WeightFormat::detect("model.gguf"), None); // File doesn't exist
        assert_eq!(WeightFormat::detect("model.safetensors"), None); // File doesn't exist
    }

    #[test]
    fn test_format_detection_prefers_safetensors_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        std::fs::File::create(dir.path().join("extra.gguf")).unwrap();

        assert_eq!(
            WeightFormat::detect(dir.path()),
            Some(WeightFormat::Safetensors)
        );
    }

    #[test]
    fn test_find_gguf_file_requires_explicit_path_for_ambiguous_dirs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::File::create(dir.path().join("a.gguf")).unwrap();
        std::fs::File::create(dir.path().join("b.gguf")).unwrap();

        assert!(find_gguf_file_in_dir(dir.path()).is_err());
    }

    #[test]
    fn test_find_gguf_file_prefers_model_gguf() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::File::create(dir.path().join("z.gguf")).unwrap();
        std::fs::File::create(dir.path().join("model.gguf")).unwrap();

        assert_eq!(
            find_gguf_file_in_dir(dir.path()).unwrap(),
            dir.path().join("model.gguf")
        );
    }

    #[test]
    fn a_directory_with_a_split_model_and_a_projector_is_one_model() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "Model-Q4-00001-of-00003.gguf",
            "Model-Q4-00002-of-00003.gguf",
            "Model-Q4-00003-of-00003.gguf",
            "mmproj-F16.gguf",
        ] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        assert_eq!(
            find_gguf_file_in_dir(dir.path()).unwrap(),
            dir.path().join("Model-Q4-00001-of-00003.gguf")
        );

        // Two different models are still ambiguous.
        std::fs::write(dir.path().join("Other-Q8_0.gguf"), b"x").unwrap();
        assert!(find_gguf_file_in_dir(dir.path()).is_err());
    }

    /// the GGUF converter's `LlamaModel.permute`, written out row by row rather than as
    /// the reshape it is in the converter, so the loader cannot agree with it by
    /// construction: head row `a·d/2 + b` goes to row `2b + a`.
    fn gguf_permute(rows: &[Vec<f32>], heads: usize) -> Vec<Vec<f32>> {
        let d = rows.len() / heads;
        let mut out = vec![Vec::new(); rows.len()];
        for h in 0..heads {
            for a in 0..2 {
                for b in 0..d / 2 {
                    out[h * d + 2 * b + a] = rows[h * d + a * (d / 2) + b].clone();
                }
            }
        }
        out
    }

    fn matrix(rows: &[Vec<f32>]) -> Array {
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Array::from_f32_slice(&flat, &[rows.len() as i32, rows[0].len() as i32])
    }

    fn rows_of(array: &Array) -> Vec<Vec<f32>> {
        let (rows, cols) = (array.shape()[0] as usize, array.shape()[1] as usize);
        let mut array = array.clone();
        let flat = array.to_f32_vec(rows * cols).unwrap();
        flat.chunks(cols).map(<[f32]>::to_vec).collect()
    }

    /// ⚠️ Every `llama`-architecture GGUF stores its q and k rows permuted, and
    /// the loader assigned them as they were.
    #[test]
    fn gguf_row_permutation_is_undone_for_q_and_k_but_not_v() {
        let (heads, kv_heads, head_dim, hidden) = (4usize, 2usize, 8usize, 3usize);
        let rows = |n: usize, seed: f32| -> Vec<Vec<f32>> {
            (0..n)
                .map(|r| {
                    (0..hidden)
                        .map(|c| seed + (r * hidden + c) as f32)
                        .collect()
                })
                .collect()
        };
        let q = rows(heads * head_dim, 0.0);
        let k = rows(kv_heads * head_dim, 1000.0);
        let v = rows(kv_heads * head_dim, 2000.0);

        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            matrix(&gguf_permute(&q, heads)),
        );
        weights.insert(
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            matrix(&gguf_permute(&k, kv_heads)),
        );
        weights.insert(
            "model.layers.0.self_attn.v_proj.weight".to_string(),
            matrix(&v),
        );

        unpermute_llama_qk(&mut weights, heads as i32, kv_heads as i32).unwrap();

        assert_eq!(
            rows_of(&weights["model.layers.0.self_attn.q_proj.weight"]),
            q
        );
        assert_eq!(
            rows_of(&weights["model.layers.0.self_attn.k_proj.weight"]),
            k
        );
        assert_eq!(
            rows_of(&weights["model.layers.0.self_attn.v_proj.weight"]),
            v
        );
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    /// A query bias is permuted the same way as the rows it belongs to.
    #[test]
    fn a_permuted_bias_is_unpermuted_too() {
        let (heads, head_dim) = (2usize, 4usize);
        let rows: Vec<Vec<f32>> = (0..heads * head_dim).map(|r| vec![r as f32]).collect();
        let permuted = gguf_permute(&rows, heads);
        let flat: Vec<f32> = permuted.iter().flatten().copied().collect();
        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.0.self_attn.q_proj.bias".to_string(),
            Array::from_f32_slice(&flat, &[(heads * head_dim) as i32]),
        );
        unpermute_llama_qk(&mut weights, heads as i32, heads as i32).unwrap();
        let mut bias = weights["model.layers.0.self_attn.q_proj.bias"].clone();
        let want: Vec<f32> = rows.iter().flatten().copied().collect();
        assert_eq!(bias.to_f32_vec(want.len()).unwrap(), want);
    }

    #[test]
    fn rows_that_cannot_be_rotary_pairs_are_refused() {
        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            Array::from_f32_slice(&[0.0; 9], &[3, 3]),
        );
        assert!(unpermute_llama_qk(&mut weights, 1, 1).is_err());
    }

    #[test]
    #[serial_test::serial]
    fn loads_and_runs_qwen3_moe_and_mixtral_gguf() {
        use crate::dispatcher::{DynamicModel, DynamicModelLoadOptions};
        use pmetal_gguf::GgufBuilder;

        // 1. Synthetic Qwen3-MoE GGUF
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen3moe.gguf");
        let mut b = GgufBuilder::with_model("qwen3moe", "tiny-qwen3moe");
        b.add_u32("qwen3moe.block_count", 1)
            .add_u32("qwen3moe.embedding_length", 16)
            .add_u32("qwen3moe.attention.head_count", 2)
            .add_u32("qwen3moe.attention.head_count_kv", 1)
            .add_u32("qwen3moe.attention.key_length", 8)
            .add_u32("qwen3moe.context_length", 64)
            .add_u32("qwen3moe.expert_count", 4)
            .add_u32("qwen3moe.expert_used_count", 2)
            .add_u32("qwen3moe.expert_feed_forward_length", 16)
            .add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
            .add_f32("qwen3moe.rope.freq_base", 10_000.0);
        b.add_f32_tensor("token_embd.weight", vec![32, 16], vec![0.02; 32 * 16]);
        b.add_f32_tensor("output_norm.weight", vec![16], vec![1.0; 16]);
        b.add_f32_tensor("output.weight", vec![32, 16], vec![0.02; 32 * 16]);
        b.add_f32_tensor("blk.0.attn_norm.weight", vec![16], vec![1.0; 16]);
        b.add_f32_tensor("blk.0.ffn_norm.weight", vec![16], vec![1.0; 16]);
        b.add_f32_tensor("blk.0.attn_q.weight", vec![16, 16], vec![0.02; 16 * 16]);
        b.add_f32_tensor("blk.0.attn_k.weight", vec![8, 16], vec![0.02; 8 * 16]);
        b.add_f32_tensor("blk.0.attn_v.weight", vec![8, 16], vec![0.02; 8 * 16]);
        b.add_f32_tensor(
            "blk.0.attn_output.weight",
            vec![16, 16],
            vec![0.02; 16 * 16],
        );
        b.add_f32_tensor("blk.0.attn_q_norm.weight", vec![8], vec![1.0; 8]);
        b.add_f32_tensor("blk.0.attn_k_norm.weight", vec![8], vec![1.0; 8]);
        b.add_f32_tensor("blk.0.ffn_gate_inp.weight", vec![4, 16], vec![0.01; 4 * 16]);
        b.add_f32_tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![4, 16, 16],
            vec![0.02; 4 * 16 * 16],
        );
        b.add_f32_tensor(
            "blk.0.ffn_up_exps.weight",
            vec![4, 16, 16],
            vec![0.02; 4 * 16 * 16],
        );
        b.add_f32_tensor(
            "blk.0.ffn_down_exps.weight",
            vec![4, 16, 16],
            vec![0.02; 4 * 16 * 16],
        );
        b.write_file(&path).unwrap();

        let mut model = DynamicModel::load_gguf(&path, DynamicModelLoadOptions::default()).unwrap();
        let ids = Array::from_slice(&[1i32, 2, 3], &[1, 3]);
        let logits = model.forward(&ids, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 3, 32]);

        // 2. Mixtral exported as `llama` with `expert_count > 0`
        let mix_path = dir.path().join("mixtral.gguf");
        let mut mb = GgufBuilder::with_model("llama", "tiny-mixtral");
        mb.add_u32("llama.block_count", 1)
            .add_u32("llama.embedding_length", 16)
            .add_u32("llama.attention.head_count", 2)
            .add_u32("llama.attention.head_count_kv", 1)
            .add_u32("llama.context_length", 64)
            .add_u32("llama.expert_count", 4)
            .add_u32("llama.expert_used_count", 2)
            .add_u32("llama.expert_feed_forward_length", 16)
            .add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
            .add_f32("llama.rope.freq_base", 10_000.0);
        mb.add_f32_tensor("token_embd.weight", vec![32, 16], vec![0.02; 32 * 16]);
        mb.add_f32_tensor("output_norm.weight", vec![16], vec![1.0; 16]);
        mb.add_f32_tensor("output.weight", vec![32, 16], vec![0.02; 32 * 16]);
        mb.add_f32_tensor("blk.0.attn_norm.weight", vec![16], vec![1.0; 16]);
        mb.add_f32_tensor("blk.0.ffn_norm.weight", vec![16], vec![1.0; 16]);
        mb.add_f32_tensor("blk.0.attn_q.weight", vec![16, 16], vec![0.02; 16 * 16]);
        mb.add_f32_tensor("blk.0.attn_k.weight", vec![8, 16], vec![0.02; 8 * 16]);
        mb.add_f32_tensor("blk.0.attn_v.weight", vec![8, 16], vec![0.02; 8 * 16]);
        mb.add_f32_tensor(
            "blk.0.attn_output.weight",
            vec![16, 16],
            vec![0.02; 16 * 16],
        );
        mb.add_f32_tensor("blk.0.ffn_gate_inp.weight", vec![4, 16], vec![0.01; 4 * 16]);
        mb.add_f32_tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![4, 16, 16],
            vec![0.02; 4 * 16 * 16],
        );
        mb.add_f32_tensor(
            "blk.0.ffn_up_exps.weight",
            vec![4, 16, 16],
            vec![0.02; 4 * 16 * 16],
        );
        mb.add_f32_tensor(
            "blk.0.ffn_down_exps.weight",
            vec![4, 16, 16],
            vec![0.02; 4 * 16 * 16],
        );
        mb.write_file(&mix_path).unwrap();

        let mut mix =
            DynamicModel::load_gguf(&mix_path, DynamicModelLoadOptions::default()).unwrap();
        let mix_logits = mix.forward(&ids, None).unwrap();
        mix_logits.eval();
        assert_eq!(mix_logits.shape(), &[1, 3, 32]);
    }

    // --- WeightFormat detection & metadata paths ---

    #[test]
    fn weight_format_detect_handles_files_case_and_empty_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("model.GGUF");
        let st = dir.path().join("model.SAFETENSORS");
        let other = dir.path().join("readme.txt");
        std::fs::write(&gguf, b"").unwrap();
        std::fs::write(&st, b"").unwrap();
        std::fs::write(&other, b"").unwrap();

        assert_eq!(WeightFormat::detect(&gguf), Some(WeightFormat::Gguf));
        assert_eq!(WeightFormat::detect(&st), Some(WeightFormat::Safetensors));
        assert_eq!(WeightFormat::detect(&other), None);

        let empty_dir = tempfile::tempdir().unwrap();
        assert_eq!(WeightFormat::detect(empty_dir.path()), None);
    }

    #[test]
    fn weight_format_detect_recognizes_sharded_safetensors_index() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("fallback.gguf"), b"").unwrap();
        assert_eq!(
            WeightFormat::detect(dir.path()),
            Some(WeightFormat::Safetensors)
        );
    }

    #[test]
    fn weight_format_detect_falls_back_to_single_gguf_in_dir() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("weights.gguf"), b"x").unwrap();
        assert_eq!(WeightFormat::detect(dir.path()), Some(WeightFormat::Gguf));
    }

    #[test]
    fn gemma_gguf_classification_and_norm_offset_policy() {
        assert_eq!(GemmaGguf::of(Some("gemma")), Some(GemmaGguf::Gemma));
        assert_eq!(GemmaGguf::of(Some("gemma2")), Some(GemmaGguf::PrePostNorm));
        assert_eq!(GemmaGguf::of(Some("gemma3")), Some(GemmaGguf::PrePostNorm));
        assert_eq!(GemmaGguf::of(Some("gemma4")), Some(GemmaGguf::Gemma4));
        assert_eq!(GemmaGguf::of(Some("llama")), None);
        assert_eq!(GemmaGguf::of(None), None);

        assert!(GemmaGguf::Gemma.norms_include_the_offset());
        assert!(GemmaGguf::PrePostNorm.norms_include_the_offset());
        assert!(!GemmaGguf::Gemma4.norms_include_the_offset());
    }

    #[test]
    fn gguf_shape_to_i32_converts_valid_and_rejects_overflow() {
        assert_eq!(
            gguf_shape_to_i32(&[4, 16, 32], "t").unwrap(),
            vec![4, 16, 32]
        );
        assert!(gguf_shape_to_i32(&[u64::from(i32::MAX as u32) + 1], "big").is_err());
        assert!(gguf_shape_to_i32(&[u64::MAX], "huge").is_err());
    }

    #[test]
    fn gguf_to_hf_name_maps_mla_shared_experts_and_passthrough() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.2.attn_q_a.weight"),
            "model.layers.2.self_attn.q_a_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.2.attn_q_b.weight"),
            "model.layers.2.self_attn.q_b_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.2.attn_q_a_norm.weight"),
            "model.layers.2.self_attn.q_a_layernorm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.2.attn_kv_a_mqa.weight"),
            "model.layers.2.self_attn.kv_a_proj_with_mqa.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.2.attn_kv_b.weight"),
            "model.layers.2.self_attn.kv_b_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.2.attn_kv_a_norm.weight"),
            "model.layers.2.self_attn.kv_a_layernorm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("blk.0.ffn_gate_inp_shexp.weight"),
            "model.layers.0.mlp.shared_expert_gate.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name("custom.unknown.weight"),
            "custom.unknown.weight"
        );
    }

    #[test]
    fn hf_to_gguf_name_handles_aliases_and_non_numeric_layers() {
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.mlp.router.weight"),
            "blk.0.ffn_gate_inp.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.block_sparse_moe.gate.weight"),
            "blk.0.ffn_gate_inp.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.mlp.switch_mlp.down_proj.weight"),
            "blk.0.ffn_down_exps.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.0.mlp.shared_experts.gate_proj.weight"),
            "blk.0.ffn_gate_shexp.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("model.layers.notanumber.self_attn.q_proj.weight"),
            "model.layers.notanumber.self_attn.q_proj.weight"
        );
        assert_eq!(
            WeightLoader::hf_to_gguf_name("vision.patch_embed.weight"),
            "vision.patch_embed.weight"
        );
    }

    #[test]
    fn gemma4_layer_scalar_name_round_trips() {
        let hf = "model.layers.5.layer_scalar";
        let gguf = "blk.5.layer_output_scale.weight";
        assert_eq!(WeightLoader::hf_to_gguf_name_gemma(hf), gguf);
        assert_eq!(WeightLoader::gguf_to_hf_name_gemma(gguf), hf);
    }

    #[test]
    fn gguf_model_config_missing_required_keys_fail() {
        use pmetal_gguf::GgufBuilder;

        let dir = tempfile::tempdir().unwrap();
        let write_and_read = |name: &str, build: &dyn Fn(&mut GgufBuilder)| {
            let p = dir.path().join(name);
            let mut b = GgufBuilder::with_model("llama", "incomplete");
            build(&mut b);
            b.write_file(&p).unwrap();
            let model = pmetal_gguf::GgufModel::open(&p).unwrap();
            GgufModelConfig::from_gguf(model.metadata_content())
        };

        // Missing vocab_size
        assert!(
            write_and_read("no_vocab.gguf", &|b| {
                b.add_u32("llama.block_count", 1)
                    .add_u32("llama.embedding_length", 16)
                    .add_u32("llama.attention.head_count", 2)
                    .add_u32("llama.feed_forward_length", 32);
            })
            .is_err()
        );
        // Missing feed_forward_length (and no expert_feed_forward_length)
        assert!(
            write_and_read("no_ffn.gguf", &|b| {
                b.add_u32("llama.block_count", 1)
                    .add_u32("llama.embedding_length", 16)
                    .add_u32("llama.attention.head_count", 2)
                    .add_u32("llama.vocab_size", 64);
            })
            .is_err()
        );
        // Complete minimal config with defaults
        let ok = write_and_read("ok.gguf", &|b| {
            b.add_u32("llama.block_count", 2)
                .add_u32("llama.embedding_length", 32)
                .add_u32("llama.attention.head_count", 4)
                .add_u32("llama.feed_forward_length", 64)
                .add_u32("llama.vocab_size", 128);
        })
        .unwrap();
        assert_eq!(ok.rms_norm_eps, 1e-5);
        assert_eq!(ok.rope_theta, 10_000.0);
        assert_eq!(ok.max_position_embeddings, 4096);
    }

    #[test]
    fn gguf_model_config_converters_produce_consistent_dims() {
        let cfg = GgufModelConfig {
            architecture: "llama".into(),
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: Some(2),
            intermediate_size: 128,
            vocab_size: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 500_000.0,
            max_position_embeddings: 8192,
            head_dim: Some(16),
            rope_dimension_count: Some(8),
            num_experts: Some(8),
            num_experts_per_tok: Some(2),
            moe_intermediate_size: Some(64),
            q_lora_rank: Some(32),
            kv_lora_rank: Some(16),
            key_length_mla: Some(24),
            value_length_mla: Some(16),
            ..Default::default()
        };
        assert_eq!(cfg.to_llama_config().hidden_size, 64);
        assert_eq!(cfg.to_qwen2_config().num_hidden_layers, 2);
        assert_eq!(cfg.to_qwen3_config().head_dim, 16);
        assert!((cfg.to_phi_config().partial_rotary_factor - 0.5).abs() < 1e-6);
        assert_eq!(cfg.to_mistral_config().vocab_size, 256);
        assert_eq!(cfg.to_mixtral_config().num_local_experts, 8);
        assert_eq!(cfg.to_olmoe_config().num_experts, 8);
        assert_eq!(cfg.to_qwen3_moe_config().num_experts, 8);
        assert_eq!(cfg.to_glm4_moe_config().n_routed_experts, Some(8));
        assert_eq!(cfg.to_deepseek_config().model_type, "deepseek_v3");
        assert_eq!(cfg.to_qwen3_next_config().num_experts, 8);

        let mut ds_v2 = cfg;
        ds_v2.q_lora_rank = None;
        assert_eq!(ds_v2.to_deepseek_config().model_type, "deepseek_v2");
    }

    #[test]
    fn remap_gguf_moe_weights_routes_mixtral_qwen_and_deepseek_keys() {
        use crate::dispatcher::ModelArchitecture;

        let make = || {
            let mut m = HashMap::new();
            m.insert(
                "model.layers.0.mlp.experts.gate_proj.weight".into(),
                Array::from_f32_slice(&[1.0], &[1]),
            );
            m.insert(
                "model.layers.0.mlp.experts.up_proj.weight".into(),
                Array::from_f32_slice(&[1.0], &[1]),
            );
            m.insert(
                "model.layers.0.mlp.experts.down_proj.weight".into(),
                Array::from_f32_slice(&[1.0], &[1]),
            );
            m.insert(
                "model.layers.0.mlp.gate.weight".into(),
                Array::from_f32_slice(&[1.0], &[1]),
            );
            m.insert(
                "model.layers.0.mlp.shared_expert.up_proj.weight".into(),
                Array::from_f32_slice(&[1.0], &[1]),
            );
            m
        };

        let mut mix = make();
        remap_gguf_moe_weights(ModelArchitecture::Mixtral, &mut mix);
        assert!(mix.contains_key("model.layers.0.block_sparse_moe.switch_mlp.gate_proj.weight"));
        assert!(mix.contains_key("model.layers.0.block_sparse_moe.gate.weight"));

        let mut qwen = make();
        remap_gguf_moe_weights(ModelArchitecture::Qwen3MoE, &mut qwen);
        assert!(qwen.contains_key("model.layers.0.mlp.switch_mlp.up_proj.weight"));
        assert!(qwen.contains_key("model.layers.0.mlp.gate.weight"));

        let mut ds = make();
        remap_gguf_moe_weights(ModelArchitecture::DeepSeek, &mut ds);
        assert!(ds.contains_key("model.layers.0.mlp.shared_experts.up_proj.weight"));
    }

    #[test]
    fn name_phi3_fused_tensors_renames_only_when_separate_gate_absent() {
        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.0.attn_qkv.weight".into(),
            Array::from_f32_slice(&[1.0], &[1]),
        );
        weights.insert(
            "model.layers.0.mlp.up_proj.weight".into(),
            Array::from_f32_slice(&[1.0], &[1]),
        );
        // Layer 1 has an explicit gate_proj -> up_proj stays untouched.
        weights.insert(
            "model.layers.1.mlp.gate_proj.weight".into(),
            Array::from_f32_slice(&[1.0], &[1]),
        );
        weights.insert(
            "model.layers.1.mlp.up_proj.weight".into(),
            Array::from_f32_slice(&[1.0], &[1]),
        );

        name_phi3_fused_tensors(&mut weights);
        assert!(weights.contains_key("model.layers.0.self_attn.qkv_proj.weight"));
        assert!(weights.contains_key("model.layers.0.mlp.gate_up_proj.weight"));
        assert!(weights.contains_key("model.layers.1.mlp.up_proj.weight"));
        assert!(!weights.contains_key("model.layers.1.mlp.gate_up_proj.weight"));
    }

    #[test]
    fn gemma3_subtracts_norm_offset_while_gemma4_preserves_raw_norms() {
        use pmetal_gguf::GgufBuilder;

        let dir = tempfile::tempdir().unwrap();
        let make_norm_gguf = |arch: &str, name: &str| {
            let p = dir.path().join(name);
            let mut b = GgufBuilder::with_model(arch, name);
            b.add_f32_tensor("output_norm.weight", vec![4], vec![2.5; 4]);
            b.add_f32_tensor("blk.0.attn_norm.weight", vec![4], vec![3.0; 4]);
            b.write_file(&p).unwrap();
            p
        };

        let g3 = WeightLoader::load_gguf(make_norm_gguf("gemma3", "g3.gguf")).unwrap();
        let mut g3_norm = g3["model.norm.weight"].clone();
        assert_eq!(g3_norm.to_f32_vec(4).unwrap(), vec![1.5; 4]);

        let g4 = WeightLoader::load_gguf(make_norm_gguf("gemma4", "g4.gguf")).unwrap();
        let mut g4_norm = g4["model.norm.weight"].clone();
        assert_eq!(g4_norm.to_f32_vec(4).unwrap(), vec![2.5; 4]);
    }

    #[test]
    fn load_gguf_preserves_f16_bf16_f32_native_dtypes() {
        use pmetal_gguf::{GgmlType, GgufBuilder};

        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("dtypes.gguf");
        let mut b = GgufBuilder::with_model("llama", "dtypes");
        b.add_f32_tensor("output_norm.weight", vec![4], vec![1.0; 4]);
        b.add_raw_tensor(
            "token_embd.weight",
            vec![2, 4],
            GgmlType::F16,
            vec![0u8; 16],
        );
        b.add_raw_tensor("output.weight", vec![2, 4], GgmlType::Bf16, vec![0u8; 16]);
        b.write_file(&p).unwrap();

        let (weights, quantized) = WeightLoader::load_gguf_with_quantized_set(&p).unwrap();
        assert_eq!(weights["model.norm.weight"].dtype(), Dtype::Float32);
        assert_eq!(weights["model.embed_tokens.weight"].dtype(), Dtype::Float16);
        assert_eq!(weights["lm_head.weight"].dtype(), Dtype::Bfloat16);
        assert!(quantized.is_empty());
        assert_eq!(get_gguf_architecture(&p).unwrap().as_deref(), Some("llama"));
    }

    #[test]
    fn gemma4_config_from_path_refuses_per_layer_input_and_moe() {
        use pmetal_gguf::GgufBuilder;

        let dir = tempfile::tempdir().unwrap();
        let ple = dir.path().join("gemma4_ple.gguf");
        let mut b = GgufBuilder::with_model("gemma4", "ple");
        b.add_u32("gemma4.embedding_length_per_layer_input", 16);
        b.write_file(&ple).unwrap();
        assert!(gemma4_config_from_path(&ple).is_err());

        let moe = dir.path().join("gemma4_moe.gguf");
        let mut b2 = GgufBuilder::with_model("gemma4", "moe");
        b2.add_f32_tensor("blk.0.ffn_gate_inp.weight", vec![4, 8], vec![0.0; 32]);
        b2.write_file(&moe).unwrap();
        assert!(gemma4_config_from_path(&moe).is_err());
    }

    #[test]
    fn set_longrope_factors_errors_on_one_sided_tensor() {
        let mut cfg = GgufModelConfig::default();
        assert!(cfg.set_longrope_factors(Some(&[1.0, 2.0]), None).is_err());
        assert!(cfg.set_longrope_factors(None, Some(&[1.0, 2.0])).is_err());
        assert!(cfg.set_longrope_factors(None, None).is_ok());
        assert!(cfg.rope_scaling.is_none());
    }

    #[test]
    fn find_gguf_file_in_empty_dir_fails() {
        let dir = tempfile::tempdir().unwrap();
        assert!(find_gguf_file_in_dir(dir.path()).is_err());
    }

    #[test]
    fn gguf_to_mlx_quant_params_preserves_native_bit_widths() {
        use pmetal_gguf::GgmlType;
        assert_eq!(
            WeightLoader::gguf_to_mlx_quant_params(GgmlType::Q4K, 256).map(|p| p.bits),
            Some(4)
        );
        assert_eq!(
            WeightLoader::gguf_to_mlx_quant_params(GgmlType::Q6K, 256).map(|p| p.bits),
            Some(6)
        );
        assert_eq!(
            WeightLoader::gguf_to_mlx_quant_params(GgmlType::Q8_0, 256).map(|p| p.bits),
            Some(8)
        );
        assert_eq!(
            WeightLoader::gguf_to_mlx_quant_params(GgmlType::Q4K, 32).map(|p| p.group_size),
            Some(32)
        );
        assert_eq!(
            WeightLoader::gguf_to_mlx_quant_params(GgmlType::Mxfp4, 64).map(|p| p.mode),
            Some(pmetal_runtime::QuantizedMode::Mxfp4)
        );
        assert_eq!(
            WeightLoader::gguf_to_mlx_quant_params(GgmlType::Nvfp4, 32).map(|p| p.mode),
            Some(pmetal_runtime::QuantizedMode::Nvfp4)
        );
        assert_eq!(
            WeightLoader::classify_gguf_quant(GgmlType::Tq1_0),
            GgufQuantKind::Ternary
        );
        assert_eq!(
            WeightLoader::classify_gguf_quant(GgmlType::Q1_0),
            GgufQuantKind::OneBit
        );
        assert!(WeightLoader::gguf_to_mlx_quant_params(GgmlType::F16, 256).is_none());
    }

    #[test]
    fn load_gguf_with_packed_tensors_preserves_mxfp4_and_tq1_without_bf16_downcast() {
        use pmetal_gguf::{GgmlType, GgufBuilder};

        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("packed_raw.gguf");
        let mut b = GgufBuilder::with_model("llama", "raw-packed");
        b.add_f32_tensor("output_norm.weight", vec![32], vec![1.0; 32]);
        let mxfp4_bytes = vec![0x7au8; GgmlType::Mxfp4.type_size()];
        b.add_raw_tensor(
            "blk.0.attn_q.weight",
            vec![1, 32],
            GgmlType::Mxfp4,
            mxfp4_bytes.clone(),
        );
        let tq2_bytes = vec![0x55u8; GgmlType::Tq2_0.type_size()];
        b.add_raw_tensor(
            "blk.0.attn_k.weight",
            vec![1, 256],
            GgmlType::Tq2_0,
            tq2_bytes.clone(),
        );
        b.write_file(&p).unwrap();

        let loaded = WeightLoader::load_gguf_with_packed_tensors(&p).unwrap();
        assert!(loaded.weights.contains_key("model.norm.weight"));
        assert!(
            !loaded
                .weights
                .contains_key("model.layers.0.self_attn.q_proj.weight")
        );
        assert!(
            !loaded
                .weights
                .contains_key("model.layers.0.self_attn.k_proj.weight")
        );

        let q_packed = &loaded.packed["model.layers.0.self_attn.q_proj.weight"];
        assert_eq!(q_packed.ggml_type, GgmlType::Mxfp4);
        assert_eq!(q_packed.quant_kind(), GgufQuantKind::Mxfp4);
        assert_eq!(q_packed.raw_bytes, mxfp4_bytes);
        assert!(q_packed.is_native_gguf_quant());

        let k_packed = &loaded.packed["model.layers.0.self_attn.k_proj.weight"];
        assert_eq!(k_packed.ggml_type, GgmlType::Tq2_0);
        assert_eq!(k_packed.quant_kind(), GgufQuantKind::Ternary);
        assert_eq!(k_packed.raw_bytes, tq2_bytes);
    }

    #[test]
    fn gguf_config_converters_cover_expanded_architectures() {
        let cfg = GgufModelConfig {
            architecture: "lfm2moe".into(),
            hidden_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: Some(2),
            intermediate_size: 256,
            vocab_size: 512,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 2048,
            num_experts: Some(4),
            num_experts_per_tok: Some(2),
            moe_intermediate_size: Some(64),
            ..Default::default()
        };
        assert_eq!(cfg.to_lfm3_config().num_hidden_layers, 2);
        assert_eq!(cfg.to_lfm2_moe_config().num_experts, 4);
        assert_eq!(cfg.to_nemotron_h_config().n_routed_experts, Some(4));
        assert_eq!(cfg.to_granite_config().model_type, "granitemoe");
        assert_eq!(cfg.to_cohere_config().hidden_size, 128);
        assert_eq!(cfg.to_llama4_config().num_local_experts, 4);
        assert_eq!(cfg.to_kimi_linear_config().unwrap().hidden_size, 128);
        assert_eq!(cfg.to_minimax_m3_config().unwrap().num_local_experts, 4);
    }

    #[test]
    fn lfm3_gguf_key_map_and_config_handle_hybrid_schedule_and_rope_freqs() {
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("output_norm.weight"),
            "model.embedding_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.0.attn_norm.weight"),
            "model.layers.0.operator_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.0.post_attention_norm.weight"),
            "model.layers.0.post_operator_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.0.ffn_norm.weight"),
            "model.layers.0.ffn_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.0.post_ffw_norm.weight"),
            "model.layers.0.post_ffn_norm.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.0.shortconv.conv.weight"),
            "model.layers.0.conv.conv.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.2.attn_gate.weight"),
            "model.layers.2.self_attn.gate_proj.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("blk.2.ffn_gate.weight"),
            "model.layers.2.feed_forward.w1.weight"
        );
        assert_eq!(
            WeightLoader::gguf_to_hf_name_lfm3("rope_freqs.weight"),
            "rope_freqs.weight"
        );

        let mut cfg = GgufModelConfig {
            architecture: "lfm3".into(),
            hidden_size: 64,
            num_hidden_layers: 5,
            num_attention_heads: 4,
            num_kv_heads: None,
            num_kv_heads_per_layer: Some(vec![0, 0, 2, 0, 2]),
            sliding_window_pattern: Some(vec![false, false, false, false, true]),
            sliding_window: Some(128),
            shortconv_l_cache: Some(7),
            head_dim: Some(16),
            intermediate_size: 128,
            vocab_size: 256,
            rope_theta: 1_000_000.0,
            rope_local_base_freq: Some(10_000.0),
            ..Default::default()
        };
        let factors = [1.0f32, 1.0, 1.0, 1.0, 1e30, 1e30, 1e30, 1e30];
        cfg.set_rope_frequency_factors(&factors).unwrap();
        let lfm = cfg.to_lfm3_config();
        assert_eq!(lfm.num_key_value_heads, Some(2));
        assert_eq!(lfm.conv_l_cache, 7);
        assert_eq!(
            lfm.effective_layer_types(),
            vec![
                "conv",
                "conv",
                "full_attention",
                "conv",
                "sliding_attention"
            ]
        );
        let full_spec = lfm.rope_spec_for("full_attention").unwrap();
        assert_eq!(full_spec.theta, 1_000_000.0);
        assert_eq!(full_spec.frequency_factors.as_ref().unwrap().len(), 8);
        assert!((full_spec.partial_rotary_factor - 0.5).abs() < 1e-6);
        let swa_spec = lfm.rope_spec_for("sliding_attention").unwrap();
        assert_eq!(swa_spec.theta, 10_000.0);
        assert!(swa_spec.frequency_factors.is_none());
        assert_eq!(swa_spec.partial_rotary_factor, 1.0);
    }
}
