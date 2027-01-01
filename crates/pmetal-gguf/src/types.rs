//! GGUF format types and constants.

/// GGUF magic number: "GGUF" in bytes.
pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" little-endian

/// Current GGUF version.
pub const GGUF_VERSION: u32 = 3;

/// Default alignment for tensor data.
pub const GGUF_DEFAULT_ALIGNMENT: u32 = 32;

/// GGML tensor data types.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum GgmlType {
    /// 32-bit float
    F32 = 0,
    /// 16-bit float
    F16 = 1,
    /// 4-bit quantization (type 0)
    Q4_0 = 2,
    /// 4-bit quantization (type 1)
    Q4_1 = 3,
    /// 5-bit quantization (type 0)
    Q5_0 = 6,
    /// 5-bit quantization (type 1)
    Q5_1 = 7,
    /// 8-bit quantization (type 0)
    Q8_0 = 8,
    /// 8-bit quantization (type 1)
    Q8_1 = 9,
    /// K-quant 2-bit
    Q2K = 10,
    /// K-quant 3-bit
    Q3K = 11,
    /// K-quant 4-bit
    Q4K = 12,
    /// K-quant 5-bit
    Q5K = 13,
    /// K-quant 6-bit
    Q6K = 14,
    /// K-quant 8-bit
    Q8K = 15,
    /// IQ2 extra-extra-small
    Iq2Xxs = 16,
    /// IQ2 extra-small
    Iq2Xs = 17,
    /// IQ3 extra-extra-small
    Iq3Xxs = 18,
    /// IQ1 small
    Iq1S = 19,
    /// IQ4 non-linear
    Iq4Nl = 20,
    /// IQ3 small
    Iq3S = 21,
    /// IQ2 small
    Iq2S = 22,
    /// IQ4 extra-small
    Iq4Xs = 23,
    /// 8-bit integer
    I8 = 24,
    /// 16-bit integer
    I16 = 25,
    /// 32-bit integer
    I32 = 26,
    /// 64-bit integer
    I64 = 27,
    /// 64-bit float
    F64 = 28,
    /// IQ1 medium
    Iq1M = 29,
    /// BFloat16
    Bf16 = 30,
    /// Q4_0 packed for 4x4 tiles
    Q4_0_4_4 = 31,
    /// Q4_0 packed for 4x8 tiles
    Q4_0_4_8 = 32,
    /// Q4_0 packed for 8x8 tiles
    Q4_0_8_8 = 33,
    /// TQ1 type 0
    Tq1_0 = 34,
    /// TQ2 type 0
    Tq2_0 = 35,
    /// IQ4_NL packed for 4x4 tiles
    Iq4Nl_4_4 = 36,
    /// IQ4_NL packed for 4x8 tiles
    Iq4Nl_4_8 = 37,
    /// IQ4_NL packed for 8x8 tiles
    Iq4Nl_8_8 = 38,
    /// MXFP4 block-floating format
    Mxfp4 = 39,
    /// NVFP4 block-floating format
    Nvfp4 = 40,
    /// 1-bit quantization (type 0)
    Q1_0 = 41,
    /// Packed 2-bit ternary quantization (type 0, group 128; `GGML_TYPE_PQ2_0`).
    Pq2_0 = 142,
    /// Packed ternary quantization (type 1, group 128; `GGML_TYPE_PTQ1_0`).
    Ptq1_0 = 143,
    /// Asymmetric-Hadamard 2-bit IQ quantization (`IQ2_AH`, provisional extension slot).
    Iq2Ah = 144,
}

impl TryFrom<u32> for GgmlType {
    type Error = ();

    /// Decode the type id stored in a tensor-info entry.
    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Ok(match value {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            31 => Self::Q4_0_4_4,
            32 => Self::Q4_0_4_8,
            33 => Self::Q4_0_8_8,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            36 => Self::Iq4Nl_4_4,
            37 => Self::Iq4Nl_4_8,
            38 => Self::Iq4Nl_8_8,
            39 => Self::Mxfp4,
            40 => Self::Nvfp4,
            41 => Self::Q1_0,
            142 => Self::Pq2_0,
            143 => Self::Ptq1_0,
            144 => Self::Iq2Ah,
            _ => return Err(()),
        })
    }
}

impl GgmlType {
    /// Get the number of bytes per element for this type.
    /// Note: For quantized types, this returns the block size in bytes.
    pub fn type_size(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18, // 32 values in 18 bytes (16 + 2 scale)
            Self::Q4_1 => 20, // 32 values in 20 bytes
            Self::Q5_0 => 22, // 32 values in 22 bytes
            Self::Q5_1 => 24, // 32 values in 24 bytes
            Self::Q8_0 => 34, // 32 values in 34 bytes
            Self::Q8_1 => 36, // 32 values in 36 bytes
            Self::Q2K => 84,  // 256 values in 84 bytes
            Self::Q3K => 110, // 256 values in 110 bytes
            Self::Q4K => 144, // 256 values in 144 bytes
            Self::Q5K => 176, // 256 values in 176 bytes
            Self::Q6K => 210, // 256 values in 210 bytes
            Self::Q8K => 292, // 256 values in 292 bytes
            // IQ types (importance-weighted quantization)
            Self::Iq1S => 50,   // 256 values in 50 bytes (~1.5625 bits/element)
            Self::Iq1M => 56,   // 256 values in 56 bytes (~1.75 bits/element)
            Self::Iq2Xxs => 66, // 256 values in 66 bytes (~2.0625 bits/element)
            Self::Iq2Xs => 74,  // 256 values in 74 bytes (~2.3125 bits/element)
            Self::Iq2S => 82,   // 256 values in 82 bytes (~2.5625 bits/element)
            Self::Iq3Xxs => 98, // 256 values in 98 bytes (~3.0625 bits/element)
            Self::Iq3S => 110,  // 256 values in 110 bytes (~3.4375 bits/element)
            Self::Iq4Nl => 18,  // 32 values in 18 bytes (~4.5 bits/element)
            Self::Iq4Xs => 136, // 256 values in 136 bytes (~4.25 bits/element)
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
            // Architecture-specific repacked variants. They store the same
            // 32-value Q4_0/IQ4_NL payloads, only laid out for tile kernels.
            Self::Q4_0_4_4 | Self::Q4_0_4_8 | Self::Q4_0_8_8 => 18,
            Self::Iq4Nl_4_4 | Self::Iq4Nl_4_8 | Self::Iq4Nl_8_8 => 18,
            // Ternary and MXFP4 formats from current ggml.
            Self::Tq1_0 => 54,  // 256 values: 48 qs + 4 qh + 2-byte scale
            Self::Tq2_0 => 66,  // 256 values: 64 qs + 2-byte scale
            Self::Mxfp4 => 17,  // 32 values: 1 E8M0 scale + 16 packed FP4 bytes
            Self::Nvfp4 => 36,  // 64 values: 4-byte scales + 32 packed FP4 bytes
            Self::Q1_0 => 18,   // 128 values: f16 scale + 16 packed 1-bit bytes
            Self::Pq2_0 => 34,  // 128 values: f16 scale + 32 packed 2-bit bytes
            Self::Ptq1_0 => 28, // 128 values: 24 qs + 2 qh + f16 scale
            Self::Iq2Ah => 66,  // 256 values: provisional 2-bit IQ2_AH block size
        }
    }

    /// Whether the type stores blocks of quantized values (as opposed to plain
    /// floats and integers). Such a file must declare
    /// `general.quantization_version`.
    pub fn is_quantized(&self) -> bool {
        self.block_size() > 1
    }

    /// Get the block size (number of elements per block) for quantized types.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::F64 => 1,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q4_0_4_4 | Self::Q4_0_4_8 | Self::Q4_0_8_8 => 32,
            Self::Iq4Nl_4_4 | Self::Iq4Nl_4_8 | Self::Iq4Nl_8_8 => 32,
            Self::Mxfp4 => 32,
            Self::Nvfp4 => 64,
            Self::Q1_0 => 128,
            Self::Pq2_0 | Self::Ptq1_0 => 128,
            Self::Q2K | Self::Q3K | Self::Q8K => 256,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
            Self::Tq1_0 | Self::Tq2_0 => 256,
            // IQ types: IQ4_NL uses 32, all others use 256
            Self::Iq4Nl => 32,
            Self::Iq1S
            | Self::Iq1M
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq2Ah
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq4Xs => 256,
        }
    }

    /// Parse a recognized GGML quantization type name (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_uppercase().as_str() {
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "Q4_0" => Some(Self::Q4_0),
            "Q4_1" => Some(Self::Q4_1),
            "Q5_0" => Some(Self::Q5_0),
            "Q5_1" => Some(Self::Q5_1),
            "Q8_0" => Some(Self::Q8_0),
            "Q8_1" => Some(Self::Q8_1),
            "Q2_K" | "Q2K" => Some(Self::Q2K),
            "Q3_K" | "Q3K" => Some(Self::Q3K),
            "Q4_K" | "Q4K" => Some(Self::Q4K),
            "Q5_K" | "Q5K" => Some(Self::Q5K),
            "Q6_K" | "Q6K" => Some(Self::Q6K),
            "Q8_K" | "Q8K" => Some(Self::Q8K),
            "IQ2_XXS" => Some(Self::Iq2Xxs),
            "IQ2_XS" => Some(Self::Iq2Xs),
            "IQ2_S" => Some(Self::Iq2S),
            "IQ2_AH" => Some(Self::Iq2Ah),
            "IQ3_XXS" => Some(Self::Iq3Xxs),
            "IQ3_S" => Some(Self::Iq3S),
            "IQ1_S" => Some(Self::Iq1S),
            "IQ1_M" => Some(Self::Iq1M),
            "IQ4_NL" => Some(Self::Iq4Nl),
            "IQ4_XS" => Some(Self::Iq4Xs),
            "TQ1_0" => Some(Self::Tq1_0),
            "TQ2_0" => Some(Self::Tq2_0),
            "MXFP4" => Some(Self::Mxfp4),
            "NVFP4" => Some(Self::Nvfp4),
            "Q1_0" => Some(Self::Q1_0),
            "PQ2_0" => Some(Self::Pq2_0),
            "PTQ1_0" => Some(Self::Ptq1_0),
            _ => None,
        }
    }

    /// Calculate the byte size for a tensor with given number of elements.
    pub fn tensor_size(&self, n_elements: usize) -> usize {
        let block_size = self.block_size();
        let n_blocks = n_elements.div_ceil(block_size);
        n_blocks * self.type_size()
    }

    /// Calculate the byte size with checked arithmetic.
    ///
    /// Returns `None` if the calculation would overflow.
    pub fn tensor_size_checked(&self, n_elements: usize) -> Option<usize> {
        let block_size = self.block_size();
        // (n_elements + block_size - 1) / block_size with overflow checking
        let n_blocks = n_elements.checked_add(block_size.checked_sub(1)?)? / block_size;
        n_blocks.checked_mul(self.type_size())
    }
}

/// GGUF metadata value types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MetadataValueType {
    /// 8-bit unsigned integer
    Uint8 = 0,
    /// 8-bit signed integer
    Int8 = 1,
    /// 16-bit unsigned integer
    Uint16 = 2,
    /// 16-bit signed integer
    Int16 = 3,
    /// 32-bit unsigned integer
    Uint32 = 4,
    /// 32-bit signed integer
    Int32 = 5,
    /// 32-bit float
    Float32 = 6,
    /// Boolean (1 byte)
    Bool = 7,
    /// UTF-8 string with length prefix
    String = 8,
    /// Array of values
    Array = 9,
    /// 64-bit unsigned integer
    Uint64 = 10,
    /// 64-bit signed integer
    Int64 = 11,
    /// 64-bit float
    Float64 = 12,
}

/// A metadata value in GGUF format.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    /// 8-bit unsigned integer
    Uint8(u8),
    /// 8-bit signed integer
    Int8(i8),
    /// 16-bit unsigned integer
    Uint16(u16),
    /// 16-bit signed integer
    Int16(i16),
    /// 32-bit unsigned integer
    Uint32(u32),
    /// 32-bit signed integer
    Int32(i32),
    /// 32-bit float
    Float32(f32),
    /// Boolean
    Bool(bool),
    /// UTF-8 string
    String(String),
    /// Array of values (all same type)
    Array(Vec<MetadataValue>),
    /// 64-bit unsigned integer
    Uint64(u64),
    /// 64-bit signed integer
    Int64(i64),
    /// 64-bit float
    Float64(f64),
}

impl MetadataValue {
    /// Get the type of this value.
    pub fn value_type(&self) -> MetadataValueType {
        match self {
            Self::Uint8(_) => MetadataValueType::Uint8,
            Self::Int8(_) => MetadataValueType::Int8,
            Self::Uint16(_) => MetadataValueType::Uint16,
            Self::Int16(_) => MetadataValueType::Int16,
            Self::Uint32(_) => MetadataValueType::Uint32,
            Self::Int32(_) => MetadataValueType::Int32,
            Self::Float32(_) => MetadataValueType::Float32,
            Self::Bool(_) => MetadataValueType::Bool,
            Self::String(_) => MetadataValueType::String,
            Self::Array(_) => MetadataValueType::Array,
            Self::Uint64(_) => MetadataValueType::Uint64,
            Self::Int64(_) => MetadataValueType::Int64,
            Self::Float64(_) => MetadataValueType::Float64,
        }
    }

    /// The value as an unsigned integer, if it is an integer type holding a
    /// non-negative value that fits.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(v) => Some(u64::from(*v)),
            Self::Uint16(v) => Some(u64::from(*v)),
            Self::Uint32(v) => Some(u64::from(*v)),
            Self::Uint64(v) => Some(*v),
            Self::Int8(v) => u64::try_from(*v).ok(),
            Self::Int16(v) => u64::try_from(*v).ok(),
            Self::Int32(v) => u64::try_from(*v).ok(),
            Self::Int64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// The value as a signed integer, if it is an integer type that fits.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int8(v) => Some(i64::from(*v)),
            Self::Int16(v) => Some(i64::from(*v)),
            Self::Int32(v) => Some(i64::from(*v)),
            Self::Int64(v) => Some(*v),
            Self::Uint8(v) => Some(i64::from(*v)),
            Self::Uint16(v) => Some(i64::from(*v)),
            Self::Uint32(v) => Some(i64::from(*v)),
            Self::Uint64(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// The value as a float: a float type, or an integer (converted).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float32(v) => Some(f64::from(*v)),
            Self::Float64(v) => Some(*v),
            other => other
                .as_i64()
                .map(|v| v as f64)
                .or_else(|| other.as_u64().map(|v| v as f64)),
        }
    }

    /// The value as a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// The value as a bool.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// The value as an array.
    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Get the element type for arrays.
    pub fn array_element_type(&self) -> Option<MetadataValueType> {
        match self {
            Self::Array(arr) => arr.first().map(|v| v.value_type()),
            _ => None,
        }
    }
}

/// Information about a tensor in the GGUF file.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TensorInfo {
    /// Name of the tensor (max 64 bytes).
    pub name: String,
    /// Number of dimensions.
    pub n_dimensions: u32,
    /// Dimensions of the tensor.
    pub dimensions: Vec<u64>,
    /// Data type of the tensor.
    pub dtype: GgmlType,
    /// Offset of tensor data (relative to tensor_data section).
    pub offset: u64,
}

/// Error type for tensor size calculations.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum TensorSizeError {
    /// Integer overflow in element count calculation.
    #[error("Integer overflow calculating tensor element count")]
    ElementCountOverflow,
    /// Tensor element count exceeds usize limits.
    #[error("Tensor element count {0} exceeds system limits")]
    ElementCountTooLarge(u64),
    /// Integer overflow in byte size calculation.
    #[error("Integer overflow calculating tensor byte size")]
    ByteSizeOverflow,
}

impl TensorInfo {
    /// Create a new tensor info.
    pub fn new(name: impl Into<String>, dimensions: Vec<u64>, dtype: GgmlType) -> Self {
        let name = name.into();
        let n_dimensions = dimensions.len() as u32;
        Self {
            name,
            n_dimensions,
            dimensions,
            dtype,
            offset: 0, // Set by writer
        }
    }

    /// Get the number of elements in the tensor with checked arithmetic.
    ///
    /// Returns an error if the calculation would overflow.
    pub fn n_elements_checked(&self) -> Result<usize, TensorSizeError> {
        let total = self
            .dimensions
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .ok_or(TensorSizeError::ElementCountOverflow)?;

        usize::try_from(total).map_err(|_| TensorSizeError::ElementCountTooLarge(total))
    }

    /// Get the number of elements in the tensor.
    ///
    /// # Panics
    /// Panics if the calculation would overflow. Prefer `n_elements_checked`
    /// when processing untrusted input (e.g., GGUF files from external sources).
    pub fn n_elements(&self) -> usize {
        self.n_elements_checked()
            .expect("tensor element count overflow — use n_elements_checked() for untrusted input")
    }

    /// Get the byte size of the tensor data with checked arithmetic.
    ///
    /// Returns an error if the calculation would overflow.
    pub fn byte_size_checked(&self) -> Result<usize, TensorSizeError> {
        let n_elements = self.n_elements_checked()?;
        self.dtype
            .tensor_size_checked(n_elements)
            .ok_or(TensorSizeError::ByteSizeOverflow)
    }

    /// Get the byte size of the tensor data.
    ///
    /// # Panics
    /// Panics if the calculation would overflow. Prefer `byte_size_checked`
    /// when processing untrusted input (e.g., GGUF files from external sources).
    pub fn byte_size(&self) -> usize {
        self.byte_size_checked()
            .expect("tensor byte size overflow — use byte_size_checked() for untrusted input")
    }
}

/// Standard metadata keys for GGUF files.
pub mod keys {
    // General (required)
    /// Model architecture name
    pub const GENERAL_ARCHITECTURE: &str = "general.architecture";
    /// Quantization format version
    pub const GENERAL_QUANTIZATION_VERSION: &str = "general.quantization_version";
    /// Data alignment
    pub const GENERAL_ALIGNMENT: &str = "general.alignment";

    // General metadata (optional)
    /// Model name
    pub const GENERAL_NAME: &str = "general.name";
    /// Model author
    pub const GENERAL_AUTHOR: &str = "general.author";
    /// Model version
    pub const GENERAL_VERSION: &str = "general.version";
    /// Model description
    pub const GENERAL_DESCRIPTION: &str = "general.description";
    /// File type (quantization)
    pub const GENERAL_FILE_TYPE: &str = "general.file_type";

    // LLM architecture (use with architecture prefix, e.g., "llama.")
    /// Context length
    pub const LLM_CONTEXT_LENGTH: &str = "context_length";
    /// Embedding size
    pub const LLM_EMBEDDING_LENGTH: &str = "embedding_length";
    /// Number of transformer blocks
    pub const LLM_BLOCK_COUNT: &str = "block_count";
    /// Feed-forward layer size
    pub const LLM_FEED_FORWARD_LENGTH: &str = "feed_forward_length";
    /// Number of attention heads
    pub const LLM_ATTENTION_HEAD_COUNT: &str = "attention.head_count";
    /// Number of KV attention heads (for GQA)
    pub const LLM_ATTENTION_HEAD_COUNT_KV: &str = "attention.head_count_kv";
    /// Layer norm epsilon
    pub const LLM_ATTENTION_LAYER_NORM_EPSILON: &str = "attention.layer_norm_epsilon";
    /// RMS norm epsilon
    pub const LLM_ATTENTION_LAYER_NORM_RMS_EPSILON: &str = "attention.layer_norm_rms_epsilon";
    /// RoPE dimension count
    pub const LLM_ROPE_DIMENSION_COUNT: &str = "rope.dimension_count";
    /// RoPE frequency base
    pub const LLM_ROPE_FREQ_BASE: &str = "rope.freq_base";
    /// Expert count (MoE)
    pub const LLM_EXPERT_COUNT: &str = "expert_count";
    /// Experts used per token (MoE)
    pub const LLM_EXPERT_USED_COUNT: &str = "expert_used_count";

    // Tokenizer
    /// Tokenizer model type
    pub const TOKENIZER_MODEL: &str = "tokenizer.ggml.model";
    /// Token list
    pub const TOKENIZER_TOKENS: &str = "tokenizer.ggml.tokens";
    /// Token scores
    pub const TOKENIZER_SCORES: &str = "tokenizer.ggml.scores";
    /// Token types
    pub const TOKENIZER_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
    /// BPE merges
    pub const TOKENIZER_MERGES: &str = "tokenizer.ggml.merges";
    /// Added tokens
    pub const TOKENIZER_ADDED_TOKENS: &str = "tokenizer.ggml.added_tokens";
    /// BOS token ID
    pub const TOKENIZER_BOS_TOKEN_ID: &str = "tokenizer.ggml.bos_token_id";
    /// EOS token ID
    pub const TOKENIZER_EOS_TOKEN_ID: &str = "tokenizer.ggml.eos_token_id";
    /// Unknown token ID
    pub const TOKENIZER_UNK_TOKEN_ID: &str = "tokenizer.ggml.unknown_token_id";
    /// Padding token ID
    pub const TOKENIZER_PAD_TOKEN_ID: &str = "tokenizer.ggml.padding_token_id";
    /// Chat template
    pub const TOKENIZER_CHAT_TEMPLATE: &str = "tokenizer.chat_template";
    /// Named chat template list
    pub const TOKENIZER_CHAT_TEMPLATES: &str = "tokenizer.chat_templates";
    /// Named chat template key prefix; append the sanitized template name.
    pub const TOKENIZER_CHAT_TEMPLATE_N_PREFIX: &str = "tokenizer.chat_template.";
    /// Pre-tokenizer type
    pub const TOKENIZER_PRE: &str = "tokenizer.ggml.pre";
    /// Token type count for BERT-style tokenizers
    pub const TOKENIZER_TOKEN_TYPE_COUNT: &str = "tokenizer.ggml.token_type_count";
    /// EOT token ID
    pub const TOKENIZER_EOT_TOKEN_ID: &str = "tokenizer.ggml.eot_token_id";
    /// EOM token ID
    pub const TOKENIZER_EOM_TOKEN_ID: &str = "tokenizer.ggml.eom_token_id";
    /// Separator token ID
    pub const TOKENIZER_SEP_TOKEN_ID: &str = "tokenizer.ggml.seperator_token_id";
    /// Mask token ID
    pub const TOKENIZER_MASK_TOKEN_ID: &str = "tokenizer.ggml.mask_token_id";
    /// Whether to add BOS during tokenization
    pub const TOKENIZER_ADD_BOS: &str = "tokenizer.ggml.add_bos_token";
    /// Whether to add EOS during tokenization
    pub const TOKENIZER_ADD_EOS: &str = "tokenizer.ggml.add_eos_token";
    /// Whether to add SEP during tokenization
    pub const TOKENIZER_ADD_SEP: &str = "tokenizer.ggml.add_sep_token";
    /// Whether to add a space prefix during tokenization
    pub const TOKENIZER_ADD_SPACE_PREFIX: &str = "tokenizer.ggml.add_space_prefix";
    /// Whether to remove extra whitespace during tokenization
    pub const TOKENIZER_REMOVE_EXTRA_WHITESPACES: &str = "tokenizer.ggml.remove_extra_whitespaces";
    /// Full HuggingFace tokenizer JSON for provenance/debugging
    pub const TOKENIZER_HF_JSON: &str = "tokenizer.huggingface.json";
}

/// File type enumeration for quantized models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum FileType {
    /// All F32
    AllF32 = 0,
    /// Mostly F16
    MostlyF16 = 1,
    /// Mostly Q4_0
    MostlyQ4_0 = 2,
    /// Mostly Q4_1
    MostlyQ4_1 = 3,
    /// Mostly Q8_0
    MostlyQ8_0 = 7,
    /// Mostly Q5_0
    MostlyQ5_0 = 8,
    /// Mostly Q5_1
    MostlyQ5_1 = 9,
    /// Mostly Q2_K
    MostlyQ2K = 10,
    /// Mostly Q3_K_S
    MostlyQ3KS = 11,
    /// Mostly Q3_K_M
    MostlyQ3KM = 12,
    /// Mostly Q3_K_L
    MostlyQ3KL = 13,
    /// Mostly Q4_K_S
    MostlyQ4KS = 14,
    /// Mostly Q4_K_M
    MostlyQ4KM = 15,
    /// Mostly Q5_K_S
    MostlyQ5KS = 16,
    /// Mostly Q5_K_M
    MostlyQ5KM = 17,
    /// Mostly Q6_K
    MostlyQ6K = 18,
    /// Mostly IQ2_XXS
    MostlyIq2Xxs = 19,
    /// Mostly IQ2_XS
    MostlyIq2Xs = 20,
    /// Mostly Q2_K_S
    MostlyQ2KS = 21,
    /// Mostly IQ3_XS
    MostlyIq3Xs = 22,
    /// Mostly IQ3_XXS
    MostlyIq3Xxs = 23,
    /// Mostly IQ1_S
    MostlyIq1S = 24,
    /// Mostly IQ4_NL
    MostlyIq4Nl = 25,
    /// Mostly IQ3_S
    MostlyIq3S = 26,
    /// Mostly IQ3_M
    MostlyIq3M = 27,
    /// Mostly IQ2_S
    MostlyIq2S = 28,
    /// Mostly IQ2_M
    MostlyIq2M = 29,
    /// Mostly IQ4_XS
    MostlyIq4Xs = 30,
    /// Mostly IQ1_M
    MostlyIq1M = 31,
    /// Mostly BF16
    MostlyBf16 = 32,
    /// Mostly TQ1_0
    MostlyTq1_0 = 36,
    /// Mostly TQ2_0
    MostlyTq2_0 = 37,
    /// Mostly MXFP4 MoE
    MostlyMxfp4Moe = 38,
    /// Mostly NVFP4
    MostlyNvfp4 = 39,
    /// Mostly Q1_0
    MostlyQ1_0 = 40,
}

#[cfg(test)]
mod tests {
    use super::GgmlType;

    #[test]
    fn current_ggml_block_sizes_are_accounted_for() {
        assert_eq!(GgmlType::Tq1_0.block_size(), 256);
        assert_eq!(GgmlType::Tq1_0.type_size(), 54);
        assert_eq!(GgmlType::Tq2_0.block_size(), 256);
        assert_eq!(GgmlType::Tq2_0.type_size(), 66);
        assert_eq!(GgmlType::Mxfp4.block_size(), 32);
        assert_eq!(GgmlType::Mxfp4.type_size(), 17);
        assert_eq!(GgmlType::Nvfp4.block_size(), 64);
        assert_eq!(GgmlType::Nvfp4.type_size(), 36);
        assert_eq!(GgmlType::Q1_0.block_size(), 128);
        assert_eq!(GgmlType::Q1_0.type_size(), 18);
        assert_eq!(GgmlType::Pq2_0.block_size(), 128);
        assert_eq!(GgmlType::Pq2_0.type_size(), 34);
        assert_eq!(GgmlType::Ptq1_0.block_size(), 128);
        assert_eq!(GgmlType::Ptq1_0.type_size(), 28);
        assert_eq!(GgmlType::Iq2Ah.block_size(), 256);
        assert_eq!(GgmlType::Iq2Ah.type_size(), 66);
        assert_eq!(GgmlType::try_from(142), Ok(GgmlType::Pq2_0));
        assert_eq!(GgmlType::try_from(143), Ok(GgmlType::Ptq1_0));
        assert_eq!(GgmlType::try_from(144), Ok(GgmlType::Iq2Ah));
        assert_eq!(GgmlType::from_name("pq2_0"), Some(GgmlType::Pq2_0));
        assert_eq!(GgmlType::from_name("PTQ1_0"), Some(GgmlType::Ptq1_0));
        assert_eq!(GgmlType::from_name("iq2_ah"), Some(GgmlType::Iq2Ah));
    }

    #[test]
    fn metadata_accessors_convert_only_when_lossless() {
        use super::MetadataValue as V;
        assert_eq!(V::Uint8(7).as_u64(), Some(7));
        assert_eq!(V::Int32(-1).as_u64(), None);
        assert_eq!(V::Int32(-1).as_i64(), Some(-1));
        assert_eq!(V::Uint64(u64::MAX).as_i64(), None);
        assert_eq!(V::Uint32(3).as_f64(), Some(3.0));
        assert_eq!(V::Int16(-2).as_f64(), Some(-2.0));
        assert_eq!(V::Float32(0.5).as_f64(), Some(0.5));
        assert_eq!(V::String("x".into()).as_u64(), None);
        assert_eq!(V::String("x".into()).as_str(), Some("x"));
        assert_eq!(V::Bool(true).as_bool(), Some(true));
        assert_eq!(
            V::Array(vec![V::Uint8(1)]).as_array().map(<[_]>::len),
            Some(1)
        );
    }
}
