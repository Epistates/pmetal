//! Error types for model merging operations.

use thiserror::Error;

/// Errors that can occur during model merging.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MergeError {
    /// Model loading error.
    #[error("Failed to load model: {0}")]
    ModelLoad(String),

    /// Tensor not found in model.
    #[error("Tensor not found: {0}")]
    TensorNotFound(String),

    /// Shape mismatch between tensors.
    #[error("Shape mismatch for tensor '{name}': expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Tensor name.
        name: String,
        /// Expected shape.
        expected: Vec<i32>,
        /// Actual shape.
        actual: Vec<i32>,
    },

    /// Architecture mismatch between models.
    #[error("Architecture mismatch: {0}")]
    ArchitectureMismatch(String),

    /// Invalid merge configuration.
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    /// A runtime operation failed.
    #[error("Runtime error: {0}")]
    Runtime(#[from] pmetal_runtime::RuntimeError),

    /// MLX operation error.
    #[error("MLX error: {0}")]
    Mlx(#[from] pmetal_runtime::compat::Exception),

    /// Safetensors error.
    #[error("Safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),

    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization error.
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    /// YAML parsing error.
    #[error("YAML error: {0}")]
    Yaml(#[from] serde_saphyr::Error),

    /// HuggingFace Hub error.
    #[error("Hub error: {0}")]
    Hub(String),

    /// Method requires base model but none provided.
    #[error("Base model required for {method} merge but not provided")]
    BaseModelRequired {
        /// The merge method that requires a base model.
        method: String,
    },

    /// Not enough models for merge operation.
    #[error("Expected at least {expected} models, got {actual}")]
    NotEnoughModels {
        /// Expected number of models.
        expected: usize,
        /// Actual number of models.
        actual: usize,
    },

    /// Unsupported or unparseable dtype string.
    #[error("Unsupported dtype: {0}")]
    UnsupportedDtype(String),

    /// Dtypes disagree across input models for the same tensor.
    #[error(
        "Dtype mismatch for tensor '{name}': models report {dtypes:?}; \
         set `allow_mixed_dtype: true` to upcast to f32"
    )]
    DtypeMismatch {
        /// Tensor name.
        name: String,
        /// Per-model dtype labels (one per model).
        dtypes: Vec<String>,
    },
}

impl From<pmetal_hub::safetensors_index::IndexError> for MergeError {
    fn from(e: pmetal_hub::safetensors_index::IndexError) -> Self {
        use pmetal_hub::safetensors_index::IndexError;
        match e {
            IndexError::Io { source, .. } => Self::Io(source),
            IndexError::Json(e) => Self::Serde(e),
            IndexError::ShardEscapes(shard) => {
                Self::InvalidConfig(format!("shard filename '{shard}' contains path traversal"))
            }
            IndexError::Malformed(what) => Self::ModelLoad(what),
            // An index problem this crate has no variant for keeps its message.
            other => Self::ModelLoad(other.to_string()),
        }
    }
}

/// Result type for merge operations.
pub type Result<T> = std::result::Result<T, MergeError>;
