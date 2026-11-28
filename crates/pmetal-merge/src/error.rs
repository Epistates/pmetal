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

    /// A safetensors file could not be read or written. The cause is the
    /// error's `source()`; its type is not part of this API.
    #[error("Safetensors error: {0}")]
    Safetensors(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON that could not be read or written. The serializer's error is the
    /// error's `source()`; its type is not part of this API.
    #[error("Serialization error: {0}")]
    Serde(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// A merge config that is not valid YAML. The parser's error is the
    /// error's `source()`; its type is not part of this API.
    #[error("YAML error: {0}")]
    Yaml(#[source] Box<dyn std::error::Error + Send + Sync>),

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

impl MergeError {
    /// JSON that could not be read or written.
    pub(crate) fn json(e: serde_json::Error) -> Self {
        Self::Serde(Box::new(e))
    }
}

/// Result type for merge operations.
pub type Result<T> = std::result::Result<T, MergeError>;

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::MergeError;

    #[test]
    fn a_safetensors_failure_is_the_source() {
        let Err(cause) = safetensors::SafeTensors::deserialize(b"not a safetensors file") else {
            panic!("the bytes parsed as a safetensors file");
        };
        let message = cause.to_string();
        let error = MergeError::Safetensors(Box::new(cause));
        let source = error.source().expect("the safetensors error is the source");
        assert!(
            source
                .downcast_ref::<safetensors::SafeTensorError>()
                .is_some()
        );
        assert_eq!(source.to_string(), message);
        assert_eq!(error.to_string(), format!("Safetensors error: {message}"));
    }

    #[test]
    fn a_yaml_failure_is_the_source() {
        let Err(error) = crate::MergeConfig::from_yaml("merge_method: [linear") else {
            panic!("the text parsed as a merge config");
        };
        assert!(matches!(error, MergeError::Yaml(_)), "{error:?}");
        let source = error.source().expect("the parser's error is the source");
        assert!(source.downcast_ref::<serde_saphyr::Error>().is_some());
        assert_eq!(error.to_string(), format!("YAML error: {source}"));
    }

    #[test]
    fn a_json_failure_is_the_source() {
        let direct = MergeError::json(serde_json::from_str::<u32>("{").unwrap_err());
        let from_index = MergeError::from(
            pmetal_hub::safetensors_index::ShardIndex::parse(b"not json").unwrap_err(),
        );
        for error in [direct, from_index] {
            assert!(matches!(error, MergeError::Serde(_)), "{error:?}");
            let source = error.source().expect("the parser's error is the source");
            assert!(source.downcast_ref::<serde_json::Error>().is_some());
            assert_eq!(error.to_string(), format!("Serialization error: {source}"));
        }
    }
}
