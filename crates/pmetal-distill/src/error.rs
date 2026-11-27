//! Error types for knowledge distillation operations.

use thiserror::Error;

/// Errors that can occur during knowledge distillation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DistillError {
    /// Teacher model loading error.
    #[error("Failed to load teacher model: {0}")]
    TeacherLoad(String),

    /// Student model loading error.
    #[error("Failed to load student model: {0}")]
    StudentLoad(String),

    /// Logit cache error.
    #[error("Logit cache error: {0}")]
    LogitCache(String),

    /// Shape mismatch between teacher and student outputs.
    #[error("Shape mismatch: teacher {teacher:?}, student {student:?}")]
    ShapeMismatch {
        /// Teacher output shape.
        teacher: Vec<i32>,
        /// Student output shape.
        student: Vec<i32>,
    },

    /// Vocabulary size mismatch.
    #[error("Vocabulary size mismatch: teacher {teacher}, student {student}")]
    VocabMismatch {
        /// Teacher vocabulary size.
        teacher: usize,
        /// Student vocabulary size.
        student: usize,
    },

    /// Invalid temperature value.
    #[error("Invalid temperature: {0} (must be > 0)")]
    InvalidTemperature(f32),

    /// Invalid alpha value.
    #[error("Invalid alpha: {0} (must be in [0, 1])")]
    InvalidAlpha(f32),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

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

    /// A distillation config that is not valid YAML. The parser's error is
    /// the error's `source()`; its type is not part of this API.
    #[error("YAML error: {0}")]
    Yaml(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// A cached logit file that could not be encoded or decoded. The
    /// encoder's error is the error's `source()`; its type is not part of
    /// this API.
    #[error("Bitcode error: {0}")]
    Bitcode(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// Layer mapping error.
    #[error("Layer mapping error: {0}")]
    LayerMapping(String),

    /// Metal GPU error.
    #[error("Metal GPU error: {0}")]
    Metal(String),

    /// Generic error for miscellaneous failures.
    #[error("{0}")]
    Other(String),
}

impl DistillError {
    /// JSON that could not be read or written.
    pub(crate) fn json(e: serde_json::Error) -> Self {
        Self::Serde(Box::new(e))
    }
}

/// Result type for distillation operations.
pub type Result<T> = std::result::Result<T, DistillError>;

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::DistillError;

    #[test]
    fn a_safetensors_failure_is_the_source() {
        let Err(cause) = safetensors::SafeTensors::deserialize(b"not a safetensors file") else {
            panic!("the bytes parsed as a safetensors file");
        };
        let message = cause.to_string();
        let error = DistillError::Safetensors(Box::new(cause));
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
        let Err(error) = crate::DistillConfig::from_yaml("teacher: [Qwen/Qwen3-8B") else {
            panic!("the text parsed as a distillation config");
        };
        assert!(matches!(error, DistillError::Yaml(_)), "{error:?}");
        let source = error.source().expect("the parser's error is the source");
        assert!(source.downcast_ref::<serde_saphyr::Error>().is_some());
        assert_eq!(error.to_string(), format!("YAML error: {source}"));
    }

    #[test]
    fn a_bitcode_failure_is_the_source() {
        let Err(cause) = bitcode::deserialize::<crate::CompressedLogits>(b"") else {
            panic!("no bytes decoded as cached logits");
        };
        let message = cause.to_string();
        let error = DistillError::Bitcode(Box::new(cause));
        let source = error.source().expect("the decoder's error is the source");
        assert!(source.downcast_ref::<bitcode::Error>().is_some());
        assert_eq!(error.to_string(), format!("Bitcode error: {message}"));
    }

    #[test]
    fn a_json_failure_is_the_source() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("metadata.json"), "not json").unwrap();
        let Err(error) = crate::LogitCache::load(dir.path()) else {
            panic!("a cache with unreadable metadata loaded");
        };
        assert!(matches!(error, DistillError::Serde(_)), "{error:?}");
        let source = error.source().expect("the parser's error is the source");
        assert!(source.downcast_ref::<serde_json::Error>().is_some());
        assert_eq!(error.to_string(), format!("Serialization error: {source}"));
    }
}
