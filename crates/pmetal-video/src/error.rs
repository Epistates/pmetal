//! Errors surfaced by `pmetal-video`.

use thiserror::Error;

/// Result alias for `pmetal-video`.
pub type Result<T> = std::result::Result<T, VideoError>;

/// Errors produced when loading or running Wan video generation pipelines.
#[derive(Debug, Error)]
pub enum VideoError {
    /// Underlying filesystem or process I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON configuration parsing error.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    /// Image decoding/resizing error.
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    /// Shared image/FFmpeg/weight helper failure.
    #[error("diffusion/video I/O error: {0}")]
    ImageCrate(#[from] pmetal_image::ImageError),

    /// Runtime/MLX execution failure.
    #[error("MLX runtime error: {0}")]
    Runtime(#[from] pmetal_runtime::compat::Exception),

    /// Invalid or unsupported model configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Weight or safetensors loading mismatch.
    #[error("weight load error: {0}")]
    WeightLoad(String),

    /// Tokenizer loading or encoding error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Caller-supplied generation parameters are invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}
