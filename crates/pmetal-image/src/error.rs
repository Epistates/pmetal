//! Errors returned by image super-resolution and latent diffusion pipelines.

use pmetal_runtime::compat::Exception;

/// Error type for [`crate`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ImageError {
    /// Filesystem I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON configuration parsing failure.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Image decoding or encoding failure.
    #[error(transparent)]
    Image(#[from] image::ImageError),
    /// Video probing, decoding, or encoding failure via `ffmpeg` / GIF codecs.
    #[error("video I/O: {0}")]
    VideoIo(String),
    /// MLX runtime operation error.
    #[error("runtime: {0}")]
    Runtime(#[from] Exception),
    /// Hugging Face Hub download or path resolution failure.
    #[error("hub: {0}")]
    Hub(String),
    /// Checkpoint weights were missing, unexpected, or had an incompatible shape/dtype.
    #[error("loading weights: {0}")]
    WeightLoad(String),
    /// Model or pipeline configuration is invalid or unsupported.
    #[error("configuration: {0}")]
    InvalidConfig(String),
    /// Caller-supplied image or options are invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Prompt tokenization error.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
}

/// Result alias for [`crate`].
pub type Result<T> = std::result::Result<T, ImageError>;
