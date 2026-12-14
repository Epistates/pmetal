//! Error types for `pmetal-music`.

use thiserror::Error;

/// Result alias for `pmetal-music`.
pub type Result<T> = std::result::Result<T, MusicError>;

/// Errors produced by ACE-Music loading, planning, DiT synthesis, and audio decoding.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MusicError {
    /// Invalid request parameter or configuration.
    #[error("invalid music request: {0}")]
    InvalidRequest(String),

    /// Missing or malformed checkpoint config or weights.
    #[error("model configuration error: {0}")]
    Config(String),

    /// Tokenizer loading or token range validation failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Planning / YAML / ABC contract violation.
    #[error("composition stage error: {0}")]
    Protocol(String),

    /// Bidirectional GDN DiT error.
    #[error("DiT error: {0}")]
    DiT(String),

    /// 48 kHz spectral audio decoder error.
    #[error("audio decoder error: {0}")]
    Decoder(String),

    /// Timeline or end-to-end pipeline error.
    #[error("music pipeline error: {0}")]
    Pipeline(String),

    /// Missing bundle directory or component.
    #[error("missing ACE-Music component: {0}")]
    MissingComponent(String),

    /// Generation was cancelled by the caller.
    #[error("music generation cancelled")]
    Cancelled,

    /// Underlying MLX error.
    #[error("MLX error: {0}")]
    Mlx(#[from] pmetal_runtime::compat::Exception),

    /// Underlying MLX/Metal runtime error.
    #[error("runtime error: {0}")]
    Runtime(#[from] pmetal_runtime::RuntimeError),

    /// Underlying audio/vocoder error.
    #[error("audio error: {0}")]
    Vocoder(#[from] pmetal_vocoder::VocoderError),

    /// Model loading error.
    #[error("weight load error: {0}")]
    Load(#[from] pmetal_models::LoadError),

    /// Core PMetal / Hub error.
    #[error("{0}")]
    Core(#[from] pmetal_core::PMetalError),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parsing error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
