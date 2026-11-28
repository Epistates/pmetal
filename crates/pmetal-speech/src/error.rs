//! Errors.

use pmetal_runtime::compat::Exception;

/// What can go wrong loading or running a speech model.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SpeechError {
    /// A model's configuration is missing, malformed or unsupported.
    #[error("configuration: {0}")]
    Config(String),
    /// A checkpoint couldn't be read or didn't fit the model.
    #[error("loading weights: {0}")]
    Load(String),
    /// The request can't be served as asked (an unknown speaker, ...).
    #[error("{0}")]
    Request(String),
    /// Tokenizing failed.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// Fetching model files failed.
    #[error("hub: {0}")]
    Hub(String),
    /// The audio decoder failed.
    #[error(transparent)]
    Vocoder(#[from] pmetal_vocoder::VocoderError),
    /// A runtime operation failed.
    #[error("runtime: {0}")]
    Runtime(#[from] Exception),
    /// I/O.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, SpeechError>;

impl From<pmetal_models::loader::LoadError> for SpeechError {
    fn from(e: pmetal_models::loader::LoadError) -> Self {
        Self::Load(e.to_string())
    }
}

impl From<pmetal_core::PMetalError> for SpeechError {
    fn from(e: pmetal_core::PMetalError) -> Self {
        Self::Tokenizer(e.to_string())
    }
}
