//! Minimal offline stub of `pmetal_core` exposing only the error API used by
//! `crates/pmetal-core/src/torch/pickle.rs`.

use std::fmt;

/// Result type alias matching `pmetal_core::Result`.
pub type Result<T> = std::result::Result<T, PMetalError>;

/// Minimal error type matching the `pmetal_core::PMetalError` variant used by
/// the PyTorch pickle loader.
#[derive(Debug)]
#[non_exhaustive]
pub enum PMetalError {
    /// Serialization errors.
    Serialization(String),
}

impl fmt::Display for PMetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialization(msg) => write!(f, "Serialization error: {msg}"),
        }
    }
}

impl std::error::Error for PMetalError {}
