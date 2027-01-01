//! Error types for Metal operations.

use std::fmt;
use std::time::Duration;

/// Result type for Metal operations.
pub type Result<T> = std::result::Result<T, MetalError>;

/// Errors that can occur during Metal operations.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum MetalError {
    /// No Metal device found on the system.
    NoDevice,

    /// Failed to create command queue.
    CommandQueueCreation,

    /// Failed to create command buffer.
    CommandBufferCreation,

    /// Failed to create compute encoder.
    EncoderCreation,

    /// Failed to load Metal library.
    LibraryLoad(String),

    /// Failed to find function in library.
    FunctionNotFound(String),

    /// Failed to create compute pipeline.
    PipelineCreation(String),

    /// Failed to create buffer.
    BufferCreation {
        /// Size of buffer that failed to allocate.
        size: usize,
        /// Reason for failure.
        reason: String,
    },

    /// Buffer size mismatch.
    BufferSizeMismatch {
        /// Expected size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },

    /// Invalid configuration.
    InvalidConfig(String),

    /// Shader compilation error.
    ShaderCompilation(String),

    /// Command execution failed.
    ExecutionFailed(String),

    /// Dimension mismatch in operation.
    DimensionMismatch {
        /// Name of the parameter.
        param: &'static str,
        /// Expected value.
        expected: usize,
        /// Actual value.
        actual: usize,
    },

    /// Unsupported data type.
    UnsupportedDtype(String),

    /// Operation or format is unsupported on this platform or hardware build.
    Unsupported(String),

    /// GPU command buffer didn't complete within timeout (potential GPU hang).
    GpuTimeout {
        /// Operation ID of the timed-out command buffer.
        operation_id: u64,
        /// Timeout duration that was exceeded.
        timeout: Duration,
    },

    /// Metal 4 command buffer signaled its event without starting GPU execution.
    /// Safe to retry once on the Metal 3 fallback path.
    SubmissionSkipped {
        /// Double-buffered command slot index.
        slot: usize,
        /// Shared event signal value covering the submission.
        value: u64,
    },

    /// Metal 4 command buffer began executing on the GPU without recording its
    /// finish sentinel mark. Non-retryable; sticky GPU fault is latched.
    PartialExecution {
        /// Double-buffered command slot index.
        slot: usize,
        /// Shared event signal value covering the submission.
        value: u64,
        /// Diagnostic description of the incomplete mark state.
        reason: String,
    },

    /// Internal error (should not happen in normal operation).
    Internal(String),

    /// ANE not available on this device.
    #[cfg(feature = "ane")]
    AneNotAvailable,

    /// Private `AppleNeuralEngine.framework` selectors changed or are absent on
    /// this macOS version.
    #[cfg(feature = "ane")]
    AneAbiIncompatible {
        /// Human-readable list of missing classes/selectors.
        missing: String,
    },

    /// ANE model compilation failed.
    #[cfg(feature = "ane")]
    AneCompileFailed(String),

    /// ANE model loading failed.
    #[cfg(feature = "ane")]
    AneLoadFailed(String),

    /// ANE model evaluation failed.
    #[cfg(feature = "ane")]
    AneEvalFailed(String),

    /// IOSurface creation failed.
    #[cfg(feature = "ane")]
    IoSurfaceCreation {
        /// Requested size in bytes.
        size: usize,
        /// Reason for failure.
        reason: String,
    },

    /// MIL program generation error.
    #[cfg(feature = "ane")]
    MilGeneration(String),
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetalError::NoDevice => {
                write!(
                    f,
                    "No Metal device found. Ensure running on Apple Silicon or macOS with Metal support."
                )
            }
            MetalError::CommandQueueCreation => {
                write!(f, "Failed to create Metal command queue")
            }
            MetalError::CommandBufferCreation => {
                write!(f, "Failed to create Metal command buffer")
            }
            MetalError::EncoderCreation => {
                write!(f, "Failed to create Metal compute command encoder")
            }
            MetalError::LibraryLoad(msg) => {
                write!(f, "Failed to load Metal library: {}", msg)
            }
            MetalError::FunctionNotFound(name) => {
                write!(f, "Metal function '{}' not found in library", name)
            }
            MetalError::PipelineCreation(msg) => {
                write!(f, "Failed to create compute pipeline: {}", msg)
            }
            MetalError::BufferCreation { size, reason } => {
                write!(f, "Failed to create buffer of size {}: {}", size, reason)
            }
            MetalError::BufferSizeMismatch { expected, actual } => {
                write!(
                    f,
                    "Buffer size mismatch: expected {} bytes, got {} bytes",
                    expected, actual
                )
            }
            MetalError::InvalidConfig(msg) => {
                write!(f, "Invalid configuration: {}", msg)
            }
            MetalError::ShaderCompilation(msg) => {
                write!(f, "Shader compilation error: {}", msg)
            }
            MetalError::ExecutionFailed(msg) => {
                write!(f, "Command execution failed: {}", msg)
            }
            MetalError::DimensionMismatch {
                param,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "Dimension mismatch for '{}': expected {}, got {}",
                    param, expected, actual
                )
            }
            MetalError::UnsupportedDtype(dtype) => {
                write!(f, "Unsupported data type: {}", dtype)
            }
            MetalError::Unsupported(msg) => {
                write!(f, "Unsupported: {}", msg)
            }
            MetalError::GpuTimeout {
                operation_id,
                timeout,
            } => {
                write!(
                    f,
                    "GPU timeout: operation {} did not complete within {:?} (potential GPU hang)",
                    operation_id, timeout
                )
            }
            MetalError::SubmissionSkipped { slot, value } => {
                write!(
                    f,
                    "Metal 4 submission skipped without starting (slot={slot}, event={value}); retryable on Metal 3"
                )
            }
            MetalError::PartialExecution {
                slot,
                value,
                reason,
            } => {
                write!(
                    f,
                    "Metal 4 partial execution fault (slot={slot}, event={value}): {reason}"
                )
            }
            MetalError::Internal(msg) => {
                write!(f, "Internal error: {}", msg)
            }
            #[cfg(feature = "ane")]
            MetalError::AneNotAvailable => {
                write!(f, "Apple Neural Engine not available on this device")
            }
            #[cfg(feature = "ane")]
            MetalError::AneAbiIncompatible { missing } => {
                write!(
                    f,
                    "AppleNeuralEngine.framework ABI incompatible on this macOS version (missing: {missing})"
                )
            }
            #[cfg(feature = "ane")]
            MetalError::AneCompileFailed(msg) => {
                write!(f, "ANE compilation failed: {}", msg)
            }
            #[cfg(feature = "ane")]
            MetalError::AneLoadFailed(msg) => {
                write!(f, "ANE model loading failed: {}", msg)
            }
            #[cfg(feature = "ane")]
            MetalError::AneEvalFailed(msg) => {
                write!(f, "ANE evaluation failed: {}", msg)
            }
            #[cfg(feature = "ane")]
            MetalError::IoSurfaceCreation { size, reason } => {
                write!(
                    f,
                    "Failed to create IOSurface of {} bytes: {}",
                    size, reason
                )
            }
            #[cfg(feature = "ane")]
            MetalError::MilGeneration(msg) => {
                write!(f, "MIL program generation error: {}", msg)
            }
        }
    }
}

impl std::error::Error for MetalError {}

impl From<String> for MetalError {
    fn from(s: String) -> Self {
        MetalError::Internal(s)
    }
}

impl From<&str> for MetalError {
    fn from(s: &str) -> Self {
        MetalError::Internal(s.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn display_formats_variants_and_from_conversions_preserve_message() {
        let cases: Vec<(MetalError, &str)> = vec![
            (MetalError::NoDevice, "No Metal device"),
            (MetalError::CommandQueueCreation, "command queue"),
            (MetalError::CommandBufferCreation, "command buffer"),
            (MetalError::EncoderCreation, "compute command encoder"),
            (
                MetalError::LibraryLoad("bad metallib".into()),
                "bad metallib",
            ),
            (MetalError::FunctionNotFound("rope_f16".into()), "rope_f16"),
            (
                MetalError::BufferCreation {
                    size: 4096,
                    reason: "oom".into(),
                },
                "4096",
            ),
            (
                MetalError::BufferSizeMismatch {
                    expected: 64,
                    actual: 32,
                },
                "expected 64 bytes, got 32 bytes",
            ),
            (
                MetalError::DimensionMismatch {
                    param: "head_dim",
                    expected: 128,
                    actual: 64,
                },
                "head_dim",
            ),
            (
                MetalError::GpuTimeout {
                    operation_id: 7,
                    timeout: Duration::from_secs(5),
                },
                "operation 7",
            ),
            (
                MetalError::SubmissionSkipped { slot: 1, value: 9 },
                "slot=1, event=9",
            ),
            (
                MetalError::PartialExecution {
                    slot: 0,
                    value: 4,
                    reason: "missing finish mark".into(),
                },
                "missing finish mark",
            ),
        ];

        for (err, needle) in cases {
            let msg = err.to_string();
            assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
            assert!(err.source().is_none());
        }

        let from_str: MetalError = "boom".into();
        assert!(matches!(from_str, MetalError::Internal(ref s) if s == "boom"));
        let from_string: MetalError = String::from("kaput").into();
        assert!(matches!(from_string, MetalError::Internal(ref s) if s == "kaput"));
    }
}
