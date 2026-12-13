//! Common type definitions.

use serde::{Deserialize, Serialize};

/// Deserializers that read JSON's stand-in for a non-finite float back.
///
/// JSON has no NaN or infinity, so `serde_json` writes them as `null`. A
/// plain `f64` field then fails to read its own output, which loses the one
/// event a monitor most needs: the step where the loss diverged. Fields that
/// carry measurements read `null` as NaN instead.
pub(crate) mod lenient_f64 {
    use serde::{Deserialize, Deserializer};
    use std::collections::HashMap;

    /// A float, or `null` read as NaN.
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
    }

    /// A map of floats, any of which may be `null`.
    pub(crate) fn map<'de, D: Deserializer<'de>>(d: D) -> Result<HashMap<String, f64>, D::Error> {
        let raw = HashMap::<String, Option<f64>>::deserialize(d)?;
        Ok(raw
            .into_iter()
            .map(|(k, v)| (k, v.unwrap_or(f64::NAN)))
            .collect())
    }
}

/// Data type for tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Dtype {
    /// 32-bit floating point.
    Float32,
    /// 16-bit floating point.
    Float16,
    /// Brain floating point (16-bit).
    #[default]
    BFloat16,
    /// 8-bit floating point (E4M3).
    Float8E4M3,
    /// 8-bit floating point (E5M2).
    Float8E5M2,
    /// 32-bit integer.
    Int32,
    /// 64-bit integer.
    Int64,
    /// 8-bit unsigned integer.
    UInt8,
    /// Boolean.
    Bool,
}

impl Dtype {
    /// Size of the dtype in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        match self {
            Self::Float32 | Self::Int32 => 4,
            Self::Float16 | Self::BFloat16 => 2,
            Self::Float8E4M3 | Self::Float8E5M2 | Self::UInt8 | Self::Bool => 1,
            Self::Int64 => 8,
        }
    }
}

/// Quantization scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Quantization {
    /// No quantization (full precision).
    #[default]
    None,
    /// 4-bit Normal Float quantization.
    NF4,
    /// 4-bit Floating Point quantization.
    FP4,
    /// 8-bit integer quantization.
    Int8,
    /// 8-bit floating point quantization.
    FP8,
    // ── GGUF K-quant variants ────────────────────────────────────────────────
    /// GGUF Q4_0: 4-bit, legacy block format (32 weights, 1 fp16 scale).
    #[serde(rename = "q4_0")]
    Q4_0,
    /// GGUF Q5_0: 5-bit, legacy block format (32 weights, 1 fp16 scale).
    #[serde(rename = "q5_0")]
    Q5_0,
    /// GGUF Q8_0: 8-bit, legacy block format (32 weights, 1 fp16 scale).
    #[serde(rename = "q8_0")]
    Q8_0,
    /// GGUF Q2_K: 2-bit super-block K-quant with 6-bit scales.
    #[serde(rename = "q2k")]
    Q2K,
    /// GGUF Q3_K: 3-bit super-block K-quant with 6-bit scales.
    #[serde(rename = "q3k")]
    Q3K,
    /// GGUF Q4_K_M: 4-bit medium K-quant (mixed 4/6-bit scales).
    #[serde(rename = "q4km")]
    Q4KM,
    /// GGUF Q5_K_M: 5-bit medium K-quant (mixed 5/6-bit scales).
    #[serde(rename = "q5km")]
    Q5KM,
    /// GGUF Q6_K: 6-bit super-block K-quant with 8-bit scales.
    #[serde(rename = "q6k")]
    Q6K,
    /// GGUF Q8_K: 8-bit super-block K-quant (full weights, used for MoE gates).
    #[serde(rename = "q8k")]
    Q8K,
}

/// Evaluation metrics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct EvalMetrics {
    /// Loss value.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub loss: f64,
    /// Perplexity.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub perplexity: f64,
    /// Accuracy (if applicable).
    pub accuracy: Option<f64>,
    /// Custom metrics.
    #[serde(deserialize_with = "lenient_f64::map")]
    pub custom: std::collections::HashMap<String, f64>,
}

/// Training state tracked during training loop.
///
/// This is the canonical training state used across all trainers.
/// Algorithm-specific trainers can extend this with additional fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct TrainingState {
    /// Current global step.
    pub step: usize,
    /// Current epoch.
    pub epoch: usize,
    /// Current loss value.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub loss: f64,
    /// Current learning rate.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub learning_rate: f64,
    /// Total tokens processed.
    pub tokens_processed: usize,
    /// Gradient norm (if computed).
    pub grad_norm: Option<f64>,
    /// Best validation loss seen.
    pub best_val_loss: Option<f64>,
    /// Samples processed in current epoch.
    pub epoch_samples: usize,
    /// Total training time in seconds.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub elapsed_secs: f64,
}

impl TrainingState {
    /// Create a new training state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Tokens per second throughput.
    #[must_use]
    pub fn tokens_per_sec(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.tokens_processed as f64 / self.elapsed_secs
        } else {
            0.0
        }
    }

    /// Update state after a training step.
    pub fn update_step(&mut self, loss: f64, lr: f64, tokens: usize) {
        self.step += 1;
        self.loss = loss;
        self.learning_rate = lr;
        self.tokens_processed += tokens;
        self.epoch_samples += 1;
    }

    /// Advance to next epoch.
    pub fn next_epoch(&mut self) {
        self.epoch += 1;
        self.epoch_samples = 0;
    }
}

/// Rich per-step metrics for dashboard and callback consumption.
///
/// Carries timing breakdown, throughput, and learning rate alongside loss.
/// Used by `TrainingCallback::on_step_end_with_metrics` to feed real-time
/// dashboards and JSONL loggers with complete training telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct StepMetrics {
    /// Step number.
    pub step: usize,
    /// Current epoch (0-indexed).
    pub epoch: usize,
    /// Total number of epochs.
    pub total_epochs: usize,
    /// Total number of training steps (if known).
    pub total_steps: usize,
    /// Loss value.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub loss: f64,
    /// Learning rate.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub lr: f64,
    /// Tokens processed per second.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub tok_sec: f64,
    /// ANE forward pass time (ms). Zero for GPU-only training.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub ane_fwd_ms: f64,
    /// ANE backward pass time (ms). Zero for GPU-only training.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub ane_bwd_ms: f64,
    /// RMSNorm CPU time (ms).
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub rmsnorm_ms: f64,
    /// cblas weight gradient time (ms).
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub cblas_ms: f64,
    /// Adam optimizer time (ms).
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub adam_ms: f64,
    /// Total step time (ms).
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub total_ms: f64,
    /// Number of tokens in this step.
    pub tokens: usize,
    /// Gradient norm (if computed).
    pub grad_norm: Option<f64>,
    /// GPU forward+backward time (ms). Zero for ANE-only training.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub gpu_fwd_bwd_ms: f64,
    /// Optimizer step time (ms) — covers Metal fused, MLX, or CPU Adam.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub optimizer_ms: f64,
    /// I/O staging time (ms) — IOSurface writes + expert pread.
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub io_staging_ms: f64,
    /// Overhead not attributed to any category (ms).
    #[serde(deserialize_with = "lenient_f64::deserialize")]
    pub overhead_ms: f64,
}

/// Checkpoint metadata for saving/loading training state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CheckpointMetadata {
    /// Training state at checkpoint.
    pub state: TrainingState,
    /// Model configuration hash for validation.
    pub config_hash: Option<String>,
    /// Timestamp when checkpoint was created.
    pub timestamp: String,
    /// PMetal version.
    pub version: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_size_bytes_matches_element_width() {
        assert_eq!(Dtype::Float32.size_bytes(), 4);
        assert_eq!(Dtype::Int32.size_bytes(), 4);
        assert_eq!(Dtype::Float16.size_bytes(), 2);
        assert_eq!(Dtype::BFloat16.size_bytes(), 2);
        assert_eq!(Dtype::Float8E4M3.size_bytes(), 1);
        assert_eq!(Dtype::Float8E5M2.size_bytes(), 1);
        assert_eq!(Dtype::UInt8.size_bytes(), 1);
        assert_eq!(Dtype::Bool.size_bytes(), 1);
        assert_eq!(Dtype::Int64.size_bytes(), 8);
    }

    #[test]
    fn training_state_updates_steps_epochs_and_throughput() {
        let mut state = TrainingState::new();
        assert_eq!(state.step, 0);
        assert_eq!(state.epoch, 0);
        assert_eq!(state.tokens_per_sec(), 0.0);

        state.update_step(1.5, 2e-4, 250);
        assert_eq!(state.step, 1);
        assert_eq!(state.loss, 1.5);
        assert_eq!(state.learning_rate, 2e-4);
        assert_eq!(state.tokens_processed, 250);
        assert_eq!(state.epoch_samples, 1);

        state.elapsed_secs = 0.5;
        assert!((state.tokens_per_sec() - 500.0).abs() < 1e-12);

        state.next_epoch();
        assert_eq!(state.epoch, 1);
        assert_eq!(state.epoch_samples, 0);
        assert_eq!(state.step, 1);
    }

    #[test]
    fn lenient_f64_reads_null_back_as_nan() {
        let step_json = r#"{"step":3,"loss":null,"lr":0.001}"#;
        let step: StepMetrics = serde_json::from_str(step_json).unwrap();
        assert_eq!(step.step, 3);
        assert!(step.loss.is_nan());
        assert_eq!(step.lr, 0.001);

        let eval_json = r#"{"loss":null,"perplexity":1.5,"custom":{"acc":null,"f1":0.9}}"#;
        let eval: EvalMetrics = serde_json::from_str(eval_json).unwrap();
        assert!(eval.loss.is_nan());
        assert_eq!(eval.perplexity, 1.5);
        assert!(eval.custom["acc"].is_nan());
        assert_eq!(eval.custom["f1"], 0.9);

        let state_json = r#"{"step":2,"loss":null,"learning_rate":null}"#;
        let state: TrainingState = serde_json::from_str(state_json).unwrap();
        assert_eq!(state.step, 2);
        assert!(state.loss.is_nan());
        assert!(state.learning_rate.is_nan());
    }
}
