//! Off-subject firing/KL audit and anchor regression gates.

use super::gates_math::{
    self, AnchorInputs, AnchorThresholds, GateMathError, OffSubjectThresholds, ProbeObservation,
};
use super::*;

impl From<GateMathError> for ContinualGuardError {
    fn from(err: GateMathError) -> Self {
        match err {
            GateMathError::InsufficientProbes { provided, required } => {
                Self::InsufficientProbes { provided, required }
            }
            GateMathError::InvalidMetric { metric, detail } => {
                Self::InvalidMetric { metric, detail }
            }
            GateMathError::OffSubjectAuditFailed {
                max_kl,
                max_kl_limit,
                mean_kl,
                mean_kl_limit,
                firing_rate,
                firing_rate_limit,
                firing_drift,
                firing_drift_limit,
                fired_probes,
                total_probes,
            } => Self::OffSubjectAuditFailed {
                max_kl,
                max_kl_limit,
                mean_kl,
                mean_kl_limit,
                firing_rate,
                firing_rate_limit,
                firing_drift,
                firing_drift_limit,
                fired_probes,
                total_probes,
            },
            GateMathError::AnchorRegression {
                sample_count,
                min_samples,
                loss_delta,
                max_loss_increase,
                accuracy_drop,
                max_accuracy_drop,
            } => Self::AnchorRegression {
                sample_count,
                min_samples,
                loss_delta,
                max_loss_increase,
                accuracy_drop,
                max_accuracy_drop,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Off-Subject Firing / KL Audit & Anchor Regression Gates
// ---------------------------------------------------------------------------

/// Compute forward KL divergence `D_KL(softmax(base_logits) || softmax(edited_logits))`
/// in nats using numerically stable log-softmax.
pub fn kl_divergence_from_logits(
    base_logits: &[f32],
    edited_logits: &[f32],
) -> Result<f64, ContinualGuardError> {
    gates_math::kl_divergence_from_logits(base_logits, edited_logits).map_err(Into::into)
}

/// Evaluation outcome for one off-subject probe prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeOutcome {
    pub probe_id: String,
    /// Forward KL divergence `D_KL(P_base || P_new)` in nats (`>= 0.0`).
    pub kl_divergence: f64,
    /// Off-subject LoRA firing/activation magnitude (`>= 0.0`).
    pub firing_magnitude: f64,
}

/// Complete off-subject audit probe suite measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffSubjectSuite {
    /// Pre-edit baseline off-subject firing fraction (`0.0..=1.0`).
    pub baseline_firing_rate: f64,
    /// Per-probe KL & firing measurements (default minimum: 256 probes).
    pub outcomes: Vec<ProbeOutcome>,
}

/// Summary produced by [`evaluate_off_subject_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffSubjectReport {
    pub total_probes: usize,
    pub fired_probes: usize,
    pub firing_rate: f64,
    pub firing_rate_drift: f64,
    pub max_kl: f64,
    pub mean_kl: f64,
}

/// Evaluate the off-subject firing & KL regression audit gate (fail-closed).
pub fn evaluate_off_subject_gate(
    suite: &OffSubjectSuite,
    config: &ContinualGuardConfig,
) -> Result<OffSubjectReport, ContinualGuardError> {
    let thresholds = OffSubjectThresholds {
        min_off_subject_probes: config.min_off_subject_probes,
        max_probe_kl: config.max_probe_kl,
        max_mean_kl: config.max_mean_kl,
        firing_magnitude_threshold: config.firing_magnitude_threshold,
        firing_kl_threshold: config.firing_kl_threshold,
        max_off_subject_firing_rate: config.max_off_subject_firing_rate,
        max_firing_rate_drift: config.max_firing_rate_drift,
    };
    let observations = suite.outcomes.iter().map(|probe| ProbeObservation {
        probe_id: probe.probe_id.as_str(),
        kl_divergence: probe.kl_divergence,
        firing_magnitude: probe.firing_magnitude,
    });
    let summary = gates_math::evaluate_off_subject_gate(
        suite.baseline_firing_rate,
        observations,
        &thresholds,
    )?;
    Ok(OffSubjectReport {
        total_probes: summary.total_probes,
        fired_probes: summary.fired_probes,
        firing_rate: summary.firing_rate,
        firing_rate_drift: summary.firing_rate_drift,
        max_kl: summary.max_kl,
        mean_kl: summary.mean_kl,
    })
}

/// Baseline vs post-edit evaluation metrics on the anchor benchmark set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorMetrics {
    pub sample_count: usize,
    pub baseline_loss: f64,
    pub post_loss: f64,
    pub baseline_accuracy: f64,
    pub post_accuracy: f64,
}

/// Summary produced by [`evaluate_anchor_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorReport {
    pub sample_count: usize,
    pub loss_delta: f64,
    pub accuracy_drop: f64,
}

/// Evaluate the anchor benchmark regression gate (fail-closed).
pub fn evaluate_anchor_gate(
    metrics: &AnchorMetrics,
    config: &ContinualGuardConfig,
) -> Result<AnchorReport, ContinualGuardError> {
    let inputs = AnchorInputs {
        sample_count: metrics.sample_count,
        baseline_loss: metrics.baseline_loss,
        post_loss: metrics.post_loss,
        baseline_accuracy: metrics.baseline_accuracy,
        post_accuracy: metrics.post_accuracy,
    };
    let thresholds = AnchorThresholds {
        min_anchor_samples: config.min_anchor_samples,
        max_anchor_loss_increase: config.max_anchor_loss_increase,
        max_anchor_accuracy_drop: config.max_anchor_accuracy_drop,
    };
    let summary = gates_math::evaluate_anchor_gate(&inputs, &thresholds)?;
    Ok(AnchorReport {
        sample_count: summary.sample_count,
        loss_delta: summary.loss_delta,
        accuracy_drop: summary.accuracy_drop,
    })
}

/// Combined audit outputs returned by an update evaluator callback.
#[derive(Debug, Clone)]
pub struct AuditBundle {
    pub off_subject: OffSubjectSuite,
    pub anchor: AnchorMetrics,
}
