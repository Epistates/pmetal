//! Off-subject firing/KL audit and anchor regression gates.

use super::*;

// ---------------------------------------------------------------------------
// Off-Subject Firing / KL Audit & Anchor Regression Gates
// ---------------------------------------------------------------------------

/// Compute forward KL divergence `D_KL(softmax(base_logits) || softmax(edited_logits))`
/// in nats using numerically stable log-softmax.
pub fn kl_divergence_from_logits(
    base_logits: &[f32],
    edited_logits: &[f32],
) -> Result<f64, ContinualGuardError> {
    if base_logits.is_empty() || base_logits.len() != edited_logits.len() {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "logits",
            detail: format!(
                "non-empty matching logit slices required (got {} vs {})",
                base_logits.len(),
                edited_logits.len()
            ),
        });
    }
    if base_logits.iter().any(|v| !v.is_finite()) || edited_logits.iter().any(|v| !v.is_finite()) {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "logits",
            detail: "non-finite logit value encountered".into(),
        });
    }

    let max_b = base_logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_e = edited_logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);

    let lse_b = max_b
        + base_logits
            .iter()
            .map(|&v| (f64::from(v) - max_b).exp())
            .sum::<f64>()
            .ln();
    let lse_e = max_e
        + edited_logits
            .iter()
            .map(|&v| (f64::from(v) - max_e).exp())
            .sum::<f64>()
            .ln();

    let mut kl = 0.0f64;
    for (&b, &e) in base_logits.iter().zip(edited_logits.iter()) {
        let log_p = f64::from(b) - lse_b;
        let log_q = f64::from(e) - lse_e;
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    if !kl.is_finite() {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "kl_divergence",
            detail: "computed non-finite KL divergence".into(),
        });
    }
    Ok(kl.max(0.0))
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
    let required = config.min_off_subject_probes.max(1);
    let total_probes = suite.outcomes.len();
    if total_probes < required {
        return Err(ContinualGuardError::InsufficientProbes {
            provided: total_probes,
            required,
        });
    }
    if !suite.baseline_firing_rate.is_finite() || !(0.0..=1.0).contains(&suite.baseline_firing_rate)
    {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "baseline_firing_rate",
            detail: format!(
                "must be finite in [0, 1], got {}",
                suite.baseline_firing_rate
            ),
        });
    }

    let mut max_kl = 0.0f64;
    let mut sum_kl = 0.0f64;
    let mut fired_probes = 0usize;

    for probe in &suite.outcomes {
        if !probe.kl_divergence.is_finite() || probe.kl_divergence < 0.0 {
            return Err(ContinualGuardError::InvalidMetric {
                metric: "probe.kl_divergence",
                detail: format!("probe `{}` had KL {}", probe.probe_id, probe.kl_divergence),
            });
        }
        if !probe.firing_magnitude.is_finite() || probe.firing_magnitude < 0.0 {
            return Err(ContinualGuardError::InvalidMetric {
                metric: "probe.firing_magnitude",
                detail: format!(
                    "probe `{}` had firing_magnitude {}",
                    probe.probe_id, probe.firing_magnitude
                ),
            });
        }
        max_kl = max_kl.max(probe.kl_divergence);
        sum_kl += probe.kl_divergence;
        if probe.firing_magnitude > config.firing_magnitude_threshold
            || probe.kl_divergence > config.firing_kl_threshold
        {
            fired_probes += 1;
        }
    }

    let mean_kl = sum_kl / total_probes as f64;
    let firing_rate = fired_probes as f64 / total_probes as f64;
    let firing_rate_drift = (firing_rate - suite.baseline_firing_rate).max(0.0);

    if max_kl > config.max_probe_kl
        || mean_kl > config.max_mean_kl
        || firing_rate > config.max_off_subject_firing_rate
        || firing_rate_drift > config.max_firing_rate_drift
    {
        return Err(ContinualGuardError::OffSubjectAuditFailed {
            max_kl,
            max_kl_limit: config.max_probe_kl,
            mean_kl,
            mean_kl_limit: config.max_mean_kl,
            firing_rate,
            firing_rate_limit: config.max_off_subject_firing_rate,
            firing_drift: firing_rate_drift,
            firing_drift_limit: config.max_firing_rate_drift,
            fired_probes,
            total_probes,
        });
    }

    Ok(OffSubjectReport {
        total_probes,
        fired_probes,
        firing_rate,
        firing_rate_drift,
        max_kl,
        mean_kl,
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
    for (name, val) in [
        ("baseline_loss", metrics.baseline_loss),
        ("post_loss", metrics.post_loss),
        ("baseline_accuracy", metrics.baseline_accuracy),
        ("post_accuracy", metrics.post_accuracy),
    ] {
        if !val.is_finite() {
            return Err(ContinualGuardError::InvalidMetric {
                metric: name,
                detail: format!("non-finite value {val}"),
            });
        }
    }
    if !(0.0..=1.0).contains(&metrics.baseline_accuracy)
        || !(0.0..=1.0).contains(&metrics.post_accuracy)
    {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "anchor_accuracy",
            detail: "accuracy values must lie in [0.0, 1.0]".into(),
        });
    }

    let loss_delta = metrics.post_loss - metrics.baseline_loss;
    let accuracy_drop = metrics.baseline_accuracy - metrics.post_accuracy;

    if metrics.sample_count < config.min_anchor_samples
        || loss_delta > config.max_anchor_loss_increase
        || accuracy_drop > config.max_anchor_accuracy_drop
    {
        return Err(ContinualGuardError::AnchorRegression {
            sample_count: metrics.sample_count,
            min_samples: config.min_anchor_samples,
            loss_delta,
            max_loss_increase: config.max_anchor_loss_increase,
            accuracy_drop,
            max_accuracy_drop: config.max_anchor_accuracy_drop,
        });
    }

    Ok(AnchorReport {
        sample_count: metrics.sample_count,
        loss_delta,
        accuracy_drop,
    })
}

/// Combined audit outputs returned by an update evaluator callback.
#[derive(Debug, Clone)]
pub struct AuditBundle {
    pub off_subject: OffSubjectSuite,
    pub anchor: AnchorMetrics,
}
