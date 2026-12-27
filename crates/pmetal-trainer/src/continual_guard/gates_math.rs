//! Pure-`std` numerical and threshold gating core for continual LoRA audit gates.

use std::fmt::{self, Write as _};

/// Fixed stack buffer implementing [`fmt::Write`] so short fail-closed error
/// details allocate once at their exact length instead of growing via `realloc`.
struct StackFmt<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackFmt<N> {
    const fn new() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        // Every write comes from `fmt::Write::write_str`, which passes valid UTF-8.
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl<const N: usize> fmt::Write for StackFmt<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let next = self.len.checked_add(bytes.len()).ok_or(fmt::Error)?;
        if next > N {
            return Err(fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        Ok(())
    }
}

#[cold]
fn format_detail(args: fmt::Arguments<'_>) -> String {
    let mut stack = StackFmt::<256>::new();
    if stack.write_fmt(args).is_ok() {
        String::from(stack.as_str())
    } else {
        fmt::format(args)
    }
}

/// Errors returned by the pure-`std` continual guard math and gating routines.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GateMathError {
    InsufficientProbes {
        provided: usize,
        required: usize,
    },
    InvalidMetric {
        metric: &'static str,
        detail: String,
    },
    OffSubjectAuditFailed {
        max_kl: f64,
        max_kl_limit: f64,
        mean_kl: f64,
        mean_kl_limit: f64,
        firing_rate: f64,
        firing_rate_limit: f64,
        firing_drift: f64,
        firing_drift_limit: f64,
        fired_probes: usize,
        total_probes: usize,
    },
    AnchorRegression {
        sample_count: usize,
        min_samples: usize,
        loss_delta: f64,
        max_loss_increase: f64,
        accuracy_drop: f64,
        max_accuracy_drop: f64,
    },
}

/// Borrowed view of one off-subject probe measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProbeObservation<'a> {
    pub probe_id: &'a str,
    pub kl_divergence: f64,
    pub firing_magnitude: f64,
}

/// Threshold parameters for [`evaluate_off_subject_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct OffSubjectThresholds {
    pub min_off_subject_probes: usize,
    pub max_probe_kl: f64,
    pub max_mean_kl: f64,
    pub firing_magnitude_threshold: f64,
    pub firing_kl_threshold: f64,
    pub max_off_subject_firing_rate: f64,
    pub max_firing_rate_drift: f64,
}

/// Aggregate metrics returned by [`evaluate_off_subject_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct OffSubjectSummary {
    pub total_probes: usize,
    pub fired_probes: usize,
    pub firing_rate: f64,
    pub firing_rate_drift: f64,
    pub max_kl: f64,
    pub mean_kl: f64,
}

/// Baseline vs post-edit metrics passed to [`evaluate_anchor_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchorInputs {
    pub sample_count: usize,
    pub baseline_loss: f64,
    pub post_loss: f64,
    pub baseline_accuracy: f64,
    pub post_accuracy: f64,
}

/// Threshold parameters for [`evaluate_anchor_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchorThresholds {
    pub min_anchor_samples: usize,
    pub max_anchor_loss_increase: f64,
    pub max_anchor_accuracy_drop: f64,
}

/// Aggregate deltas returned by [`evaluate_anchor_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchorSummary {
    pub sample_count: usize,
    pub loss_delta: f64,
    pub accuracy_drop: f64,
}

/// Compute numerically stable `log(sum(exp(x_i)))` in `f64` using max-shifting.
pub(crate) fn log_sum_exp(logits: &[f32]) -> f64 {
    let max_val = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    max_val
        + logits
            .iter()
            .map(|&v| (f64::from(v) - max_val).exp())
            .sum::<f64>()
            .ln()
}

/// Compute forward KL divergence `D_KL(softmax(base_logits) || softmax(edited_logits))`
/// in nats using numerically stable log-softmax.
pub(crate) fn kl_divergence_from_logits(
    base_logits: &[f32],
    edited_logits: &[f32],
) -> Result<f64, GateMathError> {
    if base_logits.is_empty() || base_logits.len() != edited_logits.len() {
        return Err(GateMathError::InvalidMetric {
            metric: "logits",
            detail: format_detail(format_args!(
                "non-empty matching logit slices required (got {} vs {})",
                base_logits.len(),
                edited_logits.len()
            )),
        });
    }
    if base_logits.iter().any(|v| !v.is_finite()) || edited_logits.iter().any(|v| !v.is_finite()) {
        return Err(GateMathError::InvalidMetric {
            metric: "logits",
            detail: "non-finite logit value encountered".into(),
        });
    }

    let lse_b = log_sum_exp(base_logits);
    let lse_e = log_sum_exp(edited_logits);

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
        return Err(GateMathError::InvalidMetric {
            metric: "kl_divergence",
            detail: "computed non-finite KL divergence".into(),
        });
    }
    Ok(kl.max(0.0))
}

/// Evaluate the off-subject firing & KL regression audit gate (fail-closed).
pub(crate) fn evaluate_off_subject_gate<'a, I>(
    baseline_firing_rate: f64,
    outcomes: I,
    thresholds: &OffSubjectThresholds,
) -> Result<OffSubjectSummary, GateMathError>
where
    I: ExactSizeIterator<Item = ProbeObservation<'a>>,
{
    let required = thresholds.min_off_subject_probes.max(1);
    let total_probes = outcomes.len();
    if total_probes < required {
        return Err(GateMathError::InsufficientProbes {
            provided: total_probes,
            required,
        });
    }
    if !baseline_firing_rate.is_finite() || !(0.0..=1.0).contains(&baseline_firing_rate) {
        return Err(GateMathError::InvalidMetric {
            metric: "baseline_firing_rate",
            detail: format_detail(format_args!(
                "must be finite in [0, 1], got {baseline_firing_rate}"
            )),
        });
    }

    let mut max_kl = 0.0f64;
    let mut sum_kl = 0.0f64;
    let mut fired_probes = 0usize;

    for probe in outcomes {
        if !probe.kl_divergence.is_finite() || probe.kl_divergence < 0.0 {
            return Err(GateMathError::InvalidMetric {
                metric: "probe.kl_divergence",
                detail: format_detail(format_args!(
                    "probe `{}` had KL {}",
                    probe.probe_id, probe.kl_divergence
                )),
            });
        }
        if !probe.firing_magnitude.is_finite() || probe.firing_magnitude < 0.0 {
            return Err(GateMathError::InvalidMetric {
                metric: "probe.firing_magnitude",
                detail: format_detail(format_args!(
                    "probe `{}` had firing_magnitude {}",
                    probe.probe_id, probe.firing_magnitude
                )),
            });
        }
        max_kl = max_kl.max(probe.kl_divergence);
        sum_kl += probe.kl_divergence;
        if probe.firing_magnitude > thresholds.firing_magnitude_threshold
            || probe.kl_divergence > thresholds.firing_kl_threshold
        {
            fired_probes += 1;
        }
    }

    let mean_kl = sum_kl / total_probes as f64;
    let firing_rate = fired_probes as f64 / total_probes as f64;
    let firing_rate_drift = (firing_rate - baseline_firing_rate).max(0.0);

    if max_kl > thresholds.max_probe_kl
        || mean_kl > thresholds.max_mean_kl
        || firing_rate > thresholds.max_off_subject_firing_rate
        || firing_rate_drift > thresholds.max_firing_rate_drift
    {
        return Err(GateMathError::OffSubjectAuditFailed {
            max_kl,
            max_kl_limit: thresholds.max_probe_kl,
            mean_kl,
            mean_kl_limit: thresholds.max_mean_kl,
            firing_rate,
            firing_rate_limit: thresholds.max_off_subject_firing_rate,
            firing_drift: firing_rate_drift,
            firing_drift_limit: thresholds.max_firing_rate_drift,
            fired_probes,
            total_probes,
        });
    }

    Ok(OffSubjectSummary {
        total_probes,
        fired_probes,
        firing_rate,
        firing_rate_drift,
        max_kl,
        mean_kl,
    })
}

/// Evaluate the anchor benchmark regression gate (fail-closed).
pub(crate) fn evaluate_anchor_gate(
    metrics: &AnchorInputs,
    thresholds: &AnchorThresholds,
) -> Result<AnchorSummary, GateMathError> {
    for (name, val) in [
        ("baseline_loss", metrics.baseline_loss),
        ("post_loss", metrics.post_loss),
        ("baseline_accuracy", metrics.baseline_accuracy),
        ("post_accuracy", metrics.post_accuracy),
    ] {
        if !val.is_finite() {
            return Err(GateMathError::InvalidMetric {
                metric: name,
                detail: format_detail(format_args!("non-finite value {val}")),
            });
        }
    }
    if !(0.0..=1.0).contains(&metrics.baseline_accuracy)
        || !(0.0..=1.0).contains(&metrics.post_accuracy)
    {
        return Err(GateMathError::InvalidMetric {
            metric: "anchor_accuracy",
            detail: "accuracy values must lie in [0.0, 1.0]".into(),
        });
    }

    let loss_delta = metrics.post_loss - metrics.baseline_loss;
    let accuracy_drop = metrics.baseline_accuracy - metrics.post_accuracy;

    if metrics.sample_count < thresholds.min_anchor_samples
        || loss_delta > thresholds.max_anchor_loss_increase
        || accuracy_drop > thresholds.max_anchor_accuracy_drop
    {
        return Err(GateMathError::AnchorRegression {
            sample_count: metrics.sample_count,
            min_samples: thresholds.min_anchor_samples,
            loss_delta,
            max_loss_increase: thresholds.max_anchor_loss_increase,
            accuracy_drop,
            max_accuracy_drop: thresholds.max_anchor_accuracy_drop,
        });
    }

    Ok(AnchorSummary {
        sample_count: metrics.sample_count,
        loss_delta,
        accuracy_drop,
    })
}
