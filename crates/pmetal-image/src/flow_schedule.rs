//! Pure-`std` flow-matching Euler discrete schedule math.
//!
//! Computes Diffusers-compatible dynamic `mu` shifts and monotonic sigma /
//! timestep grids without `serde` or runtime array dependencies.

use std::fmt;

/// Parameters for Diffusers resolution-dependent log-SNR shift `mu`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicShiftParams {
    /// Lower bound shift for dynamic shifting (`0.5`).
    pub base_shift: f32,
    /// Upper bound shift for dynamic shifting (`1.15`).
    pub max_shift: f32,
    /// Reference low sequence length (`256`, i.e. 512px latent patches).
    pub base_image_seq_len: usize,
    /// Reference high sequence length (`4096`, i.e. 1024px latent patches).
    pub max_image_seq_len: usize,
}

impl Default for DynamicShiftParams {
    fn default() -> Self {
        Self {
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256,
            max_image_seq_len: 4096,
        }
    }
}

/// Computed sigma and discrete timestep schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowSchedule {
    /// Noise-level schedule (`len == timesteps.len() + 1`, ending in `0.0`).
    pub sigmas: Vec<f32>,
    /// Discrete timesteps (`sigma * num_train_timesteps`).
    pub timesteps: Vec<f32>,
}

/// Errors produced when building a flow-matching schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlowScheduleError {
    /// `num_inference_steps` was zero.
    ZeroInferenceSteps,
    /// `num_train_timesteps` was zero or the effective shift was non-finite / non-positive.
    InvalidShift,
    /// Allocating the requested number of Euler steps failed.
    AllocationFailed {
        /// Requested step count.
        steps: usize,
        /// Allocator error description.
        reason: String,
    },
    /// Computed sigmas failed to stay finite, positive, and strictly decreasing.
    NonMonotonicSigma,
}

impl fmt::Display for FlowScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroInferenceSteps => write!(f, "num_inference_steps must be positive"),
            Self::InvalidShift => write!(
                f,
                "training timestep count and effective shift must be finite and positive"
            ),
            Self::AllocationFailed { steps, reason } => {
                write!(f, "cannot allocate {steps} Euler steps: {reason}")
            }
            Self::NonMonotonicSigma => {
                write!(f, "Euler sigmas must decrease strictly to zero")
            }
        }
    }
}

impl std::error::Error for FlowScheduleError {}

/// Compute Diffusers resolution-dependent log-SNR shift `mu`.
pub fn calculate_dynamic_shift(image_seq_len: usize, params: &DynamicShiftParams) -> f32 {
    let denom = (params
        .max_image_seq_len
        .saturating_sub(params.base_image_seq_len))
    .max(1) as f32;
    let m = (params.max_shift - params.base_shift) / denom;
    let b = params.base_shift - m * (params.base_image_seq_len as f32);
    (image_seq_len as f32) * m + b
}

/// Resolve the effective rational shift from static vs. exponential dynamic shifting.
pub fn resolve_effective_shift(
    static_shift: f32,
    use_dynamic_shifting: bool,
    base_shift: f32,
    mu: Option<f32>,
) -> f32 {
    if use_dynamic_shifting {
        mu.unwrap_or(base_shift).exp()
    } else {
        static_shift
    }
}

/// Build the strictly decreasing Euler sigma grid (ending in `0.0`) and
/// corresponding discrete timesteps (`sigma * num_train_timesteps`).
pub fn build_flow_schedule(
    num_inference_steps: usize,
    num_train_timesteps: usize,
    effective_shift: f32,
) -> Result<FlowSchedule, FlowScheduleError> {
    if num_inference_steps == 0 {
        return Err(FlowScheduleError::ZeroInferenceSteps);
    }

    let max_t = num_train_timesteps as f32;
    let min_sigma = 1.0 / max_t;
    if max_t == 0.0 || !effective_shift.is_finite() || effective_shift <= 0.0 {
        return Err(FlowScheduleError::InvalidShift);
    }

    let mut sigmas = Vec::new();
    sigmas
        .try_reserve_exact(num_inference_steps.saturating_add(1))
        .map_err(|e| FlowScheduleError::AllocationFailed {
            steps: num_inference_steps,
            reason: e.to_string(),
        })?;
    for i in 0..num_inference_steps {
        let frac = if num_inference_steps == 1 {
            0.0
        } else {
            i as f32 / (num_inference_steps - 1) as f32
        };
        let t_norm = 1.0 - frac * (1.0 - min_sigma);
        // Static and exponential shifting share the same rational form.
        let numerator = effective_shift * t_norm;
        let shifted = numerator / ((1.0 - t_norm) + numerator);
        if !shifted.is_finite()
            || shifted <= 0.0
            || sigmas.last().is_some_and(|&prev| prev <= shifted)
        {
            return Err(FlowScheduleError::NonMonotonicSigma);
        }
        sigmas.push(shifted);
    }
    sigmas.push(0.0);

    let timesteps = sigmas[..num_inference_steps]
        .iter()
        .map(|&s| s * max_t)
        .collect();
    Ok(FlowSchedule { sigmas, timesteps })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_and_dynamic_schedules_decrease_monotonically_to_zero() {
        let sched = build_flow_schedule(4, 1000, 3.0).unwrap();
        assert_eq!(sched.sigmas.len(), 5);
        assert_eq!(sched.timesteps.len(), 4);
        assert!((sched.sigmas[0] - 1.0).abs() < 1e-5);
        assert!((sched.sigmas[4] - 0.0).abs() < 1e-6);
        assert!(sched.sigmas.windows(2).all(|w| w[0] > w[1]));

        let params = DynamicShiftParams::default();
        let mu = calculate_dynamic_shift(4096, &params);
        assert!((mu - 1.15).abs() < 1e-4);
        let shift = resolve_effective_shift(1.0, true, params.base_shift, Some(mu));
        let d_sched = build_flow_schedule(10, 1000, shift).unwrap();
        assert!(d_sched.sigmas.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn invalid_inputs_fail_closed() {
        assert_eq!(
            build_flow_schedule(0, 1000, 1.0),
            Err(FlowScheduleError::ZeroInferenceSteps)
        );
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                build_flow_schedule(4, 1000, bad),
                Err(FlowScheduleError::InvalidShift)
            );
        }
        assert_eq!(
            build_flow_schedule(4, 0, 1.0),
            Err(FlowScheduleError::InvalidShift)
        );
        assert!(matches!(
            build_flow_schedule(usize::MAX, 1000, 1.0),
            Err(FlowScheduleError::AllocationFailed { .. })
        ));
    }
}
