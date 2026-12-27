//! Pure learning rate schedule math.
//!
//! Stateless, allocation-free schedule calculations shared by
//! [`crate::scheduler::LearningRateScheduler`] and standalone checks.

use std::f64::consts::PI;

/// Learning rate schedule family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LrKind {
    /// Constant learning rate after warmup.
    Constant,
    /// Linear decay from `base_lr` to `min_lr`.
    Linear,
    /// Single half-period cosine decay from `base_lr` to `min_lr`.
    Cosine,
    /// Hard-restarted cosine cycles across the post-warmup span, then `min_lr`.
    CosineWithRestarts,
    /// Polynomial decay `(1 - progress)^polynomial_power`.
    Polynomial,
    /// Warmup-Stable-Decay with configurable plateau fraction and decay curve.
    Wsd,
}

/// Decay shape used in the final phase of a WSD schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsdDecayKind {
    /// `1 - p`.
    Linear,
    /// `0.5 * (1 + cos(pi * p))`.
    Cosine,
    /// `1 - sqrt(p)`.
    OneMinusSqrt,
}

impl WsdDecayKind {
    /// Decay factor at progress `p` through the WSD decay phase (1 at start, 0 at end).
    #[must_use]
    pub fn factor(self, p: f64) -> f64 {
        match self {
            Self::Linear => 1.0 - p,
            Self::Cosine => 0.5 * (1.0 + (PI * p).cos()),
            Self::OneMinusSqrt => 1.0 - p.sqrt(),
        }
    }
}

/// Parameters defining a learning rate schedule over `total_steps`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleParams {
    /// Peak (base) learning rate.
    pub base_lr: f64,
    /// Minimum learning rate used for warmup start and decay floor.
    pub min_lr: f64,
    /// Total number of training steps.
    pub total_steps: usize,
    /// Number of linear warmup steps.
    pub warmup_steps: usize,
    /// Schedule curve type.
    pub kind: LrKind,
    /// Number of cosine cycles for [`LrKind::CosineWithRestarts`].
    pub num_restarts: usize,
    /// Fraction of post-warmup steps held at `base_lr` for [`LrKind::Wsd`].
    pub stable_ratio: f64,
    /// Decay curve shape for [`LrKind::Wsd`].
    pub wsd_decay: WsdDecayKind,
    /// Exponent for [`LrKind::Polynomial`] (`1.0` = linear, `2.0` = quadratic).
    pub polynomial_power: f64,
}

/// Warmup steps for `total_steps` at `ratio`, rounded up.
#[must_use]
pub fn warmup_steps_for_ratio(total_steps: usize, ratio: f64) -> usize {
    (total_steps as f64 * ratio).ceil() as usize
}

/// Compute the learning rate at `step` for `params`.
#[must_use]
pub fn lr_at_step(params: &ScheduleParams, step: usize) -> f64 {
    let (use_cos, arg) = if step < params.warmup_steps {
        (false, step as f64 / params.warmup_steps as f64)
    } else {
        if params.total_steps <= params.warmup_steps || matches!(params.kind, LrKind::Constant) {
            return params.base_lr;
        }
        let decay_steps = params.total_steps - params.warmup_steps;
        let elapsed = step - params.warmup_steps;
        let progress = (elapsed as f64 / decay_steps as f64).min(1.0);
        match params.kind {
            LrKind::Constant => return params.base_lr,
            LrKind::Linear => (false, 1.0 - progress),
            LrKind::Cosine => (true, progress),
            LrKind::CosineWithRestarts => {
                if elapsed >= decay_steps {
                    return params.min_lr;
                }
                let scaled = params.num_restarts.max(1) as f64 * progress;
                (true, scaled - scaled.floor())
            }
            LrKind::Polynomial => (false, (1.0 - progress).powf(params.polynomial_power)),
            LrKind::Wsd => {
                let stable_steps = (decay_steps as f64 * params.stable_ratio) as usize;
                if elapsed < stable_steps {
                    return params.base_lr;
                }
                if decay_steps <= stable_steps {
                    return params.min_lr;
                }
                let tail = decay_steps - stable_steps;
                let tail_p = ((elapsed - stable_steps) as f64 / tail as f64).min(1.0);
                match params.wsd_decay {
                    WsdDecayKind::Linear => (false, 1.0 - tail_p),
                    WsdDecayKind::Cosine => (true, tail_p),
                    WsdDecayKind::OneMinusSqrt => (false, 1.0 - tail_p.sqrt()),
                }
            }
        }
    };
    let factor = if use_cos {
        // Degree-7 even Chebyshev approximation of 0.5 * (1 + cos(pi * arg))
        // around arg = 0.5; max error on [0, 1] is 2.2e-16 (full f64 precision).
        let t = arg - 0.5;
        let u = t * t;
        let poly = (-1.056_811_581_900_586_1e-5_f64)
            .mul_add(u, 0.000_232_994_821_685_346_84)
            .mul_add(u, -0.003_685_182_701_503_167_6)
            .mul_add(u, 0.041_072_939_522_488_66)
            .mul_add(u, -0.299_632_264_425_819_1)
            .mul_add(u, 1.275_082_019_931_704_6)
            .mul_add(u, -2.583_856_390_024_909)
            .mul_add(u, 1.570_796_326_794_896_3);
        (-t).mul_add(poly, 0.5)
    } else {
        arg
    };
    params.min_lr + (params.base_lr - params.min_lr) * factor
}
