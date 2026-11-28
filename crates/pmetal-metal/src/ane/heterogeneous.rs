//! Heterogeneous Apple Silicon execution coordinator (GPU target + ANE draft).
//!
//! Coordinates adaptive speculative decoding across the GPU and Apple Neural
//! Engine by tracking rolling acceptance rates and device wall-clock latencies
//! so the draft horizon `k` expands when the ANE draft tracks the target well
//! and shrinks when draft acceptance drops or verification dominates.

use std::time::Duration;

/// Configuration for the adaptive GPU + ANE speculative draft controller.
#[derive(Debug, Clone, Copy)]
pub struct HeterogeneousSpecConfig {
    /// Minimum number of draft tokens proposed per verification step.
    pub min_draft_tokens: usize,
    /// Maximum number of draft tokens proposed per verification step.
    pub max_draft_tokens: usize,
    /// Initial number of draft tokens before observations accumulate.
    pub initial_draft_tokens: usize,
    /// Exponential moving average smoothing factor in `(0.0, 1.0]`.
    pub ema_alpha: f64,
    /// Acceptance ratio threshold above which the draft horizon grows.
    pub grow_threshold: f64,
    /// Acceptance ratio threshold below which the draft horizon shrinks.
    pub shrink_threshold: f64,
}

impl Default for HeterogeneousSpecConfig {
    fn default() -> Self {
        Self {
            min_draft_tokens: 1,
            max_draft_tokens: 8,
            initial_draft_tokens: 4,
            ema_alpha: 0.25,
            grow_threshold: 0.72,
            shrink_threshold: 0.35,
        }
    }
}

/// Telemetry from a single heterogeneous draft + verify cycle.
#[derive(Debug, Clone, Copy)]
pub struct HeterogeneousStepMetrics {
    /// Number of tokens proposed by the draft engine (ANE or GPU drafter).
    pub drafted: usize,
    /// Number of proposed tokens accepted by the target model (`<= drafted`).
    pub accepted: usize,
    /// Wall time spent drafting.
    pub draft_time: Duration,
    /// Wall time spent verifying on the target engine.
    pub verify_time: Duration,
}

/// Cumulative summary of heterogeneous GPU + ANE utilization.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeterogeneousSummary {
    /// Total verification rounds completed.
    pub rounds: u64,
    /// Total tokens proposed across all rounds.
    pub total_drafted: u64,
    /// Total drafted tokens accepted (excluding bonus tokens).
    pub total_accepted: u64,
    /// Current exponential moving average acceptance rate in `[0.0, 1.0]`.
    pub ema_acceptance: f64,
    /// Current recommended draft horizon `k`.
    pub current_draft_tokens: usize,
    /// Cumulative draft wall time in milliseconds.
    pub draft_ms: f64,
    /// Cumulative verification wall time in milliseconds.
    pub verify_ms: f64,
}

impl HeterogeneousSummary {
    /// Mean tokens emitted per verification step (`1 + total_accepted / rounds`).
    pub fn tokens_per_verify(&self) -> f64 {
        if self.rounds == 0 {
            1.0
        } else {
            1.0 + (self.total_accepted as f64 / self.rounds as f64)
        }
    }

    /// Fraction of step wall time spent on the draft engine (`[0.0, 1.0]`).
    pub fn draft_time_fraction(&self) -> f64 {
        let total = self.draft_ms + self.verify_ms;
        if total <= 0.0 {
            0.0
        } else {
            self.draft_ms / total
        }
    }
}

/// Adaptive draft-horizon controller for heterogeneous GPU + ANE speculation.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    config: HeterogeneousSpecConfig,
    current_k: usize,
    ema_acceptance: f64,
    rounds: u64,
    total_drafted: u64,
    total_accepted: u64,
    draft_ms: f64,
    verify_ms: f64,
}

impl AdaptiveDraftController {
    /// Create a controller with the given bounds and thresholds.
    pub fn new(config: HeterogeneousSpecConfig) -> Self {
        let min_k = config.min_draft_tokens.max(1);
        let max_k = config.max_draft_tokens.max(min_k);
        let initial_k = config.initial_draft_tokens.clamp(min_k, max_k);
        Self {
            config: HeterogeneousSpecConfig {
                min_draft_tokens: min_k,
                max_draft_tokens: max_k,
                initial_draft_tokens: initial_k,
                ema_alpha: config.ema_alpha.clamp(0.05, 1.0),
                ..config
            },
            current_k: initial_k,
            ema_acceptance: 0.5,
            rounds: 0,
            total_drafted: 0,
            total_accepted: 0,
            draft_ms: 0.0,
            verify_ms: 0.0,
        }
    }

    /// Current recommended number of draft tokens to propose next.
    pub fn draft_tokens(&self) -> usize {
        self.current_k
    }

    /// Record a completed draft + verify step and return the updated draft
    /// horizon `k` for the next round.
    pub fn observe(&mut self, step: HeterogeneousStepMetrics) -> usize {
        self.rounds = self.rounds.saturating_add(1);
        let drafted = step.drafted.max(1);
        let accepted = step.accepted.min(drafted);
        self.total_drafted = self.total_drafted.saturating_add(drafted as u64);
        self.total_accepted = self.total_accepted.saturating_add(accepted as u64);
        self.draft_ms += step.draft_time.as_secs_f64() * 1000.0;
        self.verify_ms += step.verify_time.as_secs_f64() * 1000.0;

        let rate = accepted as f64 / drafted as f64;
        if self.rounds == 1 {
            self.ema_acceptance = rate;
        } else {
            let a = self.config.ema_alpha;
            self.ema_acceptance = a * rate + (1.0 - a) * self.ema_acceptance;
        }

        // Only expand k if acceptance is high and draft latency isn't
        // overwhelming verification latency.
        let draft_overhead_ok = step.verify_time.is_zero()
            || step.draft_time.as_secs_f64() <= step.verify_time.as_secs_f64() * 0.75;

        if self.ema_acceptance >= self.config.grow_threshold && draft_overhead_ok {
            self.current_k = (self.current_k + 1).min(self.config.max_draft_tokens);
        } else if self.ema_acceptance <= self.config.shrink_threshold {
            self.current_k = self
                .current_k
                .saturating_sub(1)
                .max(self.config.min_draft_tokens);
        }
        self.current_k
    }

    /// Return cumulative telemetry for observability and `/metrics` reporting.
    pub fn summary(&self) -> HeterogeneousSummary {
        HeterogeneousSummary {
            rounds: self.rounds,
            total_drafted: self.total_drafted,
            total_accepted: self.total_accepted,
            ema_acceptance: self.ema_acceptance,
            current_draft_tokens: self.current_k,
            draft_ms: self.draft_ms,
            verify_ms: self.verify_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_controller_grows_on_high_acceptance_and_shrinks_on_low() {
        let mut ctrl = AdaptiveDraftController::new(HeterogeneousSpecConfig {
            min_draft_tokens: 1,
            max_draft_tokens: 6,
            initial_draft_tokens: 3,
            ema_alpha: 0.5,
            grow_threshold: 0.75,
            shrink_threshold: 0.30,
        });
        assert_eq!(ctrl.draft_tokens(), 3);

        // High acceptance with fast ANE drafting expands k up to max_draft_tokens.
        for _ in 0..4 {
            ctrl.observe(HeterogeneousStepMetrics {
                drafted: ctrl.draft_tokens(),
                accepted: ctrl.draft_tokens(),
                draft_time: Duration::from_millis(2),
                verify_time: Duration::from_millis(10),
            });
        }
        assert_eq!(ctrl.draft_tokens(), 6);

        // Sustained low acceptance shrinks k back toward min_draft_tokens.
        for _ in 0..8 {
            ctrl.observe(HeterogeneousStepMetrics {
                drafted: ctrl.draft_tokens(),
                accepted: 0,
                draft_time: Duration::from_millis(2),
                verify_time: Duration::from_millis(10),
            });
        }
        assert_eq!(ctrl.draft_tokens(), 1);
        let summary = ctrl.summary();
        assert_eq!(summary.rounds, 12);
        assert!(summary.tokens_per_verify() > 1.0);
        assert!((summary.draft_time_fraction() - (2.0 / 12.0)).abs() < 1e-6);
    }

    #[test]
    fn high_draft_overhead_caps_horizon_growth() {
        let mut ctrl = AdaptiveDraftController::new(HeterogeneousSpecConfig {
            initial_draft_tokens: 3,
            max_draft_tokens: 8,
            ..Default::default()
        });
        // Even at 100% acceptance, if drafting takes longer than verification,
        // do not grow k further.
        for _ in 0..5 {
            ctrl.observe(HeterogeneousStepMetrics {
                drafted: 3,
                accepted: 3,
                draft_time: Duration::from_millis(15),
                verify_time: Duration::from_millis(10),
            });
        }
        assert_eq!(ctrl.draft_tokens(), 3);
    }
}
