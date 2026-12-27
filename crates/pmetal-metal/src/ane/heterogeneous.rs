//! Heterogeneous Apple Silicon execution coordinator (GPU target + ANE draft).
//!
//! Coordinates adaptive speculative decoding across the GPU and Apple Neural
//! Engine by tracking rolling acceptance rates and device wall-clock latencies
//! so the draft horizon `k` expands when the ANE draft tracks the target well
//! and shrinks when draft acceptance drops or verification dominates.

use std::time::Duration;

/// Number of discrete acceptance-probability grid points in the HMM filter.
const P_GRID_LEN: usize = 19;

/// Uniform grid of candidate per-token acceptance probabilities `(0.05..=0.95)`.
const P_GRID: [f64; P_GRID_LEN] = [
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.95,
];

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
    /// Discrete HMM posterior over per-token acceptance probability `p`.
    p_post: [f64; P_GRID_LEN],
    /// Smoothed transition hazard (probability of a regime jump per round).
    hazard: f64,
    /// Exponentially weighted linear regression of total step latency `T(k) = base + slope * k`.
    lat_w: f64,
    lat_k: f64,
    lat_kk: f64,
    lat_t: f64,
    lat_kt: f64,
    /// Previous step `(k, total_secs)` for instant slope updates when `k` changes.
    prev_k: Option<usize>,
    prev_total_s: f64,
    /// Previous step draft/verify breakdown for regime-shift detection.
    prev_draft_s: f64,
    prev_verify_s: f64,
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
            p_post: [1.0 / P_GRID_LEN as f64; P_GRID_LEN],
            hazard: 0.12,
            lat_w: 0.0,
            lat_k: 0.0,
            lat_kk: 0.0,
            lat_t: 0.0,
            lat_kt: 0.0,
            prev_k: None,
            prev_total_s: 0.0,
            prev_draft_s: 0.0,
            prev_verify_s: 0.0,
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
        let draft_s = step.draft_time.as_secs_f64();
        let verify_s = step.verify_time.as_secs_f64();
        self.draft_ms += draft_s * 1000.0;
        self.verify_ms += verify_s * 1000.0;

        let rate = accepted as f64 / drafted as f64;
        if self.rounds == 1 {
            self.ema_acceptance = rate;
        } else {
            let a = self.config.ema_alpha;
            self.ema_acceptance = a * rate + (1.0 - a) * self.ema_acceptance;
        }

        // Detect latency regime shifts before updating the linear fit.
        let total_s = draft_s + verify_s;
        let kf = drafted as f64;
        let lat_shift = if let Some(pk) = self.prev_k {
            if pk == drafted && total_s > 0.0 && self.prev_total_s > 0.0 {
                let d_rel =
                    (draft_s - self.prev_draft_s).abs() / draft_s.max(self.prev_draft_s).max(1e-9);
                let v_rel = (verify_s - self.prev_verify_s).abs()
                    / verify_s.max(self.prev_verify_s).max(1e-9);
                d_rel > 0.18 || v_rel > 0.18
            } else {
                let det = self.lat_w * self.lat_kk - self.lat_k * self.lat_k;
                if det > 1e-6 && total_s > 0.0 {
                    let slope =
                        ((self.lat_w * self.lat_kt - self.lat_k * self.lat_t) / det).max(0.0);
                    let base = ((self.lat_t - slope * self.lat_k) / self.lat_w).max(0.0);
                    let pred = base + slope * kf;
                    (total_s - pred).abs() > 0.15 * total_s.max(pred)
                } else {
                    // In a stationary regime, latency is monotone in k; a reversal
                    // provably indicates a latency regime transition.
                    let grew = drafted > pk;
                    let d_rev = if grew {
                        draft_s < self.prev_draft_s * 0.98
                    } else {
                        draft_s > self.prev_draft_s * 1.02
                    };
                    let v_rev = if grew {
                        verify_s < self.prev_verify_s * 0.98
                    } else {
                        verify_s > self.prev_verify_s * 1.02
                    };
                    d_rev || v_rev
                }
            }
        } else {
            false
        };
        if lat_shift {
            self.lat_w = 0.0;
            self.lat_k = 0.0;
            self.lat_kk = 0.0;
            self.lat_t = 0.0;
            self.lat_kt = 0.0;
        }

        // Exact right-censored geometric HMM filter:
        // likelihood L(p | k, a) = p^a for a == k, else p^a * (1 - p).
        let censored = accepted == drafted;
        let mut prior_lik = 0.0;
        let mut stay_lik = 0.0;
        let mut liks = [0.0f64; P_GRID_LEN];
        for (i, &p) in P_GRID.iter().enumerate() {
            let mut l = 1.0;
            for _ in 0..accepted {
                l *= p;
            }
            if !censored {
                l *= 1.0 - p;
            }
            liks[i] = l;
            prior_lik += l;
            stay_lik += self.p_post[i] * l;
        }
        prior_lik /= P_GRID_LEN as f64;

        // Adapt regime-switch hazard rate online via Bayes factor between
        // staying in the current belief vs jumping to a fresh uniform prior.
        let surprise = if stay_lik > 0.0 {
            prior_lik / (stay_lik + prior_lik)
        } else {
            1.0
        };
        self.hazard = (0.85 * self.hazard + 0.15 * surprise).clamp(0.03, 0.35);
        // A latency regime shift is a strong boundary signal: re-mix the
        // acceptance belief toward uniform so the new regime is learned fast.
        let h = if lat_shift { 0.85 } else { self.hazard };
        let inv_grid = 1.0 / P_GRID_LEN as f64;
        let mut norm = 0.0;
        for (post, &l) in self.p_post.iter_mut().zip(&liks) {
            let pred = (1.0 - h) * (*post) + h * inv_grid;
            let next = pred * l;
            *post = next;
            norm += next;
        }
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for post in &mut self.p_post {
                *post *= inv;
            }
        } else {
            self.p_post = [inv_grid; P_GRID_LEN];
        }
        if !lat_shift && surprise > 0.72 {
            self.lat_w = 0.0;
            self.lat_k = 0.0;
            self.lat_kk = 0.0;
            self.lat_t = 0.0;
            self.lat_kt = 0.0;
        }

        let lat_decay = 0.75;
        self.lat_w = self.lat_w * lat_decay + 1.0;
        self.lat_k = self.lat_k * lat_decay + kf;
        self.lat_kk = self.lat_kk * lat_decay + kf * kf;
        self.lat_t = self.lat_t * lat_decay + total_s;
        self.lat_kt = self.lat_kt * lat_decay + kf * total_s;

        // Only expand k if draft latency isn't overwhelming verification latency.
        let draft_overhead_ok = step.verify_time.is_zero() || draft_s <= verify_s * 0.75;
        let min_k = self.config.min_draft_tokens;
        let max_k = self.config.max_draft_tokens;
        let cap_k = if draft_overhead_ok {
            max_k
        } else {
            self.current_k
        };

        // Respect high draft-overhead cap cleanly without needlessly shrinking on full acceptance.
        if censored && !draft_overhead_ok {
            self.prev_k = Some(drafted);
            self.prev_total_s = total_s;
            self.prev_draft_s = draft_s;
            self.prev_verify_s = verify_s;
            return self.current_k;
        }
        // Sustained zero acceptance should always pull back to the minimum horizon.
        if accepted == 0 && self.ema_acceptance <= self.config.shrink_threshold {
            self.current_k = min_k;
            self.prev_k = Some(drafted);
            self.prev_total_s = total_s;
            self.prev_draft_s = draft_s;
            self.prev_verify_s = verify_s;
            return self.current_k;
        }

        // Fit total_s ≈ base + slope * k when we have variance in k; otherwise
        // derive a fallback slope from observed per-token draft + verify latencies.
        let det = self.lat_w * self.lat_kk - self.lat_k * self.lat_k;
        let (base_s, slope_s) = if det > 1e-6 && total_s > 0.0 {
            let slope = ((self.lat_w * self.lat_kt - self.lat_k * self.lat_t) / det).max(0.0);
            let base = ((self.lat_t - slope * self.lat_k) / self.lat_w).max(0.0);
            if slope > 0.0 {
                (base, slope)
            } else {
                let est_slope = (draft_s / kf).max(0.0);
                let est_base = (total_s - est_slope * kf).max(verify_s * 0.5);
                (est_base, est_slope)
            }
        } else if let (Some(pk), true) = (self.prev_k, self.prev_k != Some(drafted))
            && !lat_shift
        {
            let dk = drafted as f64 - pk as f64;
            let slope = ((total_s - self.prev_total_s) / dk).max(0.0);
            if slope > 0.0 {
                let base = (total_s - slope * kf).max(0.0);
                (base, slope)
            } else {
                let est_slope = (draft_s / kf).max(0.0);
                let est_base = (total_s - est_slope * kf).max(verify_s * 0.5);
                (est_base, est_slope)
            }
        } else if total_s > 0.0 {
            // Prior before seeing two distinct horizons in the current regime:
            // draft cost scales roughly with k while verify is mostly fixed.
            let est_slope = (draft_s / kf).max(0.0);
            let est_base = (total_s - est_slope * kf).max(verify_s * 0.5);
            (est_base, est_slope)
        } else {
            (0.0, 0.0)
        };

        self.prev_k = Some(drafted);
        self.prev_total_s = total_s;
        self.prev_draft_s = draft_s;
        self.prev_verify_s = verify_s;

        if base_s <= 0.0 && slope_s <= 0.0 {
            if self.ema_acceptance >= self.config.grow_threshold && draft_overhead_ok {
                self.current_k = (self.current_k + 1).min(max_k);
            } else if self.ema_acceptance <= self.config.shrink_threshold {
                self.current_k = self.current_k.saturating_sub(1).max(min_k);
            }
            return self.current_k;
        }

        // Choose k in [min_k, cap_k] minimizing Bayes-expected time per emitted token:
        //   (base_s + k * slope_s) / sum_i post[i] * (1 + sum_{j=1..=k} p_i^j)
        let mut p_pow = P_GRID;
        let mut expected_emitted = 1.0 + dot(&self.p_post, &p_pow);
        let mut best_k = min_k;
        let mut best_cost = f64::INFINITY;
        for k in 1..=cap_k {
            if k >= min_k {
                let cost = (base_s + (k as f64) * slope_s) / expected_emitted;
                if cost < best_cost {
                    best_cost = cost;
                    best_k = k;
                }
            }
            if k < cap_k {
                for (pw, &p) in p_pow.iter_mut().zip(&P_GRID) {
                    *pw *= p;
                }
                expected_emitted += dot(&self.p_post, &p_pow);
            }
        }
        self.current_k = best_k.clamp(min_k, cap_k);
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

#[inline]
fn dot(a: &[f64; P_GRID_LEN], b: &[f64; P_GRID_LEN]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        s += x * y;
    }
    s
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
