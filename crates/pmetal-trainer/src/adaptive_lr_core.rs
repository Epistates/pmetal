//! Pure-`std` core of the adaptive learning-rate controller.
//!
//! [`AdaptiveLrCore`] owns every state transition of
//! [`crate::adaptive_lr::AdaptiveLrController`]: EMA loss tracking, z-score
//! spike detection, plateau and divergence reductions, best-loss rollback,
//! warmup capping and the manual control commands. The controller wrapper in
//! `adaptive_lr.rs` keeps the `ConfigBuilder` configuration, control-file I/O
//! and `tracing` output, and reads [`AdaptiveLrCore::last_transition`] to log
//! each intervention.
//!
//! This file depends on `std` only so the offline `trainer-adaptive-lr`
//! challenge can compile it standalone.

use std::collections::VecDeque;

/// An LR adjustment event emitted by the controller.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LrEvent {
    /// Normal scheduled LR (no intervention).
    Scheduled,
    /// Loss spike detected — LR temporarily reduced.
    SpikeDetected {
        scheduled_lr: f64,
        adjusted_lr: f64,
        loss: f64,
        ema_loss: f64,
        z_score: f64,
    },
    /// Loss plateau detected — LR permanently reduced.
    PlateauReduced {
        old_lr: f64,
        new_lr: f64,
        plateau_steps: usize,
    },
    /// Sustained loss increase detected — LR aggressively reduced.
    DivergenceReduced {
        old_lr: f64,
        new_lr: f64,
        trend_slope: f64,
    },
    /// Divergence detected with rollback to best checkpoint.
    ///
    /// The training loop should restore model weights from the best snapshot,
    /// reset optimizer momentum, and continue with the reduced LR.
    RollbackTriggered {
        best_step: usize,
        best_loss: f64,
        current_loss: f64,
        new_lr: f64,
        rollback_count: usize,
    },
    /// Too many rollbacks — training should stop and use the best checkpoint.
    EarlyStop {
        best_step: usize,
        best_loss: f64,
        rollback_count: usize,
    },
    /// User manually set LR via control file.
    ManualOverride { lr: f64 },
    /// LR restored after temporary spike reduction.
    SpikeRecovered,
    /// Loss increased too much during warmup — LR ceiling reduced.
    WarmupCapped {
        loss_increase_pct: f64,
        new_multiplier: f64,
    },
    /// External request to save a checkpoint (training continues).
    ControlCheckpoint,
    /// External request for graceful stop (save best + checkpoint, then exit).
    ControlStop,
}

impl std::fmt::Display for LrEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LrEvent::Scheduled => write!(f, "scheduled"),
            LrEvent::SpikeDetected {
                adjusted_lr,
                z_score,
                ..
            } => write!(f, "spike(z={z_score:.1}, lr={adjusted_lr:.2e})"),
            LrEvent::PlateauReduced { new_lr, .. } => write!(f, "plateau(lr={new_lr:.2e})"),
            LrEvent::DivergenceReduced { new_lr, .. } => write!(f, "diverge(lr={new_lr:.2e})"),
            LrEvent::RollbackTriggered {
                new_lr,
                rollback_count,
                ..
            } => write!(f, "rollback({rollback_count}, lr={new_lr:.2e})"),
            LrEvent::EarlyStop {
                rollback_count,
                best_loss,
                ..
            } => write!(f, "early_stop(n={rollback_count}, best={best_loss:.4})"),
            LrEvent::ManualOverride { lr } => write!(f, "manual(lr={lr:.2e})"),
            LrEvent::SpikeRecovered => write!(f, "recovered"),
            LrEvent::WarmupCapped {
                loss_increase_pct,
                new_multiplier,
            } => write!(
                f,
                "warmup_cap(+{loss_increase_pct:.1}%, mult={new_multiplier:.3})"
            ),
            LrEvent::ControlCheckpoint => write!(f, "control_checkpoint"),
            LrEvent::ControlStop => write!(f, "control_stop"),
        }
    }
}

/// Numeric controller parameters (every `AdaptiveLrConfig` field except the
/// control-file poll interval, which belongs to the I/O wrapper).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLrParams {
    /// Enable adaptive LR adjustments. When false, only the base scheduler runs.
    pub enabled: bool,
    /// EMA smoothing factor for loss tracking.
    pub ema_alpha: f64,
    /// Z-score threshold for spike detection.
    pub spike_threshold: f64,
    /// Steps to keep the LR reduced after a spike.
    pub spike_cooldown_steps: usize,
    /// Factor applied to the LR during spike cooldown.
    pub spike_reduction_factor: f64,
    /// Steps without improvement before a plateau reduction.
    pub plateau_patience: usize,
    /// Factor applied to the LR multiplier on plateau.
    pub plateau_factor: f64,
    /// Minimum relative improvement that resets the plateau counter.
    pub plateau_min_delta: f64,
    /// Maximum number of plateau reductions.
    pub plateau_max_reductions: usize,
    /// Window size for divergence trend detection.
    pub divergence_window: usize,
    /// Factor applied to the LR multiplier on divergence.
    pub divergence_factor: f64,
    /// Minimum relative slope that counts toward divergence.
    pub divergence_slope_threshold: f64,
    /// Consecutive positive-slope checks required to trigger divergence.
    pub divergence_confirmation: usize,
    /// Steps to wait after a divergence reduction before checking again.
    pub divergence_cooldown_steps: usize,
    /// Maximum number of divergence-triggered reductions.
    pub max_divergence_reductions: usize,
    /// Absolute minimum LR floor.
    pub min_lr: f64,
    /// Enable weight rollback on sustained divergence.
    pub rollback_enabled: bool,
    /// Maximum number of rollback attempts before early stopping.
    pub max_rollbacks: usize,
    /// LR multiplier applied on each rollback.
    pub rollback_lr_factor: f64,
    /// Fraction of total steps covered by the grace period.
    pub warmup_fraction: f64,
    /// Maximum relative loss increase tolerated during the grace period.
    pub warmup_max_loss_increase: f64,
    /// Maximum number of warmup LR cap events.
    pub max_warmup_caps: usize,
}

/// A manual control command, decoded from the control file by the wrapper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LrControl {
    /// Pin the LR to `value` (floored at `min_lr`).
    SetLr { value: f64 },
    /// Multiply the adaptive multiplier by `factor` (clamped to `0.01..=1.0`).
    ReduceLr { factor: f64 },
    /// Reset every adaptive reduction and return to the schedule.
    ResetLr,
    /// Request a checkpoint save.
    SaveCheckpoint,
    /// Request a graceful stop.
    GracefulStop,
}

/// What the most recent [`AdaptiveLrCore::step`] did, with the values the
/// wrapper needs to log it. `Quiet` covers every step that emitted no new
/// intervention (including spike-cooldown steps that repeat the last event).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Transition {
    /// No new intervention.
    Quiet,
    /// The loss was NaN/Inf; adaptive logic was skipped.
    NonFiniteLoss,
    /// The warmup monitor reduced the LR ceiling.
    WarmupCapped {
        reference_loss: f64,
        recent_avg: f64,
        old_multiplier: f64,
    },
    /// A loss spike started a cooldown.
    SpikeDetected { base_lr: f64 },
    /// The rollback budget was exhausted.
    EarlyStop,
    /// Divergence triggered a rollback.
    Rollback { old_multiplier: f64 },
    /// Divergence triggered a plain LR reduction.
    Divergence,
    /// A plateau triggered an LR reduction.
    Plateau,
}

/// The adaptive controller's dynamic state and update rules.
#[derive(Debug, Clone)]
pub struct AdaptiveLrCore {
    pub params: AdaptiveLrParams,

    // --- Training duration (for warmup_fraction) ---
    pub total_steps: usize,
    /// Computed from warmup_fraction * total_steps. No adaptive logic fires
    /// before this step (except manual overrides and NaN detection).
    pub grace_period_steps: usize,

    // --- EMA loss tracking (spike detection) ---
    pub loss_ema: f64,
    /// EMA of squared deviation for variance estimation.
    pub loss_ema_var: f64,
    pub ema_initialized: bool,
    /// Steps since EMA init, for bias correction.
    pub ema_step_count: usize,
    /// Steps before EMA is stable enough for detection.
    pub warmup_samples: usize,

    // --- Spike state ---
    pub in_spike_cooldown: bool,
    pub spike_cooldown_remaining: usize,

    // --- Plateau detection ---
    pub best_loss: f64,
    pub plateau_counter: usize,
    pub plateau_reductions: usize,

    // --- Divergence detection ---
    pub loss_window: VecDeque<f64>,
    /// Consecutive windows with positive slope above threshold.
    pub divergence_positive_count: usize,
    /// Steps remaining in post-divergence cooldown (skip divergence checks).
    pub divergence_cooldown_remaining: usize,
    /// Total divergence reductions applied.
    pub divergence_reductions: usize,

    // --- LR multiplier (cumulative adaptive adjustments) ---
    /// Multiplicative factor applied to scheduled LR.
    /// Starts at 1.0, reduced by plateau/divergence events.
    pub lr_multiplier: f64,

    // --- Best-loss rollback ---
    /// Best EMA loss observed (for rollback decisions).
    pub best_ema_loss: f64,
    /// Step at which best EMA loss was recorded.
    pub best_ema_step: usize,
    /// Whether a best-loss snapshot is held by the training loop.
    pub has_best_snapshot: bool,
    /// Number of rollbacks performed so far.
    pub rollback_count: usize,

    // --- Warmup monitoring ---
    /// Initial loss captured from the first training step, used as reference
    /// for warmup divergence detection.
    pub warmup_reference_loss: f64,
    /// Number of warmup LR cap events fired so far.
    pub warmup_caps: usize,

    // --- Manual override ---
    pub manual_lr: Option<f64>,

    // --- Telemetry ---
    pub last_event: LrEvent,
    pub last_transition: Transition,
    pub total_spikes: usize,
    pub total_plateau_reductions: usize,
    pub total_divergence_reductions: usize,
}

impl AdaptiveLrCore {
    /// Create a fresh controller core.
    pub fn new(params: AdaptiveLrParams) -> Self {
        Self {
            total_steps: 0,
            grace_period_steps: 30, // Minimum default; recomputed by set_total_steps()
            warmup_samples: 30,     // Need 30 loss samples before spike detection activates
            loss_ema: 0.0,
            loss_ema_var: 0.0,
            ema_initialized: false,
            ema_step_count: 0,
            in_spike_cooldown: false,
            spike_cooldown_remaining: 0,
            best_loss: f64::MAX,
            plateau_counter: 0,
            plateau_reductions: 0,
            loss_window: VecDeque::with_capacity(params.divergence_window + 1),
            divergence_positive_count: 0,
            divergence_cooldown_remaining: 0,
            divergence_reductions: 0,
            lr_multiplier: 1.0,
            best_ema_loss: f64::MAX,
            best_ema_step: 0,
            has_best_snapshot: false,
            rollback_count: 0,
            warmup_reference_loss: 0.0,
            warmup_caps: 0,
            manual_lr: None,
            last_event: LrEvent::Scheduled,
            last_transition: Transition::Quiet,
            total_spikes: 0,
            total_plateau_reductions: 0,
            total_divergence_reductions: 0,
            params,
        }
    }

    /// Set the total number of training steps and derive the grace period
    /// from `warmup_fraction` (never shorter than the EMA warmup).
    pub fn set_total_steps(&mut self, total_steps: usize) {
        self.total_steps = total_steps;
        self.grace_period_steps =
            (total_steps as f64 * self.params.warmup_fraction).ceil() as usize;
        // Ensure grace period is at least as long as EMA warmup
        if self.grace_period_steps < self.warmup_samples {
            self.grace_period_steps = self.warmup_samples;
        }
    }

    /// Extend the grace period to cover the LR warmup plus a settling buffer
    /// (10% of warmup or 10 steps, whichever is larger). Returns the buffer
    /// when the grace period grew.
    pub fn set_warmup_steps(&mut self, warmup_steps: usize) -> Option<usize> {
        let buffer = (warmup_steps / 10).max(10);
        let warmup_based = warmup_steps + buffer;
        if warmup_based > self.grace_period_steps {
            self.grace_period_steps = warmup_based;
            Some(buffer)
        } else {
            None
        }
    }

    /// Process a training step and return `(adjusted_lr, event)`.
    ///
    /// `adjusted_lr` is what should be applied to the optimizer for the next
    /// step. [`Self::last_transition`] describes any new intervention.
    pub fn step(&mut self, step: usize, loss: f64, scheduled_lr: f64) -> (f64, LrEvent) {
        self.last_transition = Transition::Quiet;

        if !self.params.enabled {
            // Use manual LR if set, otherwise scheduled
            let lr = self.manual_lr.unwrap_or(scheduled_lr);
            return (lr, LrEvent::Scheduled);
        }

        // Guard against NaN/Inf loss — skip adaptive logic to avoid poisoning EMA
        if !loss.is_finite() {
            self.last_transition = Transition::NonFiniteLoss;
            let base_lr = scheduled_lr * self.lr_multiplier;
            return (base_lr.max(self.params.min_lr), LrEvent::Scheduled);
        }

        // If manual LR is set, use it directly (no adaptive logic)
        if let Some(manual) = self.manual_lr {
            return (manual, LrEvent::ManualOverride { lr: manual });
        }

        // 2. Update EMA loss tracking (always, even during grace period).
        // ZClip principle: exclude spike values from EMA (and the divergence
        // trend window) to prevent threshold inflation and spurious post-spike
        // divergence reductions/rollbacks. Only apply spike exclusion when we
        // have enough samples for reliable z-score estimation (ema_step_count > 30).
        // Early on, all losses must flow into EMA.
        let is_spike_value =
            if self.ema_initialized && self.warmup_samples == 0 && self.ema_step_count > 30 {
                let z = self.compute_z_score(loss);
                z > self.params.spike_threshold
            } else {
                false
            };
        if !is_spike_value {
            self.update_ema(loss);

            // 3. Update loss window for divergence detection (exclude transient
            // spikes so they cannot tilt the OLS slope positive after cooldown).
            self.loss_window.push_back(loss);
            if self.loss_window.len() > self.params.divergence_window {
                self.loss_window.pop_front();
            }
        }

        // Tick divergence cooldown
        if self.divergence_cooldown_remaining > 0 {
            self.divergence_cooldown_remaining -= 1;
        }

        // 3a. Grace period: skip full adaptive logic (spike/plateau/divergence)
        // but run warmup monitoring to catch runaway loss during LR ramp.
        if step < self.grace_period_steps {
            // Capture initial loss reference from the first training step.
            if self.warmup_reference_loss == 0.0 && loss.is_finite() {
                self.warmup_reference_loss = loss;
            }

            // Warmup divergence monitoring: compare recent loss average to
            // the initial loss. If loss has increased beyond the threshold,
            // reduce the LR multiplier to cap the effective peak LR.
            if self.warmup_reference_loss > 0.0
                && self.loss_window.len() >= 10
                && self.warmup_caps < self.params.max_warmup_caps
            {
                let n_recent = 5.min(self.loss_window.len());
                let recent_avg: f64 =
                    self.loss_window.iter().rev().take(n_recent).sum::<f64>() / n_recent as f64;
                let relative_increase = (recent_avg - self.warmup_reference_loss)
                    / self.warmup_reference_loss.abs().max(1e-8);

                if relative_increase > self.params.warmup_max_loss_increase {
                    self.warmup_caps += 1;
                    let old_mult = self.lr_multiplier;
                    self.lr_multiplier *= self.params.divergence_factor;

                    self.last_transition = Transition::WarmupCapped {
                        reference_loss: self.warmup_reference_loss,
                        recent_avg,
                        old_multiplier: old_mult,
                    };

                    // Reset reference so next cap needs another threshold-sized increase.
                    self.warmup_reference_loss = recent_avg;
                    // Clear window so monitoring pauses until 10 new samples arrive.
                    self.loss_window.clear();

                    let base_lr = scheduled_lr * self.lr_multiplier;
                    let event = LrEvent::WarmupCapped {
                        loss_increase_pct: relative_increase * 100.0,
                        new_multiplier: self.lr_multiplier,
                    };
                    self.last_event = event.clone();
                    return (base_lr.max(self.params.min_lr), event);
                }
            }

            let base_lr = scheduled_lr * self.lr_multiplier;
            return (base_lr.max(self.params.min_lr), LrEvent::Scheduled);
        }

        // 4. Apply adaptive logic (in priority order)
        let base_lr = scheduled_lr * self.lr_multiplier;

        // 4a. Spike detection (temporary reduction)
        if self.in_spike_cooldown {
            self.spike_cooldown_remaining = self.spike_cooldown_remaining.saturating_sub(1);
            if self.spike_cooldown_remaining == 0 {
                self.in_spike_cooldown = false;
                self.last_event = LrEvent::SpikeRecovered;
                let lr = base_lr.max(self.params.min_lr);
                return (lr, LrEvent::SpikeRecovered);
            }
            let reduced = base_lr * self.params.spike_reduction_factor;
            let lr = reduced.max(self.params.min_lr);
            return (lr, self.last_event.clone());
        }

        if self.ema_initialized && self.warmup_samples == 0 {
            let z_score = self.compute_z_score(loss);

            // Spike detected
            if z_score > self.params.spike_threshold {
                self.in_spike_cooldown = true;
                self.spike_cooldown_remaining = self.params.spike_cooldown_steps;
                self.total_spikes += 1;

                let reduced = base_lr * self.params.spike_reduction_factor;
                let lr = reduced.max(self.params.min_lr);

                let event = LrEvent::SpikeDetected {
                    scheduled_lr,
                    adjusted_lr: lr,
                    loss,
                    ema_loss: self.loss_ema,
                    z_score,
                };
                self.last_event = event.clone();
                self.last_transition = Transition::SpikeDetected { base_lr };

                return (lr, event);
            }

            // 4b. Divergence detection (permanent reduction, optionally with rollback).
            // Requires: window full + not in cooldown + not exhausted reductions.
            if self.loss_window.len() >= self.params.divergence_window
                && self.divergence_cooldown_remaining == 0
                && self.divergence_reductions < self.params.max_divergence_reductions
            {
                let slope = self.compute_trend_slope();
                if slope > self.params.divergence_slope_threshold {
                    // Positive slope — count toward confirmation
                    self.divergence_positive_count += 1;
                } else {
                    // Slope is flat/negative — reset confirmation counter
                    self.divergence_positive_count = 0;
                }

                // Only trigger if we've seen sustained upward trend for
                // `divergence_confirmation` consecutive full windows.
                if self.divergence_positive_count >= self.params.divergence_confirmation {
                    let old_mult = self.lr_multiplier;
                    self.total_divergence_reductions += 1;
                    self.divergence_reductions += 1;
                    self.divergence_positive_count = 0;
                    self.divergence_cooldown_remaining = self.params.divergence_cooldown_steps;

                    // Check rollback eligibility: enabled + have snapshot + not exhausted
                    if self.params.rollback_enabled && self.has_best_snapshot {
                        if self.rollback_count >= self.params.max_rollbacks {
                            // Exhausted rollback budget → early stop
                            let event = LrEvent::EarlyStop {
                                best_step: self.best_ema_step,
                                best_loss: self.best_ema_loss,
                                rollback_count: self.rollback_count,
                            };
                            self.last_event = event.clone();
                            self.last_transition = Transition::EarlyStop;

                            self.loss_window.clear();

                            let lr = (scheduled_lr * self.lr_multiplier).max(self.params.min_lr);
                            return (lr, event);
                        }

                        // Trigger rollback: reduce LR + signal weight restoration
                        self.lr_multiplier *= self.params.rollback_lr_factor;
                        self.rollback_count += 1;

                        let new_lr = (scheduled_lr * self.lr_multiplier).max(self.params.min_lr);

                        let event = LrEvent::RollbackTriggered {
                            best_step: self.best_ema_step,
                            best_loss: self.best_ema_loss,
                            current_loss: self.loss_ema,
                            new_lr,
                            rollback_count: self.rollback_count,
                        };
                        self.last_event = event.clone();
                        self.last_transition = Transition::Rollback {
                            old_multiplier: old_mult,
                        };

                        // Reset tracking state post-rollback
                        self.loss_window.clear();
                        self.plateau_counter = 0;
                        self.best_loss = self.best_ema_loss;
                        self.loss_ema = self.best_ema_loss;
                        self.loss_ema_var = 0.0;
                        self.warmup_samples = 10;

                        return (new_lr, event);
                    }

                    // No rollback — plain divergence reduction
                    self.lr_multiplier *= self.params.divergence_factor;
                    let new_lr = (scheduled_lr * self.lr_multiplier).max(self.params.min_lr);
                    let old_lr = scheduled_lr * old_mult;

                    let event = LrEvent::DivergenceReduced {
                        old_lr,
                        new_lr,
                        trend_slope: slope,
                    };
                    self.last_event = event.clone();
                    self.last_transition = Transition::Divergence;

                    // Reset window after intervention
                    self.loss_window.clear();
                    self.plateau_counter = 0;
                    self.best_loss = loss;

                    return (new_lr, event);
                }
            }

            // 4c. Plateau detection (permanent reduction)
            if self.plateau_reductions < self.params.plateau_max_reductions {
                // Scale the minimum-improvement threshold relative to current loss
                // magnitude so it stays meaningful across different loss regimes
                // (e.g. 0.1 loss vs 2.0 loss). A fixed absolute delta of 1e-4 is
                // invisible when loss is 2.0 but very large when loss is 0.05.
                let relative_min_delta = self.params.plateau_min_delta * self.loss_ema.max(1.0);
                if loss < self.best_loss - relative_min_delta {
                    self.best_loss = loss;
                    self.plateau_counter = 0;
                } else {
                    self.plateau_counter += 1;

                    if self.plateau_counter >= self.params.plateau_patience {
                        let old_mult = self.lr_multiplier;
                        self.lr_multiplier *= self.params.plateau_factor;
                        self.plateau_reductions += 1;
                        self.total_plateau_reductions += 1;
                        self.plateau_counter = 0;

                        let new_lr = (scheduled_lr * self.lr_multiplier).max(self.params.min_lr);
                        let old_lr = scheduled_lr * old_mult;

                        let event = LrEvent::PlateauReduced {
                            old_lr,
                            new_lr,
                            plateau_steps: self.params.plateau_patience,
                        };
                        self.last_event = event.clone();
                        self.last_transition = Transition::Plateau;

                        return (new_lr, event);
                    }
                }
            }
        }

        // 5. No intervention — return scheduled LR with multiplier
        let lr = base_lr.max(self.params.min_lr);
        self.last_event = LrEvent::Scheduled;
        (lr, LrEvent::Scheduled)
    }

    /// Record a new best EMA loss. Returns `true` when the training loop
    /// should snapshot the current model weights.
    pub fn should_snapshot_best(&mut self, step: usize) -> bool {
        if !self.params.rollback_enabled || !self.ema_initialized {
            return false;
        }

        if self.loss_ema < self.best_ema_loss {
            self.best_ema_loss = self.loss_ema;
            self.best_ema_step = step;
            self.has_best_snapshot = true;
            true
        } else {
            false
        }
    }

    /// Mark a best-loss snapshot loaded from a persisted checkpoint.
    pub fn set_has_snapshot(&mut self, best_loss: f64, best_step: usize) {
        self.has_best_snapshot = true;
        self.best_ema_loss = best_loss;
        self.best_ema_step = best_step;
    }

    /// Apply a manual control command and return `(lr, event)`.
    pub fn apply_control(&mut self, cmd: LrControl, scheduled_lr: f64) -> (f64, LrEvent) {
        match cmd {
            LrControl::SetLr { value } => {
                let lr = value.max(self.params.min_lr);
                self.manual_lr = Some(lr);
                // Reset adaptive state since user is taking control
                self.plateau_counter = 0;
                self.in_spike_cooldown = false;
                let event = LrEvent::ManualOverride { lr };
                self.last_event = event.clone();
                (lr, event)
            }
            LrControl::ReduceLr { factor } => {
                let factor = factor.clamp(0.01, 1.0);
                self.lr_multiplier *= factor;
                self.manual_lr = None; // Clear manual, use adaptive with new multiplier
                let lr = (scheduled_lr * self.lr_multiplier).max(self.params.min_lr);
                let event = LrEvent::ManualOverride { lr };
                self.last_event = event.clone();
                (lr, event)
            }
            LrControl::ResetLr => {
                self.lr_multiplier = 1.0;
                self.manual_lr = None;
                self.plateau_counter = 0;
                self.plateau_reductions = 0;
                self.in_spike_cooldown = false;
                self.divergence_positive_count = 0;
                self.divergence_cooldown_remaining = 0;
                self.divergence_reductions = 0;
                self.best_loss = f64::MAX;
                self.best_ema_loss = f64::MAX;
                self.best_ema_step = 0;
                self.has_best_snapshot = false;
                self.rollback_count = 0;
                let event = LrEvent::Scheduled;
                self.last_event = event.clone();
                (scheduled_lr, event)
            }
            LrControl::SaveCheckpoint => {
                let lr = self.manual_lr.unwrap_or(scheduled_lr * self.lr_multiplier);
                (lr, LrEvent::ControlCheckpoint)
            }
            LrControl::GracefulStop => {
                let lr = self.manual_lr.unwrap_or(scheduled_lr * self.lr_multiplier);
                (lr, LrEvent::ControlStop)
            }
        }
    }

    // --- Internal methods ---

    fn update_ema(&mut self, loss: f64) {
        if !self.ema_initialized {
            self.loss_ema = loss;
            self.loss_ema_var = 0.0;
            self.ema_initialized = true;
            self.ema_step_count = 1;
            return;
        }

        if self.warmup_samples > 0 {
            self.warmup_samples -= 1;
        }

        self.ema_step_count += 1;

        let alpha = self.params.ema_alpha;
        let delta = loss - self.loss_ema;
        self.loss_ema = alpha * self.loss_ema + (1.0 - alpha) * loss;
        self.loss_ema_var = alpha * self.loss_ema_var + (1.0 - alpha) * delta * delta;
    }

    fn compute_z_score(&self, loss: f64) -> f64 {
        // Apply bias correction to the EMA variance estimate.
        // Raw EMA variance underestimates early (starts from 0, decays toward true var).
        // Correction: var_corrected = var_raw / (1 - alpha^n)
        let alpha = self.params.ema_alpha;
        let bias_correction = 1.0 - alpha.powi(self.ema_step_count as i32);
        let corrected_var = if bias_correction > 1e-12 {
            self.loss_ema_var / bias_correction
        } else {
            self.loss_ema_var
        };

        let std_dev = corrected_var.sqrt();
        if std_dev < 1e-8 {
            // Variance too small to estimate — use absolute deviation as fallback.
            // If loss deviates >50% from EMA, treat as extreme (z=10).
            let abs_dev = (loss - self.loss_ema).abs();
            let threshold = self.loss_ema.abs().max(0.1) * 0.5;
            return if abs_dev > threshold { 10.0 } else { 0.0 };
        }
        (loss - self.loss_ema) / std_dev
    }

    /// Compute linear regression slope over the loss window.
    fn compute_trend_slope(&self) -> f64 {
        let n = self.loss_window.len() as f64;
        if n < 3.0 {
            return 0.0;
        }

        // Normalize losses by the first value to get relative slope
        let first = self.loss_window.front().copied().unwrap_or(1.0);
        let normalizer = first.abs().max(1e-8);

        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        let mut sum_xy = 0.0;
        let mut sum_xx = 0.0;

        for (i, &loss) in self.loss_window.iter().enumerate() {
            let x = i as f64;
            let y = (loss - first) / normalizer; // Relative change
            sum_x += x;
            sum_y += y;
            sum_xy += x * y;
            sum_xx += x * x;
        }

        let denom = n * sum_xx - sum_x * sum_x;
        if denom.abs() < 1e-12 {
            return 0.0;
        }

        (n * sum_xy - sum_x * sum_y) / denom
    }
}
