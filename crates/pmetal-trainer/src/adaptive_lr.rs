//! Adaptive Learning Rate Controller.
//!
//! Provides intelligent, reactive LR management that responds to training dynamics:
//! - **Spike detection**: EMA-based z-score anomaly detection (inspired by ZClip)
//! - **Plateau detection**: Patience-based LR reduction when loss stalls
//! - **Divergence detection**: Detects sustained loss increase and aggressively reduces LR
//! - **Manual override**: Control file protocol for live LR adjustment from TUI
//! - **WSD scheduling**: Warmup-Stable-Decay as the modern default
//!
//! The controller wraps the base `LearningRateScheduler` and applies adaptive
//! adjustments on top. It acts as a filter: the scheduled LR is the ceiling,
//! and adaptive logic can only reduce from there (never increase beyond schedule).
//!
//! Every state transition lives in the pure-`std` `crate::adaptive_lr_core`
//! module; this file keeps the configuration, the control-file protocol and
//! the `tracing` output.

use std::path::PathBuf;

use crate::adaptive_lr_core::{AdaptiveLrCore, AdaptiveLrParams, LrControl, Transition};

pub use crate::adaptive_lr_core::LrEvent;

/// Configuration for the adaptive LR controller.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct AdaptiveLrConfig {
    /// Enable adaptive LR adjustments. When false, only the base scheduler runs.
    pub enabled: bool,

    /// EMA smoothing factor for loss tracking (0.95-0.99).
    /// Higher values = slower adaptation, more stable.
    pub ema_alpha: f64,

    /// Z-score threshold for spike detection (2.0-4.0).
    /// Lower = more sensitive to spikes.
    pub spike_threshold: f64,

    /// Number of steps to reduce LR after a spike before attempting recovery.
    pub spike_cooldown_steps: usize,

    /// Factor to reduce LR by during spike cooldown (0.1-0.5).
    pub spike_reduction_factor: f64,

    /// Number of steps without improvement before reducing LR (plateau detection).
    pub plateau_patience: usize,

    /// Factor to reduce LR by on plateau (0.3-0.7).
    pub plateau_factor: f64,

    /// Minimum relative improvement to reset plateau counter.
    pub plateau_min_delta: f64,

    /// Maximum number of plateau reductions before giving up.
    pub plateau_max_reductions: usize,

    /// Window size for divergence trend detection.
    pub divergence_window: usize,

    /// Factor to reduce LR by on divergence (0.5-0.8).
    pub divergence_factor: f64,

    /// Minimum slope (loss increase per step) to trigger divergence.
    pub divergence_slope_threshold: f64,

    /// Number of consecutive positive-slope windows required before triggering
    /// divergence reduction. Prevents false positives from noisy single windows.
    /// Default: 2 (need two full windows of upward trend).
    pub divergence_confirmation: usize,

    /// Steps to wait after a divergence reduction before checking again.
    /// Gives the reduced LR time to take effect. Default: divergence_window * 2.
    pub divergence_cooldown_steps: usize,

    /// Maximum number of divergence-triggered LR reductions.
    /// After this many reductions, divergence detection is disabled
    /// (plateau detection still active). Default: 4.
    pub max_divergence_reductions: usize,

    /// Absolute minimum LR floor (never go below this).
    pub min_lr: f64,

    /// How often to poll the control file (in steps). 0 = disabled.
    pub control_poll_interval: usize,

    // --- Best-loss checkpoint rollback ---
    /// Enable weight rollback on sustained divergence.
    /// When true, divergence triggers weight restoration from the best in-memory
    /// snapshot instead of just reducing LR.
    ///
    /// **On by default.** The grace period (`warmup_fraction`) prevents rollback
    /// from firing while LoRA B matrices are still initializing from zero.
    /// Disable for short experimental runs where rollback overhead is undesirable.
    pub rollback_enabled: bool,

    /// Maximum number of rollback attempts before early stopping.
    pub max_rollbacks: usize,

    /// LR multiplier applied on each rollback (cumulative with existing reductions).
    pub rollback_lr_factor: f64,

    /// Fraction of total training steps to skip before activating full adaptive logic
    /// (spike, plateau, divergence detection). This is a fallback — when
    /// `set_warmup_steps()` is called with the LR scheduler's warmup duration,
    /// the grace period is extended to cover the full warmup + settling buffer.
    ///
    /// Default: 0.30 (30% of total steps). Set to 0.0 to disable.
    pub warmup_fraction: f64,

    /// Maximum relative loss increase allowed during the warmup grace period before
    /// reducing the LR ceiling. Compares a recent 5-step average to the initial loss.
    ///
    /// Default: f64::MAX (disabled). Loss increasing during LR warmup is expected.
    /// Set to 0.03-0.05 to enable early detection for pre-training runs.
    pub warmup_max_loss_increase: f64,

    /// Maximum number of warmup LR cap events. After this many, warmup monitoring
    /// stops and defers to post-warmup divergence detection.
    ///
    /// Default: 3.
    pub max_warmup_caps: usize,
}

impl Default for AdaptiveLrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ema_alpha: 0.97,
            spike_threshold: 3.5,
            spike_cooldown_steps: 10,
            spike_reduction_factor: 0.3,
            plateau_patience: 100,
            plateau_factor: 0.5,
            plateau_min_delta: 1e-4,
            plateau_max_reductions: 5,
            divergence_window: 40,
            divergence_factor: 0.7,
            divergence_slope_threshold: 0.005,
            divergence_confirmation: 2,
            divergence_cooldown_steps: 80, // 2x window
            max_divergence_reductions: 4,
            min_lr: 1e-7,
            control_poll_interval: 10,
            rollback_enabled: false,
            max_rollbacks: 5,
            rollback_lr_factor: 0.5,
            warmup_fraction: 0.30,
            warmup_max_loss_increase: f64::MAX, // Disabled by default — loss rise during warmup is expected
            max_warmup_caps: 3,
        }
    }
}

impl AdaptiveLrConfig {
    /// Config tuned for LoRA fine-tuning.
    ///
    /// Enables rollback with a conservative budget (3 attempts) and a slightly
    /// tighter LR reduction on each rollback. The 30% warmup fraction ensures
    /// rollback does not trigger during LoRA B-matrix initialization (which
    /// starts at zero and produces high early loss by design).
    pub fn for_lora() -> Self {
        Self {
            rollback_enabled: true,
            warmup_fraction: 0.30,
            max_rollbacks: 3,
            rollback_lr_factor: 0.5,
            ..Self::default()
        }
    }

    /// Config tuned for knowledge distillation (more conservative).
    pub fn for_distillation() -> Self {
        Self {
            spike_threshold: 3.0, // Slightly more sensitive — distillation losses are smoother
            spike_cooldown_steps: 15,
            plateau_patience: 50, // React faster than SFT
            plateau_factor: 0.5,
            divergence_window: 30,
            divergence_slope_threshold: 0.003, // More sensitive to divergence than SFT
            divergence_confirmation: 2,
            divergence_cooldown_steps: 60,
            max_divergence_reductions: 4,
            warmup_fraction: 0.15, // Shorter grace period (distillation has stable early loss)
            warmup_max_loss_increase: f64::MAX, // Disabled — let scheduler run without interference
            ..Self::default()
        }
    }

    /// The numeric parameters the pure-`std` controller core runs on.
    fn core_params(&self) -> AdaptiveLrParams {
        AdaptiveLrParams {
            enabled: self.enabled,
            ema_alpha: self.ema_alpha,
            spike_threshold: self.spike_threshold,
            spike_cooldown_steps: self.spike_cooldown_steps,
            spike_reduction_factor: self.spike_reduction_factor,
            plateau_patience: self.plateau_patience,
            plateau_factor: self.plateau_factor,
            plateau_min_delta: self.plateau_min_delta,
            plateau_max_reductions: self.plateau_max_reductions,
            divergence_window: self.divergence_window,
            divergence_factor: self.divergence_factor,
            divergence_slope_threshold: self.divergence_slope_threshold,
            divergence_confirmation: self.divergence_confirmation,
            divergence_cooldown_steps: self.divergence_cooldown_steps,
            max_divergence_reductions: self.max_divergence_reductions,
            min_lr: self.min_lr,
            rollback_enabled: self.rollback_enabled,
            max_rollbacks: self.max_rollbacks,
            rollback_lr_factor: self.rollback_lr_factor,
            warmup_fraction: self.warmup_fraction,
            warmup_max_loss_increase: self.warmup_max_loss_increase,
            max_warmup_caps: self.max_warmup_caps,
        }
    }
}

// The command a surface sends to a running job, and how it is written, live in
// `pmetal-core` so the TUI, the GUI and the MCP server share one definition.
pub use pmetal_core::LrControlCommand;

/// Serializable snapshot of [`AdaptiveLrController`] dynamics persisted
/// inside checkpoints so resumed runs keep their LR multiplier, rollback
/// budget, plateau counter, and EMA loss baseline.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveLrState {
    pub lr_multiplier: f64,
    pub best_ema_loss: f64,
    pub best_ema_step: usize,
    pub has_best_snapshot: bool,
    pub rollback_count: usize,
    pub plateau_counter: usize,
    pub plateau_reductions: usize,
    pub loss_ema: f64,
    pub loss_ema_var: f64,
    pub ema_initialized: bool,
    pub ema_step_count: usize,
    pub warmup_samples: usize,
    pub best_loss: f64,
    pub divergence_positive_count: usize,
    pub divergence_cooldown_remaining: usize,
    pub divergence_reductions: usize,
}

/// The adaptive LR controller.
///
/// Sits between the base scheduler and the optimizer, applying reactive
/// adjustments based on training dynamics.
pub struct AdaptiveLrController {
    config: AdaptiveLrConfig,

    /// Pure-`std` dynamics: EMA, spike/plateau/divergence/rollback state and
    /// the cumulative LR multiplier.
    core: AdaptiveLrCore,

    // --- Manual override ---
    control_file: Option<PathBuf>,
    last_control_poll: usize,
}

impl AdaptiveLrController {
    /// Create a new adaptive LR controller.
    pub fn new(config: AdaptiveLrConfig) -> Self {
        Self {
            core: AdaptiveLrCore::new(config.core_params()),
            control_file: None,
            last_control_poll: 0,
            config,
        }
    }

    /// Set the total number of training steps.
    ///
    /// This is used to compute the grace period from `warmup_fraction`.
    /// Call this before training starts (e.g., after computing total steps
    /// from epochs × batches). If not called, the grace period defaults to
    /// `warmup_samples` (30 steps).
    pub fn set_total_steps(&mut self, total_steps: usize) {
        self.core.set_total_steps(total_steps);
        tracing::info!(
            "Adaptive LR: grace period = {} steps ({:.0}% of {} total). \
             Warmup monitor: max_increase={:.0}%, max_caps={}. \
             Rollback: {}. Divergence: window={}, threshold={:.4}, \
             confirm={}, cooldown={}, max_reductions={}.",
            self.core.grace_period_steps,
            self.config.warmup_fraction * 100.0,
            total_steps,
            self.config.warmup_max_loss_increase * 100.0,
            self.config.max_warmup_caps,
            if self.config.rollback_enabled {
                "enabled"
            } else {
                "disabled"
            },
            self.config.divergence_window,
            self.config.divergence_slope_threshold,
            self.config.divergence_confirmation,
            self.config.divergence_cooldown_steps,
            self.config.max_divergence_reductions,
        );
    }

    /// Set the LR scheduler's warmup step count.
    ///
    /// Extends the grace period to cover the entire LR warmup plus a settling
    /// buffer (10% of warmup or 10 steps, whichever is larger). Loss increasing
    /// during LR warmup is expected behavior — the adaptive controller should
    /// not intervene until the LR has stabilized.
    ///
    /// Call after `set_total_steps()`. The final grace period is the maximum of
    /// the fraction-based value and the warmup-based value.
    pub fn set_warmup_steps(&mut self, warmup_steps: usize) {
        if let Some(buffer) = self.core.set_warmup_steps(warmup_steps) {
            tracing::info!(
                "Adaptive LR: grace period extended to {} steps \
                 (LR warmup={}, buffer={}).",
                self.core.grace_period_steps,
                warmup_steps,
                buffer,
            );
        }
    }

    /// Set the control file path for TUI → training communication.
    pub fn with_control_file(mut self, path: PathBuf) -> Self {
        self.control_file = Some(path);
        self
    }

    /// Process a training step and return the adjusted learning rate.
    ///
    /// Call this after each training step with the current loss and the
    /// scheduled LR from the base scheduler.
    ///
    /// Returns `(adjusted_lr, event)` where `adjusted_lr` is what should be
    /// applied to the optimizer for the *next* step.
    pub fn step(&mut self, step: usize, loss: f64, scheduled_lr: f64) -> (f64, LrEvent) {
        // Always poll the control file, even when adaptive logic is disabled.
        // This allows external control (MCP/TUI) to set LR, save checkpoints,
        // and gracefully stop — regardless of whether automatic detection is on.
        if self.config.control_poll_interval > 0
            && step.saturating_sub(self.last_control_poll) >= self.config.control_poll_interval
        {
            self.last_control_poll = step;
            if let Some(cmd) = self.poll_control_file() {
                return self.apply_control_command(cmd, scheduled_lr);
            }
        }

        let (lr, event) = self.core.step(step, loss, scheduled_lr);
        self.log_transition(step, loss, scheduled_lr, lr, &event);
        (lr, event)
    }

    /// Emit the `tracing` record for the intervention the core just made.
    fn log_transition(&self, step: usize, loss: f64, scheduled_lr: f64, lr: f64, event: &LrEvent) {
        match (self.core.last_transition, event) {
            (Transition::NonFiniteLoss, _) => {
                tracing::warn!("Non-finite loss ({loss}) at step {step}, skipping adaptive LR");
            }
            (
                Transition::WarmupCapped {
                    reference_loss,
                    recent_avg,
                    old_multiplier: old_mult,
                },
                LrEvent::WarmupCapped {
                    loss_increase_pct, ..
                },
            ) => {
                tracing::warn!(
                    "Warmup divergence: loss +{:.1}% from initial ({:.4} → {:.4}). \
                     Reducing LR ceiling: multiplier {old_mult:.3} → {:.3} (cap {}/{}).",
                    loss_increase_pct,
                    reference_loss,
                    recent_avg,
                    self.core.lr_multiplier,
                    self.core.warmup_caps,
                    self.config.max_warmup_caps,
                );
            }
            (
                Transition::SpikeDetected { base_lr },
                LrEvent::SpikeDetected {
                    z_score, ema_loss, ..
                },
            ) => {
                tracing::warn!(
                    "Loss spike detected (z={z_score:.2}, loss={loss:.4}, ema={:.4}). \
                     Reducing LR {base_lr:.2e} → {lr:.2e} for {} steps.",
                    ema_loss,
                    self.config.spike_cooldown_steps
                );
            }
            (
                Transition::EarlyStop,
                LrEvent::EarlyStop {
                    best_step,
                    best_loss,
                    rollback_count,
                },
            ) => {
                tracing::error!(
                    "Early stopping: {} rollbacks exhausted. \
                     Best loss {:.4} at step {}.",
                    rollback_count,
                    best_loss,
                    best_step,
                );
            }
            (
                Transition::Rollback {
                    old_multiplier: old_mult,
                },
                LrEvent::RollbackTriggered {
                    best_step,
                    best_loss,
                    current_loss,
                    new_lr,
                    rollback_count,
                },
            ) => {
                tracing::warn!(
                    "Rollback #{}: restoring weights from step {} (loss {:.4} → {:.4}). \
                     LR {:.2e} → {:.2e} (multiplier: {:.3}).",
                    rollback_count,
                    best_step,
                    current_loss,
                    best_loss,
                    scheduled_lr * old_mult,
                    new_lr,
                    self.core.lr_multiplier,
                );
            }
            (
                Transition::Divergence,
                LrEvent::DivergenceReduced {
                    old_lr,
                    new_lr,
                    trend_slope: slope,
                },
            ) => {
                tracing::warn!(
                    "Loss divergence detected (slope={slope:.4}, confirmed over {} windows). \
                     Reducing LR {old_lr:.2e} → {new_lr:.2e} (multiplier: {:.3}, \
                     reduction {}/{}).",
                    self.config.divergence_confirmation,
                    self.core.lr_multiplier,
                    self.core.divergence_reductions,
                    self.config.max_divergence_reductions,
                );
            }
            (Transition::Plateau, LrEvent::PlateauReduced { old_lr, new_lr, .. }) => {
                tracing::info!(
                    "Loss plateau detected ({} steps without improvement). \
                     Reducing LR {old_lr:.2e} → {new_lr:.2e} \
                     (reduction {}/{}).",
                    self.config.plateau_patience,
                    self.core.plateau_reductions,
                    self.config.plateau_max_reductions,
                );
            }
            _ => {}
        }
    }

    /// Get the last LR event.
    pub fn last_event(&self) -> &LrEvent {
        &self.core.last_event
    }

    /// Get cumulative LR multiplier from adaptive reductions.
    pub fn lr_multiplier(&self) -> f64 {
        self.core.lr_multiplier
    }

    /// Get current EMA loss (useful for logging).
    pub fn ema_loss(&self) -> f64 {
        self.core.loss_ema
    }

    /// Get summary statistics.
    pub fn stats_summary(&self) -> String {
        format!(
            "warmup_caps={}, spikes={}, plateaus={}, divergences={}, rollbacks={}, multiplier={:.3}",
            self.core.warmup_caps,
            self.core.total_spikes,
            self.core.total_plateau_reductions,
            self.core.total_divergence_reductions,
            self.core.rollback_count,
            self.core.lr_multiplier,
        )
    }

    /// Check if the current EMA loss is a new best and a weight snapshot should be taken.
    ///
    /// Call this after `step()` returns `LrEvent::Scheduled` (i.e., loss is improving
    /// or stable). Returns `true` if the EMA loss improved and the training loop
    /// should snapshot the current model weights.
    pub fn should_snapshot_best(&mut self, step: usize) -> bool {
        self.core.should_snapshot_best(step)
    }

    /// Notify the controller that a rollback was completed by the training loop.
    ///
    /// Call this after weights have been restored from the best snapshot.
    pub fn on_rollback_complete(&mut self) {
        // EMA and loss window were already reset in the rollback trigger path.
        // This is a hook for any additional post-rollback bookkeeping.
        tracing::info!(
            "Rollback complete. Resuming from step {} (loss {:.4}), LR multiplier {:.3}.",
            self.core.best_ema_step,
            self.core.best_ema_loss,
            self.core.lr_multiplier,
        );
    }

    /// Notify the controller that a best-loss snapshot has been loaded
    /// from a persisted checkpoint (e.g., on training resume).
    ///
    /// Without this call, the controller would not trigger rollbacks until
    /// a new best EMA loss is observed and `should_snapshot_best` returns true.
    pub fn set_has_snapshot(&mut self, best_loss: f64, best_step: usize) {
        self.core.set_has_snapshot(best_loss, best_step);
        tracing::debug!(
            best_loss,
            best_step,
            "Loaded persisted best snapshot into adaptive LR controller"
        );
    }

    /// Get the number of rollbacks performed.
    pub fn rollback_count(&self) -> usize {
        self.core.rollback_count
    }

    /// Get the best EMA loss seen.
    pub fn best_ema_loss(&self) -> f64 {
        self.core.best_ema_loss
    }

    /// Get the step at which the best EMA loss was observed.
    pub fn best_ema_step(&self) -> usize {
        self.core.best_ema_step
    }

    /// Whether a best-loss snapshot is currently tracked.
    pub fn has_best_snapshot(&self) -> bool {
        self.core.has_best_snapshot
    }

    /// Export serializable controller state for checkpoint persistence.
    pub fn export_state(&self) -> AdaptiveLrState {
        let core = &self.core;
        AdaptiveLrState {
            lr_multiplier: core.lr_multiplier,
            best_ema_loss: core.best_ema_loss,
            best_ema_step: core.best_ema_step,
            has_best_snapshot: core.has_best_snapshot,
            rollback_count: core.rollback_count,
            plateau_counter: core.plateau_counter,
            plateau_reductions: core.plateau_reductions,
            loss_ema: core.loss_ema,
            loss_ema_var: core.loss_ema_var,
            ema_initialized: core.ema_initialized,
            ema_step_count: core.ema_step_count,
            warmup_samples: core.warmup_samples,
            best_loss: core.best_loss,
            divergence_positive_count: core.divergence_positive_count,
            divergence_cooldown_remaining: core.divergence_cooldown_remaining,
            divergence_reductions: core.divergence_reductions,
        }
    }

    /// Restore controller state previously captured by [`Self::export_state`].
    pub fn restore_state(&mut self, state: &AdaptiveLrState) {
        let core = &mut self.core;
        core.lr_multiplier = state.lr_multiplier;
        core.best_ema_loss = state.best_ema_loss;
        core.best_ema_step = state.best_ema_step;
        core.has_best_snapshot = state.has_best_snapshot;
        core.rollback_count = state.rollback_count;
        core.plateau_counter = state.plateau_counter;
        core.plateau_reductions = state.plateau_reductions;
        core.loss_ema = state.loss_ema;
        core.loss_ema_var = state.loss_ema_var;
        core.ema_initialized = state.ema_initialized;
        core.ema_step_count = state.ema_step_count;
        core.warmup_samples = state.warmup_samples;
        core.best_loss = state.best_loss;
        core.divergence_positive_count = state.divergence_positive_count;
        core.divergence_cooldown_remaining = state.divergence_cooldown_remaining;
        core.divergence_reductions = state.divergence_reductions;
    }

    // --- Internal methods ---

    fn poll_control_file(&mut self) -> Option<LrControlCommand> {
        let path = self.control_file.as_ref()?;

        // Atomically claim the control file by renaming it before reading.
        // This prevents a race where the TUI writes a new file between our
        // read and delete operations.
        let claimed = path.with_extension("claimed");
        if std::fs::rename(path, &claimed).is_err() {
            // File doesn't exist or can't be claimed — nothing to do
            return None;
        }

        let content = std::fs::read_to_string(&claimed).ok()?;
        let _ = std::fs::remove_file(&claimed);

        let cmd: LrControlCommand = serde_json::from_str(content.trim()).ok()?;

        tracing::info!("Received LR control command: {:?}", cmd);
        Some(cmd)
    }

    fn apply_control_command(
        &mut self,
        cmd: LrControlCommand,
        scheduled_lr: f64,
    ) -> (f64, LrEvent) {
        let control = match cmd {
            LrControlCommand::SetLr { value } => LrControl::SetLr { value },
            LrControlCommand::ReduceLr { factor } => LrControl::ReduceLr { factor },
            LrControlCommand::ResetLr => LrControl::ResetLr,
            LrControlCommand::SaveCheckpoint => LrControl::SaveCheckpoint,
            LrControlCommand::GracefulStop => LrControl::GracefulStop,
        };
        let (lr, event) = self.core.apply_control(control, scheduled_lr);
        match control {
            LrControl::SetLr { .. } => tracing::info!("Manual LR override: {lr:.2e}"),
            LrControl::ReduceLr { factor } => {
                let factor = factor.clamp(0.01, 1.0);
                tracing::info!("Manual LR reduction: factor={factor}, new lr={lr:.2e}");
            }
            LrControl::ResetLr => tracing::info!("LR reset to schedule: {scheduled_lr:.2e}"),
            LrControl::SaveCheckpoint => tracing::info!("External checkpoint save requested"),
            LrControl::GracefulStop => tracing::info!("External graceful stop requested"),
        }
        (lr, event)
    }
}

/// Unit tests reach into the controller's dynamics (EMA, plateau counters,
/// grace period) the way they did before the core was extracted.
#[cfg(test)]
impl std::ops::Deref for AdaptiveLrController {
    type Target = AdaptiveLrCore;

    fn deref(&self) -> &AdaptiveLrCore {
        &self.core
    }
}

#[cfg(test)]
impl std::ops::DerefMut for AdaptiveLrController {
    fn deref_mut(&mut self) -> &mut AdaptiveLrCore {
        &mut self.core
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: create a controller with grace period disabled for unit testing.
    fn test_controller(config: AdaptiveLrConfig) -> AdaptiveLrController {
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.grace_period_steps = 0; // Disable grace period for unit tests
        ctrl
    }

    #[test]
    fn test_no_intervention_during_warmup() {
        let config = AdaptiveLrConfig::default();
        let mut ctrl = test_controller(config);

        // During EMA warmup (first 30 steps), no adaptive logic should fire
        for i in 0..30 {
            let (lr, event) = ctrl.step(i, 10.0 + (i as f64) * 0.5, 1e-4);
            assert!(matches!(event, LrEvent::Scheduled));
            assert!((lr - 1e-4).abs() < 1e-10);
        }
    }

    #[test]
    fn test_grace_period_blocks_spike_detection() {
        let config = AdaptiveLrConfig {
            warmup_fraction: 0.1,
            spike_threshold: 2.0,
            warmup_max_loss_increase: 10.0, // Disable warmup monitoring for this test
            ..Default::default()
        };
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(1000); // grace = 100 steps

        // Feed flat losses with a large spike — spike detection should NOT fire
        for i in 0..99 {
            let loss = if i == 50 { 100.0 } else { 5.0 };
            let (lr, event) = ctrl.step(i, loss, 1e-4);
            assert!(
                matches!(event, LrEvent::Scheduled),
                "Spike detection should not fire during grace period, got {event:?} at step {i}"
            );
            assert!((lr - 1e-4).abs() < 1e-10);
        }
    }

    #[test]
    fn test_warmup_monitoring_detects_divergence() {
        let config = AdaptiveLrConfig {
            warmup_fraction: 0.1,
            warmup_max_loss_increase: 0.05, // 5% threshold
            max_warmup_caps: 3,
            ..Default::default()
        };
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(1000); // grace = 100 steps

        // Feed steadily increasing losses (1% per step) — warmup monitoring should fire
        let mut warmup_capped = false;
        for i in 0..50 {
            let loss = 1.0 + (i as f64) * 0.01;
            let (_lr, event) = ctrl.step(i, loss, 1e-4);
            if matches!(event, LrEvent::WarmupCapped { .. }) {
                warmup_capped = true;
                break;
            }
        }
        assert!(
            warmup_capped,
            "Warmup monitoring should have detected divergence"
        );
        assert!(
            ctrl.lr_multiplier < 1.0,
            "LR multiplier should have been reduced"
        );
    }

    #[test]
    fn test_warmup_monitoring_no_false_trigger() {
        let config = AdaptiveLrConfig {
            warmup_fraction: 0.1,
            warmup_max_loss_increase: 0.05,
            ..Default::default()
        };
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(1000);

        // Feed stable losses with minor noise — should NOT trigger
        for i in 0..99 {
            let loss = 5.0 + (i as f64 % 5.0) * 0.01; // Oscillates 5.00–5.04
            let (_lr, event) = ctrl.step(i, loss, 1e-4);
            assert!(
                !matches!(event, LrEvent::WarmupCapped { .. }),
                "Warmup monitoring should not trigger on stable loss, got {event:?} at step {i}"
            );
        }
    }

    #[test]
    fn test_warmup_caps_respect_max_limit() {
        let config = AdaptiveLrConfig {
            warmup_fraction: 0.5,
            warmup_max_loss_increase: 0.02, // Very sensitive (2%)
            max_warmup_caps: 2,
            ..Default::default()
        };
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(1000); // grace = 500 steps

        let mut cap_count = 0;
        for i in 0..300 {
            let loss = 1.0 + (i as f64) * 0.005; // Steady increase
            let (_lr, event) = ctrl.step(i, loss, 1e-4);
            if matches!(event, LrEvent::WarmupCapped { .. }) {
                cap_count += 1;
            }
        }
        assert_eq!(
            cap_count, 2,
            "Should have capped exactly max_warmup_caps times"
        );
    }

    #[test]
    fn test_spike_detection() {
        let config = AdaptiveLrConfig {
            spike_threshold: 2.0,
            spike_cooldown_steps: 5,
            spike_reduction_factor: 0.1,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);

        // Feed stable losses to build EMA
        for i in 0..35 {
            ctrl.step(i, 5.0, 1e-4);
        }

        // Inject a massive spike
        let (lr, event) = ctrl.step(35, 50.0, 1e-4);
        assert!(matches!(event, LrEvent::SpikeDetected { .. }));
        assert!(lr < 1e-4); // LR should be reduced
    }

    #[test]
    fn test_plateau_detection() {
        let config = AdaptiveLrConfig {
            plateau_patience: 5,
            plateau_factor: 0.5,
            plateau_min_delta: 0.001,
            spike_threshold: 100.0, // High threshold so spike detection doesn't interfere
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        // Manually set up stable EMA so spike detection doesn't trigger
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.loss_ema = 4.5;
        ctrl.loss_ema_var = 0.01; // Small stable variance
        ctrl.best_loss = 4.5;

        // Feed flat losses (no improvement beyond min_delta)
        let mut found_plateau = false;
        for i in 0..10 {
            let (lr, event) = ctrl.step(i, 4.5, 1e-4);
            if matches!(event, LrEvent::PlateauReduced { .. }) {
                assert!(lr < 1e-4, "LR should be reduced on plateau");
                found_plateau = true;
                break;
            }
        }
        assert!(
            found_plateau,
            "Plateau should have been detected within 10 steps"
        );
    }

    #[test]
    fn test_divergence_detection() {
        let config = AdaptiveLrConfig {
            divergence_window: 10,
            divergence_slope_threshold: 0.005,
            divergence_factor: 0.3,
            divergence_confirmation: 2,
            divergence_cooldown_steps: 0,
            max_divergence_reductions: 4,
            spike_threshold: 100.0, // High to prevent spike interference
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.loss_ema = 5.0;
        ctrl.loss_ema_var = 0.1;

        // Feed steadily increasing losses — need enough for 2 confirmation windows
        for i in 0..30 {
            let loss = 5.0 + (i as f64) * 0.5; // Strong upward trend
            let (lr, event) = ctrl.step(i, loss, 1e-4);
            if matches!(event, LrEvent::DivergenceReduced { .. }) {
                assert!(lr < 1e-4);
                return; // Test passes
            }
        }
        panic!("Divergence should have been detected");
    }

    #[test]
    fn test_manual_override() {
        let config = AdaptiveLrConfig::default();
        let mut ctrl = test_controller(config);
        ctrl.manual_lr = Some(5e-6);

        let (lr, event) = ctrl.step(0, 10.0, 1e-4);
        assert!(matches!(event, LrEvent::ManualOverride { .. }));
        assert!((lr - 5e-6).abs() < 1e-12);
    }

    #[test]
    fn test_lr_never_below_min() {
        let config = AdaptiveLrConfig {
            min_lr: 1e-7,
            plateau_patience: 1,
            plateau_factor: 0.01,
            plateau_max_reductions: 100,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.best_loss = 1.0;

        // Trigger many plateau reductions
        for i in 0..50 {
            let (lr, _) = ctrl.step(i, 1.0, 1e-4);
            assert!(lr >= 1e-7, "LR fell below min: {lr}");
        }
    }

    #[test]
    fn test_spike_recovery() {
        let config = AdaptiveLrConfig {
            spike_threshold: 2.0,
            spike_cooldown_steps: 3,
            spike_reduction_factor: 0.1,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);

        // Build stable EMA
        for i in 0..35 {
            ctrl.step(i, 5.0, 1e-4);
        }

        // Spike
        let (lr, _) = ctrl.step(35, 100.0, 1e-4);
        assert!(lr < 1e-4);

        // Cooldown steps
        ctrl.step(36, 5.0, 1e-4);
        ctrl.step(37, 5.0, 1e-4);

        // Recovery
        let (lr, event) = ctrl.step(38, 5.0, 1e-4);
        assert!(matches!(event, LrEvent::SpikeRecovered));
        assert!((lr - 1e-4).abs() < 1e-8);
    }

    #[test]
    fn test_nan_loss_does_not_poison_ema() {
        let config = AdaptiveLrConfig::default();
        let mut ctrl = test_controller(config);

        // Build stable EMA
        for i in 0..35 {
            ctrl.step(i, 5.0, 1e-4);
        }
        let ema_before = ctrl.loss_ema;

        // Feed NaN — should be skipped
        let (lr, event) = ctrl.step(35, f64::NAN, 1e-4);
        assert!(matches!(event, LrEvent::Scheduled));
        assert!(lr.is_finite());
        assert!((ctrl.loss_ema - ema_before).abs() < 1e-12);

        // Feed Inf — should be skipped
        let (lr, event) = ctrl.step(36, f64::INFINITY, 1e-4);
        assert!(matches!(event, LrEvent::Scheduled));
        assert!(lr.is_finite());
        assert!((ctrl.loss_ema - ema_before).abs() < 1e-12);
    }

    #[test]
    fn test_zero_variance_spike_fallback() {
        let config = AdaptiveLrConfig {
            spike_threshold: 3.0,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.ema_step_count = 100;
        ctrl.loss_ema = 5.0;
        ctrl.loss_ema_var = 0.0;

        let (lr, event) = ctrl.step(0, 50.0, 1e-4);
        assert!(
            matches!(event, LrEvent::SpikeDetected { .. }),
            "Expected spike detection with zero-variance fallback, got {event:?}"
        );
        assert!(lr < 1e-4);
    }

    #[test]
    fn test_rollback_triggered_on_divergence() {
        let config = AdaptiveLrConfig {
            divergence_window: 10,
            divergence_slope_threshold: 0.005,
            divergence_confirmation: 2,
            divergence_cooldown_steps: 0,
            max_divergence_reductions: 4,
            spike_threshold: 100.0, // High to prevent spike interference
            rollback_enabled: true,
            max_rollbacks: 3,
            rollback_lr_factor: 0.5,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.loss_ema = 3.0;
        ctrl.loss_ema_var = 0.01;

        // Simulate a good training phase to establish best EMA loss
        for i in 0..5 {
            ctrl.step(i, 3.0, 1e-4);
            ctrl.should_snapshot_best(i);
        }
        ctrl.has_best_snapshot = true;
        assert!(ctrl.best_ema_loss < f64::MAX);

        // Feed steadily increasing losses to trigger divergence + rollback
        let mut triggered = false;
        for i in 5..40 {
            let loss = 3.0 + (i as f64 - 5.0) * 0.5;
            let (lr, event) = ctrl.step(i, loss, 1e-4);
            if let LrEvent::RollbackTriggered { rollback_count, .. } = &event {
                assert_eq!(*rollback_count, 1);
                assert!(lr < 1e-4);
                triggered = true;
                break;
            }
        }
        assert!(triggered, "Rollback should have been triggered");
        assert_eq!(ctrl.rollback_count(), 1);
    }

    #[test]
    fn test_early_stop_after_max_rollbacks() {
        let config = AdaptiveLrConfig {
            divergence_window: 5,
            divergence_slope_threshold: 0.005,
            divergence_confirmation: 1, // Faster for test
            divergence_cooldown_steps: 0,
            max_divergence_reductions: 10,
            rollback_enabled: true,
            max_rollbacks: 2,
            rollback_lr_factor: 0.5,
            spike_threshold: 100.0,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.has_best_snapshot = true;
        ctrl.best_ema_loss = 2.0;
        ctrl.best_ema_step = 5;
        ctrl.loss_ema = 2.0;

        let mut early_stopped = false;
        let mut step = 0;

        for _ in 0..20 {
            for j in 0..15 {
                let loss = 2.0 + (j as f64) * 0.5;
                let (_lr, event) = ctrl.step(step, loss, 1e-4);
                step += 1;

                match event {
                    LrEvent::RollbackTriggered { .. } => {
                        ctrl.on_rollback_complete();
                    }
                    LrEvent::EarlyStop { rollback_count, .. } => {
                        assert_eq!(rollback_count, 2);
                        early_stopped = true;
                        break;
                    }
                    _ => {}
                }
            }
            if early_stopped {
                break;
            }
        }
        assert!(
            early_stopped,
            "Should have triggered early stop after 2 rollbacks"
        );
    }

    #[test]
    fn test_rollback_disabled_falls_through_to_divergence() {
        let config = AdaptiveLrConfig {
            divergence_window: 10,
            divergence_slope_threshold: 0.005,
            divergence_factor: 0.3,
            divergence_confirmation: 2,
            divergence_cooldown_steps: 0,
            max_divergence_reductions: 4,
            spike_threshold: 100.0, // High to prevent spike interference
            rollback_enabled: false,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);
        ctrl.warmup_samples = 0;
        ctrl.ema_initialized = true;
        ctrl.loss_ema = 5.0;
        ctrl.loss_ema_var = 0.1;

        let mut diverged = false;
        for i in 0..30 {
            let loss = 5.0 + (i as f64) * 0.5;
            let (lr, event) = ctrl.step(i, loss, 1e-4);
            if matches!(event, LrEvent::DivergenceReduced { .. }) {
                assert!(lr < 1e-4);
                diverged = true;
                break;
            }
        }
        assert!(
            diverged,
            "Should have triggered plain divergence (not rollback)"
        );
        assert_eq!(ctrl.rollback_count(), 0);
    }

    #[test]
    fn test_should_snapshot_best_tracks_ema_improvement() {
        let config = AdaptiveLrConfig {
            rollback_enabled: true,
            ..Default::default()
        };
        let mut ctrl = test_controller(config);

        assert!(!ctrl.should_snapshot_best(0));

        ctrl.step(0, 5.0, 1e-4);
        assert!(ctrl.should_snapshot_best(0));

        ctrl.step(1, 6.0, 1e-4);
        assert!(!ctrl.should_snapshot_best(1));

        for i in 2..30 {
            ctrl.step(i, 3.0, 1e-4);
        }
        assert!(ctrl.should_snapshot_best(30));
    }

    #[test]
    fn test_default_rollback_disabled() {
        let config = AdaptiveLrConfig::default();
        assert!(
            !config.rollback_enabled,
            "Rollback should be off by default"
        );
    }

    #[test]
    fn test_lora_early_loss_rise_completes_training() {
        // Simulate the exact pattern that caused premature early stop:
        // LoRA init causes loss to rise from 0.95 → 1.3, then steadily drops.
        // With default config (rollback off, 10% grace period), training should continue.
        let config = AdaptiveLrConfig::default();
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(2500); // Grace period = 250 steps

        // Simulate: steps 0-30 loss rises (LoRA init), steps 30-250 loss drops
        for i in 0..250 {
            let loss = if i < 30 {
                0.95 + (i as f64) * 0.015 // Rise from 0.95 to ~1.4
            } else {
                1.4 - ((i - 30) as f64) * 0.003 // Drop from 1.4 to ~0.74
            };
            let (_lr, event) = ctrl.step(i, loss, 1e-4);
            assert!(
                !matches!(
                    event,
                    LrEvent::EarlyStop { .. } | LrEvent::RollbackTriggered { .. }
                ),
                "Should NOT trigger rollback/early-stop during grace period at step {i}, got {event:?}"
            );
        }
    }

    #[test]
    fn test_set_warmup_steps_extends_grace_period() {
        let config = AdaptiveLrConfig {
            warmup_fraction: 0.1,
            ..Default::default()
        };
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(1000); // fraction-based grace = 100

        // LR warmup of 200 steps → grace should extend to 200 + 20 = 220
        ctrl.set_warmup_steps(200);
        assert_eq!(ctrl.grace_period_steps, 220);

        // Losses increasing during the extended grace period should NOT trigger
        for i in 0..219 {
            let loss = 5.0 + (i as f64) * 0.1; // Strong upward trend
            let (_lr, event) = ctrl.step(i, loss, 1e-4);
            assert!(
                matches!(event, LrEvent::Scheduled),
                "No detection should fire during extended grace period, got {event:?} at step {i}"
            );
        }
    }

    #[test]
    fn test_set_warmup_steps_does_not_shrink_grace() {
        let config = AdaptiveLrConfig {
            warmup_fraction: 0.5, // 50% of 1000 = 500 steps
            ..Default::default()
        };
        let mut ctrl = AdaptiveLrController::new(config);
        ctrl.set_total_steps(1000); // fraction-based grace = 500

        // Short warmup (50 steps + buffer=10 = 60) should NOT shrink grace below 500
        ctrl.set_warmup_steps(50);
        assert_eq!(ctrl.grace_period_steps, 500);
    }
}
