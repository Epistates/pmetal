//! Asynchronous ANE prefill splitter (`AnePrefillSplitter`).
//!
//! Coordinates hybrid ANE + Metal GPU prefill splitting for int8 dense FFN
//! projections:
//! - Background async ANE compilation via [`prepare_ane`](Self::prepare_ane) so
//!   first-token latency is never stalled waiting on the ANE compiler.
//! - Instant GPU-only fallback while compiling, if compilation fails, or when
//!   opted out (`PMETAL_NO_ANE=1` or [`set_disabled`](Self::set_disabled)).
//! - Decode ticks (`is_decode = true`) **always** stay GPU-only.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

use super::plan::{CoExecConfig, SplitPlan, split_columns};
use super::power_controller::{
    PowerAwarePrefillController, PowerControllerStats, ThermalState, TriProcessorSplitConfig,
    TriProcessorSplitPlan,
};

/// Environment opt-out variable disabling ANE prefill splitting.
pub const NO_ANE_ENV: &str = "PMETAL_NO_ANE";

/// Default minimum prefill sequence length before engaging ANE splitting.
pub const DEFAULT_MIN_PREFILL_TOKENS: usize = 64;

/// Lifecycle state of the async int8 dense FFN ANE prefill program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnePrefillState {
    /// Disabled explicitly via [`NO_ANE_ENV`] or [`AnePrefillSplitter::set_disabled`].
    Disabled,
    /// Not yet compiled (`prepare_ane` has not been called).
    Idle,
    /// Background thread is compiling the int8 ANE FFN program.
    Compiling,
    /// Compiled and ready to execute ANE prefill slices.
    Ready,
    /// Background compilation failed; requests fall back to GPU permanently
    /// until re-prepared.
    Failed(String),
}

/// Configuration for [`AnePrefillSplitter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnePrefillConfig {
    /// Co-execution slicing configuration used once ANE is ready.
    pub coexec: CoExecConfig,
    /// Minimum prompt token count before splitting prefill across ANE+GPU.
    pub min_prefill_tokens: usize,
    /// Opt-out flag (`true` forces GPU-only fallback).
    pub disabled: bool,
}

impl Default for AnePrefillConfig {
    fn default() -> Self {
        let env_disabled =
            std::env::var(NO_ANE_ENV).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            coexec: CoExecConfig::default(),
            min_prefill_tokens: DEFAULT_MIN_PREFILL_TOKENS,
            disabled: env_disabled,
        }
    }
}

/// Routing decision returned by [`AnePrefillSplitter::plan_ffn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefillSplitDecision {
    /// Execute wholly on Metal GPU (decode step, opt-out, compiling, or short prompt).
    GpuOnlyFallback {
        /// Reason why ANE splitting was bypassed.
        reason: &'static str,
    },
    /// Execute int8 dense FFN prefill slices concurrently across ANE + GPU.
    AneGpuSplit(SplitPlan),
}

/// Routing decision returned by [`AnePrefillSplitter::plan_ffn_tri_processor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriProcessorPrefillDecision {
    /// Execute wholly on Metal GPU (decode step, opt-out, short prompt, or critical thermal state).
    GpuOnlyFallback {
        /// Reason why tri-processor splitting was bypassed.
        reason: &'static str,
        /// Observed thermal state at routing time.
        thermal_state: ThermalState,
    },
    /// Execute prefill columns across Metal GPU + ANE + optional CPU AMX under passive waits.
    TriProcessorSplit(TriProcessorSplitPlan),
}

/// Telemetry counters reported by [`AnePrefillSplitter::stats`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnePrefillStats {
    /// Current lifecycle state.
    pub state: AnePrefillState,
    /// Number of prefill/decode calls routed to GPU fallback.
    pub gpu_fallbacks: u64,
    /// Number of prefill calls routed to ANE + GPU split execution.
    pub ane_splits: u64,
    /// Number of prefill calls routed to GPU + ANE + CPU AMX tri-processor execution.
    pub tri_processor_splits: u64,
    /// Most recently observed thermal state.
    pub thermal_state: ThermalState,
}

/// Async-compiling ANE prefill splitter for int8 dense FFN slices with
/// power-aware thermal & GPU+ANE+CPU AMX envelope control.
pub struct AnePrefillSplitter {
    config: AnePrefillConfig,
    disabled: AtomicBool,
    state: Arc<Mutex<AnePrefillState>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    power: PowerAwarePrefillController,
    gpu_fallbacks: AtomicU64,
    ane_splits: AtomicU64,
    tri_processor_splits: AtomicU64,
}

impl std::fmt::Debug for AnePrefillSplitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnePrefillSplitter")
            .field("state", &self.state())
            .field("min_prefill_tokens", &self.config.min_prefill_tokens)
            .finish()
    }
}

impl AnePrefillSplitter {
    /// Create a new splitter using `config`.
    #[must_use]
    pub fn new(config: AnePrefillConfig) -> Self {
        let initial = if config.disabled {
            AnePrefillState::Disabled
        } else {
            AnePrefillState::Idle
        };
        let power =
            PowerAwarePrefillController::new(TriProcessorSplitConfig::from_coexec(config.coexec));
        Self {
            config,
            disabled: AtomicBool::new(config.disabled),
            state: Arc::new(Mutex::new(initial)),
            worker: Mutex::new(None),
            power,
            gpu_fallbacks: AtomicU64::new(0),
            ane_splits: AtomicU64::new(0),
            tri_processor_splits: AtomicU64::new(0),
        }
    }

    /// Create a splitter with [`AnePrefillConfig::default()`].
    #[must_use]
    pub fn with_default_config() -> Self {
        Self::new(AnePrefillConfig::default())
    }

    /// Current lifecycle state.
    #[must_use]
    pub fn state(&self) -> AnePrefillState {
        if self.disabled.load(Ordering::Acquire) {
            return AnePrefillState::Disabled;
        }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether the splitter is explicitly opted out.
    #[inline]
    #[must_use]
    pub fn is_disabled(&self) -> bool {
        self.disabled.load(Ordering::Acquire)
    }

    /// Toggle opt-out dynamically (disabling forces immediate GPU-only fallback).
    pub fn set_disabled(&self, disabled: bool) {
        self.disabled.store(disabled, Ordering::Release);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if disabled {
            *st = AnePrefillState::Disabled;
        } else if matches!(*st, AnePrefillState::Disabled) {
            *st = AnePrefillState::Idle;
        }
    }

    /// Whether background ANE compilation has completed successfully.
    #[inline]
    #[must_use]
    pub fn is_ready(&self) -> bool {
        !self.is_disabled() && matches!(self.state(), AnePrefillState::Ready)
    }

    /// Kick off asynchronous background ANE compilation for an int8 dense FFN
    /// prefill program. Returns immediately so callers can execute instant GPU
    /// fallback while compilation runs.
    ///
    /// Returns `false` if disabled or already compiling/ready.
    pub fn prepare_ane<F>(&self, compile_fn: F) -> bool
    where
        F: FnOnce() -> crate::error::Result<()> + Send + 'static,
    {
        if self.is_disabled() {
            return false;
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*st, AnePrefillState::Compiling | AnePrefillState::Ready) {
                return false;
            }
            *st = AnePrefillState::Compiling;
        }

        let state_arc = Arc::clone(&self.state);
        let handle = std::thread::Builder::new()
            .name("pmetal-ane-prefill-compile".to_string())
            .spawn(move || {
                let outcome = compile_fn();
                let mut st = state_arc.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(*st, AnePrefillState::Disabled) {
                    return;
                }
                match outcome {
                    Ok(()) => *st = AnePrefillState::Ready,
                    Err(e) => *st = AnePrefillState::Failed(e.to_string()),
                }
            });

        match handle {
            Ok(h) => {
                let mut slot = self.worker.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(h);
                true
            }
            Err(e) => {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                *st = AnePrefillState::Failed(format!("failed to spawn ANE compile thread: {e}"));
                false
            }
        }
    }

    /// Join any in-flight background compile thread (useful in tests/shutdown).
    pub fn wait_prepared(&self) -> AnePrefillState {
        let handle = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
        self.state()
    }

    /// Borrow the underlying power-aware tri-processor prefill controller.
    #[inline]
    #[must_use]
    pub fn power_controller(&self) -> &PowerAwarePrefillController {
        &self.power
    }

    /// Override thermal state for deterministic tests or external governors.
    pub fn set_thermal_override(&self, state: Option<ThermalState>) {
        self.power.set_thermal_override(state);
    }

    /// Feed measured GPU/ANE/AMX pass timings into the adaptive latency balancer.
    pub fn observe_prefill_pass(&self, gpu_ms: f64, ane_ms: f64, amx_ms: f64) {
        self.power.observe_pass(gpu_ms, ane_ms, amx_ms);
    }

    /// Snapshot power-controller telemetry (thermal state + effective fractions).
    #[must_use]
    pub fn power_stats(&self) -> PowerControllerStats {
        self.power.stats()
    }

    /// Decide whether an FFN call should split across ANE + GPU or fall back
    /// immediately to GPU-only execution. Decode always stays GPU-only, and
    /// `ThermalState::Critical` forces GPU-only passive fallback to avoid clock
    /// thrashing.
    #[must_use]
    pub fn plan_ffn(
        &self,
        seq_len: usize,
        total_cols: usize,
        is_decode: bool,
    ) -> PrefillSplitDecision {
        if is_decode {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return PrefillSplitDecision::GpuOnlyFallback {
                reason: "decode_gpu_only",
            };
        }
        if self.is_disabled() {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return PrefillSplitDecision::GpuOnlyFallback {
                reason: "ane_disabled",
            };
        }
        if seq_len < self.config.min_prefill_tokens {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return PrefillSplitDecision::GpuOnlyFallback {
                reason: "below_min_prefill_tokens",
            };
        }
        let thermal = self.power.thermal_state();
        if thermal == ThermalState::Critical {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return PrefillSplitDecision::GpuOnlyFallback {
                reason: "thermal_critical",
            };
        }
        match self.state() {
            AnePrefillState::Ready => {
                let mut eff_cfg = self.config.coexec;
                let (eff_ane, _) = self.power.effective_fractions(
                    eff_cfg.ane_fraction,
                    0.0,
                    thermal,
                    true,
                    seq_len,
                    false,
                );
                eff_cfg.ane_fraction = eff_ane;
                let plan = split_columns(total_cols, &eff_cfg);
                if plan.ane_cols == 0 {
                    self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
                    PrefillSplitDecision::GpuOnlyFallback {
                        reason: "width_below_min_ane",
                    }
                } else {
                    self.ane_splits.fetch_add(1, Ordering::Relaxed);
                    PrefillSplitDecision::AneGpuSplit(plan)
                }
            }
            AnePrefillState::Compiling => {
                self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
                PrefillSplitDecision::GpuOnlyFallback {
                    reason: "ane_compiling",
                }
            }
            AnePrefillState::Failed(_) => {
                self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
                PrefillSplitDecision::GpuOnlyFallback {
                    reason: "ane_compile_failed",
                }
            }
            AnePrefillState::Idle => {
                self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
                PrefillSplitDecision::GpuOnlyFallback {
                    reason: "ane_not_prepared",
                }
            }
            AnePrefillState::Disabled => {
                self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
                PrefillSplitDecision::GpuOnlyFallback {
                    reason: "ane_disabled",
                }
            }
        }
    }

    /// Power-aware GPU + ANE + CPU AMX tri-processor prefill planning.
    ///
    /// Respects live macOS thermal pressure and passive-wait SoC power
    /// discipline: CPU AMX joins only on long `Nominal`/`Fair` prefills and is
    /// shed immediately under `Serious`/`Critical` pressure; decode ALWAYS stays
    /// GPU-only.
    #[must_use]
    pub fn plan_ffn_tri_processor(
        &self,
        seq_len: usize,
        total_cols: usize,
        is_decode: bool,
    ) -> TriProcessorPrefillDecision {
        let thermal = self.power.thermal_state();
        if is_decode {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return TriProcessorPrefillDecision::GpuOnlyFallback {
                reason: "decode_gpu_only",
                thermal_state: thermal,
            };
        }
        if thermal == ThermalState::Critical {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return TriProcessorPrefillDecision::GpuOnlyFallback {
                reason: "thermal_critical",
                thermal_state: thermal,
            };
        }
        if seq_len < self.config.min_prefill_tokens {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return TriProcessorPrefillDecision::GpuOnlyFallback {
                reason: "below_min_prefill_tokens",
                thermal_state: thermal,
            };
        }
        let ane_ready = !self.is_disabled() && matches!(self.state(), AnePrefillState::Ready);
        let plan = self.power.plan_split(seq_len, total_cols, ane_ready, false);
        if plan.ane_cols == 0 && plan.amx_cols == 0 {
            self.gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            TriProcessorPrefillDecision::GpuOnlyFallback {
                reason: if !ane_ready {
                    "ane_unavailable_and_amx_ineligible"
                } else {
                    "width_below_split_threshold"
                },
                thermal_state: plan.thermal_state,
            }
        } else {
            self.tri_processor_splits.fetch_add(1, Ordering::Relaxed);
            if plan.ane_cols > 0 {
                self.ane_splits.fetch_add(1, Ordering::Relaxed);
            }
            TriProcessorPrefillDecision::TriProcessorSplit(plan)
        }
    }

    /// Snapshot current state and routing counters.
    #[must_use]
    pub fn stats(&self) -> AnePrefillStats {
        AnePrefillStats {
            state: self.state(),
            gpu_fallbacks: self.gpu_fallbacks.load(Ordering::Relaxed),
            ane_splits: self.ane_splits.load(Ordering::Relaxed),
            tri_processor_splits: self.tri_processor_splits.load(Ordering::Relaxed),
            thermal_state: self.power.thermal_state(),
        }
    }
}

impl Drop for AnePrefillSplitter {
    fn drop(&mut self) {
        if let Some(h) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn async_compile_falls_back_immediately_then_splits_prefill_only() {
        let cfg = AnePrefillConfig {
            coexec: CoExecConfig::default(),
            min_prefill_tokens: 64,
            disabled: false,
        };
        let splitter = AnePrefillSplitter::new(cfg);

        // Before prepare_ane: GPU fallback.
        assert!(matches!(
            splitter.plan_ffn(256, 1024, false),
            PrefillSplitDecision::GpuOnlyFallback {
                reason: "ane_not_prepared"
            }
        ));

        let gate = Arc::new(Barrier::new(2));
        let gate_bg = Arc::clone(&gate);
        assert!(splitter.prepare_ane(move || {
            gate_bg.wait();
            Ok(())
        }));

        // While compiling: instant GPU fallback without blocking.
        assert!(matches!(
            splitter.plan_ffn(256, 1024, false),
            PrefillSplitDecision::GpuOnlyFallback {
                reason: "ane_compiling"
            }
        ));

        gate.wait();
        assert_eq!(splitter.wait_prepared(), AnePrefillState::Ready);

        // Prefill >= min_prefill_tokens splits across ANE+GPU.
        assert!(matches!(
            splitter.plan_ffn(256, 1024, false),
            PrefillSplitDecision::AneGpuSplit(plan) if plan.ane_cols > 0 && plan.gpu_cols > 0
        ));

        // Decode ALWAYS stays GPU-only even when ANE is ready.
        assert!(matches!(
            splitter.plan_ffn(256, 1024, true),
            PrefillSplitDecision::GpuOnlyFallback {
                reason: "decode_gpu_only"
            }
        ));

        // Opt-out disables immediately.
        splitter.set_disabled(true);
        assert!(matches!(
            splitter.plan_ffn(256, 1024, false),
            PrefillSplitDecision::GpuOnlyFallback {
                reason: "ane_disabled"
            }
        ));
    }

    #[test]
    fn failed_compile_stays_on_gpu_fallback() {
        let splitter = AnePrefillSplitter::new(AnePrefillConfig {
            disabled: false,
            ..AnePrefillConfig::default()
        });
        assert!(
            splitter.prepare_ane(|| Err(crate::error::MetalError::AneCompileFailed(
                "synthetic failure".into()
            )))
        );
        assert!(matches!(
            splitter.wait_prepared(),
            AnePrefillState::Failed(_)
        ));
        assert!(matches!(
            splitter.plan_ffn(128, 512, false),
            PrefillSplitDecision::GpuOnlyFallback {
                reason: "ane_compile_failed"
            }
        ));
    }
}
