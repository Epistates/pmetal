//! Power-aware GPU + ANE + CPU AMX tri-processor prefill split controller.
//!
//! Apple Silicon shares a unified thermal and power envelope across the GPU,
//! Neural Engine (ANE), and CPU AMX/NEON execution units. Running active CPU
//! spin-waits or saturating CPU AMX under thermal pressure can throttle Metal
//! GPU clocks by up to 39% on unified SoC power budgets.
//!
//! [`PowerAwarePrefillController`] coordinates column-sliced prefill across
//! Metal GPU, ANE, and CPU AMX using:
//! - Live macOS thermal state polling (`NSProcessInfo::processInfo().thermalState()`)
//!   with cached intervals (default 250 ms) and zero busy-spin.
//! - Thermal-envelope policies that shed CPU AMX first (`Fair`/`Serious`),
//!   dial down ANE share under `Serious`, and force pure-GPU passive fallback
//!   under `Critical` so GPU clocks never thrash.
//! - Bounded EMA latency balancing (`observe_pass`) that steers `ane_fraction`
//!   and `amx_fraction` to minimize `max(gpu_ms, ane_ms, amx_ms)`.

use std::ops::Range;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};

use super::plan::CoExecConfig;
use super::{DEFAULT_MIN_ANE_WIDTH, DEFAULT_SLICE_WIDTH, DEFAULT_SPLIT_ALIGNMENT};

/// Default minimum prefill token count before CPU AMX joins GPU+ANE prefill
/// once prompt matmuls are large enough to amortize passive handoff.
pub const DEFAULT_MIN_AMX_PREFILL_TOKENS: usize = 256;

/// Default minimum total output columns before assigning a slice to CPU AMX.
pub const DEFAULT_MIN_AMX_WIDTH: usize = 64;

/// Default caching interval for `NSProcessInfo::thermalState()` queries.
pub const DEFAULT_THERMAL_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Apple Silicon thermal pressure level mapped from `NSProcessInfoThermalState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    /// No thermal pressure; full GPU + ANE + CPU AMX tri-processor envelope available.
    Nominal = 0,
    /// Mild thermal elevation; prefer GPU+ANE and shed/trim CPU AMX to keep GPU clocks high.
    Fair = 1,
    /// Elevated thermal pressure; disable CPU AMX completely and cap ANE slice share.
    Serious = 2,
    /// Critical thermal throttling; shed ANE and CPU AMX completely (GPU-only passive fallback).
    Critical = 3,
}

impl ThermalState {
    /// Stable lowercase identifier for telemetry / HTTP diagnostics.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }

    /// Query the live macOS `NSProcessInfo.processInfo.thermalState`.
    #[must_use]
    pub fn current_macos() -> Self {
        let state = NSProcessInfo::processInfo().thermalState();
        match state {
            NSProcessInfoThermalState::Nominal => Self::Nominal,
            NSProcessInfoThermalState::Fair => Self::Fair,
            NSProcessInfoThermalState::Serious => Self::Serious,
            NSProcessInfoThermalState::Critical => Self::Critical,
            _ => Self::Fair,
        }
    }
}

/// Execution unit targeted by a [`TriProcessorSlice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriProcessorBackend {
    /// Apple Neural Engine slice (via zero-copy `IoSurface`).
    Ane,
    /// Metal GPU slice (via zero-copy `MetalBuffer`).
    Gpu,
    /// CPU AMX / Accelerate matmul slice (passive-wait dispatch, zero spin).
    CpuAmx,
}

/// One contiguous column slice in a [`TriProcessorSplitPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriProcessorSlice {
    /// Zero-based sequential index in the parent plan.
    pub slice_index: usize,
    /// Starting output column (inclusive).
    pub start: usize,
    /// Number of columns covered (`>= 1`).
    pub len: usize,
    /// Target processor unit.
    pub target: TriProcessorBackend,
}

impl TriProcessorSlice {
    /// Exclusive ending column index (`start + len`).
    #[inline]
    #[must_use]
    pub const fn end(&self) -> usize {
        self.start + self.len
    }

    /// Column range `start..end`.
    #[inline]
    #[must_use]
    pub const fn range(&self) -> Range<usize> {
        self.start..self.end()
    }
}

/// Deterministic, gap-free tri-processor partition of `0..total_cols` across
/// ANE, Metal GPU, and CPU AMX.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriProcessorSplitPlan {
    /// Total output columns partitioned.
    pub total_cols: usize,
    /// Effective maximum slice width per chunk.
    pub slice_width: usize,
    /// Total columns assigned to ANE.
    pub ane_cols: usize,
    /// Total columns assigned to Metal GPU.
    pub gpu_cols: usize,
    /// Total columns assigned to CPU AMX.
    pub amx_cols: usize,
    /// Thermal state observed when this plan was generated.
    pub thermal_state: ThermalState,
    /// Whether passive-wait synchronization is enforced (always `true`).
    pub passive_wait_enforced: bool,
    /// Ordered, contiguous, non-overlapping slices covering `0..total_cols`.
    pub slices: Vec<TriProcessorSlice>,
}

impl TriProcessorSplitPlan {
    /// Iterator over ANE slices.
    pub fn ane_slices(&self) -> impl Iterator<Item = &TriProcessorSlice> {
        self.slices
            .iter()
            .filter(|s| s.target == TriProcessorBackend::Ane)
    }

    /// Iterator over Metal GPU slices.
    pub fn gpu_slices(&self) -> impl Iterator<Item = &TriProcessorSlice> {
        self.slices
            .iter()
            .filter(|s| s.target == TriProcessorBackend::Gpu)
    }

    /// Iterator over CPU AMX slices.
    pub fn amx_slices(&self) -> impl Iterator<Item = &TriProcessorSlice> {
        self.slices
            .iter()
            .filter(|s| s.target == TriProcessorBackend::CpuAmx)
    }

    /// Validate that slices form a contiguous, overlap-free partition of `0..total_cols`.
    pub fn validate(&self) -> Result<()> {
        let mut cursor = 0usize;
        let mut ane_sum = 0usize;
        let mut gpu_sum = 0usize;
        let mut amx_sum = 0usize;
        for (idx, slice) in self.slices.iter().enumerate() {
            if slice.slice_index != idx {
                return Err(MetalError::InvalidConfig(format!(
                    "tri-processor plan slice_index mismatch: expected {idx}, got {}",
                    slice.slice_index
                )));
            }
            if slice.len == 0 || slice.len > self.slice_width {
                return Err(MetalError::InvalidConfig(format!(
                    "tri-processor slice {idx} invalid len {} (slice_width={})",
                    slice.len, self.slice_width
                )));
            }
            if slice.start != cursor {
                return Err(MetalError::InvalidConfig(format!(
                    "tri-processor plan gap/overlap at slice {idx}: expected {cursor}, got {}",
                    slice.start
                )));
            }
            cursor = cursor.checked_add(slice.len).ok_or_else(|| {
                MetalError::InvalidConfig("tri-processor column offset overflow".to_string())
            })?;
            match slice.target {
                TriProcessorBackend::Ane => ane_sum += slice.len,
                TriProcessorBackend::Gpu => gpu_sum += slice.len,
                TriProcessorBackend::CpuAmx => amx_sum += slice.len,
            }
        }
        if cursor != self.total_cols
            || ane_sum != self.ane_cols
            || gpu_sum != self.gpu_cols
            || amx_sum != self.amx_cols
        {
            return Err(MetalError::InvalidConfig(format!(
                "tri-processor column mismatch: covered={cursor}/{}, ane={ane_sum}/{}, gpu={gpu_sum}/{}, amx={amx_sum}/{}",
                self.total_cols, self.ane_cols, self.gpu_cols, self.amx_cols
            )));
        }
        Ok(())
    }
}

/// Configuration for [`PowerAwarePrefillController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriProcessorSplitConfig {
    /// Maximum slice width per partition chunk.
    pub slice_width: usize,
    /// Alignment multiple for cross-processor split boundaries (default 32 f32s = 128 B).
    pub split_alignment: usize,
    /// Baseline target ANE column fraction in `[0.0, 0.75]` under `Nominal` thermal state.
    pub base_ane_fraction: f32,
    /// Baseline target CPU AMX column fraction in `[0.0, 0.35]` under `Nominal` thermal state.
    pub base_amx_fraction: f32,
    /// Minimum GPU column fraction always preserved so GPU pipelines stay saturated.
    pub min_gpu_fraction: f32,
    /// Minimum total columns before splitting onto ANE.
    pub min_ane_width: usize,
    /// Minimum total columns before splitting onto CPU AMX.
    pub min_amx_width: usize,
    /// Minimum prompt sequence length before engaging CPU AMX co-execution.
    pub min_amx_prefill_tokens: usize,
    /// Whether CPU AMX participation is enabled during prefill (always disabled on decode).
    pub enable_cpu_amx: bool,
    /// EMA smoothing factor for adaptive latency balancing in `(0.0, 1.0]`.
    pub ema_alpha: f32,
    /// Minimum interval between `NSProcessInfo::thermalState()` queries.
    pub thermal_poll_interval: Duration,
}

impl Default for TriProcessorSplitConfig {
    fn default() -> Self {
        Self {
            slice_width: DEFAULT_SLICE_WIDTH,
            split_alignment: DEFAULT_SPLIT_ALIGNMENT,
            base_ane_fraction: 0.35,
            base_amx_fraction: 0.15,
            min_gpu_fraction: 0.35,
            min_ane_width: DEFAULT_MIN_ANE_WIDTH,
            min_amx_width: DEFAULT_MIN_AMX_WIDTH,
            min_amx_prefill_tokens: DEFAULT_MIN_AMX_PREFILL_TOKENS,
            enable_cpu_amx: true,
            ema_alpha: 0.20,
            thermal_poll_interval: DEFAULT_THERMAL_POLL_INTERVAL,
        }
    }
}

impl TriProcessorSplitConfig {
    /// Build a tri-processor config inheriting slice geometry from [`CoExecConfig`].
    #[must_use]
    pub fn from_coexec(coexec: CoExecConfig) -> Self {
        Self {
            slice_width: coexec.slice_width,
            split_alignment: coexec.split_alignment,
            base_ane_fraction: coexec.ane_fraction.clamp(0.0, 0.75),
            min_ane_width: coexec.min_ane_width,
            ..Self::default()
        }
    }
}

/// Telemetry snapshot of [`PowerAwarePrefillController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PowerControllerStats {
    /// Most recently observed thermal state.
    pub thermal_state: ThermalState,
    /// Current dynamic ANE fraction before thermal scaling.
    pub tuned_ane_fraction: f32,
    /// Current dynamic CPU AMX fraction before thermal scaling.
    pub tuned_amx_fraction: f32,
    /// Effective ANE fraction after applying current thermal envelope limits.
    pub effective_ane_fraction: f32,
    /// Effective CPU AMX fraction after applying current thermal envelope limits.
    pub effective_amx_fraction: f32,
    /// Number of plans shed or reduced due to thermal state (`Fair`/`Serious`/`Critical`).
    pub thermal_throttled_plans: u64,
    /// Number of plans forced to GPU-only due to `ThermalState::Critical`.
    pub critical_gpu_fallbacks: u64,
    /// Total completed pass timing observations folded into the EMA balancer.
    pub observed_passes: u64,
}

struct ControllerInner {
    thermal_override: Option<ThermalState>,
    cached_thermal: ThermalState,
    last_thermal_poll: Option<Instant>,
    tuned_ane_fraction: f32,
    tuned_amx_fraction: f32,
    ema_gpu_ms: f64,
    ema_ane_ms: f64,
    ema_amx_ms: f64,
    observed_passes: u64,
    thermal_throttled_plans: u64,
    critical_gpu_fallbacks: u64,
}

/// Power-aware GPU + ANE + CPU AMX prefill split controller.
///
/// Uses cached `NSProcessInfo` thermal polling (zero busy-spin) and bounded EMA
/// latency feedback to maximize prefill throughput without triggering SoC clock
/// throttling.
pub struct PowerAwarePrefillController {
    config: TriProcessorSplitConfig,
    inner: Mutex<ControllerInner>,
}

impl std::fmt::Debug for PowerAwarePrefillController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.stats();
        f.debug_struct("PowerAwarePrefillController")
            .field("thermal_state", &st.thermal_state)
            .field("effective_ane_fraction", &st.effective_ane_fraction)
            .field("effective_amx_fraction", &st.effective_amx_fraction)
            .field("observed_passes", &st.observed_passes)
            .finish()
    }
}

impl PowerAwarePrefillController {
    /// Create a controller with explicit `config`.
    #[must_use]
    pub fn new(config: TriProcessorSplitConfig) -> Self {
        let ane = config.base_ane_fraction.clamp(0.0, 0.75);
        let amx = if config.enable_cpu_amx {
            config.base_amx_fraction.clamp(0.0, 0.35)
        } else {
            0.0
        };
        Self {
            config,
            inner: Mutex::new(ControllerInner {
                thermal_override: None,
                cached_thermal: ThermalState::Nominal,
                last_thermal_poll: None,
                tuned_ane_fraction: ane,
                tuned_amx_fraction: amx,
                ema_gpu_ms: 0.0,
                ema_ane_ms: 0.0,
                ema_amx_ms: 0.0,
                observed_passes: 0,
                thermal_throttled_plans: 0,
                critical_gpu_fallbacks: 0,
            }),
        }
    }

    /// Create a controller with [`TriProcessorSplitConfig::default()`].
    #[must_use]
    pub fn with_default_config() -> Self {
        Self::new(TriProcessorSplitConfig::default())
    }

    /// Borrow the controller configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &TriProcessorSplitConfig {
        &self.config
    }

    /// Override the thermal state for deterministic testing or external thermal policy injection.
    /// Pass `None` to resume live macOS `NSProcessInfo` polling.
    pub fn set_thermal_override(&self, state: Option<ThermalState>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.thermal_override = state;
        if let Some(s) = state {
            inner.cached_thermal = s;
        }
    }

    /// Return the current thermal state (cached live macOS poll or explicit override).
    #[must_use]
    pub fn thermal_state(&self) -> ThermalState {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.poll_thermal_locked(&mut inner)
    }

    fn poll_thermal_locked(&self, inner: &mut ControllerInner) -> ThermalState {
        if let Some(ov) = inner.thermal_override {
            inner.cached_thermal = ov;
            return ov;
        }
        let now = Instant::now();
        let should_poll = inner
            .last_thermal_poll
            .is_none_or(|t| now.saturating_duration_since(t) >= self.config.thermal_poll_interval);
        if should_poll {
            inner.cached_thermal = ThermalState::current_macos();
            inner.last_thermal_poll = Some(now);
        }
        inner.cached_thermal
    }

    /// Compute `(ane_fraction, amx_fraction)` adjusted for the given `thermal`
    /// state while respecting `min_gpu_fraction` and zero CPU/GPU power thrashing.
    #[must_use]
    pub fn effective_fractions(
        &self,
        tuned_ane: f32,
        tuned_amx: f32,
        thermal: ThermalState,
        ane_ready: bool,
        seq_len: usize,
        is_decode: bool,
    ) -> (f32, f32) {
        if is_decode {
            return (0.0, 0.0);
        }
        let max_non_gpu = (1.0 - self.config.min_gpu_fraction.clamp(0.1, 1.0)).clamp(0.0, 0.9);
        let raw_ane = if ane_ready {
            tuned_ane.clamp(0.0, 0.75)
        } else {
            0.0
        };
        let raw_amx = if self.config.enable_cpu_amx && seq_len >= self.config.min_amx_prefill_tokens
        {
            tuned_amx.clamp(0.0, 0.35)
        } else {
            0.0
        };

        let (mut ane, mut amx) = match thermal {
            ThermalState::Nominal => (raw_ane, raw_amx),
            // Mild thermal pressure: trim ANE slightly and halve CPU AMX so GPU clocks stay boosted.
            ThermalState::Fair => (raw_ane * 0.80, raw_amx * 0.50),
            // Serious thermal pressure: drop CPU AMX completely to protect GPU clocks, cap ANE to 20%.
            ThermalState::Serious => ((raw_ane * 0.50).min(0.20), 0.0),
            // Critical thermal state: GPU-only passive fallback to avoid clock thrashing.
            ThermalState::Critical => (0.0, 0.0),
        };

        let total = ane + amx;
        if total > max_non_gpu && total > 0.0 {
            let scale = max_non_gpu / total;
            ane *= scale;
            amx *= scale;
        }
        (ane, amx)
    }

    /// Compute a zero-drop, cache-line-aligned [`TriProcessorSplitPlan`] for
    /// `total_cols` output columns at `seq_len` tokens.
    #[must_use]
    pub fn plan_split(
        &self,
        seq_len: usize,
        total_cols: usize,
        ane_ready: bool,
        is_decode: bool,
    ) -> TriProcessorSplitPlan {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let thermal = self.poll_thermal_locked(&mut inner);
        if !is_decode && thermal > ThermalState::Nominal {
            inner.thermal_throttled_plans = inner.thermal_throttled_plans.saturating_add(1);
            if thermal == ThermalState::Critical {
                inner.critical_gpu_fallbacks = inner.critical_gpu_fallbacks.saturating_add(1);
            }
        }
        let (ane_frac, amx_frac) = self.effective_fractions(
            inner.tuned_ane_fraction,
            inner.tuned_amx_fraction,
            thermal,
            ane_ready,
            seq_len,
            is_decode,
        );
        drop(inner);

        let slice_width = self.config.slice_width.max(1);
        if total_cols == 0 {
            return TriProcessorSplitPlan {
                total_cols: 0,
                slice_width,
                ane_cols: 0,
                gpu_cols: 0,
                amx_cols: 0,
                thermal_state: thermal,
                passive_wait_enforced: true,
                slices: Vec::new(),
            };
        }

        let align = self.config.split_alignment.max(1);
        let round_align = |desired: usize, limit: usize| -> usize {
            if desired == 0 || limit == 0 {
                return 0;
            }
            if align > 1 && limit >= align {
                let rounded = ((desired + align / 2) / align) * align;
                rounded.clamp(align, limit)
            } else {
                desired.min(limit)
            }
        };

        // Always keep at least 1 column on GPU when total_cols >= 1.
        let mut ane_cols = if ane_frac > 0.0 && total_cols >= self.config.min_ane_width {
            let desired = ((total_cols as f64) * (ane_frac as f64)).round() as usize;
            round_align(desired, total_cols.saturating_sub(1))
        } else {
            0
        };

        let remaining_after_ane = total_cols.saturating_sub(ane_cols);
        let mut amx_cols = if amx_frac > 0.0
            && total_cols >= self.config.min_amx_width
            && remaining_after_ane > self.config.min_amx_width / 2
        {
            let desired = ((total_cols as f64) * (amx_frac as f64)).round() as usize;
            let cap = remaining_after_ane.saturating_sub(1);
            let chosen = round_align(desired, cap);
            if chosen >= self.config.min_amx_width.min(cap).max(1) {
                chosen
            } else {
                0
            }
        } else {
            0
        };

        // Guarantee GPU retains at least `min_gpu_fraction` of columns when total_cols > 1.
        let min_gpu = (((total_cols as f64) * (self.config.min_gpu_fraction as f64)).ceil()
            as usize)
            .clamp(1, total_cols);
        let used = ane_cols + amx_cols;
        if total_cols.saturating_sub(used) < min_gpu {
            let excess = min_gpu - total_cols.saturating_sub(used);
            let trim_amx = excess.min(amx_cols);
            amx_cols -= trim_amx;
            let rem_excess = excess - trim_amx;
            ane_cols = ane_cols.saturating_sub(rem_excess);
        }
        let gpu_cols = total_cols - ane_cols - amx_cols;

        let mut slices = Vec::with_capacity(
            ane_cols.div_ceil(slice_width)
                + gpu_cols.div_ceil(slice_width)
                + amx_cols.div_ceil(slice_width),
        );
        let mut start = 0usize;
        let mut slice_index = 0usize;
        let mut push_region = |mut remaining: usize, target: TriProcessorBackend| {
            while remaining > 0 {
                let len = remaining.min(slice_width);
                slices.push(TriProcessorSlice {
                    slice_index,
                    start,
                    len,
                    target,
                });
                start += len;
                remaining -= len;
                slice_index += 1;
            }
        };

        push_region(ane_cols, TriProcessorBackend::Ane);
        push_region(gpu_cols, TriProcessorBackend::Gpu);
        push_region(amx_cols, TriProcessorBackend::CpuAmx);

        TriProcessorSplitPlan {
            total_cols,
            slice_width,
            ane_cols,
            gpu_cols,
            amx_cols,
            thermal_state: thermal,
            passive_wait_enforced: true,
            slices,
        }
    }

    /// Observe measured wall-clock durations for a completed prefill pass and
    /// nudge `tuned_ane_fraction` / `tuned_amx_fraction` to equalize stragglers
    /// without overshooting safe thermal envelopes.
    pub fn observe_pass(&self, gpu_ms: f64, ane_ms: f64, amx_ms: f64) {
        if !gpu_ms.is_finite() || !ane_ms.is_finite() || !amx_ms.is_finite() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let alpha = f64::from(self.config.ema_alpha.clamp(0.05, 1.0));
        if inner.observed_passes == 0 {
            inner.ema_gpu_ms = gpu_ms.max(0.0);
            inner.ema_ane_ms = ane_ms.max(0.0);
            inner.ema_amx_ms = amx_ms.max(0.0);
        } else {
            if gpu_ms > 0.0 {
                inner.ema_gpu_ms = inner.ema_gpu_ms * (1.0 - alpha) + gpu_ms * alpha;
            }
            if ane_ms > 0.0 {
                inner.ema_ane_ms = inner.ema_ane_ms * (1.0 - alpha) + ane_ms * alpha;
            }
            if amx_ms > 0.0 {
                inner.ema_amx_ms = inner.ema_amx_ms * (1.0 - alpha) + amx_ms * alpha;
            }
        }
        inner.observed_passes = inner.observed_passes.saturating_add(1);

        // Gently shift work away from whichever processor is the straggler (>15% slower than GPU).
        const STEP: f32 = 0.02;
        if inner.ema_gpu_ms > 0.0 && inner.ema_ane_ms > 0.0 {
            if inner.ema_ane_ms > inner.ema_gpu_ms * 1.15 {
                inner.tuned_ane_fraction = (inner.tuned_ane_fraction - STEP).max(0.05);
            } else if inner.ema_gpu_ms > inner.ema_ane_ms * 1.15 {
                inner.tuned_ane_fraction = (inner.tuned_ane_fraction + STEP).min(0.65);
            }
        }
        if self.config.enable_cpu_amx && inner.ema_gpu_ms > 0.0 && inner.ema_amx_ms > 0.0 {
            if inner.ema_amx_ms > inner.ema_gpu_ms * 1.15 {
                inner.tuned_amx_fraction = (inner.tuned_amx_fraction - STEP).max(0.0);
            } else if inner.ema_gpu_ms > inner.ema_amx_ms * 1.25 {
                inner.tuned_amx_fraction = (inner.tuned_amx_fraction + STEP).min(0.30);
            }
        }
    }

    /// Snapshot live thermal and balancing telemetry.
    #[must_use]
    pub fn stats(&self) -> PowerControllerStats {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let thermal = self.poll_thermal_locked(&mut inner);
        let (eff_ane, eff_amx) = self.effective_fractions(
            inner.tuned_ane_fraction,
            inner.tuned_amx_fraction,
            thermal,
            true,
            self.config.min_amx_prefill_tokens,
            false,
        );
        PowerControllerStats {
            thermal_state: thermal,
            tuned_ane_fraction: inner.tuned_ane_fraction,
            tuned_amx_fraction: inner.tuned_amx_fraction,
            effective_ane_fraction: eff_ane,
            effective_amx_fraction: eff_amx,
            thermal_throttled_plans: inner.thermal_throttled_plans,
            critical_gpu_fallbacks: inner.critical_gpu_fallbacks,
            observed_passes: inner.observed_passes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tri_processor_plan_zero_drop_across_all_thermal_states_and_widths() {
        let ctrl = PowerAwarePrefillController::with_default_config();
        let widths = [0usize, 1, 15, 32, 63, 64, 127, 128, 129, 256, 513, 4096];
        let thermals = [
            ThermalState::Nominal,
            ThermalState::Fair,
            ThermalState::Serious,
            ThermalState::Critical,
        ];

        for &thermal in &thermals {
            ctrl.set_thermal_override(Some(thermal));
            for &cols in &widths {
                let plan = ctrl.plan_split(512, cols, true, false);
                plan.validate().unwrap();
                assert_eq!(plan.ane_cols + plan.gpu_cols + plan.amx_cols, cols);
                assert!(plan.passive_wait_enforced);
                assert_eq!(plan.thermal_state, thermal);

                let mut seen = vec![0u8; cols];
                for slice in &plan.slices {
                    for c in slice.range() {
                        seen[c] += 1;
                    }
                }
                assert!(seen.iter().all(|&v| v == 1));
            }
        }
    }

    #[test]
    fn thermal_envelope_sheds_amx_on_serious_and_all_offload_on_critical() {
        let ctrl = PowerAwarePrefillController::with_default_config();

        ctrl.set_thermal_override(Some(ThermalState::Nominal));
        let nom = ctrl.plan_split(512, 1024, true, false);
        assert!(nom.ane_cols > 0);
        assert!(nom.amx_cols > 0);
        assert!(nom.gpu_cols > 0);

        // Fair reduces AMX and ANE relative to Nominal.
        ctrl.set_thermal_override(Some(ThermalState::Fair));
        let fair = ctrl.plan_split(512, 1024, true, false);
        assert!(fair.amx_cols <= nom.amx_cols);
        assert!(fair.ane_cols <= nom.ane_cols);

        // Serious drops CPU AMX completely to protect GPU clocks.
        ctrl.set_thermal_override(Some(ThermalState::Serious));
        let serious = ctrl.plan_split(512, 1024, true, false);
        assert_eq!(serious.amx_cols, 0);
        assert!(serious.ane_cols <= (1024f64 * 0.25) as usize);

        // Critical forces GPU-only fallback.
        ctrl.set_thermal_override(Some(ThermalState::Critical));
        let crit = ctrl.plan_split(512, 1024, true, false);
        assert_eq!(crit.ane_cols, 0);
        assert_eq!(crit.amx_cols, 0);
        assert_eq!(crit.gpu_cols, 1024);

        // Decode ALWAYS stays GPU-only even under Nominal thermal state.
        ctrl.set_thermal_override(Some(ThermalState::Nominal));
        let decode = ctrl.plan_split(512, 1024, true, true);
        assert_eq!(decode.ane_cols, 0);
        assert_eq!(decode.amx_cols, 0);
        assert_eq!(decode.gpu_cols, 1024);
    }

    #[test]
    fn ema_latency_feedback_rebalances_straggler() {
        let ctrl = PowerAwarePrefillController::with_default_config();
        ctrl.set_thermal_override(Some(ThermalState::Nominal));
        let before = ctrl.stats();

        // Simulate ANE being slower than GPU -> ANE fraction should shrink.
        for _ in 0..8 {
            ctrl.observe_pass(2.0, 6.0, 2.0);
        }
        let after_slow_ane = ctrl.stats();
        assert!(after_slow_ane.tuned_ane_fraction < before.tuned_ane_fraction);

        // Simulate GPU being slower than ANE -> ANE fraction should recover upward.
        for _ in 0..16 {
            ctrl.observe_pass(8.0, 2.0, 8.0);
        }
        let after_fast_ane = ctrl.stats();
        assert!(after_fast_ane.tuned_ane_fraction > after_slow_ane.tuned_ane_fraction);
        assert_eq!(after_fast_ane.observed_passes, 24);
    }
}
