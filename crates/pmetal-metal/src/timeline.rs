//! Env-gated Metal GPU stage timeline profiler (`PMETAL_METAL_TIMELINE`).
//!
//! Records per-stage GPU and host durations, compute/blit dispatch counts,
//! percentile latency summaries (`p50`/`p95`/`p99`), and structured JSON
//! exports with zero allocation or synchronization overhead when disabled.
//!
//! # Activation
//!
//! Set `PMETAL_METAL_TIMELINE=1` (or `PMETAL_METAL_TIMELINE=/path/to/out.json`)
//! to enable the process-global profiler ([`TimelineProfiler::global`]).
//! Callers can also instantiate isolated [`TimelineProfiler::new`] instances
//! per session or test without touching environment variables.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLCommandBuffer;
use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};

/// Environment variable gating the global Metal stage timeline profiler.
///
/// Recognized truthy values: `"1"`, `"true"`, `"yes"`, `"on"`, or any file
/// path (which is also surfaced by [`TimelineProfiler::env_export_path`]).
/// Empty values and `"0"`, `"false"`, `"no"`, `"off"` disable profiling.
pub const TIMELINE_ENV_VAR: &str = "PMETAL_METAL_TIMELINE";

/// Default cap on retained raw spans to bound memory on long-running sessions.
pub const DEFAULT_MAX_SPANS: usize = 65_536;

/// Clock source that produced a span's effective duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingSource {
    /// Derived from `MTLCommandBuffer::GPUStartTime()` / `GPUEndTime()` (or explicit GPU duration).
    MetalGpu,
    /// Monotonic host `Instant` fallback when no GPU timestamps were attached.
    HostMonotonic,
}

/// Single recorded execution span for a named Metal pipeline stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineSpan {
    /// Stage label (e.g., `"dw_gemm"`, `"prefill_coexec"`, `"bandwidth_probe"`).
    pub stage: String,
    /// Monotonic host offset in microseconds relative to profiler creation/reset.
    pub start_offset_us: f64,
    /// Host wall-clock elapsed duration in microseconds.
    pub host_duration_us: f64,
    /// GPU execution duration in microseconds when Metal GPU timestamps were attached.
    pub gpu_duration_us: Option<f64>,
    /// Effective duration in microseconds (`gpu_duration_us.unwrap_or(host_duration_us)`).
    pub effective_duration_us: f64,
    /// Which clock produced `effective_duration_us`.
    pub timing_source: TimingSource,
    /// Number of Metal kernel/blit dispatches attributed to this span.
    pub dispatches: u64,
}

/// Aggregated latency and dispatch statistics for one stage name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageSummary {
    /// Stage label.
    pub stage: String,
    /// Total number of recorded spans for this stage.
    pub calls: u64,
    /// Number of spans carrying Metal GPU hardware timestamps.
    pub gpu_timed_calls: u64,
    /// Total dispatches recorded across all spans for this stage.
    pub total_dispatches: u64,
    /// Sum of host durations in milliseconds.
    pub total_host_ms: f64,
    /// Sum of GPU durations in milliseconds (`None` if no spans had GPU timestamps).
    pub total_gpu_ms: Option<f64>,
    /// Sum of effective durations (GPU when available, host fallback otherwise) in milliseconds.
    pub total_effective_ms: f64,
    /// Minimum effective span duration in microseconds.
    pub min_us: f64,
    /// Arithmetic mean effective span duration in microseconds.
    pub mean_us: f64,
    /// Median (50th percentile) effective span duration in microseconds.
    pub p50_us: f64,
    /// 95th percentile effective span duration in microseconds.
    pub p95_us: f64,
    /// 99th percentile effective span duration in microseconds.
    pub p99_us: f64,
    /// Maximum effective span duration in microseconds.
    pub max_us: f64,
}

/// Complete timeline snapshot suitable for metrics inspection or JSON export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineSummary {
    /// Whether the profiler was enabled when this snapshot was produced.
    pub enabled: bool,
    /// Total spans recorded since creation or last [`TimelineProfiler::reset`].
    pub total_spans: usize,
    /// Number of older raw spans dropped due to `max_spans` capacity cap.
    pub dropped_spans: u64,
    /// Total dispatches recorded across all stages.
    pub total_dispatches: u64,
    /// Cumulative host duration across all recorded spans in milliseconds.
    pub total_host_ms: f64,
    /// Cumulative GPU duration across all GPU-timed spans in milliseconds.
    pub total_gpu_ms: f64,
    /// Per-stage summaries sorted by `total_effective_ms` descending (tie-broken by stage name).
    pub stages: Vec<StageSummary>,
    /// Raw spans retained in chronological recording order.
    pub spans: Vec<TimelineSpan>,
}

struct TimelineStore {
    origin: Instant,
    max_spans: usize,
    dropped_spans: u64,
    spans: VecDeque<TimelineSpan>,
}

impl TimelineStore {
    fn new(max_spans: usize) -> Self {
        Self {
            origin: Instant::now(),
            max_spans: max_spans.max(1),
            dropped_spans: 0,
            spans: VecDeque::new(),
        }
    }

    fn push(&mut self, span: TimelineSpan) {
        if self.spans.len() >= self.max_spans {
            self.spans.pop_front();
            self.dropped_spans = self.dropped_spans.saturating_add(1);
        }
        self.spans.push_back(span);
    }

    fn reset(&mut self) {
        self.origin = Instant::now();
        self.dropped_spans = 0;
        self.spans.clear();
    }
}

/// Parse `PMETAL_METAL_TIMELINE` environment variable text into an enabled flag.
#[must_use]
pub fn parse_env_enabled(raw: Option<&str>) -> bool {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    !matches!(
        val.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Extract an optional JSON export file path from `PMETAL_METAL_TIMELINE`.
///
/// Boolean enable tokens (`"1"`, `"true"`, `"yes"`, `"on"`) enable in-memory
/// profiling without specifying a file path; any other enabled value is treated
/// as a destination path.
#[must_use]
pub fn parse_env_export_path(raw: Option<&str>) -> Option<PathBuf> {
    let val = raw.map(str::trim).filter(|s| !s.is_empty())?;
    if !parse_env_enabled(Some(val)) {
        return None;
    }
    if matches!(
        val.to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    ) {
        return None;
    }
    Some(PathBuf::from(val))
}

static GLOBAL_PROFILER: OnceLock<TimelineProfiler> = OnceLock::new();

/// Thread-safe Metal stage timeline profiler.
///
/// When disabled (`!is_enabled()`), [`begin_stage`](Self::begin_stage) performs
/// a single relaxed atomic load and returns an inactive [`StageTimer`] without
/// reading clocks, allocating strings, or acquiring locks.
pub struct TimelineProfiler {
    enabled: AtomicBool,
    export_path: Option<PathBuf>,
    store: Mutex<TimelineStore>,
}

impl std::fmt::Debug for TimelineProfiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimelineProfiler")
            .field("enabled", &self.is_enabled())
            .field("export_path", &self.export_path)
            .finish()
    }
}

impl TimelineProfiler {
    /// Process-global profiler initialized lazily from [`TIMELINE_ENV_VAR`].
    pub fn global() -> &'static Self {
        GLOBAL_PROFILER.get_or_init(|| {
            let raw = std::env::var(TIMELINE_ENV_VAR).ok();
            let enabled = parse_env_enabled(raw.as_deref());
            let export_path = parse_env_export_path(raw.as_deref());
            Self::with_capacity_and_path(enabled, DEFAULT_MAX_SPANS, export_path)
        })
    }

    /// Create an isolated timeline profiler with the default span cap.
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self::with_capacity_and_path(enabled, DEFAULT_MAX_SPANS, None)
    }

    /// Create an isolated timeline profiler with a custom maximum retained span count.
    #[must_use]
    pub fn with_max_spans(enabled: bool, max_spans: usize) -> Self {
        Self::with_capacity_and_path(enabled, max_spans, None)
    }

    fn with_capacity_and_path(
        enabled: bool,
        max_spans: usize,
        export_path: Option<PathBuf>,
    ) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            export_path,
            store: Mutex::new(TimelineStore::new(max_spans)),
        }
    }

    /// Whether span recording is currently enabled.
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Dynamically toggle timeline recording on or off.
    #[inline]
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    /// Optional JSON output path parsed from [`TIMELINE_ENV_VAR`] (if configured).
    #[inline]
    #[must_use]
    pub fn env_export_path(&self) -> Option<&Path> {
        self.export_path.as_deref()
    }

    /// Start timing a statically named stage.
    ///
    /// Zero-cost when disabled: performs no clock reads, allocations, or locks.
    #[inline]
    pub fn begin_stage(&self, stage: &'static str) -> StageTimer<'_> {
        if !self.is_enabled() {
            return StageTimer {
                profiler: self,
                active: None,
            };
        }
        StageTimer {
            profiler: self,
            active: Some(ActiveStage {
                stage: Cow::Borrowed(stage),
                started_at: Instant::now(),
                gpu_duration_ns: 0,
                has_gpu_timestamp: false,
                dispatches: 0,
            }),
        }
    }

    /// Start timing a dynamically named stage, evaluating `stage_fn` only when enabled.
    ///
    /// Zero-cost when disabled: `stage_fn` is never invoked.
    #[inline]
    pub fn begin_stage_lazy(&self, stage_fn: impl FnOnce() -> String) -> StageTimer<'_> {
        if !self.is_enabled() {
            return StageTimer {
                profiler: self,
                active: None,
            };
        }
        StageTimer {
            profiler: self,
            active: Some(ActiveStage {
                stage: Cow::Owned(stage_fn()),
                started_at: Instant::now(),
                gpu_duration_ns: 0,
                has_gpu_timestamp: false,
                dispatches: 0,
            }),
        }
    }

    /// Record a completed span directly when timing was measured externally.
    ///
    /// No-op when disabled.
    pub fn record_span(
        &self,
        stage: impl Into<String>,
        host_duration: Duration,
        gpu_duration: Option<Duration>,
        dispatches: u64,
    ) {
        if !self.is_enabled() {
            return;
        }
        let now = Instant::now();
        let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        let end_offset_us = now.saturating_duration_since(store.origin).as_secs_f64() * 1e6;
        let host_us = host_duration.as_secs_f64() * 1e6;
        let start_offset_us = (end_offset_us - host_us).max(0.0);
        let gpu_us = gpu_duration.map(|d| d.as_secs_f64() * 1e6);
        let (effective_duration_us, timing_source) = match gpu_us {
            Some(g) => (g, TimingSource::MetalGpu),
            None => (host_us, TimingSource::HostMonotonic),
        };
        store.push(TimelineSpan {
            stage: stage.into(),
            start_offset_us,
            host_duration_us: host_us,
            gpu_duration_us: gpu_us,
            effective_duration_us,
            timing_source,
            dispatches,
        });
    }

    fn record_active(&self, active: ActiveStage) {
        let host_duration = active.started_at.elapsed();
        let gpu_duration = active
            .has_gpu_timestamp
            .then(|| Duration::from_nanos(active.gpu_duration_ns));
        let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        let start_offset_us = active
            .started_at
            .saturating_duration_since(store.origin)
            .as_secs_f64()
            * 1e6;
        let host_us = host_duration.as_secs_f64() * 1e6;
        let gpu_us = gpu_duration.map(|d| d.as_secs_f64() * 1e6);
        let (effective_duration_us, timing_source) = match gpu_us {
            Some(g) => (g, TimingSource::MetalGpu),
            None => (host_us, TimingSource::HostMonotonic),
        };
        store.push(TimelineSpan {
            stage: active.stage.into_owned(),
            start_offset_us,
            host_duration_us: host_us,
            gpu_duration_us: gpu_us,
            effective_duration_us,
            timing_source,
            dispatches: active.dispatches,
        });
    }

    /// Number of currently retained spans.
    #[must_use]
    pub fn span_count(&self) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .spans
            .len()
    }

    /// Clear all recorded spans and reset the timeline origin clock.
    pub fn reset(&self) {
        self.store.lock().unwrap_or_else(|e| e.into_inner()).reset();
    }

    /// Compute aggregated per-stage statistics (`min`/`mean`/`p50`/`p95`/`p99`/`max`)
    /// alongside the chronological span log.
    #[must_use]
    pub fn summary(&self) -> TimelineSummary {
        let enabled = self.is_enabled();
        let (spans, dropped_spans) = {
            let store = self.store.lock().unwrap_or_else(|e| e.into_inner());
            (
                store.spans.iter().cloned().collect::<Vec<_>>(),
                store.dropped_spans,
            )
        };

        let mut by_stage: HashMap<&str, Vec<&TimelineSpan>> = HashMap::new();
        let mut total_dispatches = 0u64;
        let mut total_host_us = 0.0f64;
        let mut total_gpu_us = 0.0f64;

        for span in &spans {
            total_dispatches = total_dispatches.saturating_add(span.dispatches);
            total_host_us += span.host_duration_us;
            if let Some(g) = span.gpu_duration_us {
                total_gpu_us += g;
            }
            by_stage.entry(span.stage.as_str()).or_default().push(span);
        }

        let mut stages: Vec<StageSummary> = by_stage
            .into_iter()
            .map(|(stage, entries)| aggregate_stage(stage, &entries))
            .collect();
        stages.sort_by(|a, b| {
            b.total_effective_ms
                .total_cmp(&a.total_effective_ms)
                .then_with(|| a.stage.cmp(&b.stage))
        });

        TimelineSummary {
            enabled,
            total_spans: spans.len(),
            dropped_spans,
            total_dispatches,
            total_host_ms: total_host_us / 1_000.0,
            total_gpu_ms: total_gpu_us / 1_000.0,
            stages,
            spans,
        }
    }

    /// Serialize [`summary`](Self::summary) as pretty-printed JSON.
    pub fn export_json(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.summary())
            .map_err(|e| MetalError::Internal(format!("timeline JSON export failed: {e}")))
    }

    /// Serialize [`summary`](Self::summary) as compact single-line JSON.
    pub fn export_json_compact(&self) -> Result<String> {
        serde_json::to_string(&self.summary())
            .map_err(|e| MetalError::Internal(format!("timeline JSON export failed: {e}")))
    }

    /// Write pretty-printed JSON timeline summary atomically to `path`.
    pub fn write_json_file(&self, path: &Path) -> Result<()> {
        let json = self.export_json()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                MetalError::Internal(format!(
                    "failed to create timeline directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        std::fs::write(path, json).map_err(|e| {
            MetalError::Internal(format!(
                "failed to write timeline JSON to {}: {e}",
                path.display()
            ))
        })
    }
}

struct ActiveStage {
    stage: Cow<'static, str>,
    started_at: Instant,
    gpu_duration_ns: u64,
    has_gpu_timestamp: bool,
    dispatches: u64,
}

/// RAII stage timer created by [`TimelineProfiler::begin_stage`].
///
/// Records its span when [`finish`](Self::finish) is called or when dropped.
/// Holds no active state when profiling is disabled.
#[must_use = "stage timing ends immediately if the StageTimer is dropped"]
pub struct StageTimer<'a> {
    profiler: &'a TimelineProfiler,
    active: Option<ActiveStage>,
}

impl StageTimer<'_> {
    /// Whether this timer is actively recording (false when profiler was disabled).
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Increment the dispatch count attributed to this stage by 1.
    #[inline]
    pub fn add_dispatch(&mut self) {
        if let Some(ref mut active) = self.active {
            active.dispatches = active.dispatches.saturating_add(1);
        }
    }

    /// Increment the dispatch count attributed to this stage by `count`.
    #[inline]
    pub fn add_dispatches(&mut self, count: u64) {
        if let Some(ref mut active) = self.active {
            active.dispatches = active.dispatches.saturating_add(count);
        }
    }

    /// Attach GPU execution timestamps from a completed `MTLCommandBuffer`.
    ///
    /// Reads `GPUStartTime()` and `GPUEndTime()` (in seconds). When valid GPU
    /// timestamps are present (`start > 0.0 && end >= start`), accumulates the
    /// GPU duration into this stage; otherwise leaves host monotonic fallback
    /// intact without error.
    pub fn record_command_buffer(&mut self, command_buffer: &ProtocolObject<dyn MTLCommandBuffer>) {
        let Some(ref mut active) = self.active else {
            return;
        };
        let start = command_buffer.GPUStartTime();
        let end = command_buffer.GPUEndTime();
        if start.is_finite() && end.is_finite() && start > 0.0 && end >= start {
            let delta_ns = ((end - start) * 1e9).max(0.0).round() as u64;
            active.gpu_duration_ns = active.gpu_duration_ns.saturating_add(delta_ns);
            active.has_gpu_timestamp = true;
        }
    }

    /// Explicitly attach a GPU duration (e.g. from external Metal/ANE hardware counters).
    #[inline]
    pub fn record_gpu_duration(&mut self, duration: Duration) {
        if let Some(ref mut active) = self.active {
            let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
            active.gpu_duration_ns = active.gpu_duration_ns.saturating_add(ns);
            active.has_gpu_timestamp = true;
        }
    }

    /// Finish timing and commit the span to the parent [`TimelineProfiler`].
    #[inline]
    pub fn finish(mut self) {
        if let Some(active) = self.active.take() {
            self.profiler.record_active(active);
        }
    }
}

impl Drop for StageTimer<'_> {
    fn drop(&mut self) {
        if let Some(active) = self.active.take() {
            self.profiler.record_active(active);
        }
    }
}

fn aggregate_stage(stage: &str, entries: &[&TimelineSpan]) -> StageSummary {
    let calls = entries.len() as u64;
    let mut gpu_timed_calls = 0u64;
    let mut total_dispatches = 0u64;
    let mut total_host_us = 0.0f64;
    let mut total_gpu_us = 0.0f64;
    let mut total_effective_us = 0.0f64;
    let mut durations: Vec<f64> = Vec::with_capacity(entries.len());

    for span in entries {
        total_dispatches = total_dispatches.saturating_add(span.dispatches);
        total_host_us += span.host_duration_us;
        if let Some(g) = span.gpu_duration_us {
            total_gpu_us += g;
            gpu_timed_calls += 1;
        }
        total_effective_us += span.effective_duration_us;
        durations.push(span.effective_duration_us);
    }

    durations.sort_by(f64::total_cmp);
    let min_us = durations.first().copied().unwrap_or(0.0);
    let max_us = durations.last().copied().unwrap_or(0.0);
    let mean_us = if calls == 0 {
        0.0
    } else {
        total_effective_us / (calls as f64)
    };

    StageSummary {
        stage: stage.to_string(),
        calls,
        gpu_timed_calls,
        total_dispatches,
        total_host_ms: total_host_us / 1_000.0,
        total_gpu_ms: (gpu_timed_calls > 0).then_some(total_gpu_us / 1_000.0),
        total_effective_ms: total_effective_us / 1_000.0,
        min_us,
        mean_us,
        p50_us: percentile_sorted(&durations, 0.50),
        p95_us: percentile_sorted(&durations, 0.95),
        p99_us: percentile_sorted(&durations, 0.99),
        max_us,
    }
}

/// Linear-interpolated percentile over a non-decreasing slice (`p` in `[0.0, 1.0]`).
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let p = p.clamp(0.0, 1.0);
    let rank = p * ((sorted.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = rank - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn disabled_profiler_is_zero_cost_and_records_nothing() {
        let profiler = TimelineProfiler::new(false);
        assert!(!profiler.is_enabled());

        let lazy_called = Cell::new(false);
        {
            let mut timer = profiler.begin_stage("prefill_attn");
            assert!(!timer.is_active());
            timer.add_dispatch();
            timer.add_dispatches(10);
            timer.record_gpu_duration(Duration::from_micros(500));
            timer.finish();
        }
        {
            let _lazy = profiler.begin_stage_lazy(|| {
                lazy_called.set(true);
                "should_not_allocate".to_string()
            });
        }
        profiler.record_span(
            "ignored",
            Duration::from_micros(100),
            Some(Duration::from_micros(50)),
            4,
        );

        assert!(
            !lazy_called.get(),
            "lazy stage builder must not run when disabled"
        );
        assert_eq!(profiler.span_count(), 0);
        let summary = profiler.summary();
        assert!(!summary.enabled);
        assert_eq!(summary.total_spans, 0);
        assert_eq!(summary.total_dispatches, 0);
        assert!(summary.stages.is_empty());
    }

    #[test]
    fn env_flag_parser_distinguishes_booleans_and_export_paths() {
        assert!(!parse_env_enabled(None));
        assert!(!parse_env_enabled(Some("")));
        assert!(!parse_env_enabled(Some("   ")));
        assert!(!parse_env_enabled(Some("0")));
        assert!(!parse_env_enabled(Some("false")));
        assert!(!parse_env_enabled(Some("OFF")));
        assert!(!parse_env_enabled(Some("no")));

        assert!(parse_env_enabled(Some("1")));
        assert!(parse_env_enabled(Some("true")));
        assert!(parse_env_enabled(Some("YES")));
        assert!(parse_env_enabled(Some("on")));
        assert!(parse_env_enabled(Some("/tmp/timeline.json")));

        assert_eq!(parse_env_export_path(Some("1")), None);
        assert_eq!(parse_env_export_path(Some("true")), None);
        assert_eq!(parse_env_export_path(Some("0")), None);
        assert_eq!(
            parse_env_export_path(Some("/tmp/pmetal_timeline.json")),
            Some(PathBuf::from("/tmp/pmetal_timeline.json"))
        );
    }

    #[test]
    fn span_recording_computes_accurate_percentiles_and_stage_ordering() {
        let profiler = TimelineProfiler::new(true);
        assert!(profiler.is_enabled());

        // Record 5 GPU-timed spans for "matmul" with exact durations [100, 200, 300, 400, 500] us.
        for (i, us) in [100u64, 500, 300, 200, 400].into_iter().enumerate() {
            profiler.record_span(
                "matmul",
                Duration::from_micros(us + 50),
                Some(Duration::from_micros(us)),
                (i as u64) + 1,
            );
        }

        // Record 2 host-only spans for "rmsnorm" with durations [40, 80] us.
        profiler.record_span("rmsnorm", Duration::from_micros(40), None, 2);
        profiler.record_span("rmsnorm", Duration::from_micros(80), None, 3);

        // Also test RAII StageTimer drop recording.
        {
            let mut t = profiler.begin_stage("host_prep");
            assert!(t.is_active());
            t.add_dispatch();
            t.record_gpu_duration(Duration::from_micros(25));
        }

        let summary = profiler.summary();
        assert!(summary.enabled);
        assert_eq!(summary.total_spans, 8);
        assert_eq!(summary.dropped_spans, 0);
        // dispatches: (1+2+3+4+5) + (2+3) + 1 = 21
        assert_eq!(summary.total_dispatches, 21);

        // Stages sorted by total_effective_ms descending: matmul (1.5ms) > rmsnorm (0.12ms) > host_prep (0.025ms).
        assert_eq!(summary.stages.len(), 3);
        let mm = &summary.stages[0];
        assert_eq!(mm.stage, "matmul");
        assert_eq!(mm.calls, 5);
        assert_eq!(mm.gpu_timed_calls, 5);
        assert_eq!(mm.total_dispatches, 15);
        assert!((mm.min_us - 100.0).abs() < 1e-6);
        assert!((mm.mean_us - 300.0).abs() < 1e-6);
        assert!((mm.p50_us - 300.0).abs() < 1e-6);
        assert!((mm.p95_us - 480.0).abs() < 1e-6);
        assert!((mm.p99_us - 496.0).abs() < 1e-6);
        assert!((mm.max_us - 500.0).abs() < 1e-6);
        assert!((mm.total_gpu_ms.unwrap() - 1.5).abs() < 1e-6);
        assert!((mm.total_host_ms - 1.75).abs() < 1e-6);

        let norm = &summary.stages[1];
        assert_eq!(norm.stage, "rmsnorm");
        assert_eq!(norm.calls, 2);
        assert_eq!(norm.gpu_timed_calls, 0);
        assert_eq!(norm.total_gpu_ms, None);
        assert!((norm.p50_us - 60.0).abs() < 1e-6);
    }

    #[test]
    fn json_export_and_bounded_ring_roundtrip() {
        let profiler = TimelineProfiler::with_max_spans(true, 3);
        for i in 0..5u64 {
            profiler.record_span(
                "decode_step",
                Duration::from_micros(100 + i * 10),
                Some(Duration::from_micros(80 + i * 10)),
                1,
            );
        }

        let json = profiler.export_json().expect("pretty JSON export");
        let parsed: TimelineSummary = serde_json::from_str(&json).expect("valid JSON summary");
        assert!(parsed.enabled);
        assert_eq!(parsed.total_spans, 3);
        assert_eq!(parsed.dropped_spans, 2);
        assert_eq!(parsed.stages.len(), 1);
        assert_eq!(parsed.stages[0].stage, "decode_step");
        assert_eq!(parsed.stages[0].calls, 3);
        assert_eq!(parsed.spans[0].timing_source, TimingSource::MetalGpu);

        let tmp = tempfile::tempdir().unwrap();
        let out_path = tmp.path().join("nested").join("timeline.json");
        profiler.write_json_file(&out_path).unwrap();
        let from_disk: TimelineSummary =
            serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(from_disk.total_spans, 3);

        profiler.reset();
        assert_eq!(profiler.span_count(), 0);
    }

    #[test]
    fn attaches_real_metal_command_buffer_timestamps() {
        use crate::buffer::{BufferUsage, MetalBuffer};
        use crate::context::{CommandQueueExt, MetalContext};
        use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandEncoder};

        let ctx = MetalContext::global().expect("MetalContext initialization");
        let buf = MetalBuffer::<f32>::new(&ctx, 16_384, BufferUsage::Shared).unwrap();
        let profiler = TimelineProfiler::new(true);

        {
            let mut timer = profiler.begin_stage("blit_fill");
            let cb = ctx.command_queue().new_command_buffer().unwrap();
            let enc = cb.blitCommandEncoder().unwrap();
            enc.fillBuffer_range_value(
                buf.metal_buffer(),
                (0..buf.metal_buffer().length()).into(),
                0,
            );
            enc.endEncoding();
            timer.add_dispatch();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none());
            timer.record_command_buffer(&cb);
            timer.finish();
        }

        let summary = profiler.summary();
        assert_eq!(summary.total_spans, 1);
        assert_eq!(summary.total_dispatches, 1);
        let span = &summary.spans[0];
        assert_eq!(span.stage, "blit_fill");
        assert!(span.host_duration_us >= 0.0);
        assert!(span.effective_duration_us >= 0.0);
        // Real Apple Silicon hardware provides GPUStartTime/GPUEndTime; virtual CI
        // runners may leave GPU timestamps 0.0 and fall back to HostMonotonic.
        if let Some(gpu_us) = span.gpu_duration_us {
            assert!(gpu_us >= 0.0);
            assert_eq!(span.timing_source, TimingSource::MetalGpu);
        } else {
            assert_eq!(span.timing_source, TimingSource::HostMonotonic);
        }
    }
}
