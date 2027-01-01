//! Live throughput telemetry exposed on `GET /health` and
//! `generation_config.json` sampling-default resolution.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::RequestMetrics;

/// Throughput snapshot nested under `"throughput"` in `GET /health`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HealthThroughputSnapshot {
    pub prompt_tokens_total: u64,
    pub output_tokens_total: u64,
    pub active_requests: usize,
    pub live_tok_s: f64,
    pub last_ttft_ms: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct InFlightTrack {
    started: Instant,
    first_token_at: Option<Instant>,
    output_tokens: u64,
}

impl InFlightTrack {
    fn live_tok_s(&self, now: Instant) -> f64 {
        let elapsed_ms = now.duration_since(self.started).as_secs_f64() * 1000.0;
        let ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.started).as_secs_f64() * 1000.0);
        compute_tok_s(self.output_tokens, elapsed_ms, ttft_ms)
    }
}

fn compute_tok_s(output_tokens: u64, elapsed_ms: f64, ttft_ms: Option<f64>) -> f64 {
    if output_tokens == 0 {
        return 0.0;
    }
    if let Some(ttft) = ttft_ms
        && output_tokens > 1
        && elapsed_ms > ttft
    {
        return (output_tokens - 1) as f64 / ((elapsed_ms - ttft) / 1000.0);
    }
    if elapsed_ms > 0.0 {
        output_tokens as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    }
}

/// Shared live throughput state read by `GET /health`.
#[derive(Debug, Default)]
pub struct HealthTelemetry {
    next_id: AtomicU64,
    prompt_tokens_total: AtomicU64,
    output_tokens_total: AtomicU64,
    active_requests: AtomicUsize,
    last_ttft_ms: Mutex<Option<f64>>,
    in_flight: Mutex<HashMap<u64, InFlightTrack>>,
    undeclared_tool_calls_demoted: Arc<AtomicU64>,
}

impl HealthTelemetry {
    /// Create a zero-initialized telemetry tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an in-flight request starting at `Instant::now()`.
    pub fn begin_request(&self) -> u64 {
        self.begin_request_at(Instant::now())
    }

    /// Register an in-flight request starting at an explicit `started` timestamp.
    pub fn begin_request_at(&self, started: Instant) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(
            id,
            InFlightTrack {
                started,
                first_token_at: None,
                output_tokens: 0,
            },
        );
        self.active_requests.store(map.len(), Ordering::Relaxed);
        id
    }

    /// Record `count` newly emitted output tokens for an active request.
    pub fn record_token(&self, id: u64, count: u64) {
        self.record_token_at(id, count, Instant::now());
    }

    /// Record `count` newly emitted output tokens at an explicit timestamp.
    pub fn record_token_at(&self, id: u64, count: u64, now: Instant) {
        if count == 0 {
            return;
        }
        let mut new_ttft = None;
        {
            let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(track) = map.get_mut(&id) {
                if track.first_token_at.is_none() {
                    track.first_token_at = Some(now);
                    new_ttft = Some(now.duration_since(track.started).as_secs_f64() * 1000.0);
                }
                track.output_tokens = track.output_tokens.saturating_add(count);
            }
        }
        self.output_tokens_total.fetch_add(count, Ordering::Relaxed);
        if let Some(ttft) = new_ttft {
            self.set_last_ttft_ms(ttft);
        }
    }

    /// Mark an in-flight request finished, reconciling totals atomically so
    /// monotonic counters never regress or double-count.
    pub fn finish_request(
        &self,
        id: u64,
        prompt_tokens: u64,
        output_tokens: u64,
        ttft_ms: Option<f64>,
    ) {
        let removed = {
            let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let entry = map.remove(&id);
            self.active_requests.store(map.len(), Ordering::Relaxed);
            entry
        };
        self.prompt_tokens_total
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        if let Some(track) = removed {
            let extra = output_tokens.saturating_sub(track.output_tokens);
            if extra > 0 {
                self.output_tokens_total.fetch_add(extra, Ordering::Relaxed);
            }
            if track.first_token_at.is_none()
                && let Some(ttft) = ttft_ms
            {
                self.set_last_ttft_ms(ttft);
            }
        } else {
            if output_tokens > 0 {
                self.output_tokens_total
                    .fetch_add(output_tokens, Ordering::Relaxed);
            }
            if let Some(ttft) = ttft_ms {
                self.set_last_ttft_ms(ttft);
            }
        }
    }

    /// Cancel/remove an in-flight request without adding prompt tokens.
    pub fn abort_request(&self, id: u64) {
        let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        map.remove(&id);
        self.active_requests.store(map.len(), Ordering::Relaxed);
    }

    /// Record metrics from a completed request on paths without a live track.
    pub fn record_completed_metrics(&self, metrics: &RequestMetrics) {
        self.prompt_tokens_total
            .fetch_add(metrics.prompt_tokens as u64, Ordering::Relaxed);
        self.output_tokens_total
            .fetch_add(metrics.completion_tokens as u64, Ordering::Relaxed);
        if metrics.completion_tokens > 0 && metrics.first_token_latency_ms.is_finite() {
            self.set_last_ttft_ms(metrics.first_token_latency_ms.max(0.0));
        }
    }

    /// Increment the undeclared-tool-call demotion counter.
    pub fn record_demoted_tool_calls(&self, count: u64) {
        self.undeclared_tool_calls_demoted
            .fetch_add(count, Ordering::Relaxed);
    }

    /// Total undeclared tool calls demoted back to plain text.
    pub fn demoted_tool_calls(&self) -> u64 {
        self.undeclared_tool_calls_demoted.load(Ordering::Relaxed)
    }

    /// Shared handle to the undeclared-tool-call demotion counter for wiring
    /// into [`crate::dynamic_tools::DeclaredToolGuard`].
    pub fn demoted_tool_calls_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.undeclared_tool_calls_demoted)
    }

    /// Snapshot live throughput metrics as of `Instant::now()`.
    pub fn snapshot(&self) -> HealthThroughputSnapshot {
        self.snapshot_at(Instant::now())
    }

    /// Snapshot live throughput metrics at an explicit timestamp `now`.
    pub fn snapshot_at(&self, now: Instant) -> HealthThroughputSnapshot {
        let (active_requests, live_tok_s) = {
            let map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let rate = map.values().fold(0.0, |sum, r| sum + r.live_tok_s(now));
            (map.len(), rate)
        };
        let last_ttft_ms = *self.last_ttft_ms.lock().unwrap_or_else(|e| e.into_inner());
        HealthThroughputSnapshot {
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            output_tokens_total: self.output_tokens_total.load(Ordering::Relaxed),
            active_requests,
            live_tok_s,
            last_ttft_ms,
        }
    }

    fn set_last_ttft_ms(&self, ttft_ms: f64) {
        if !ttft_ms.is_finite() {
            return;
        }
        *self.last_ttft_ms.lock().unwrap_or_else(|e| e.into_inner()) = Some(ttft_ms.max(0.0));
    }
}

/// RAII handle that removes an in-flight request from [`HealthTelemetry`] if
/// dropped before [`finish`](Self::finish) is called.
#[derive(Debug)]
pub struct InFlightGuard {
    telemetry: Arc<HealthTelemetry>,
    id: u64,
    finished: bool,
}

impl InFlightGuard {
    /// Register a new in-flight request guarded by RAII cleanup.
    pub fn start(telemetry: Arc<HealthTelemetry>) -> Self {
        let id = telemetry.begin_request();
        Self {
            telemetry,
            id,
            finished: false,
        }
    }

    /// Record `count` emitted output tokens on this active request.
    pub fn record_token(&self, count: u64) {
        if !self.finished {
            self.telemetry.record_token(self.id, count);
        }
    }

    /// Complete the request and record exact final token counts and TTFT.
    pub fn finish(&mut self, metrics: &RequestMetrics) {
        if self.finished {
            return;
        }
        self.finished = true;
        let ttft = (metrics.completion_tokens > 0 && metrics.first_token_latency_ms.is_finite())
            .then(|| metrics.first_token_latency_ms.max(0.0));
        self.telemetry.finish_request(
            self.id,
            metrics.prompt_tokens as u64,
            metrics.completion_tokens as u64,
            ttft,
        );
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.telemetry.abort_request(self.id);
        }
    }
}

/// Per-request optional sampling fields merged against `generation_config.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
}

/// Resolved sampling parameters after merging request overrides with a model's
/// `generation_config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedSamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
}

impl ResolvedSamplingDefaults {
    /// Exact greedy decoding parameters.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
    };
}

/// Resolve effective sampling parameters from optional per-request overrides
/// and a loaded model's `generation_config.json`.
///
/// - Omitted (`None`) `temperature`/`top_p`/`top_k`/`min_p` inherit the model's
///   `generation_config.json` values (falling back to greedy when the config
///   publishes none or sets `do_sample: false`).
/// - An explicit `temperature: Some(0.0)` always forces exact greedy decoding
///   (`temperature = 0.0, top_p = 1.0, top_k = 0, min_p = 0.0`).
pub fn resolve_sampling_defaults(
    req_params: &SamplingOverrides,
    model_gen_config: &Value,
) -> ResolvedSamplingDefaults {
    if req_params.temperature == Some(0.0) {
        return ResolvedSamplingDefaults::GREEDY;
    }

    let num = |key: &str| {
        model_gen_config
            .get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    let temperature = num("temperature");
    let top_p = num("top_p");
    let top_k = model_gen_config.get("top_k").and_then(|v| {
        if v.as_i64() == Some(-1) {
            Some(0usize)
        } else {
            v.as_u64().and_then(|n| usize::try_from(n).ok())
        }
    });
    let min_p = num("min_p");

    let published = temperature.is_some() || top_p.is_some() || top_k.is_some() || min_p.is_some();
    let do_sample = model_gen_config
        .get("do_sample")
        .and_then(Value::as_bool)
        .unwrap_or(published);

    let model_defaults = if !do_sample {
        ResolvedSamplingDefaults::GREEDY
    } else {
        ResolvedSamplingDefaults {
            temperature: temperature.unwrap_or(1.0) as f32,
            top_p: top_p.map_or(1.0, |v| v.clamp(0.0, 1.0)) as f32,
            top_k: top_k.unwrap_or(0),
            min_p: min_p.map_or(0.0, |v| v.clamp(0.0, 1.0)) as f32,
        }
    };

    ResolvedSamplingDefaults {
        temperature: req_params.temperature.unwrap_or(model_defaults.temperature),
        top_p: req_params.top_p.unwrap_or(model_defaults.top_p),
        top_k: req_params.top_k.unwrap_or(model_defaults.top_k),
        min_p: req_params.min_p.unwrap_or(model_defaults.min_p),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::Duration;

    #[test]
    fn health_telemetry_tracks_in_flight_rate_ttft_and_monotonic_totals() {
        let telemetry = HealthTelemetry::new();
        let t0 = Instant::now();
        assert_eq!(
            telemetry.snapshot_at(t0),
            HealthThroughputSnapshot {
                prompt_tokens_total: 0,
                output_tokens_total: 0,
                active_requests: 0,
                live_tok_s: 0.0,
                last_ttft_ms: None,
            }
        );

        let id = telemetry.begin_request_at(t0);
        let t1 = t0 + Duration::from_millis(50);
        telemetry.record_token_at(id, 1, t1);
        let t2 = t1 + Duration::from_millis(200);
        telemetry.record_token_at(id, 4, t2);

        let live = telemetry.snapshot_at(t2);
        assert_eq!(live.active_requests, 1);
        assert_eq!(live.output_tokens_total, 5);
        assert!((live.last_ttft_ms.unwrap() - 50.0).abs() < 1e-6);
        // 4 tokens decoded over 0.2s after first token => 20.0 tok/s
        assert!((live.live_tok_s - 20.0).abs() < 1e-3);

        telemetry.finish_request(id, 128, 6, Some(49.0));
        let done = telemetry.snapshot_at(t2 + Duration::from_millis(10));
        assert_eq!(done.active_requests, 0);
        assert_eq!(done.prompt_tokens_total, 128);
        assert_eq!(done.output_tokens_total, 6);
        assert_eq!(done.live_tok_s, 0.0);
        // Keeps the first stamped TTFT when already captured mid-stream.
        assert!((done.last_ttft_ms.unwrap() - 50.0).abs() < 1e-6);

        // Short request finishing before record_token still stamps last_ttft_ms.
        let id2 = telemetry.begin_request_at(t2);
        telemetry.finish_request(id2, 32, 2, Some(12.5));
        let done2 = telemetry.snapshot_at(t2 + Duration::from_millis(20));
        assert_eq!(done2.prompt_tokens_total, 160);
        assert_eq!(done2.output_tokens_total, 8);
        assert!((done2.last_ttft_ms.unwrap() - 12.5).abs() < 1e-6);
    }

    #[test]
    fn resolve_sampling_defaults_inherits_gen_config_and_forces_greedy_at_zero() {
        let gen_cfg = json!({
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.05
        });

        let inherited = resolve_sampling_defaults(&SamplingOverrides::default(), &gen_cfg);
        assert_eq!(
            inherited,
            ResolvedSamplingDefaults {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.05,
            }
        );

        let partial = resolve_sampling_defaults(
            &SamplingOverrides {
                temperature: Some(0.8),
                ..SamplingOverrides::default()
            },
            &gen_cfg,
        );
        assert_eq!(
            partial,
            ResolvedSamplingDefaults {
                temperature: 0.8,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.05,
            }
        );

        let greedy = resolve_sampling_defaults(
            &SamplingOverrides {
                temperature: Some(0.0),
                top_p: Some(0.9),
                top_k: Some(40),
                min_p: Some(0.1),
            },
            &gen_cfg,
        );
        assert_eq!(greedy, ResolvedSamplingDefaults::GREEDY);

        let do_sample_false = json!({
            "do_sample": false,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50
        });
        assert_eq!(
            resolve_sampling_defaults(&SamplingOverrides::default(), &do_sample_false),
            ResolvedSamplingDefaults::GREEDY
        );
    }
}
