//! Prometheus and OpenMetrics instrumentation, served at `GET /metrics`.
//!
//! The registry is an [`prometheus_client`] one, local to the server (no
//! process-wide recorder), so two servers in one process, and the tests, keep
//! separate numbers. Three kinds of series live in it:
//!
//! * HTTP, from the `track_http` middleware: requests by route, method and status, a
//!   latency histogram per route (for a streamed reply, the time to its
//!   headers), and the requests in flight. Routes are the router's patterns,
//!   never the raw path, so a client cannot mint series.
//! * Generation, from [`Telemetry::record_request`], once per finished
//!   generation: prompt, cached-prompt and completion tokens, time to first
//!   token, duration, decode speed, and the speculative decoder's drafted and
//!   accepted tokens (the acceptance rate is `accepted / drafted`).
//! * State, read off the engine at each scrape ([`Telemetry::render`]): the
//!   requests running and waiting, the batching slots, the prefix cache, and
//!   the GPU memory MLX holds.
//!
//! Names follow the Prometheus conventions: a `pmetal_` prefix, base units
//! (seconds, bytes), `_total` on counters.
//!
//! # Formats
//!
//! The registry encodes OpenMetrics. A scraper that accepts
//! `application/openmetrics-text` gets that; every other client gets the
//! classic text exposition format 0.0.4, which is the OpenMetrics text with
//! its counter families named by their `_total` series and without the
//! `# EOF` terminator ([`classic_text`]).

use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::extract::{MatchedPath, Request, State};
use axum::http::{HeaderMap, HeaderValue, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::{Histogram, exponential_buckets};
use prometheus_client::registry::Registry;
use std::sync::Arc;

use crate::engine::{InferenceEngine, RequestMetrics};
use crate::routes::AppState;

/// `Content-Type` of an OpenMetrics 1.0 text body.
pub const OPENMETRICS_CONTENT_TYPE: &str =
    "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// `Content-Type` of a classic Prometheus text body, exposition format 0.0.4.
pub const CLASSIC_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct HttpLabels {
    route: String,
    method: String,
    status: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct RouteLabels {
    route: String,
    method: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct BuildLabels {
    version: String,
    model: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct TokenLabels {
    kind: &'static str,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct CacheWhyLabels {
    reason: &'static str,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ExactnessLabels {
    class: &'static str,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct TaintLabels {
    flag: &'static str,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct EngineLabels {
    engine: &'static str,
}

/// The wire format a scraper asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// OpenMetrics 1.0 text.
    OpenMetrics,
    /// Prometheus text exposition format 0.0.4.
    Classic,
}

impl Format {
    /// The format an `Accept` header asks for: OpenMetrics when it ranks
    /// `application/openmetrics-text` at least as high as `text/plain`, the
    /// classic format otherwise, and for a client that states no preference
    /// (no header, `*/*`).
    pub fn negotiate(accept: Option<&str>) -> Self {
        let Some(accept) = accept else {
            return Self::Classic;
        };
        let (mut openmetrics, mut plain, mut any) = (None::<f32>, None::<f32>, None::<f32>);
        for range in accept.split(',') {
            let mut parts = range.split(';');
            let media = parts.next().unwrap_or_default().trim().to_ascii_lowercase();
            let q = parts
                .filter_map(|p| p.trim().strip_prefix("q="))
                .find_map(|q| q.trim().parse::<f32>().ok())
                .unwrap_or(1.0);
            let slot = match media.as_str() {
                "application/openmetrics-text" => &mut openmetrics,
                "text/plain" | "text/*" => &mut plain,
                "*/*" => &mut any,
                _ => continue,
            };
            *slot = Some(slot.map_or(q, |old| old.max(q)));
        }
        // A wildcard stands in for whatever the client named nothing for.
        let openmetrics = openmetrics.or(any).unwrap_or(0.0);
        let plain = plain.or(any).unwrap_or(0.0);
        if openmetrics > plain {
            Self::OpenMetrics
        } else {
            Self::Classic
        }
    }

    /// The `Content-Type` of a body in this format.
    pub fn content_type(self) -> &'static str {
        match self {
            Self::OpenMetrics => OPENMETRICS_CONTENT_TYPE,
            Self::Classic => CLASSIC_CONTENT_TYPE,
        }
    }
}

/// What the engine and the server's limits look like at one moment.
struct Snapshot {
    running: usize,
    queued: usize,
    capacity: usize,
    batching_slots: usize,
    batching_queued: usize,
    batching_max_slots: usize,
    prefix_entries: usize,
    prefix_bytes: usize,
    prefix_disk_entries: usize,
    prefix_disk_bytes: usize,
    prefix_disk_hits: u64,
    prefix_hits: u64,
    prefix_misses: u64,
    prefix_ram_blocks: Option<u64>,
    prefix_ssd_promoted_blocks: Option<u64>,
    prefix_burst_coalesced_requests: Option<u64>,
    prefix_burst_blit_clones: Option<u64>,
    prefix_burst_deduped_tokens: Option<u64>,
    memory_active: usize,
    memory_peak: usize,
    memory_cache: usize,
}

impl Snapshot {
    /// The gauges now; the language model's are zero while it loads, or when
    /// the server serves none.
    fn read(engine: Option<&InferenceEngine>, permits_in_use: usize, capacity: usize) -> Self {
        let (batching_slots, batching_queued) =
            engine.map_or((0, 0), InferenceEngine::continuous_batching_depth);
        let batching_max_slots = engine.map_or(0, InferenceEngine::continuous_batching_capacity);
        let (prefix_entries, prefix_bytes, prefix_hits, prefix_misses, _) =
            engine.map_or((0, 0, 0, 0, 0.0), InferenceEngine::prefix_cache_stats);
        let (prefix_disk_entries, prefix_disk_bytes) =
            engine.map_or((0, 0), InferenceEngine::prefix_cache_disk_stats);
        let prefix_disk_hits = engine.map_or(0, InferenceEngine::prefix_cache_disk_hits);
        let (prefix_ram_blocks, prefix_ssd_promoted_blocks) = match engine {
            Some(eng) => {
                let (ram, ssd) = eng.paged_prefix_block_counters();
                (Some(ram), Some(ssd))
            }
            None => (None, None),
        };
        let (
            prefix_burst_coalesced_requests,
            prefix_burst_blit_clones,
            prefix_burst_deduped_tokens,
        ) = match engine {
            Some(eng) => {
                let stats = eng.prefix_burst_stats();
                (
                    Some(stats.coalesced_requests),
                    Some(stats.blit_clones),
                    Some(stats.deduped_prefill_tokens),
                )
            }
            None => (None, None, None),
        };
        Self {
            running: permits_in_use,
            queued: engine.map_or(0, InferenceEngine::queue_depth),
            capacity,
            batching_slots,
            batching_queued,
            batching_max_slots,
            prefix_entries,
            prefix_bytes,
            prefix_disk_entries,
            prefix_disk_bytes,
            prefix_disk_hits,
            prefix_hits,
            prefix_misses,
            prefix_ram_blocks,
            prefix_ssd_promoted_blocks,
            prefix_burst_coalesced_requests,
            prefix_burst_blit_clones,
            prefix_burst_deduped_tokens,
            memory_active: pmetal_runtime::inline_array::get_active_memory(),
            memory_peak: pmetal_runtime::inline_array::get_peak_memory(),
            memory_cache: pmetal_runtime::inline_array::get_cache_memory(),
        }
    }
}

/// The server's metrics: the registry and the handles that feed it.
pub struct Telemetry {
    registry: Mutex<Registry>,
    http_requests: Family<HttpLabels, Counter>,
    http_duration: Family<RouteLabels, Histogram>,
    http_in_flight: Gauge,
    generations: Counter,
    tokens: Family<TokenLabels, Counter>,
    time_to_first_token: Histogram,
    generation_duration: Histogram,
    tokens_per_second: Histogram,
    spec_drafted: Counter,
    spec_accepted: Counter,
    exactness_certificates: Family<ExactnessLabels, Counter>,
    provenance_taint: Family<TaintLabels, Counter>,
    serving_engine_requests: Family<EngineLabels, Counter>,
    spec_partial_emits: Counter,
    preemption_decode_replays: Counter,
    spec_overshoot_trimmed: Counter,
    prefix_burst_coalesced_requests: Counter,
    prefix_burst_blit_clones: Counter,
    prefix_burst_deduped_tokens: Counter,
    running: Gauge,
    queued: Gauge,
    capacity: Gauge,
    batching_slots: Gauge,
    batching_queued: Gauge,
    batching_max_slots: Gauge,
    prefix_entries: Gauge,
    prefix_bytes: Gauge,
    prefix_disk_entries: Gauge,
    prefix_disk_bytes: Gauge,
    prefix_disk_hits: Counter,
    prefix_hits: Counter,
    prefix_misses: Counter,
    prefix_ram_blocks: Counter,
    prefix_ssd_promoted_blocks: Counter,
    prefix_cache_why: Family<CacheWhyLabels, Counter>,
    prefix_cache_flushes: Counter,
    memory_active: Gauge,
    memory_peak: Gauge,
    memory_cache: Gauge,
}

impl Telemetry {
    /// A registry for a server of `model`.
    pub fn new(model: &str) -> Self {
        let mut registry = Registry::default();
        let http_requests = Family::<HttpLabels, Counter>::default();
        let http_duration = Family::<RouteLabels, Histogram>::new_with_constructor(|| {
            // 5 ms to about 5 minutes: a health check to a long generation.
            Histogram::new(exponential_buckets(0.005, 2.5, 14))
        });
        let http_in_flight = Gauge::default();
        let generations = Counter::default();
        let tokens = Family::<TokenLabels, Counter>::default();
        let time_to_first_token = Histogram::new(exponential_buckets(0.01, 2.0, 14));
        let generation_duration = Histogram::new(exponential_buckets(0.05, 2.0, 14));
        let tokens_per_second = Histogram::new(exponential_buckets(1.0, 2.0, 12));
        let spec_drafted = Counter::default();
        let spec_accepted = Counter::default();
        let exactness_certificates = Family::<ExactnessLabels, Counter>::default();
        let provenance_taint = Family::<TaintLabels, Counter>::default();
        let serving_engine_requests = Family::<EngineLabels, Counter>::default();
        let spec_partial_emits = Counter::default();
        let preemption_decode_replays = Counter::default();
        let spec_overshoot_trimmed = Counter::default();
        let prefix_burst_coalesced_requests = Counter::default();
        let prefix_burst_blit_clones = Counter::default();
        let prefix_burst_deduped_tokens = Counter::default();
        let gauge = Gauge::default;
        let (running, queued, capacity) = (gauge(), gauge(), gauge());
        let (batching_slots, batching_queued, batching_max_slots) = (gauge(), gauge(), gauge());
        let (prefix_entries, prefix_bytes, prefix_disk_entries, prefix_disk_bytes) =
            (gauge(), gauge(), gauge(), gauge());
        let (prefix_hits, prefix_misses) = (Counter::default(), Counter::default());
        let prefix_disk_hits = Counter::default();
        let (prefix_ram_blocks, prefix_ssd_promoted_blocks) =
            (Counter::default(), Counter::default());
        let prefix_cache_why = Family::<CacheWhyLabels, Counter>::default();
        let prefix_cache_flushes = Counter::default();
        let (memory_active, memory_peak, memory_cache) = (gauge(), gauge(), gauge());

        registry.register(
            "pmetal_http_requests",
            "HTTP requests answered, by route pattern, method and status",
            http_requests.clone(),
        );
        registry.register(
            "pmetal_http_request_duration_seconds",
            "Seconds from a request's arrival to its response headers, by route pattern",
            http_duration.clone(),
        );
        registry.register(
            "pmetal_http_requests_in_flight",
            "HTTP requests being handled, scrapes included",
            http_in_flight.clone(),
        );
        registry.register(
            "pmetal_generation_requests",
            "Generations finished",
            generations.clone(),
        );
        registry.register(
            "pmetal_tokens",
            "Tokens processed: prompt tokens, prompt tokens the prefix cache supplied, and completion tokens",
            tokens.clone(),
        );
        registry.register(
            "pmetal_time_to_first_token_seconds",
            "Seconds from a generation's start to its first token",
            time_to_first_token.clone(),
        );
        registry.register(
            "pmetal_generation_duration_seconds",
            "Seconds a generation took, start to last token",
            generation_duration.clone(),
        );
        registry.register(
            "pmetal_generation_tokens_per_second",
            "Completion tokens over each generation's whole time, the prompt included",
            tokens_per_second.clone(),
        );
        registry.register(
            "pmetal_speculative_drafted_tokens",
            "Tokens a draft model or MTP head proposed to the target model",
            spec_drafted.clone(),
        );
        registry.register(
            "pmetal_speculative_accepted_tokens",
            "Drafted tokens the target model accepted; divide by drafted for the acceptance rate",
            spec_accepted.clone(),
        );
        registry.register(
            "pmetal_exactness_certificates",
            "Completed requests partitioned by granted exactness certificate class",
            exactness_certificates.clone(),
        );
        registry.register(
            "pmetal_provenance_taint",
            "Active sticky provenance taint flags recorded on completed serving requests",
            provenance_taint.clone(),
        );
        registry.register(
            "pmetal_serving_engine_requests",
            "Completed serving requests partitioned by active execution engine backend",
            serving_engine_requests.clone(),
        );
        registry.register(
            "pmetal_speculative_partial_emits",
            "Verified speculative tokens streamed immediately mid-tick prior to round completion",
            spec_partial_emits.clone(),
        );
        registry.register(
            "pmetal_preemption_decode_replays",
            "Previously generated tokens replayed schedule-exact upon continuous-batching resume",
            preemption_decode_replays.clone(),
        );
        registry.register(
            "pmetal_speculative_overshoot_trimmed",
            "Speculative overshoot tokens clamped and rolled back at stop or max-token boundaries",
            spec_overshoot_trimmed.clone(),
        );
        registry.register(
            "pmetal_prefix_burst_coalesced_requests",
            "Concurrent cold-prefill requests coalesced behind a shared-prefix leader",
            prefix_burst_coalesced_requests.clone(),
        );
        registry.register(
            "pmetal_prefix_burst_blit_clones",
            "GPU KV/GDN state blit-clones executed across shared-prefix burst followers",
            prefix_burst_blit_clones.clone(),
        );
        registry.register(
            "pmetal_prefix_burst_deduped_tokens",
            "Prompt tokens deduplicated via concurrent shared-prefix prefill coalescing and blit-clone",
            prefix_burst_deduped_tokens.clone(),
        );
        registry.register(
            "pmetal_requests_running",
            "Generation requests holding a slot",
            running.clone(),
        );
        registry.register(
            "pmetal_requests_queued",
            "Generation requests waiting for the model",
            queued.clone(),
        );
        registry.register(
            "pmetal_request_capacity",
            "Generation requests the server runs at once before it answers 429",
            capacity.clone(),
        );
        registry.register(
            "pmetal_continuous_batching_active_slots",
            "Sequences decoding together under continuous batching",
            batching_slots.clone(),
        );
        registry.register(
            "pmetal_continuous_batching_queued_requests",
            "Requests waiting for a continuous-batching slot",
            batching_queued.clone(),
        );
        registry.register(
            "pmetal_continuous_batching_max_slots",
            "Configured maximum concurrent slots for continuous batching",
            batching_max_slots.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_entries",
            "Prompt prefixes held in the prefix cache",
            prefix_entries.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_bytes",
            "Bytes the prefix cache holds",
            prefix_bytes.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_disk_entries",
            "Prompt prefixes held in the SSD prefix cache tier",
            prefix_disk_entries.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_disk_bytes",
            "Bytes the SSD prefix cache tier holds",
            prefix_disk_bytes.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_disk_hits",
            "Prompts restored from the SSD (.pmkv) prefix cache tier",
            prefix_disk_hits.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_hits",
            "Prompts that found a cached prefix",
            prefix_hits.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_misses",
            "Prompts that found no cached prefix",
            prefix_misses.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_ram_blocks",
            "Block-paged prefix cache blocks served directly from hot RAM",
            prefix_ram_blocks.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_ssd_promoted_blocks",
            "Block-paged prefix cache blocks promoted from the SSD cold tier into RAM",
            prefix_ssd_promoted_blocks.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_why",
            "Prefix-cache lookup outcomes broken down by diagnostic reason",
            prefix_cache_why.clone(),
        );
        registry.register(
            "pmetal_prefix_cache_flushes",
            "Explicit admin prefix-cache flush operations completed",
            prefix_cache_flushes.clone(),
        );
        registry.register(
            "pmetal_memory_active_bytes",
            "GPU memory in live arrays",
            memory_active.clone(),
        );
        registry.register(
            "pmetal_memory_peak_bytes",
            "Most GPU memory in live arrays since the server started",
            memory_peak.clone(),
        );
        registry.register(
            "pmetal_memory_cache_bytes",
            "GPU memory the allocator holds for reuse",
            memory_cache.clone(),
        );
        let build = Family::<BuildLabels, Gauge>::default();
        build
            .get_or_create(&BuildLabels {
                version: env!("CARGO_PKG_VERSION").to_string(),
                model: model.to_string(),
            })
            .set(1);
        registry.register(
            "pmetal_build_info",
            "The server's version and the model it serves; always 1",
            build,
        );
        let started = Gauge::<i64, std::sync::atomic::AtomicI64>::default();
        started.set(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX)),
        );
        registry.register(
            "pmetal_start_time_seconds",
            "Unix time the server started",
            started,
        );

        Self {
            registry: Mutex::new(registry),
            http_requests,
            http_duration,
            http_in_flight,
            generations,
            tokens,
            time_to_first_token,
            generation_duration,
            tokens_per_second,
            spec_drafted,
            spec_accepted,
            exactness_certificates,
            provenance_taint,
            serving_engine_requests,
            spec_partial_emits,
            preemption_decode_replays,
            spec_overshoot_trimmed,
            prefix_burst_coalesced_requests,
            prefix_burst_blit_clones,
            prefix_burst_deduped_tokens,
            running,
            queued,
            capacity,
            batching_slots,
            batching_queued,
            batching_max_slots,
            prefix_entries,
            prefix_bytes,
            prefix_disk_entries,
            prefix_disk_bytes,
            prefix_disk_hits,
            prefix_hits,
            prefix_misses,
            prefix_ram_blocks,
            prefix_ssd_promoted_blocks,
            prefix_cache_why,
            prefix_cache_flushes,
            memory_active,
            memory_peak,
            memory_cache,
        }
    }

    /// Count one finished generation.
    pub fn record_request(&self, metrics: &RequestMetrics) {
        self.generations.inc();
        let tokens = |kind, n: usize| {
            self.tokens
                .get_or_create(&TokenLabels { kind })
                .inc_by(n as u64);
        };
        tokens("prompt", metrics.prompt_tokens);
        tokens("cached", metrics.cached_prompt_tokens);
        tokens("completion", metrics.completion_tokens);
        self.time_to_first_token
            .observe(metrics.first_token_latency_ms / 1000.0);
        self.generation_duration
            .observe(metrics.total_latency_ms / 1000.0);
        if metrics.completion_tokens > 0 && metrics.tokens_per_second.is_finite() {
            self.tokens_per_second.observe(metrics.tokens_per_second);
        }
        if let Some(spec) = &metrics.speculative {
            self.spec_drafted.inc_by(spec.drafted_tokens as u64);
            self.spec_accepted.inc_by(spec.accepted_tokens as u64);
        }
        self.exactness_certificates
            .get_or_create(&ExactnessLabels {
                class: metrics.exactness.granted_class.as_str(),
            })
            .inc();
        for flag in metrics.exactness.taint.names() {
            self.provenance_taint
                .get_or_create(&TaintLabels { flag })
                .inc();
        }
        self.serving_engine_requests
            .get_or_create(&EngineLabels {
                engine: metrics.exactness.engine.as_str(),
            })
            .inc();
        if metrics.exactness.partial_emits > 0 {
            self.spec_partial_emits
                .inc_by(metrics.exactness.partial_emits as u64);
        }
        if metrics.exactness.decode_replayed_tokens > 0 {
            self.preemption_decode_replays
                .inc_by(metrics.exactness.decode_replayed_tokens as u64);
        }
        if metrics.exactness.speculative_overshoot_tokens > 0 {
            self.spec_overshoot_trimmed
                .inc_by(metrics.exactness.speculative_overshoot_tokens as u64);
        }
    }

    /// Count one prefix-cache lookup diagnostic outcome (`hit`, `salt_mismatch`,
    /// `adapter_mismatch`, `evicted`, `length_too_short`, `disabled`, `no_prefix`).
    pub fn record_cache_why(&self, why: pmetal_cache::prefix_cache::CacheWhy) {
        self.prefix_cache_why
            .get_or_create(&CacheWhyLabels {
                reason: why.as_str(),
            })
            .inc();
    }

    /// Count one explicit prefix-cache flush via `POST /v1/prompt_cache/flush`.
    pub fn record_cache_flush(&self) {
        self.prefix_cache_flushes.inc();
    }

    /// Count block-paged prefix-cache hits served from RAM and promoted from SSD.
    pub fn record_paged_prefix_blocks(&self, ram_blocks: u64, ssd_promoted_blocks: u64) {
        if ram_blocks > 0 {
            self.prefix_ram_blocks.inc_by(ram_blocks);
        }
        if ssd_promoted_blocks > 0 {
            self.prefix_ssd_promoted_blocks.inc_by(ssd_promoted_blocks);
        }
    }

    /// Count an HTTP request that has been answered.
    fn record_http(&self, route: &str, method: &str, status: u16, seconds: f64) {
        self.http_requests
            .get_or_create(&HttpLabels {
                route: route.to_string(),
                method: method.to_string(),
                status: status.to_string(),
            })
            .inc();
        self.http_duration
            .get_or_create(&RouteLabels {
                route: route.to_string(),
                method: method.to_string(),
            })
            .observe(seconds);
    }

    /// The exposition: the engine's present state, then every series, in the
    /// format asked for. Returns its `Content-Type` and body.
    pub fn render(
        &self,
        engine: Option<&InferenceEngine>,
        permits_in_use: usize,
        capacity: usize,
        format: Format,
    ) -> (&'static str, String) {
        let snapshot = Snapshot::read(engine, permits_in_use, capacity);
        // Scrapes take turns, so a body never mixes two snapshots.
        let registry = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        self.apply(&snapshot);
        let mut body = String::new();
        encode(&mut body, &registry).expect("writing to a String cannot fail");
        let body = match format {
            Format::OpenMetrics => body,
            Format::Classic => classic_text(&body),
        };
        (format.content_type(), body)
    }

    fn apply(&self, s: &Snapshot) {
        let gauge = |g: &Gauge, v: usize| {
            g.set(i64::try_from(v).unwrap_or(i64::MAX));
        };
        gauge(&self.running, s.running);
        gauge(&self.queued, s.queued);
        gauge(&self.capacity, s.capacity);
        gauge(&self.batching_slots, s.batching_slots);
        gauge(&self.batching_queued, s.batching_queued);
        gauge(&self.batching_max_slots, s.batching_max_slots);
        gauge(&self.prefix_entries, s.prefix_entries);
        gauge(&self.prefix_bytes, s.prefix_bytes);
        gauge(&self.prefix_disk_entries, s.prefix_disk_entries);
        gauge(&self.prefix_disk_bytes, s.prefix_disk_bytes);
        gauge(&self.memory_active, s.memory_active);
        gauge(&self.memory_peak, s.memory_peak);
        gauge(&self.memory_cache, s.memory_cache);
        // The cache keeps its own totals; a counter takes them as they are.
        self.prefix_hits
            .inner()
            .store(s.prefix_hits, Ordering::Relaxed);
        self.prefix_misses
            .inner()
            .store(s.prefix_misses, Ordering::Relaxed);
        self.prefix_disk_hits
            .inner()
            .store(s.prefix_disk_hits, Ordering::Relaxed);
        if let Some(ram) = s.prefix_ram_blocks {
            self.prefix_ram_blocks.inner().store(ram, Ordering::Relaxed);
        }
        if let Some(ssd) = s.prefix_ssd_promoted_blocks {
            self.prefix_ssd_promoted_blocks
                .inner()
                .store(ssd, Ordering::Relaxed);
        }
        if let Some(coalesced) = s.prefix_burst_coalesced_requests {
            self.prefix_burst_coalesced_requests
                .inner()
                .store(coalesced, Ordering::Relaxed);
        }
        if let Some(clones) = s.prefix_burst_blit_clones {
            self.prefix_burst_blit_clones
                .inner()
                .store(clones, Ordering::Relaxed);
        }
        if let Some(deduped) = s.prefix_burst_deduped_tokens {
            self.prefix_burst_deduped_tokens
                .inner()
                .store(deduped, Ordering::Relaxed);
        }
    }
}

/// An OpenMetrics text body as the classic text exposition format 0.0.4.
///
/// The two differ in three ways that matter to a parser of the older format:
/// OpenMetrics names a counter family without `_total` (`# TYPE x counter`
/// over `x_total` samples) where the classic format names the family by the
/// series; OpenMetrics ends with `# EOF`; and it has `# UNIT` lines and the
/// `info` and `stateset` types, which the classic format lacks. Samples and
/// histograms are the same in both.
pub fn classic_text(openmetrics: &str) -> String {
    let counters: Vec<&str> = openmetrics
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("# TYPE ")?;
            let (name, kind) = rest.split_once(' ')?;
            (kind == "counter").then_some(name)
        })
        .collect();
    let mut out = String::with_capacity(openmetrics.len());
    for line in openmetrics.lines() {
        if line == "# EOF" || line.starts_with("# UNIT ") {
            continue;
        }
        let mut renamed = None;
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            if let Some((name, kind)) = rest.split_once(' ') {
                let kind = match kind {
                    "info" | "stateset" => "gauge",
                    other => other,
                };
                if counters.contains(&name) {
                    renamed = Some(format!("# TYPE {name}_total counter"));
                } else {
                    renamed = Some(format!("# TYPE {name} {kind}"));
                }
            }
        } else if let Some(rest) = line.strip_prefix("# HELP ") {
            if let Some((name, help)) = rest.split_once(' ')
                && counters.contains(&name)
            {
                renamed = Some(format!("# HELP {name}_total {help}"));
            }
        }
        match renamed {
            Some(line) => out.push_str(&line),
            None => out.push_str(line),
        }
        out.push('\n');
    }
    out
}

/// The route label for a request: the router's pattern, so a client cannot
/// make a series by inventing paths. A request no route matched is
/// `unmatched`.
fn route_label(request: &Request) -> String {
    request
        .extensions()
        .get::<MatchedPath>()
        .map_or_else(|| "unmatched".to_string(), |p| p.as_str().to_string())
}

/// RAII guard for `http_in_flight` so cancelled futures never leak the gauge.
struct InFlightGuard<'a>(&'a prometheus_client::metrics::gauge::Gauge);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.dec();
    }
}

/// Middleware counting every request: by route, method and status, with its
/// latency, and while it is in flight.
pub(crate) async fn track_http(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let route = route_label(&request);
    let method = request.method().as_str().to_string();
    let started = Instant::now();
    state.telemetry.http_in_flight.inc();
    let _guard = InFlightGuard(&state.telemetry.http_in_flight);
    let response = next.run(request).await;
    state.telemetry.record_http(
        &route,
        &method,
        response.status().as_u16(),
        started.elapsed().as_secs_f64(),
    );
    response
}

/// `GET /metrics` — the Prometheus scrape endpoint.
///
/// Like every route but `/health`, it needs an API key when the server has
/// one: a scraper sends it as `Authorization: Bearer <key>`.
pub async fn metrics(State(state): State<Arc<AppState>>, headers: HeaderMap) -> impl IntoResponse {
    let accept = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok());
    let format = Format::negotiate(accept);
    let in_use = state
        .configured_permits
        .saturating_sub(state.request_permits.available_permits());
    let (content_type, body) = state.telemetry.render(
        state.llm().ok().map(|engine| &**engine),
        in_use,
        state.configured_permits,
        format,
    );
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static(content_type))],
        body,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negotiation_follows_the_accept_header() {
        use Format::{Classic, OpenMetrics};
        let cases = [
            (None, Classic),
            (Some("*/*"), Classic),
            (Some("text/plain"), Classic),
            (Some("text/plain; version=0.0.4"), Classic),
            (Some("application/openmetrics-text"), OpenMetrics),
            (
                Some("application/openmetrics-text; version=1.0.0; charset=utf-8"),
                OpenMetrics,
            ),
            // What a Prometheus server sends.
            (
                Some(
                    "application/openmetrics-text;version=1.0.0,application/openmetrics-text;version=0.0.1;q=0.75,text/plain;version=0.0.4;q=0.5,*/*;q=0.1",
                ),
                OpenMetrics,
            ),
            // The classic format ranked higher.
            (
                Some("application/openmetrics-text;q=0.5, text/plain;q=0.9"),
                Classic,
            ),
            (Some("application/openmetrics-text;q=0"), Classic),
            // Something else entirely.
            (Some("application/json"), Classic),
            (Some("text/html, application/xhtml+xml"), Classic),
        ];
        for (accept, want) in cases {
            assert_eq!(Format::negotiate(accept), want, "Accept: {accept:?}");
        }
    }

    const OPENMETRICS: &str = "\
# HELP requests Requests answered.
# TYPE requests counter
requests_total{route=\"/v1/models\"} 3
# HELP latency_seconds How long.
# TYPE latency_seconds histogram
latency_seconds_sum 1.5
latency_seconds_count 3
latency_seconds_bucket{le=\"+Inf\"} 3
# HELP up Whether it is up.
# TYPE up gauge
up 1
# HELP build_info Build.
# TYPE build_info info
build_info{version=\"1\"} 1
# HELP size_bytes Size.
# TYPE size_bytes gauge
# UNIT size_bytes bytes
size_bytes 7
# EOF
";

    #[test]
    fn classic_text_names_counters_by_their_series() {
        let classic = classic_text(OPENMETRICS);
        assert!(classic.contains("# HELP requests_total Requests answered.\n"));
        assert!(classic.contains("# TYPE requests_total counter\n"));
        assert!(classic.contains("requests_total{route=\"/v1/models\"} 3\n"));
        assert!(!classic.contains("# TYPE requests counter"));
        // Everything else passes through, the info metric as a gauge.
        assert!(classic.contains("# TYPE latency_seconds histogram\n"));
        assert!(classic.contains("latency_seconds_bucket{le=\"+Inf\"} 3\n"));
        assert!(classic.contains("# TYPE up gauge\nup 1\n"));
        assert!(classic.contains("# TYPE build_info gauge\n"));
        // And the OpenMetrics-only lines are gone.
        assert!(!classic.contains("# EOF"));
        assert!(!classic.contains("# UNIT"));
        assert!(classic.ends_with('\n'));
    }

    /// What the registry really emits, through the converter: every line of
    /// the classic body is a comment or `name{labels} value`.
    #[test]
    fn the_registry_encodes_to_both_formats() {
        let telemetry = Telemetry::new("m");
        telemetry.record_http("/v1/models", "GET", 200, 0.02);
        let mut raw = String::new();
        encode(&mut raw, &telemetry.registry.lock().unwrap()).unwrap();
        assert!(raw.ends_with("# EOF\n"), "{raw}");
        let classic = classic_text(&raw);
        assert!(classic.contains(
            "pmetal_http_requests_total{route=\"/v1/models\",method=\"GET\",status=\"200\"} 1\n"
        ));
        assert!(classic.contains("# TYPE pmetal_http_requests_total counter\n"));
        for line in classic.lines().filter(|l| !l.starts_with('#')) {
            let (series, value) = line.rsplit_once(' ').expect("a sample line");
            assert!(!series.is_empty());
            value.parse::<f64>().unwrap_or_else(|_| panic!("{line}"));
        }
    }

    #[test]
    fn cache_why_and_flush_counters_encode_cleanly() {
        use pmetal_cache::prefix_cache::CacheWhy;

        let telemetry = Telemetry::new("m");
        telemetry.record_cache_why(CacheWhy::Hit);
        telemetry.record_cache_why(CacheWhy::SaltMismatch);
        telemetry.record_cache_why(CacheWhy::SaltMismatch);
        telemetry.record_cache_why(CacheWhy::Evicted);
        telemetry.record_cache_flush();

        let (_ct, classic) = telemetry.render(None, 0, 1, Format::Classic);
        assert!(
            classic.contains("pmetal_prefix_cache_why_total{reason=\"hit\"} 1\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_prefix_cache_why_total{reason=\"salt_mismatch\"} 2\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_prefix_cache_why_total{reason=\"evicted\"} 1\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_prefix_cache_flushes_total 1\n"),
            "{classic}"
        );

        telemetry.record_paged_prefix_blocks(5, 3);
        let (_ct, classic_blocks) = telemetry.render(None, 0, 1, Format::Classic);
        assert!(
            classic_blocks.contains("pmetal_prefix_cache_ram_blocks_total 5\n"),
            "{classic_blocks}"
        );
        assert!(
            classic_blocks.contains("pmetal_prefix_cache_ssd_promoted_blocks_total 3\n"),
            "{classic_blocks}"
        );
        let (_ct, om_blocks) = telemetry.render(None, 0, 1, Format::OpenMetrics);
        assert!(
            om_blocks.contains("pmetal_prefix_cache_ram_blocks_total 5\n"),
            "{om_blocks}"
        );
        assert!(
            om_blocks.contains("pmetal_prefix_cache_ssd_promoted_blocks_total 3\n"),
            "{om_blocks}"
        );
        assert!(
            classic_blocks.contains("pmetal_prefix_cache_disk_hits_total 0\n"),
            "{classic_blocks}"
        );
        assert!(
            om_blocks.contains("pmetal_prefix_cache_disk_hits_total 0\n"),
            "{om_blocks}"
        );
    }

    #[test]
    fn exactness_taint_engine_and_contract_counters_encode_cleanly() {
        use crate::contracts::{
            ExactnessCertificate, ProvenanceTaint, SamplingModeClass, ServingEngineKind,
        };

        let telemetry = Telemetry::new("m");
        let mut cert = ExactnessCertificate::certify(
            ServingEngineKind::DirectMetal,
            SamplingModeClass::Greedy,
            ProvenanceTaint::SPECULATIVE_OVERSHOOT | ProvenanceTaint::QUANTIZED_DEMOTION,
            Some("dflash".to_string()),
        );
        cert.partial_emits = 5;
        cert.decode_replayed_tokens = 3;
        cert.speculative_overshoot_tokens = 2;

        let metrics = RequestMetrics {
            prompt_tokens: 16,
            cached_prompt_tokens: 8,
            completion_tokens: 10,
            first_token_latency_ms: 4.0,
            total_latency_ms: 20.0,
            tokens_per_second: 500.0,
            speculative: None,
            exactness: cert,
        };
        telemetry.record_request(&metrics);

        let (_ct, classic) = telemetry.render(None, 0, 1, Format::Classic);
        assert!(
            classic
                .contains("pmetal_exactness_certificates_total{class=\"distribution_exact\"} 1\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_provenance_taint_total{flag=\"quantized_demotion\"} 1\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_provenance_taint_total{flag=\"speculative_overshoot\"} 1\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_serving_engine_requests_total{engine=\"direct-metal\"} 1\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_speculative_partial_emits_total 5\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_preemption_decode_replays_total 3\n"),
            "{classic}"
        );
        assert!(
            classic.contains("pmetal_speculative_overshoot_trimmed_total 2\n"),
            "{classic}"
        );
    }
}
