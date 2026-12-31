//! Embedded zero-dependency `/admin` control plane.
//!
//! Serves a self-contained dark-mode HTML dashboard at `GET /admin` and a
//! secret-free JSON snapshot at `GET /admin/api/overview`.
//!
//! `GET /admin` serves the static HTML control-plane shell publicly so
//! browsers can render the `<input id="adminKey">` prompt before polling
//! `/admin/api/*`. All `/admin/api/*` routes require
//! [`crate::auth_scope::ApiKeyScope::ADMIN`] when scoped auth is enabled and
//! enforce `SecurityPolicy::check_admin` when unauthenticated. [`AdminOverview`]
//! deliberately omits API keys, key hashes, HMAC salts, cluster secrets, Noise
//! PSKs, bearer tokens, and raw adapter filesystem paths.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::adapters::AdapterInfo;
use crate::error::ServeError;
use crate::router::WorkerStatus;
use crate::routes::AppState;

/// Embedded single-file admin control plane HTML/CSS/JS (zero external assets).
pub const ADMIN_HTML: &str = include_str!("../assets/admin.html");

/// Strict Content-Security-Policy applied to `GET /admin`.
pub const ADMIN_CSP: &str = "default-src 'self'; script-src 'unsafe-inline'; \
style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'";

/// Placeholder origin embedded in [`AdminClientSnippet`] strings so browsers
/// substitute `window.location.origin` safely via `textContent`.
pub const ORIGIN_PLACEHOLDER: &str = "<PMETAL_ORIGIN>";

/// Placeholder API key emitted in [`AdminClientSnippet`] when auth is enabled.
pub const API_KEY_PLACEHOLDER: &str = "<YOUR_API_KEY>";

/// Return `true` if `path` belongs to the embedded `/admin` control plane.
pub fn is_admin_ui_path(path: &str) -> bool {
    path == "/admin" || path == "/admin/" || path.starts_with("/admin/")
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminHardware {
    pub chip_name: String,
    pub architecture: String,
    pub total_memory_bytes: u64,
    pub max_buffer_length_bytes: u64,
    pub resource_limit: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminMemory {
    pub phys_footprint_bytes: u64,
    pub peak_footprint_bytes: u64,
    pub working_set_bytes: u64,
    pub active_bytes: u64,
    pub peak_bytes: u64,
    pub cache_bytes: u64,
    pub system_total_bytes: u64,
}

/// Safe summary of a resident model slot or [`crate::router::ModelRouter`] worker.
#[derive(Debug, Clone, Serialize)]
pub struct AdminWorkerSummary {
    pub model_id: String,
    pub role: String,
    pub status: String,
    pub active_leases: usize,
    pub idle_ms: u64,
    pub pid: Option<u32>,
    pub addr: Option<String>,
    pub estimated_bytes: Option<u64>,
}

impl From<&WorkerStatus> for AdminWorkerSummary {
    fn from(status: &WorkerStatus) -> Self {
        Self {
            model_id: status.endpoint.model_id.clone(),
            role: "router-worker".to_owned(),
            status: "ready".to_owned(),
            active_leases: status.active_leases,
            idle_ms: status.idle_ms,
            pid: Some(status.endpoint.pid),
            addr: Some(status.endpoint.addr.to_string()),
            estimated_bytes: Some(status.endpoint.estimated_bytes),
        }
    }
}

/// Safe LoRA adapter summary (raw filesystem path intentionally omitted).
#[derive(Debug, Clone, Serialize)]
pub struct AdminAdapterSummary {
    pub name: String,
    pub base_model: String,
    pub rank: Option<usize>,
    pub matched_tensors: usize,
    pub created: i64,
    pub requests_served: u64,
}

impl From<AdapterInfo> for AdminAdapterSummary {
    fn from(info: AdapterInfo) -> Self {
        Self {
            name: info.name,
            base_model: info.base_model,
            rank: info.rank,
            matched_tensors: info.matched_tensors,
            created: info.created,
            requests_served: info.requests_served,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminPrefixCache {
    pub entries: usize,
    pub bytes: usize,
    pub disk_entries: usize,
    pub disk_bytes: usize,
    pub disk_hits: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub ram_blocks: u64,
    pub ssd_promoted_blocks: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminMoeStats {
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_hit_rate: f64,
    pub resident_count: u64,
    pub resident_bytes: u64,
    pub capacity_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminTelemetry {
    pub total_requests: u64,
    pub in_flight_requests: u64,
    pub avg_first_token_latency_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub avg_total_latency_ms: f64,
    pub rolling_tokens_per_second: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub speculative_drafted_tokens: u64,
    pub speculative_accepted_tokens: u64,
    pub speculative_replayed_tokens: u64,
    pub speculative_acceptance_rate: f64,
    pub continuous_batching_enabled: bool,
    pub active_slots: usize,
    pub queued_requests: usize,
    pub max_slots: usize,
    pub permits_in_use: usize,
    pub configured_permits: usize,
    pub engine_queue_depth: usize,
    pub adaptive_speculation: bool,
    pub moe: AdminMoeStats,
    pub prefix_cache: AdminPrefixCache,
    pub recent_requests: Vec<crate::routes::RequestStreamEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminPeerSummary {
    pub peer: String,
    pub base_url: String,
    pub models: Vec<String>,
    pub pinned: bool,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminClusterSummary {
    pub local_peer: String,
    pub peer_count: usize,
    pub peers: Vec<AdminPeerSummary>,
    pub distributed_enabled: bool,
    pub disaggregated_role: Option<String>,
    pub wire_version: Option<u16>,
    pub leader_id: Option<String>,
    pub rdma_ready: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminClientSnippet {
    pub id: String,
    pub label: String,
    pub hint: String,
    pub snippet: String,
}

/// Secret-free JSON payload returned by `GET /admin/api/overview`.
#[derive(Debug, Clone, Serialize)]
pub struct AdminOverview {
    pub version: String,
    pub hardware: AdminHardware,
    pub memory: AdminMemory,
    pub auth_enabled: bool,
    pub active_model: Option<String>,
    pub active_adapter: Option<String>,
    pub workers: Vec<AdminWorkerSummary>,
    pub adapters: Vec<AdminAdapterSummary>,
    pub telemetry: AdminTelemetry,
    pub cluster: AdminClusterSummary,
    pub origin_placeholder: String,
    pub client_snippets: Vec<AdminClientSnippet>,
}

/// Build tabbed client setup snippets using safe origin/key placeholders.
pub fn build_client_snippets(
    origin: &str,
    model_id: Option<&str>,
    auth_enabled: bool,
) -> Vec<AdminClientSnippet> {
    let model = model_id.unwrap_or("your-model-id");
    let key = if auth_enabled {
        API_KEY_PLACEHOLDER
    } else {
        "local"
    };
    let auth_line = if auth_enabled {
        format!("export OPENAI_API_KEY=\"{API_KEY_PLACEHOLDER}\"\n")
    } else {
        String::new()
    };
    vec![
        AdminClientSnippet {
            id: "claude-code".to_owned(),
            label: "Claude Code".to_owned(),
            hint: "Anthropic Messages API environment variables for Claude Code.".to_owned(),
            snippet: format!(
                "export ANTHROPIC_BASE_URL=\"{origin}\"\nexport ANTHROPIC_AUTH_TOKEN=\"{key}\"\nexport ANTHROPIC_MODEL=\"{model}\"\nclaude"
            ),
        },
        AdminClientSnippet {
            id: "cursor".to_owned(),
            label: "Cursor".to_owned(),
            hint: "Cursor Settings -> Models -> Override OpenAI Base URL.".to_owned(),
            snippet: format!("OpenAI Base URL: {origin}/v1\nAPI Key: {key}\nModel Name: {model}"),
        },
        AdminClientSnippet {
            id: "codex".to_owned(),
            label: "Codex CLI".to_owned(),
            hint: "OpenAI-compatible provider environment for Codex CLI.".to_owned(),
            snippet: format!(
                "export OPENAI_BASE_URL=\"{origin}/v1\"\n{auth_line}codex --model \"{model}\""
            ),
        },
        AdminClientSnippet {
            id: "aider".to_owned(),
            label: "Aider".to_owned(),
            hint: "Point Aider at PMetal's OpenAI-compatible endpoint.".to_owned(),
            snippet: format!(
                "export OPENAI_API_BASE=\"{origin}/v1\"\nexport OPENAI_API_KEY=\"{key}\"\naider --model \"openai/{model}\""
            ),
        },
        AdminClientSnippet {
            id: "openclaw".to_owned(),
            label: "OpenClaw".to_owned(),
            hint: "Provider configuration snippet for OpenClaw.".to_owned(),
            snippet: format!(
                "{{\n  \"provider\": \"openai-compatible\",\n  \"baseUrl\": \"{origin}/v1\",\n  \"apiKey\": \"{key}\",\n  \"model\": \"{model}\"\n}}"
            ),
        },
    ]
}

fn read_hardware_and_memory() -> (AdminHardware, AdminMemory) {
    let dev = pmetal_runtime::inline_array::device_info().ok();
    let sys_total = dev
        .as_ref()
        .map(|d| d.memory_size)
        .filter(|&b| b > 0)
        .or_else(pmetal_runtime::memory::get_system_memory)
        .unwrap_or(0);
    let (phys_footprint_bytes, peak_footprint_bytes) =
        pmetal_runtime::memory::get_process_footprint();
    let hardware = AdminHardware {
        chip_name: dev
            .as_ref()
            .map(|d| d.device_name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown".to_owned()),
        architecture: dev
            .as_ref()
            .map(|d| d.architecture.clone())
            .unwrap_or_default(),
        total_memory_bytes: sys_total,
        max_buffer_length_bytes: dev.as_ref().map_or(0, |d| d.max_buffer_length),
        resource_limit: dev.as_ref().map_or(0, |d| d.resource_limit),
    };
    let memory = AdminMemory {
        phys_footprint_bytes,
        peak_footprint_bytes,
        working_set_bytes: dev
            .as_ref()
            .map_or(0, |d| d.max_recommended_working_set_size),
        active_bytes: pmetal_runtime::inline_array::get_active_memory() as u64,
        peak_bytes: pmetal_runtime::inline_array::get_peak_memory() as u64,
        cache_bytes: pmetal_runtime::inline_array::get_cache_memory() as u64,
        system_total_bytes: sys_total,
    };
    (hardware, memory)
}

fn collect_workers(state: &AppState) -> Vec<AdminWorkerSummary> {
    let mut workers = Vec::new();
    let permits_in_use = state
        .configured_permits
        .saturating_sub(state.request_permits.available_permits());
    if let Some(ref slot) = state.llm {
        workers.push(AdminWorkerSummary {
            model_id: slot.id().to_owned(),
            role: "primary".to_owned(),
            status: if slot.is_ready() { "ready" } else { "loading" }.to_owned(),
            active_leases: permits_in_use,
            idle_ms: 0,
            pid: Some(std::process::id()),
            addr: None,
            estimated_bytes: None,
        });
    }
    let primary_id = state.llm.as_ref().map(|s| s.id());
    for (id, _) in state.llm_pool.list_loaded() {
        if primary_id == Some(id.as_str()) {
            continue;
        }
        workers.push(AdminWorkerSummary {
            active_leases: state.llm_pool.active_requests(&id),
            model_id: id,
            role: "pooled".to_owned(),
            status: "ready".to_owned(),
            idle_ms: 0,
            pid: Some(std::process::id()),
            addr: None,
            estimated_bytes: None,
        });
    }
    workers
}

fn collect_telemetry(state: &AppState) -> AdminTelemetry {
    let m = &state.metrics;
    let total = m.total_requests.load(Ordering::Relaxed);
    let sum_first = m.sum_first_token_us.load(Ordering::Relaxed);
    let sum_total = m.sum_total_latency_us.load(Ordering::Relaxed);
    let sum_compl = m.sum_completion_tokens.load(Ordering::Relaxed);
    let drafted = m.sum_drafted_tokens.load(Ordering::Relaxed);
    let accepted = m.sum_accepted_tokens.load(Ordering::Relaxed);
    let avg = |sum: u64| {
        if total > 0 {
            (sum as f64 / total as f64) / 1000.0
        } else {
            0.0
        }
    };
    let engine = state.llm().ok();
    let (active_slots, queued_requests) = engine.map_or((0, 0), |e| e.continuous_batching_depth());
    let (entries, bytes, hits, misses, hit_rate) =
        engine.map_or((0, 0, 0, 0, 0.0), |e| e.prefix_cache_stats());
    let (disk_entries, disk_bytes) = engine.map_or((0, 0), |e| e.prefix_cache_disk_stats());
    let disk_hits = engine.map_or(0, |e| e.prefix_cache_disk_hits());
    let (ram_blocks, ssd_promoted_blocks) =
        engine.map_or((0, 0), |e| e.paged_prefix_block_counters());
    let (ttft_p50_ms, ttft_p95_ms, ttft_p99_ms) = m.ttft_percentiles_ms();
    let replayed = m.sum_replayed_tokens.load(Ordering::Relaxed);
    let moe_hits = m.moe_expert_hits.load(Ordering::Relaxed);
    let moe_misses = m.moe_expert_misses.load(Ordering::Relaxed);
    let moe_total = moe_hits + moe_misses;

    AdminTelemetry {
        total_requests: total,
        in_flight_requests: m.in_flight_requests.load(Ordering::Relaxed),
        avg_first_token_latency_ms: avg(sum_first),
        ttft_p50_ms,
        ttft_p95_ms,
        ttft_p99_ms,
        avg_total_latency_ms: avg(sum_total),
        rolling_tokens_per_second: if sum_total > 0 {
            sum_compl as f64 / (sum_total as f64 / 1_000_000.0)
        } else {
            0.0
        },
        total_prompt_tokens: m.sum_prompt_tokens.load(Ordering::Relaxed),
        total_completion_tokens: sum_compl,
        speculative_drafted_tokens: drafted,
        speculative_accepted_tokens: accepted,
        speculative_replayed_tokens: replayed,
        speculative_acceptance_rate: if drafted > 0 {
            accepted as f64 / drafted as f64
        } else {
            0.0
        },
        continuous_batching_enabled: engine.is_some_and(|e| e.continuous_batching_enabled()),
        active_slots,
        queued_requests,
        max_slots: engine.map_or(0, |e| e.continuous_batching_capacity()),
        permits_in_use: state
            .configured_permits
            .saturating_sub(state.request_permits.available_permits()),
        configured_permits: state.configured_permits,
        engine_queue_depth: engine.map_or(0, |e| e.queue_depth()),
        adaptive_speculation: engine.is_some_and(|e| e.adaptive_speculation_active()),
        moe: AdminMoeStats {
            expert_hits: moe_hits,
            expert_misses: moe_misses,
            expert_hit_rate: if moe_total > 0 {
                moe_hits as f64 / moe_total as f64
            } else {
                0.0
            },
            resident_count: m.moe_resident_count.load(Ordering::Relaxed),
            resident_bytes: m.moe_resident_bytes.load(Ordering::Relaxed),
            capacity_bytes: m.moe_capacity_bytes.load(Ordering::Relaxed),
        },
        prefix_cache: AdminPrefixCache {
            entries,
            bytes,
            disk_entries,
            disk_bytes,
            disk_hits,
            hits,
            misses,
            hit_rate,
            ram_blocks,
            ssd_promoted_blocks,
        },
        recent_requests: m.recent_requests_snapshot(16),
    }
}

fn collect_cluster(state: &AppState) -> AdminClusterSummary {
    let peers: Vec<AdminPeerSummary> = state
        .peers
        .active_peers()
        .into_iter()
        .map(|p| AdminPeerSummary {
            peer: p.peer,
            base_url: p.base_url,
            models: p.models,
            pinned: p.pinned,
            updated_at: p.updated_at,
        })
        .collect();
    let peer_count = peers.len();

    #[cfg(feature = "distributed")]
    let (distributed_enabled, disaggregated_role, wire_version, leader_id, rdma_ready) = {
        let role = match state.cluster.disaggregated_role {
            crate::cluster::DisaggregatedServeRole::Standalone => "standalone",
            crate::cluster::DisaggregatedServeRole::Prefill { .. } => "prefill",
            crate::cluster::DisaggregatedServeRole::Decode { .. } => "decode",
        };
        (
            true,
            Some(role.to_owned()),
            Some(state.cluster.wire_tag.wire_version()),
            Some(state.cluster.session_epoch.leader_id.clone()),
            Some(pmetal_distributed::LocalRdmaCapabilities::probe().is_ready()),
        )
    };
    #[cfg(not(feature = "distributed"))]
    let (distributed_enabled, disaggregated_role, wire_version, leader_id, rdma_ready) =
        (false, None, None, None, None);

    AdminClusterSummary {
        local_peer: state.peers.local_peer().to_owned(),
        peer_count,
        peers,
        distributed_enabled,
        disaggregated_role,
        wire_version,
        leader_id,
        rdma_ready,
    }
}

/// Assemble a complete, secret-free [`AdminOverview`] snapshot from `state`.
pub fn build_overview(state: &AppState) -> AdminOverview {
    let (hardware, memory) = read_hardware_and_memory();
    let workers = collect_workers(state);
    let active_model = workers.first().map(|w| w.model_id.clone());
    let auth_enabled = state.security.key_store.is_auth_enabled();
    AdminOverview {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        hardware,
        memory,
        auth_enabled,
        active_adapter: state.llm().ok().and_then(|e| e.active_adapter()),
        client_snippets: build_client_snippets(
            ORIGIN_PLACEHOLDER,
            active_model.as_deref(),
            auth_enabled,
        ),
        active_model,
        workers,
        adapters: state
            .adapters
            .list()
            .into_iter()
            .map(AdminAdapterSummary::from)
            .collect(),
        telemetry: collect_telemetry(state),
        cluster: collect_cluster(state),
        origin_placeholder: ORIGIN_PLACEHOLDER.to_owned(),
    }
}

/// `GET /admin` — serve the embedded control plane HTML shell publicly with
/// strict security headers so browsers can enter an admin key before calling
/// authenticated `/admin/api/*` endpoints.
pub async fn admin_page() -> Response {
    let mut response = (StatusCode::OK, ADMIN_HTML).into_response();
    let h = response.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(ADMIN_CSP),
    );
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

/// `GET /admin/api/overview` — return live JSON overview snapshot.
pub async fn admin_overview(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Response, ServeError> {
    state.security.check_admin(&headers)?;
    let mut response = Json(build_overview(&state)).into_response();
    let h = response.headers_mut();
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    Ok(response)
}
