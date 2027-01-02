//! Server setup and configuration.

use crate::admission::{AdmissionConfig, AdmissionController, enforce_admission};
use crate::anthropic;
use crate::auth_scope::{
    API_KEYS_FILE_ENV, ApiKeyScope, ApiKeyStore, CACHE_WHY_HEADER, ct_key_matches,
    presented_api_keys, random_hmac_secret, required_scope, spawn_sighup_reloader,
};
use crate::continuous_batch::BatcherConfig;
use crate::engine::InferenceEngine;
use crate::error::{ErrorInfo, ServeError};
use crate::models::{ModelSlot, ServedModels};
use crate::routes::{self, AppState, ServingMetrics};
use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

/// Server configuration.
#[derive(Debug, Clone, pmetal_core_derive::ConfigBuilder)]
#[non_exhaustive]
pub struct ServeConfig {
    /// Port to listen on.
    pub port: u16,
    /// Host to bind to.
    pub host: String,
    /// Maximum concurrent requests.
    pub max_concurrent: usize,
    /// When set, enable the continuous-batching engine at startup with
    /// the given slot-pool configuration. `None` (default) keeps the
    /// engine on the single-request `generate_streaming` path.
    pub continuous_batching: Option<BatcherConfig>,
    /// API keys that may call the server. Empty (the default) leaves it open,
    /// which is only sane on a loopback address. A request carries a key as
    /// `Authorization: Bearer <key>` (OpenAI clients) or `x-api-key: <key>`
    /// (Anthropic clients); `/health` needs none.
    pub api_keys: Vec<String>,
    /// Browser origins (`https://app.example`) whose pages may call the
    /// server, or `*` for any. Empty (the default) sends no CORS headers, so
    /// a browser lets only same-origin pages read the replies.
    pub cors_allowed_origins: Vec<String>,
    /// The largest request body accepted, in bytes.
    pub max_body_bytes: usize,
    /// How long one request may run, from arrival to its last byte; `None`
    /// lets a request run until it finishes or the client leaves.
    pub request_timeout: Option<Duration>,
    /// The most choices (`n`) a request may ask for.
    pub max_choices: usize,
    /// Maximum number of LoRA adapters that may be loaded simultaneously.
    pub max_adapters: usize,
    /// Named LoRA adapters `(name, path)` to pre-load and register at startup.
    pub startup_adapters: Vec<(String, std::path::PathBuf)>,
    /// Maximum resident models kept in the dynamic multi-model LRU pool.
    pub max_models: usize,
    /// Optional explicit LAN peers `(peer_name, base_url)` for `<model>@<peer>` aggregation.
    pub lan_peers: Vec<(String, String)>,
    /// Enable UDP LAN multicast discovery beacon for automatic `<model>@<peer>` federation.
    pub lan_discovery: bool,
    /// Allow OpenAI `web_search_options` queries through `pmetal_hub::web_search`.
    pub allow_web_search: bool,
    /// Optional explicit root directories from which dynamic LoRA adapters
    /// (`POST /v1/adapters`) may be loaded. When empty, falls back to
    /// `PMETAL_ADAPTER_ROOTS` or safe default cache/working directories.
    pub adapter_roots: Vec<std::path::PathBuf>,
    /// Optional explicit CIDR ranges (e.g. `"100.64.0.0/10"`) allowed for LAN
    /// peer federation in addition to loopback, RFC 1918 private, and ULA IPv6.
    pub allowed_peer_cidrs: Vec<String>,
    /// Optional shared cluster secret used to sign/verify UDP LAN beacons and
    /// authenticate outbound peer proxy requests (`x-pmetal-cluster-secret`).
    /// Falls back to `PMETAL_CLUSTER_SECRET` when `None`.
    pub cluster_secret: Option<String>,
    /// Optional admin-scoped API keys allowed to invoke privileged/destructive
    /// endpoints (`POST /v1/adapters`, `POST /v1/cluster/peers`, `POST /api/pull`,
    /// `DELETE /api/delete`, `POST /v1/prompt_cache/flush`). When empty, falls
    /// back to `PMETAL_ADMIN_API_KEY` or `api_keys` (on authenticated servers) /
    /// same-origin loopback.
    pub admin_api_keys: Vec<String>,
    /// Optional path to a scoped API keys file (JSON or line-based
    /// `key:scope1,scope2` format). On Unix, group/world-readable files are
    /// rejected (`chmod 600` required). Supports `SIGHUP` hot-reload. Falls
    /// back to `PMETAL_API_KEYS_FILE` when `None`.
    pub api_keys_file: Option<std::path::PathBuf>,
    /// Per-key admission control limits (concurrency semaphore, token-bucket
    /// RPS/burst rate limiting, and bounded wait queue).
    pub admission: AdmissionConfig,
    /// When `true`, derive a per-API-key HMAC-SHA256 prefix-cache salt so
    /// distinct tenants never share or probe each other's cached KV prefixes.
    pub cache_salt_per_key: bool,
    /// Optional allowlist of TTS control tags / delivery directives permitted on
    /// `/v1/audio/speech`. Empty (the default) allows all controls; whitespace
    /// is trimmed and empty entries are dropped.
    pub allowed_controls: Vec<String>,
    /// Optional sliding-window tool-call loop guard configuration. Falls back
    /// to `PMETAL_TOOL_LOOP_WINDOW` / `PMETAL_TOOL_LOOP_MAX_REPEATS` when unset.
    pub tool_loop_guard: Option<crate::tool_loop_guard::ToolLoopGuardConfig>,
    /// Optional disaggregated prefill/decode role for multi-Mac serving.
    #[cfg(feature = "distributed")]
    pub disaggregated: crate::cluster::DisaggregatedServeRole,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            port: 8080,
            // Default to loopback only — callers that need external access should
            // explicitly set host to "0.0.0.0" or a specific interface address.
            host: "127.0.0.1".to_string(),
            max_concurrent: 16,
            continuous_batching: None,
            api_keys: Vec::new(),
            cors_allowed_origins: Vec::new(),
            max_body_bytes: MAX_REQUEST_BODY_BYTES,
            request_timeout: Some(Duration::from_secs(30 * 60)),
            max_choices: 16,
            max_adapters: crate::adapters::MAX_LOADED_ADAPTERS,
            startup_adapters: Vec::new(),
            max_models: 2,
            lan_peers: Vec::new(),
            lan_discovery: false,
            allow_web_search: false,
            adapter_roots: Vec::new(),
            allowed_peer_cidrs: Vec::new(),
            cluster_secret: None,
            admin_api_keys: Vec::new(),
            api_keys_file: None,
            admission: AdmissionConfig::default(),
            cache_salt_per_key: false,
            allowed_controls: Vec::new(),
            tool_loop_guard: env_tool_loop_guard(),
            #[cfg(feature = "distributed")]
            disaggregated: crate::cluster::DisaggregatedServeRole::Standalone,
        }
    }
}

fn env_tool_loop_guard() -> Option<crate::tool_loop_guard::ToolLoopGuardConfig> {
    let window = std::env::var("PMETAL_TOOL_LOOP_WINDOW")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let max_repeats = std::env::var("PMETAL_TOOL_LOOP_MAX_REPEATS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    match (window, max_repeats) {
        (Some(window), Some(max_repeats)) if window > 0 && max_repeats > 1 => {
            Some(crate::tool_loop_guard::ToolLoopGuardConfig {
                window,
                max_repeats,
            })
        }
        (Some(window), None) if window > 0 => Some(crate::tool_loop_guard::ToolLoopGuardConfig {
            window,
            max_repeats: 3,
        }),
        (None, Some(max_repeats)) if max_repeats > 1 => {
            Some(crate::tool_loop_guard::ToolLoopGuardConfig {
                window: 8,
                max_repeats,
            })
        }
        _ => None,
    }
}

/// Apply unified-memory pressure relief: shrink RAM prefix caches, evict idle
/// pooled engines by byte footprint, and clear Metal's buffer cache.
///
/// Returns `(prefix_bytes_freed, models_evicted)`.
pub fn apply_memory_pressure_relief(
    state: &AppState,
    available_bytes: u64,
    min_free_bytes: u64,
) -> (usize, usize) {
    if available_bytes >= min_free_bytes {
        return (0, 0);
    }
    let mut prefix_freed = 0usize;
    if let Ok(engine) = state.llm() {
        prefix_freed = prefix_freed.saturating_add(engine.shrink_prefix_cache_ram(0));
    }
    for (_, engine) in state.llm_pool.list_loaded() {
        prefix_freed = prefix_freed.saturating_add(engine.shrink_prefix_cache_ram(0));
    }
    let evicted = state
        .llm_pool
        .evict_under_memory_pressure(available_bytes, min_free_bytes);
    pmetal_runtime::inline_array::clear_cache();
    (prefix_freed, evicted)
}

/// Spawn a lightweight background memory-pressure poll loop that runs OS
/// `vm_stat` queries off the Tokio executor via `spawn_blocking` and triggers
/// [`apply_memory_pressure_relief`] whenever free unified memory falls below
/// `min_free_bytes`.
pub fn spawn_memory_pressure_monitor(
    state: Arc<AppState>,
    min_free_bytes: u64,
    interval: Duration,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = ticker.tick() => {
                    let avail = tokio::task::spawn_blocking(query_system_available_bytes)
                        .await
                        .ok()
                        .flatten();
                    if let Some(bytes) = avail && bytes < min_free_bytes {
                        let (freed, evicted) =
                            apply_memory_pressure_relief(&state, bytes, min_free_bytes);
                        if freed > 0 || evicted > 0 {
                            tracing::warn!(
                                available_mb = bytes / (1024 * 1024),
                                min_free_mb = min_free_bytes / (1024 * 1024),
                                prefix_freed_mb = freed / (1024 * 1024),
                                evicted_models = evicted,
                                "Unified-memory pressure relief applied"
                            );
                        }
                    }
                }
            }
        }
    })
}

fn query_system_available_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/bin/vm_stat")
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8(out.stdout).ok()?;
        crate::router::parse_vm_stat_available_bytes(&text)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// The largest request body the server reads by default: room for a few
/// base64-encoded photos or a short clip's frames (base64 adds a third to the
/// bytes).
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Build the axum router with all routes and the default configuration.
pub fn build_router(engine: InferenceEngine, max_concurrent: usize) -> Router {
    build_router_with(
        engine,
        &ServeConfig {
            max_concurrent,
            ..ServeConfig::default()
        },
    )
}

/// Build the axum router with all routes, under `config`.
pub fn build_router_with(engine: InferenceEngine, config: &ServeConfig) -> Router {
    let llm = ModelSlot::ready(engine.model_id().to_owned(), engine);
    build_router_for(ServedModels::with_llm(llm), config)
}

/// Build the axum router for the models in `models`, under `config`. A slot
/// still loading answers `503` until its loader fills it.
pub fn build_router_for(models: ServedModels, config: &ServeConfig) -> Router {
    build_router_for_with_state(models, config).0
}

pub(crate) fn build_router_for_with_state(
    models: ServedModels,
    config: &ServeConfig,
) -> (Router, Arc<AppState>) {
    let permits = config.max_concurrent.max(1);
    let label = models.llm.as_ref().map(ModelSlot::id);
    #[cfg(feature = "speech")]
    let label = label
        .or_else(|| models.speech.as_ref().map(ModelSlot::id))
        .or_else(|| models.transcription.as_ref().map(ModelSlot::id));
    #[cfg(feature = "image")]
    let label = label
        .or_else(|| models.image_gen.as_ref().map(ModelSlot::id))
        .or_else(|| models.image_upscale.as_ref().map(ModelSlot::id));
    #[cfg(feature = "music")]
    let label = label.or_else(|| models.music.as_ref().map(ModelSlot::id));
    #[cfg(feature = "video")]
    let label = label.or_else(|| models.video.as_ref().map(ModelSlot::id));
    let label = label.unwrap_or("none").to_owned();
    let security = SecurityPolicy::from_config(config);
    let cluster_secret = config.cluster_secret.clone().or_else(|| {
        std::env::var("PMETAL_CLUSTER_SECRET")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    });
    let mut peer_cidrs = crate::lan::parse_peer_cidrs(&config.allowed_peer_cidrs);
    if let Ok(env_cidrs) = std::env::var(crate::lan::ALLOWED_PEER_CIDRS_ENV) {
        let extra: Vec<String> = env_cidrs
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        peer_cidrs.extend(crate::lan::parse_peer_cidrs(&extra));
    }
    let adapters = if !config.adapter_roots.is_empty() {
        crate::adapters::AdapterRegistry::with_allowed_roots(
            config.max_adapters,
            config.adapter_roots.clone(),
        )
    } else if !config.startup_adapters.is_empty()
        && std::env::var_os(crate::adapters::ADAPTER_ROOTS_ENV)
            .filter(|s| !s.is_empty())
            .is_none()
    {
        let mut roots = crate::adapters::default_adapter_roots();
        for (_, path) in &config.startup_adapters {
            roots.push(if path.is_file() {
                path.parent().unwrap_or(path).to_path_buf()
            } else {
                path.clone()
            });
        }
        crate::adapters::AdapterRegistry::with_allowed_roots(config.max_adapters, roots)
    } else {
        crate::adapters::AdapterRegistry::with_max_loaded(config.max_adapters)
    };
    let state = Arc::new(AppState {
        telemetry: crate::telemetry::Telemetry::new(&label),
        llm: models.llm,
        llm_pool: crate::models::LlmPool::new(config.max_models),
        peers: crate::lan::PeerRegistry::with_config(
            crate::lan::default_peer_name(),
            cluster_secret,
            peer_cidrs,
        ),
        tool_loop_guard: config.tool_loop_guard,
        response_history: crate::responses::ResponseHistory::default(),
        allow_web_search: config.allow_web_search,
        #[cfg(feature = "speech")]
        speech: models.speech,
        #[cfg(feature = "speech")]
        transcription: models.transcription,
        #[cfg(feature = "image")]
        image_gen: models.image_gen,
        #[cfg(feature = "image")]
        image_upscale: models.image_upscale,
        #[cfg(feature = "music")]
        music: models.music,
        #[cfg(feature = "video")]
        video: models.video,
        adapters,
        adapter_ops: tokio::sync::Mutex::new(()),
        #[cfg(feature = "distributed")]
        cluster: crate::cluster::ClusterState::new(config.disaggregated.clone()),
        metrics: ServingMetrics::default(),
        health_telemetry: Arc::new(crate::health_telemetry::HealthTelemetry::new()),
        enterprise: crate::enterprise_routes::EnterpriseState::default(),
        request_permits: Arc::new(tokio::sync::Semaphore::new(permits)),
        configured_permits: permits,
        request_timeout: config.request_timeout,
        max_choices: config.max_choices.max(1),
        max_body_bytes: config.max_body_bytes,
        ws_permits: Arc::new(tokio::sync::Semaphore::new(
            crate::responses::MAX_CONCURRENT_WS_CONNECTIONS,
        )),
        pull_permits: Arc::new(tokio::sync::Semaphore::new(
            crate::ollama::MAX_CONCURRENT_PULLS,
        )),
        cache_salt_secret: random_hmac_secret(),
        cache_salt_per_key: config.cache_salt_per_key,
        security,
    });

    for (peer_name, base_url) in &config.lan_peers {
        state.peers.upsert(
            crate::lan::LanPeerAnnouncement {
                peer: peer_name.clone(),
                base_url: base_url.clone(),
                models: Vec::new(),
                updated_at: 0,
            },
            true,
        );
    }

    let router = Router::new()
        .route("/health", axum::routing::get(routes::health_with_state))
        .route("/v1/models", axum::routing::get(routes::list_models))
        .route(
            "/v1/models/{*id}",
            axum::routing::get(routes::get_model).delete(routes::delete_model),
        )
        .route(
            "/v1/adapters",
            axum::routing::get(routes::list_adapters).post(routes::register_adapter),
        )
        .route(
            "/v1/adapters/{*name}",
            axum::routing::delete(routes::unregister_adapter),
        )
        .route(
            "/v1/prompt_cache/flush",
            axum::routing::post(routes::flush_prompt_cache),
        )
        .route("/v1/metrics", axum::routing::get(routes::serving_metrics))
        .route("/metrics", axum::routing::get(crate::telemetry::metrics))
        .route("/admin", axum::routing::get(crate::admin_ui::admin_page))
        .route("/admin/", axum::routing::get(crate::admin_ui::admin_page))
        .route(
            "/admin/api/overview",
            axum::routing::get(crate::admin_ui::admin_overview),
        )
        .route(
            "/v1/chat/completions",
            axum::routing::post(routes::chat_completions),
        )
        .route("/v1/completions", axum::routing::post(routes::completions))
        .route("/v1/embeddings", axum::routing::post(routes::embeddings))
        .route("/v1/rerank", axum::routing::post(crate::rerank::rerank))
        .route("/rerank", axum::routing::post(crate::rerank::rerank))
        .route("/v1/messages", axum::routing::post(anthropic::messages))
        .route(
            "/v1/messages/count_tokens",
            axum::routing::post(anthropic::count_tokens),
        )
        .route(
            "/v1/responses",
            axum::routing::post(crate::responses::responses).get(crate::responses::responses_ws),
        )
        .route(
            "/v1/realtime",
            axum::routing::get(crate::realtime::realtime_ws),
        )
        .route(
            "/v1/systemone",
            axum::routing::post(crate::decision::not_a_decision_model),
        )
        .route(
            "/v1/decisions",
            axum::routing::post(crate::decision::not_a_decision_model),
        )
        .route(
            "/systemone",
            axum::routing::post(crate::decision::not_a_decision_model),
        )
        .route(
            "/decisions",
            axum::routing::post(crate::decision::not_a_decision_model),
        )
        .route(
            "/api/hello",
            axum::routing::get(crate::decision::api_hello).head(crate::decision::api_hello),
        )
        .route(
            "/v1/tokenize",
            axum::routing::post(crate::enterprise_routes::tokenize),
        )
        .route(
            "/tokenize",
            axum::routing::post(crate::enterprise_routes::tokenize),
        )
        .route(
            "/v1/detokenize",
            axum::routing::post(crate::enterprise_routes::detokenize),
        )
        .route(
            "/detokenize",
            axum::routing::post(crate::enterprise_routes::detokenize),
        )
        .route(
            "/v1/apply-template",
            axum::routing::post(crate::enterprise_routes::apply_template),
        )
        .route(
            "/apply-template",
            axum::routing::post(crate::enterprise_routes::apply_template),
        )
        .route(
            "/v1/files",
            axum::routing::get(crate::enterprise_routes::list_files)
                .post(crate::enterprise_routes::create_file),
        )
        .route(
            "/v1/files/{id}",
            axum::routing::get(crate::enterprise_routes::get_file)
                .delete(crate::enterprise_routes::delete_file),
        )
        .route(
            "/v1/files/{id}/content",
            axum::routing::get(crate::enterprise_routes::get_file_content),
        )
        .route(
            "/v1/batches",
            axum::routing::get(crate::enterprise_routes::list_batches)
                .post(crate::enterprise_routes::create_batch),
        )
        .route(
            "/v1/batches/{id}",
            axum::routing::get(crate::enterprise_routes::get_batch),
        )
        .route(
            "/v1/batches/{id}/cancel",
            axum::routing::post(crate::enterprise_routes::cancel_batch),
        )
        .route(
            "/props",
            axum::routing::get(crate::enterprise_routes::props),
        )
        .route(
            "/slots",
            axum::routing::get(crate::enterprise_routes::list_slots),
        )
        .route(
            "/slots/{id}",
            axum::routing::post(crate::enterprise_routes::slot_action),
        )
        .route(
            "/v1/models/load",
            axum::routing::post(crate::enterprise_routes::load_model),
        )
        .route(
            "/v1/models/unload",
            axum::routing::post(crate::enterprise_routes::unload_model),
        )
        .route(
            "/v1/stream",
            axum::routing::post(crate::enterprise_routes::create_stream),
        )
        .route(
            "/v1/stream/{id}",
            axum::routing::get(crate::enterprise_routes::resume_stream),
        )
        .route(
            "/v1/streams/lookup",
            axum::routing::get(crate::enterprise_routes::lookup_streams),
        );
    #[cfg(feature = "speech")]
    let router = router
        .route(
            "/v1/audio/speech",
            axum::routing::post(crate::speech::speech),
        )
        .route(
            "/v1/audio/transcriptions",
            axum::routing::post(crate::transcription::transcriptions),
        );
    #[cfg(feature = "image")]
    let router = router
        .route(
            "/v1/images/generations",
            axum::routing::post(crate::image_gen::generations),
        )
        .route(
            "/v1/images/edits",
            axum::routing::post(crate::image_gen::edits),
        )
        .route(
            "/v1/images/upscale",
            axum::routing::post(crate::image_upscale::upscale),
        );
    #[cfg(feature = "music")]
    let router = router.route("/v1/audio/music", axum::routing::post(crate::music::music));
    #[cfg(feature = "video")]
    let router = router
        .route(
            "/v1/videos/generations",
            axum::routing::post(crate::video::generate_video),
        )
        .route(
            "/v1/video/generations",
            axum::routing::post(crate::video::generate_video),
        );
    let router = router
        // Native Ollama API compatibility (both `/api/*` for Ollama clients
        // and `/ollama/api/*` for OpenWebUI / exo-compatible clients).
        .route("/api/version", axum::routing::get(crate::ollama::version))
        .route("/api/tags", axum::routing::get(crate::ollama::tags))
        .route("/api/ps", axum::routing::get(crate::ollama::ps))
        .route("/api/show", axum::routing::post(crate::ollama::show))
        .route("/api/chat", axum::routing::post(crate::ollama::chat))
        .route(
            "/api/generate",
            axum::routing::post(crate::ollama::generate_text),
        )
        .route("/api/embed", axum::routing::post(crate::ollama::embed))
        .route(
            "/api/embeddings",
            axum::routing::post(crate::ollama::embeddings),
        )
        .route("/api/pull", axum::routing::post(crate::ollama::pull))
        .route(
            "/api/delete",
            axum::routing::delete(crate::ollama::delete_model),
        )
        .route(
            "/ollama/api/version",
            axum::routing::get(crate::ollama::version),
        )
        .route("/ollama/api/tags", axum::routing::get(crate::ollama::tags))
        .route("/ollama/api/ps", axum::routing::get(crate::ollama::ps))
        .route("/ollama/api/show", axum::routing::post(crate::ollama::show))
        .route("/ollama/api/chat", axum::routing::post(crate::ollama::chat))
        .route(
            "/ollama/api/generate",
            axum::routing::post(crate::ollama::generate_text),
        )
        .route(
            "/ollama/api/embed",
            axum::routing::post(crate::ollama::embed),
        )
        .route(
            "/ollama/api/embeddings",
            axum::routing::post(crate::ollama::embeddings),
        )
        .route("/ollama/api/pull", axum::routing::post(crate::ollama::pull))
        .route(
            "/ollama/api/delete",
            axum::routing::delete(crate::ollama::delete_model),
        )
        .route(
            "/v1/cluster/peers",
            axum::routing::get(crate::lan::list_peers).post(crate::lan::register_peer),
        );
    #[cfg(feature = "distributed")]
    let router = router
        .route(
            "/v1/cluster/rdma",
            axum::routing::get(crate::cluster::rdma_status),
        )
        .route(
            "/v1/cluster/previews",
            axum::routing::post(crate::cluster::placement_previews),
        )
        .route(
            "/v1/cluster/incompatible-peers",
            axum::routing::get(crate::cluster::incompatible_peers),
        )
        .route(
            "/v1/cluster/election",
            axum::routing::get(crate::cluster::election_status),
        );
    let router = router.layer(middleware::from_fn_with_state(
        Arc::clone(&state),
        crate::lan::proxy_middleware,
    ));
    // Outermost, so a request the API key refuses is counted too.
    let router = harden_with_security(router, config, state.security.clone())
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            crate::telemetry::track_http,
        ))
        .with_state(Arc::clone(&state));
    (router, state)
}

/// Environment variable specifying comma-separated admin-scoped API keys.
pub const ADMIN_API_KEY_ENV: &str = "PMETAL_ADMIN_API_KEY";

/// Whether `host` binds exclusively to a loopback interface.
pub(crate) fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") || trimmed == "[::1]" {
        return true;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Whether `host` (without port, IPv6 brackets optional) is one of the allowed
/// loopback hostnames (`localhost`, `127.0.0.1`, `[::1]` / `::1`).
fn is_loopback_hostname(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host == "127.0.0.1"
        || host == "[::1]"
        || host == "::1"
}

/// Parse an HTTP `Host` header value into `(host, optional_port)`.
///
/// Rejects whitespace, control characters, empty hosts, userinfo (`@`), and
/// malformed or zero ports.
fn parse_host_header(raw: &str) -> Option<(&str, Option<u16>)> {
    if raw.is_empty()
        || raw
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        || raw.contains('@')
        || raw.contains('/')
    {
        return None;
    }
    if let Some(rest) = raw.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = &raw[..=close + 1];
        let tail = &rest[close + 1..];
        if tail.is_empty() {
            return Some((host, None));
        }
        let port_str = tail.strip_prefix(':')?;
        let port = port_str.parse::<u16>().ok().filter(|&p| p > 0)?;
        return Some((host, Some(port)));
    }
    match raw.split_once(':') {
        Some((host, port_str)) if !host.is_empty() && !port_str.contains(':') => {
            let port = port_str.parse::<u16>().ok().filter(|&p| p > 0)?;
            Some((host, Some(port)))
        }
        Some(_) => None,
        None => Some((raw, None)),
    }
}

/// Parse an HTTP `Origin` header value (`http(s)://host[:port]`) into
/// `(scheme, host, effective_port)`.
fn parse_origin_header(raw: &str) -> Option<(&str, &str, u16)> {
    let trimmed = raw.trim_end_matches('/');
    let (scheme, authority) = trimmed.split_once("://")?;
    let default_port = if scheme.eq_ignore_ascii_case("http") {
        80
    } else if scheme.eq_ignore_ascii_case("https") {
        443
    } else {
        return None;
    };
    let (host, port_opt) = parse_host_header(authority)?;
    Some((scheme, host, port_opt.unwrap_or(default_port)))
}

/// Shared Host DNS-rebinding, same-origin / CORS, and admin-access policy.
#[derive(Debug, Clone)]
pub(crate) struct SecurityPolicy {
    pub is_loopback: bool,
    pub port: u16,
    pub allowed_origins: Arc<[String]>,
    pub allow_any_origin: bool,
    pub api_keys: Arc<[String]>,
    pub key_store: ApiKeyStore,
    pub key_store_load_error: Option<String>,
    /// Normalized non-empty allowlist of TTS control tags/directives (empty = unrestricted).
    #[cfg(feature = "speech")]
    pub allowed_speech_controls: Arc<[String]>,
}

impl SecurityPolicy {
    pub(crate) fn from_config(config: &ServeConfig) -> Self {
        let allow_any_origin = config.cors_allowed_origins.iter().any(|o| o.trim() == "*");
        let allowed_origins: Vec<String> = config
            .cors_allowed_origins
            .iter()
            .map(|o| o.trim().trim_end_matches('/'))
            .filter(|o| !o.is_empty() && *o != "*")
            .filter(|o| HeaderValue::from_str(o).is_ok())
            .map(str::to_owned)
            .collect();
        let mut admin_keys = config.admin_api_keys.clone();
        if let Ok(env_admin) = std::env::var(ADMIN_API_KEY_ENV) {
            admin_keys.extend(
                env_admin
                    .split(',')
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .map(str::to_owned),
            );
        }
        let keys_file = config.api_keys_file.clone().or_else(|| {
            std::env::var(API_KEYS_FILE_ENV)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        });
        let (key_store, key_store_load_error) =
            ApiKeyStore::from_parts(&config.api_keys, &admin_keys, keys_file);
        #[cfg(feature = "speech")]
        let allowed_speech_controls: Vec<String> = config
            .allowed_controls
            .iter()
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty())
            .collect();
        Self {
            is_loopback: is_loopback_host(&config.host),
            port: config.port,
            allowed_origins: allowed_origins.into(),
            allow_any_origin,
            api_keys: config.api_keys.clone().into(),
            key_store,
            key_store_load_error,
            #[cfg(feature = "speech")]
            allowed_speech_controls: allowed_speech_controls.into(),
        }
    }

    /// Enforce loopback `Host` header DNS-rebinding protection.
    ///
    /// On loopback listeners, a present `Host` header must name `localhost`,
    /// `127.0.0.1`, or `[::1]` with an optional port matching the listener.
    pub(crate) fn check_host(&self, headers: &HeaderMap) -> Result<(), &'static str> {
        if !self.is_loopback {
            return Ok(());
        }
        let Some(raw_val) = headers.get(header::HOST) else {
            return Ok(());
        };
        let Ok(raw) = raw_val.to_str() else {
            return Err("invalid Host header on loopback listener");
        };
        let Some((host, port_opt)) = parse_host_header(raw) else {
            return Err("malformed Host header on loopback listener");
        };
        if !is_loopback_hostname(host) {
            return Err("Host header rejected by loopback DNS-rebinding protection");
        }
        if let Some(port) = port_opt
            && self.port != 0
            && port != self.port
        {
            return Err("Host header port does not match loopback listener");
        }
        Ok(())
    }

    /// Whether `origin_raw` is strictly same-origin with this listener (ignoring
    /// wildcard `--cors-origin`).
    fn is_strict_same_origin(&self, origin_raw: &str, headers: &HeaderMap) -> bool {
        let Some((_scheme, origin_host, origin_port)) = parse_origin_header(origin_raw) else {
            return false;
        };
        let host_parsed = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_host_header);

        if self.is_loopback {
            if !is_loopback_hostname(origin_host) {
                return false;
            }
            let expected_port = host_parsed
                .and_then(|(_, p)| p)
                .or((self.port != 0).then_some(self.port));
            return expected_port.is_none_or(|p| p == origin_port);
        }

        if let Some((req_host, req_port_opt)) = host_parsed
            && origin_host.eq_ignore_ascii_case(req_host)
        {
            return match req_port_opt {
                Some(p) => p == origin_port,
                None => origin_port == 80 || origin_port == 443 || origin_port == self.port,
            };
        }
        false
    }

    /// Enforce same-origin / explicit CORS allowlist on requests carrying an
    /// `Origin` header (protecting both HTTP endpoints and WebSocket upgrades).
    pub(crate) fn check_origin(&self, headers: &HeaderMap) -> Result<(), &'static str> {
        let Some(raw_val) = headers.get(header::ORIGIN) else {
            return Ok(());
        };
        let Ok(raw) = raw_val.to_str() else {
            return Err("invalid Origin header");
        };
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err("empty Origin header rejected");
        }
        if self.allow_any_origin {
            return Ok(());
        }
        if trimmed.eq_ignore_ascii_case("null") {
            return Err("null Origin header rejected");
        }
        if self
            .allowed_origins
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(trimmed))
        {
            return Ok(());
        }
        if self.is_strict_same_origin(trimmed, headers) {
            return Ok(());
        }
        Err("cross-origin request blocked; configure --cors-origin to allow this origin")
    }

    /// Require explicit admin authorization for privileged or destructive
    /// endpoints (`POST /v1/adapters`, `DELETE /v1/adapters/*`,
    /// `POST /v1/cluster/peers`, `POST /api/pull`, `DELETE /api/delete`).
    ///
    /// Policy:
    /// - If `admin_api_keys` / `PMETAL_ADMIN_API_KEY` is configured: require a
    ///   matching admin key.
    /// - On non-loopback listeners: refuse unauthenticated requests outright
    ///   (require configured `api_keys` + valid presented key).
    /// - On loopback listeners: validate `Host`, require a valid key if
    ///   `api_keys` is configured, and on key-less loopback refuse any
    ///   cross-origin or `Sec-Fetch-Site: cross-site`/`same-site` browser
    ///   request (even when `--cors-origin *` is enabled).
    pub(crate) fn check_admin(&self, headers: &HeaderMap) -> Result<(), ServeError> {
        if let Err(msg) = self.check_host(headers) {
            return Err(ServeError::Unauthorized(msg.into()));
        }
        if self.key_store.has_explicit_admin_policy() {
            if self
                .key_store
                .authenticate_headers(headers)
                .is_some_and(|auth| auth.scopes.contains(ApiKeyScope::ADMIN))
            {
                return Ok(());
            }
            return Err(ServeError::Unauthorized(
                "Admin API key required for this privileged endpoint.".into(),
            ));
        }
        if !self.is_loopback {
            if self.api_keys.is_empty() {
                return Err(ServeError::Unauthorized(
                    "Privileged/destructive endpoints are disabled on non-loopback listeners \
                     without an API key. Configure `--api-key` or `PMETAL_ADMIN_API_KEY`."
                        .into(),
                ));
            }
            if !presented_api_keys(headers).any(|k| key_matches(&self.api_keys, k)) {
                return Err(ServeError::Unauthorized(
                    "Valid API key required for this privileged endpoint.".into(),
                ));
            }
            if let Err(msg) = self.check_origin(headers) {
                return Err(ServeError::Unauthorized(msg.into()));
            }
            return Ok(());
        }
        // Loopback listener:
        if !self.api_keys.is_empty() {
            if !presented_api_keys(headers).any(|k| key_matches(&self.api_keys, k)) {
                return Err(ServeError::Unauthorized(
                    "Valid API key required for this privileged endpoint.".into(),
                ));
            }
            if let Err(msg) = self.check_origin(headers) {
                return Err(ServeError::Unauthorized(msg.into()));
            }
            return Ok(());
        }
        // Key-less loopback: refuse browser cross-origin requests unconditionally.
        if let Some(fetch_site) = headers
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            && !fetch_site.eq_ignore_ascii_case("same-origin")
            && !fetch_site.eq_ignore_ascii_case("none")
        {
            return Err(ServeError::Unauthorized(
                "Cross-site browser requests to privileged loopback endpoints require an API key."
                    .into(),
            ));
        }
        if let Some(raw_origin) = headers.get(header::ORIGIN) {
            let Ok(origin_str) = raw_origin.to_str() else {
                return Err(ServeError::Unauthorized("Invalid Origin header.".into()));
            };
            if !self.is_strict_same_origin(origin_str.trim(), headers) {
                return Err(ServeError::Unauthorized(
                    "Cross-origin requests to privileged loopback endpoints require an API key."
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// Build a `403 Forbidden` response carrying [`ErrorInfo`] so [`shape_errors`]
/// renders it in the active route's OpenAI / Anthropic / Ollama format.
pub(crate) fn forbidden_response(message: impl Into<String>) -> Response {
    let mut info = ErrorInfo::from_status(StatusCode::FORBIDDEN);
    info.message = message.into();
    info.code = Some("forbidden".into());
    let mut response = (info.status, axum::Json(info.openai_body())).into_response();
    response.extensions_mut().insert(info);
    response
}

/// Middleware enforcing loopback `Host` DNS-rebinding protection and
/// same-origin / CORS `Origin` validation.
async fn loopback_host_and_origin_guard(
    State(policy): State<SecurityPolicy>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(reason) = policy.check_host(request.headers()) {
        tracing::warn!(
            path = %request.uri().path(),
            host = ?request.headers().get(header::HOST),
            reason,
            "blocked request with disallowed Host header"
        );
        return forbidden_response(reason);
    }
    if request.method() != Method::OPTIONS
        && let Err(reason) = policy.check_origin(request.headers())
    {
        tracing::warn!(
            path = %request.uri().path(),
            origin = ?request.headers().get(header::ORIGIN),
            reason,
            "blocked cross-origin request"
        );
        return forbidden_response(reason);
    }
    next.run(request).await
}

/// The layers every router of this server carries, outermost last: request
/// logging, CORS, spec-shaped errors, loopback Host/Origin guard, the body
/// limit, scoped API key auth, and per-key admission control.
pub(crate) fn harden<S>(router: Router<S>, config: &ServeConfig) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let security = SecurityPolicy::from_config(config);
    harden_with_security(router, config, security)
}

/// Same as [`harden`], sharing an already-constructed [`SecurityPolicy`] so
/// middleware and handlers observe the exact same hot-reloadable [`ApiKeyStore`].
pub(crate) fn harden_with_security<S>(
    router: Router<S>,
    config: &ServeConfig,
    security: SecurityPolicy,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let admission = AdmissionController::new(config.admission.clone());
    let router = router
        .fallback(|| async { StatusCode::NOT_FOUND })
        .layer(middleware::from_fn_with_state(admission, enforce_admission));
    let router = if security.key_store.is_auth_enabled() {
        router.layer(middleware::from_fn_with_state(
            security.key_store.clone(),
            require_api_key,
        ))
    } else {
        router
    };
    let router = limit_request_bodies(router, config.max_body_bytes)
        .layer(middleware::from_fn_with_state(
            security,
            loopback_host_and_origin_guard,
        ))
        .layer(middleware::from_fn(shape_errors));
    let router = match cors_layer(&config.cors_allowed_origins) {
        Some(cors) => router.layer(cors),
        None => router,
    };
    router.layer(TraceLayer::new_for_http())
}

/// CORS for the origins configured, or none at all.
fn cors_layer(origins: &[String]) -> Option<CorsLayer> {
    if origins.is_empty() {
        return None;
    }
    let allow_origin = if origins.iter().any(|origin| origin.trim() == "*") {
        AllowOrigin::from(Any)
    } else {
        let mut list = Vec::with_capacity(origins.len());
        for origin in origins {
            let trimmed = origin.trim().trim_end_matches('/');
            if trimmed.is_empty() {
                tracing::warn!("ignoring empty origin in cors_allowed_origins");
                continue;
            }
            match HeaderValue::from_str(trimmed) {
                Ok(val) => list.push(val),
                Err(err) => {
                    tracing::warn!(
                        origin = %origin,
                        error = %err,
                        "ignoring invalid origin in cors_allowed_origins"
                    );
                }
            }
        }
        if list.is_empty() {
            return None;
        }
        AllowOrigin::list(list)
    };
    Some(
        CorsLayer::new()
            .allow_origin(allow_origin)
            .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
            .allow_headers([
                header::AUTHORIZATION,
                header::CONTENT_TYPE,
                header::HeaderName::from_static("x-api-key"),
                header::HeaderName::from_static("x-request-id"),
                header::HeaderName::from_static("x-cache-salt"),
                header::HeaderName::from_static("anthropic-version"),
                header::HeaderName::from_static("anthropic-beta"),
                header::HeaderName::from_static("anthropic-dangerous-direct-browser-access"),
            ])
            .expose_headers([
                header::HeaderName::from_static(CACHE_WHY_HEADER),
                header::RETRY_AFTER,
            ])
            .max_age(Duration::from_secs(600)),
    )
}

/// Cap request bodies at `max_bytes`: images and video frames arrive
/// base64-encoded in the body, and anything past the cap is refused before it
/// is buffered.
///
/// axum's `Json` extractor carries a 2 MiB limit of its own
/// (`DefaultBodyLimit`), which refused any request holding a photo however
/// high the outer limit was set; it is lifted so this one limit holds.
pub(crate) fn limit_request_bodies<S>(router: Router<S>, max_bytes: usize) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router
        .layer(DefaultBodyLimit::disable())
        .layer(RequestBodyLimitLayer::new(max_bytes))
}

/// Whether `candidate` is one of `keys`, without the time it takes depending
/// on key length or how many leading bytes match.
fn key_matches(keys: &[String], candidate: &str) -> bool {
    ct_key_matches(keys, candidate)
}

/// Refuse a request without a valid API key carrying the required scope for the
/// target route. `/health` and CORS preflights are open: a load balancer and a
/// browser ask before they can know the key.
async fn require_api_key(
    State(store): State<ApiKeyStore>,
    mut request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    if path == "/health"
        || request.method() == Method::OPTIONS
        || (request.method() == Method::GET && (path == "/admin" || path == "/admin/"))
    {
        return next.run(request).await;
    }
    let Some(auth) = store.authenticate_headers(request.headers()) else {
        let mut response = ServeError::Unauthorized(
            "Incorrect API key provided. Send one as `Authorization: Bearer <key>` or `x-api-key`."
                .into(),
        )
        .into_response();
        response
            .headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        return response;
    };
    let needed = required_scope(request.method(), request.uri().path());
    if !auth.scopes.satisfies(needed) {
        if needed == ApiKeyScope::ADMIN {
            if crate::admin_ui::is_admin_ui_path(request.uri().path()) {
                return forbidden_response("Admin API key required for the /admin control plane.");
            }
            return ServeError::Unauthorized(
                "Admin API key required for this privileged endpoint.".into(),
            )
            .into_response();
        }
        return forbidden_response(format!(
            "API key lacks required `{needed}` scope for this endpoint."
        ));
    }
    request.extensions_mut().insert(auth);
    next.run(request).await
}

/// Give every error response the body its API's spec asks for: OpenAI's
/// error object, or Anthropic's on `/v1/messages`. Handlers' errors carry
/// their [`ErrorInfo`]; a failure the framework or a layer answered with an
/// empty body (a body over the limit, an unknown route, a wrong method) is
/// given one here.
async fn shape_errors(request: Request, next: Next) -> Response {
    let path = request.uri().path();
    let anthropic = path.starts_with("/v1/messages");
    let ollama = path.starts_with("/api/") || path.starts_with("/ollama/api/");
    let mut response = next.run(request).await;
    let status = response.status();
    if !(status.is_client_error() || status.is_server_error()) {
        return response;
    }
    let info = match response.extensions_mut().remove::<ErrorInfo>() {
        Some(info) => info,
        None if response.headers().contains_key(header::CONTENT_TYPE) => return response,
        None => ErrorInfo::from_status(status),
    };
    let body = if anthropic {
        info.anthropic_body()
    } else if ollama {
        info.ollama_body()
    } else {
        info.openai_body()
    };
    let (mut parts, _) = response.into_parts();
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    (parts, axum::Json(body)).into_response()
}

fn configure_engine_adapters(
    engine: &InferenceEngine,
    state: &AppState,
    max_adapters: usize,
    startup_adapters: &[(String, std::path::PathBuf)],
) -> anyhow::Result<()> {
    engine
        .set_max_adapters(max_adapters)
        .map_err(|e| anyhow::anyhow!("configuring max adapters: {e}"))?;
    let base_model = engine.model_id().to_owned();
    for (name, path) in startup_adapters {
        let path = state
            .adapters
            .precheck_register(name, path, &base_model)
            .map_err(|e| anyhow::anyhow!("startup adapter '{name}': {e}"))?;
        let meta = engine
            .load_adapter(name, &path)
            .map_err(|e| anyhow::anyhow!("loading startup adapter '{name}': {e}"))?;
        let info = state
            .adapters
            .register_loaded(name.clone(), path, base_model.clone(), meta)
            .map_err(|e| anyhow::anyhow!("registering startup adapter '{name}': {e}"))?;
        tracing::info!(
            adapter = %info.name,
            path = %info.path.display(),
            rank = ?info.rank,
            matched_tensors = info.matched_tensors,
            "Pre-loaded LoRA adapter"
        );
    }
    Ok(())
}

/// Start the server.
pub async fn run_server(engine: InferenceEngine, config: ServeConfig) -> anyhow::Result<()> {
    // Opt-in continuous batching. Enabled here (before building the
    // router) so the driver thread is up and the route handler can
    // rely on `continuous_batching_enabled()` returning a stable
    // answer for the lifetime of the server.
    if let Some(batcher_config) = config.continuous_batching.clone() {
        tracing::info!(
            max_slots = batcher_config.max_slots,
            max_queue_depth = batcher_config.max_queue_depth,
            block_size = batcher_config.effective_block_size(),
            max_blocks = batcher_config.max_blocks,
            "Enabling continuous batching"
        );
        engine.enable_continuous_batching_auto(batcher_config)?;
    }

    let llm = ModelSlot::ready(engine.model_id().to_owned(), engine);
    let (router, state) = build_router_for_with_state(ServedModels::with_llm(llm.clone()), &config);
    if let Some(ref err) = state.security.key_store_load_error {
        anyhow::bail!("{err}");
    }
    if let Ok(eng) = llm.get() {
        configure_engine_adapters(eng, &state, config.max_adapters, &config.startup_adapters)?;
    }
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    warn_if_exposed(&addr, &config);

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let sighup_handle = spawn_sighup_reloader(state.security.key_store.clone(), shutdown_rx);

    tracing::info!("Starting PMetal inference server on {}", addr);
    tracing::info!("OpenAI-compatible API available at http://{}/v1", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    let _ = shutdown_tx.send(true);
    if let Some(handle) = sighup_handle {
        let abort = handle.abort_handle();
        if tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .is_err()
        {
            abort.abort();
        }
    }

    Ok(())
}

/// Wait for SIGINT (Ctrl-C) or SIGTERM so in-flight HTTP requests can drain
/// cleanly before the process exits.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => tracing::info!("Received SIGINT; draining in-flight requests"),
        _ = terminate => tracing::info!("Received SIGTERM; draining in-flight requests"),
    }
}

/// A model to load while the server already answers.
pub struct ModelLoad<T> {
    /// The id requests name it by.
    pub id: String,
    /// Builds the engine, warmed up, on a blocking thread.
    pub load: Box<dyn FnOnce() -> anyhow::Result<T> + Send>,
}

/// The models [`run_server_loading`] loads, by kind.
#[derive(Default)]
pub struct ModelLoads {
    /// The language model.
    pub llm: Option<ModelLoad<InferenceEngine>>,
    /// Optional on-demand loader for additional local models requested by id.
    pub llm_loader: Option<crate::models::LlmLoader>,
    /// The text-to-speech model.
    #[cfg(feature = "speech")]
    pub speech: Option<ModelLoad<crate::speech::SpeechEngine>>,
    /// The speech-to-text model.
    #[cfg(feature = "speech")]
    pub transcription: Option<ModelLoad<crate::transcription::TranscriptionEngine>>,
    /// The text-to-image / image-edit model.
    #[cfg(feature = "image")]
    pub image_gen: Option<ModelLoad<crate::image_gen::ImageGenEngine>>,
    /// The image super-resolution model.
    #[cfg(feature = "image")]
    pub image_upscale: Option<ModelLoad<crate::image_upscale::ImageUpscaleEngine>>,
    /// The text-to-song music model.
    #[cfg(feature = "music")]
    pub music: Option<ModelLoad<crate::music::MusicEngine>>,
    /// The video generation model.
    #[cfg(feature = "video")]
    pub video: Option<ModelLoad<crate::video::VideoEngine>>,
}

/// Start the server at once and load `loads` behind it. `/health` answers from
/// the start; `/v1/models` lists each model once it has loaded and warmed up,
/// and a request for a model still loading gets `503` with `Retry-After`. A
/// model that fails to load stops the server, which returns that error.
pub async fn run_server_loading(loads: ModelLoads, config: ServeConfig) -> anyhow::Result<()> {
    let llm = loads.llm.as_ref().map(|l| ModelSlot::loading(l.id.clone()));
    #[cfg(feature = "speech")]
    let speech = loads
        .speech
        .as_ref()
        .map(|l| ModelSlot::loading(l.id.clone()));
    #[cfg(feature = "speech")]
    let transcription = loads
        .transcription
        .as_ref()
        .map(|l| ModelSlot::loading(l.id.clone()));
    #[cfg(feature = "image")]
    let image_gen = loads
        .image_gen
        .as_ref()
        .map(|l| ModelSlot::loading(l.id.clone()));
    #[cfg(feature = "image")]
    let image_upscale = loads
        .image_upscale
        .as_ref()
        .map(|l| ModelSlot::loading(l.id.clone()));
    #[cfg(feature = "music")]
    let music = loads
        .music
        .as_ref()
        .map(|l| ModelSlot::loading(l.id.clone()));
    #[cfg(feature = "video")]
    let video = loads
        .video
        .as_ref()
        .map(|l| ModelSlot::loading(l.id.clone()));
    let (router, state) = build_router_for_with_state(
        ServedModels {
            llm: llm.clone(),
            #[cfg(feature = "speech")]
            speech: speech.clone(),
            #[cfg(feature = "speech")]
            transcription: transcription.clone(),
            #[cfg(feature = "image")]
            image_gen: image_gen.clone(),
            #[cfg(feature = "image")]
            image_upscale: image_upscale.clone(),
            #[cfg(feature = "music")]
            music: music.clone(),
            #[cfg(feature = "video")]
            video: video.clone(),
        },
        &config,
    );
    if let Some(ref err) = state.security.key_store_load_error {
        anyhow::bail!("{err}");
    }
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    warn_if_exposed(&addr, &config);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    if let Some(loader) = loads.llm_loader {
        state.llm_pool.set_loader_sync(loader);
    }
    for (peer_name, base_url) in &config.lan_peers {
        let reg = Arc::clone(&state);
        let peer_name = peer_name.clone();
        let base_url = base_url.clone();
        tokio::spawn(async move {
            crate::lan::poll_peer_models(&reg.peers, &peer_name, &base_url).await;
        });
    }
    let (lan_shutdown_tx, lan_shutdown_rx) = tokio::sync::watch::channel(false);
    let mem_pressure_handle = {
        let total = pmetal_runtime::memory::get_system_memory().unwrap_or(0);
        let floor = (total / 10).max(2 * 1024 * 1024 * 1024);
        (total > 0).then(|| {
            spawn_memory_pressure_monitor(
                Arc::clone(&state),
                floor,
                Duration::from_secs(15),
                lan_shutdown_rx.clone(),
            )
        })
    };
    let sighup_handle =
        spawn_sighup_reloader(state.security.key_store.clone(), lan_shutdown_rx.clone());
    let lan_beacon_handle = if config.lan_discovery {
        let advert_host = if addr.ip().is_unspecified() {
            "127.0.0.1".to_owned()
        } else {
            addr.ip().to_string()
        };
        Some(crate::lan::spawn_lan_beacon_with_shutdown(
            Arc::clone(&state),
            format!("http://{advert_host}:{}", addr.port()),
            lan_shutdown_rx,
        ))
    } else {
        None
    };
    tracing::info!("PMetal server listening on http://{addr}; loading models");

    let (failed, mut failures) = tokio::sync::mpsc::channel::<anyhow::Error>(4);
    #[cfg(feature = "distributed")]
    let (disaggregated_prefill_handle, disaggregated_decode_target) = match config.disaggregated {
        crate::cluster::DisaggregatedServeRole::Prefill { bind, kv_codec } => {
            let (_addr, handle) =
                crate::cluster::spawn_disaggregated_prefill_server(bind, kv_codec, llm.clone())
                    .await?;
            (Some(handle), None)
        }
        crate::cluster::DisaggregatedServeRole::Decode {
            prefill_addr,
            kv_codec,
        } => {
            tracing::info!(
                %prefill_addr,
                codec = ?kv_codec,
                "Disaggregated decode worker configured to fetch prefill KV caches"
            );
            (None, Some((prefill_addr, kv_codec)))
        }
        crate::cluster::DisaggregatedServeRole::Standalone => (None, None),
    };
    let max_adapters = config.max_adapters;
    let startup_adapters = config.startup_adapters.clone();
    let llm_load = loads.llm.map(|l| {
        let state = Arc::clone(&state);
        ModelLoad {
            id: l.id,
            load: Box::new(move || {
                let engine = (l.load)()?;
                #[cfg(feature = "distributed")]
                if let Some((prefill_addr, kv_codec)) = disaggregated_decode_target {
                    engine.set_disaggregated_prefill(prefill_addr, kv_codec);
                }
                configure_engine_adapters(&engine, &state, max_adapters, &startup_adapters)?;
                Ok(engine)
            }),
        }
    });
    load_into(llm_load, llm, "language model", failed.clone());
    #[cfg(feature = "speech")]
    {
        load_into(loads.speech, speech, "speech model", failed.clone());
        load_into(
            loads.transcription,
            transcription,
            "speech-to-text model",
            failed.clone(),
        );
    }
    #[cfg(feature = "image")]
    {
        load_into(
            loads.image_gen,
            image_gen,
            "image generation model",
            failed.clone(),
        );
        load_into(
            loads.image_upscale,
            image_upscale,
            "image upscale model",
            failed.clone(),
        );
    }
    #[cfg(feature = "music")]
    {
        load_into(loads.music, music, "music model", failed.clone());
    }
    #[cfg(feature = "video")]
    {
        load_into(loads.video, video, "video model", failed.clone());
    }
    drop(failed);

    let failure = Arc::new(std::sync::Mutex::new(None));
    let stop = {
        let failure = Arc::clone(&failure);
        async move {
            tokio::select! {
                res = failures.recv() => match res {
                    Some(e) => {
                        tracing::error!("{e:#}");
                        *failure.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                    }
                    // Every model loaded: serve until signalled to stop.
                    None => shutdown_signal().await,
                },
                _ = shutdown_signal() => {}
            }
        }
    };
    axum::serve(listener, router)
        .with_graceful_shutdown(stop)
        .await?;
    let _ = lan_shutdown_tx.send(true);
    if let Some(handle) = mem_pressure_handle {
        let abort = handle.abort_handle();
        if tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .is_err()
        {
            abort.abort();
        }
    }
    if let Some(handle) = lan_beacon_handle {
        let abort = handle.abort_handle();
        if tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .is_err()
        {
            abort.abort();
            tracing::debug!("LAN beacon did not exit within shutdown grace window; aborted");
        }
    }
    if let Some(handle) = sighup_handle {
        let abort = handle.abort_handle();
        if tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .is_err()
        {
            abort.abort();
            tracing::debug!("SIGHUP reloader did not exit within shutdown grace window; aborted");
        }
    }
    #[cfg(feature = "distributed")]
    if let Some(handle) = disaggregated_prefill_handle {
        handle.abort();
    }
    match failure.lock().unwrap_or_else(|p| p.into_inner()).take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Load `load` on a blocking thread and fill `slot` with it, or report the
/// failure on `failed`.
fn load_into<T: Send + Sync + 'static>(
    load: Option<ModelLoad<T>>,
    slot: Option<ModelSlot<T>>,
    what: &'static str,
    failed: tokio::sync::mpsc::Sender<anyhow::Error>,
) {
    let (Some(load), Some(slot)) = (load, slot) else {
        return;
    };
    tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        match (load.load)() {
            Ok(engine) => {
                slot.fill(engine);
                tracing::info!(
                    model = %load.id,
                    seconds = started.elapsed().as_secs_f64(),
                    "{what} ready"
                );
            }
            Err(e) => {
                let _ =
                    failed.blocking_send(e.context(format!("loading the {what} `{}`", load.id)));
            }
        }
    });
}

/// A server reachable beyond this machine with no API key lets anyone on the
/// network spend the GPU.
pub(crate) fn warn_if_exposed(addr: &SocketAddr, config: &ServeConfig) {
    let has_keys_file = config.api_keys_file.is_some()
        || std::env::var(API_KEYS_FILE_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_some();
    if !addr.ip().is_loopback() && config.api_keys.is_empty() && !has_keys_file {
        tracing::warn!(
            "binding the server to a non-loopback address without an API key; \
             anyone who can reach {addr} can use it. Set an API key or expose it only on \
             trusted networks"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{SecurityPolicy, ServeConfig, cors_layer, harden, is_loopback_host, key_matches};
    use axum::Router;
    use axum::body::Body;
    use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
    use axum::routing::get;
    use tower::ServiceExt as _;

    #[test]
    fn keys_compare_whole() {
        let keys = vec!["sk-one".to_string(), "sk-two".to_string()];
        assert!(key_matches(&keys, "sk-one"));
        assert!(key_matches(&keys, "sk-two"));
        assert!(!key_matches(&keys, "sk-on"));
        assert!(!key_matches(&keys, "sk-onee"));
        assert!(!key_matches(&keys, ""));
        assert!(!key_matches(&[], "sk-one"));
    }

    #[test]
    fn loopback_host_detection_covers_v4_v6_and_localhost() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.1.5"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("::"));
        assert!(!is_loopback_host("192.168.1.10"));
    }

    #[tokio::test]
    async fn loopback_host_header_blocks_dns_rebinding_and_allows_loopback() {
        let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
        let router = harden(
            Router::new().route("/v1/models", get(|| async { "ok" })),
            &cfg,
        );

        for valid_host in [
            "localhost",
            "localhost:8080",
            "127.0.0.1",
            "127.0.0.1:8080",
            "[::1]",
            "[::1]:8080",
        ] {
            let req = Request::get("/v1/models")
                .header(header::HOST, valid_host)
                .body(Body::empty())
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "expected {valid_host} allowed"
            );
        }

        for bad_host in [
            "evil.example",
            "evil.example:8080",
            "localhost.evil.example:8080",
            "127.0.0.1:9999",
            "192.168.1.10:8080",
            "user@localhost:8080",
        ] {
            let req = Request::get("/v1/models")
                .header(header::HOST, bad_host)
                .body(Body::empty())
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected {bad_host} blocked"
            );
        }
    }

    #[tokio::test]
    async fn origin_guard_blocks_cross_origin_and_respects_cors_allowlist() {
        let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
        let router = harden(
            Router::new().route("/v1/models", get(|| async { "ok" })),
            &cfg,
        );

        // Same-origin loopback allowed.
        for ok_origin in [
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ] {
            let req = Request::get("/v1/models")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::ORIGIN, ok_origin)
                .body(Body::empty())
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "origin {ok_origin}");
        }

        // Cross-origin, wrong port, or `null` origin blocked on loopback without CORS.
        for bad_origin in [
            "https://evil.example",
            "http://localhost:3000",
            "null",
            "file://",
        ] {
            let req = Request::get("/v1/models")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::ORIGIN, bad_origin)
                .body(Body::empty())
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "origin {bad_origin}");
        }

        // Explicit --cors-origin allows that origin and exposes CORS headers including
        // x-request-id and x-cache-salt.
        let cors_cfg = ServeConfig::builder()
            .host("127.0.0.1")
            .port(8080)
            .cors_allowed_origins(vec![
                "https://app.example".into(),
                "bad\norigin".into(), // invalid origin logged & ignored without panicking
            ])
            .build();
        let cors_router = harden(
            Router::new().route("/v1/models", get(|| async { "ok" })),
            &cors_cfg,
        );
        let req = Request::get("/v1/models")
            .header(header::ORIGIN, "https://app.example")
            .body(Body::empty())
            .unwrap();
        let resp = cors_router.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .unwrap(),
            "https://app.example"
        );

        // Preflight confirms x-request-id and x-cache-salt are allowed headers.
        let preflight = Request::options("/v1/models")
            .header(header::ORIGIN, "https://app.example")
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
            .header(
                header::ACCESS_CONTROL_REQUEST_HEADERS,
                "x-request-id, x-cache-salt",
            )
            .body(Body::empty())
            .unwrap();
        let preflight_resp = cors_router.oneshot(preflight).await.unwrap();
        let allowed_hdrs = preflight_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(allowed_hdrs.contains("x-request-id"), "{allowed_hdrs}");
        assert!(allowed_hdrs.contains("x-cache-salt"), "{allowed_hdrs}");

        // All-invalid CORS list returns None rather than an empty AllowOrigin list.
        assert!(cors_layer(&["bad\r\norigin".into()]).is_none());
    }

    #[test]
    fn admin_policy_blocks_unauth_remote_and_keyless_loopback_cross_origin() {
        // 1. Unauthenticated non-loopback listener refuses admin access outright.
        let remote_unauth =
            SecurityPolicy::from_config(&ServeConfig::builder().host("0.0.0.0").port(8080).build());
        assert!(remote_unauth.check_admin(&HeaderMap::new()).is_err());

        // 2. Key-less loopback refuses cross-origin even if --cors-origin * is set.
        let keyless_loopback_wildcard = SecurityPolicy::from_config(
            &ServeConfig::builder()
                .host("127.0.0.1")
                .port(8080)
                .cors_allowed_origins(vec!["*".into()])
                .build(),
        );
        let mut cross_origin = HeaderMap::new();
        cross_origin.insert(
            header::ORIGIN,
            HeaderValue::from_static("https://evil.example"),
        );
        assert!(
            keyless_loopback_wildcard
                .check_admin(&cross_origin)
                .is_err()
        );

        let mut cross_site = HeaderMap::new();
        cross_site.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(keyless_loopback_wildcard.check_admin(&cross_site).is_err());

        // Local key-less CLI request (no Origin) succeeds on loopback.
        assert!(
            keyless_loopback_wildcard
                .check_admin(&HeaderMap::new())
                .is_ok()
        );

        // 3. Authenticated remote requires a matching key.
        let remote_auth = SecurityPolicy::from_config(
            &ServeConfig::builder()
                .host("0.0.0.0")
                .port(8080)
                .api_keys(vec!["sk-admin".into()])
                .build(),
        );
        assert!(remote_auth.check_admin(&HeaderMap::new()).is_err());
        let mut authed = HeaderMap::new();
        authed.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer sk-admin"),
        );
        assert!(remote_auth.check_admin(&authed).is_ok());
    }

    #[tokio::test]
    async fn distinct_admin_api_key_passes_outer_auth_while_regular_key_blocked_on_admin() {
        let cfg = ServeConfig::builder()
            .host("0.0.0.0")
            .port(8080)
            .api_keys(vec!["sk-regular".into()])
            .admin_api_keys(vec!["sk-super-admin".into()])
            .build();
        let router = super::build_router_for(crate::models::ServedModels::default(), &cfg);

        // 1. Both regular key and distinct admin key can reach `/v1/models`.
        for key in ["sk-regular", "sk-super-admin"] {
            let req = Request::get("/v1/models")
                .header(header::AUTHORIZATION, format!("Bearer {key}"))
                .body(Body::empty())
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "key {key} on /v1/models");
        }

        // Unknown key is rejected on `/v1/models`.
        let unknown = Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-unknown")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(unknown).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // 2. Regular key is rejected on admin route `POST /v1/cluster/peers`.
        let reg_admin_req = Request::post("/v1/cluster/peers")
            .header(header::AUTHORIZATION, "Bearer sk-regular")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"peer":"studio","base_url":"http://127.0.0.1:9090","models":["m"]}"#,
            ))
            .unwrap();
        assert_eq!(
            router
                .clone()
                .oneshot(reg_admin_req)
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        // 3. Distinct admin key passes BOTH outer `require_api_key` and inner `check_admin`.
        let admin_req = Request::post("/v1/cluster/peers")
            .header(header::AUTHORIZATION, "Bearer sk-super-admin")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"peer":"studio","base_url":"http://127.0.0.1:9090","models":["m"]}"#,
            ))
            .unwrap();
        assert_eq!(
            router.oneshot(admin_req).await.unwrap().status(),
            StatusCode::CREATED
        );
    }

    #[tokio::test]
    async fn scoped_keys_file_enforces_read_inference_switch_and_admin_scopes() {
        let path = std::env::temp_dir().join(format!(
            "pmetal-server-scoped-keys-{}.txt",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &path,
            "sk-read:read\nsk-infer:inference\nsk-switch:switch\nsk-admin:admin\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        let cfg = ServeConfig::builder()
            .host("0.0.0.0")
            .port(8080)
            .api_keys_file(path.clone())
            .build();
        let router = super::build_router_for(crate::models::ServedModels::default(), &cfg);

        // Read-only key can list models, but is refused on inference/switch/admin.
        let ok_read = Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-read")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(ok_read).await.unwrap().status(),
            StatusCode::OK
        );

        let denied_infer = Request::post("/v1/chat/completions")
            .header(header::AUTHORIZATION, "Bearer sk-read")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"model":"m","messages":[]}"#))
            .unwrap();
        assert_eq!(
            router.clone().oneshot(denied_infer).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );

        let denied_switch = Request::delete("/v1/models/some-model")
            .header(header::AUTHORIZATION, "Bearer sk-read")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router
                .clone()
                .oneshot(denied_switch)
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        let denied_admin = Request::post("/v1/prompt_cache/flush")
            .header(header::AUTHORIZATION, "Bearer sk-read")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(denied_admin).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // Inference-only key cannot list models, but passes auth on inference routes.
        let infer_read = Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-infer")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(infer_read).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
        let infer_post = Request::post("/v1/chat/completions")
            .header(header::AUTHORIZATION, "Bearer sk-infer")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"model":"m","messages":[]}"#))
            .unwrap();
        let infer_status = router.clone().oneshot(infer_post).await.unwrap().status();
        assert_ne!(infer_status, StatusCode::UNAUTHORIZED);
        assert_ne!(infer_status, StatusCode::FORBIDDEN);

        // Switch-only key is refused on DELETE /v1/models/* (requires ADMIN).
        let switch_del = Request::delete("/v1/models/nonexistent")
            .header(header::AUTHORIZATION, "Bearer sk-switch")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(switch_del).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // Admin key passes auth on DELETE /v1/models/* (reaches handler -> 404).
        let admin_del = Request::delete("/v1/models/nonexistent")
            .header(header::AUTHORIZATION, "Bearer sk-admin")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(admin_del).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );

        // Admin key can call both read and admin routes, including prompt cache flush.
        let admin_flush = Request::post("/v1/prompt_cache/flush")
            .header(header::AUTHORIZATION, "Bearer sk-admin")
            .body(Body::empty())
            .unwrap();
        let resp = router.oneshot(admin_flush).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(json["status"], "flushed");
        assert_eq!(json["models_flushed"], 0);
        assert_eq!(json["entries_cleared"], 0);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn prompt_cache_flush_is_admin_gated_on_remote_and_allowed_on_loopback_cli() {
        let remote_cfg = ServeConfig::builder().host("0.0.0.0").port(8080).build();
        let remote_router =
            super::build_router_for(crate::models::ServedModels::default(), &remote_cfg);
        let req = Request::post("/v1/prompt_cache/flush")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            remote_router.oneshot(req).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        let loopback_cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
        let loopback_router =
            super::build_router_for(crate::models::ServedModels::default(), &loopback_cfg);
        let req = Request::post("/v1/prompt_cache/flush")
            .body(Body::empty())
            .unwrap();
        let resp = loopback_router.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn admission_middleware_returns_429_with_retry_after_and_shaped_error() {
        let cfg = ServeConfig::builder()
            .host("127.0.0.1")
            .port(8080)
            .api_keys(vec!["sk-a".into(), "sk-b".into()])
            .admission(crate::admission::AdmissionConfig {
                max_concurrent_per_key: 4,
                rps_per_key: 0.1,
                burst_per_key: 1,
                max_wait_queue_per_key: 0,
                queue_timeout: std::time::Duration::from_millis(10),
                max_tracked_keys: 16,
            })
            .build();
        let router = super::build_router_for(crate::models::ServedModels::default(), &cfg);

        // First request for key A succeeds.
        let r1 = Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-a")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(r1).await.unwrap().status(),
            StatusCode::OK
        );

        // Second immediate request for key A gets 429 with Retry-After and OpenAI JSON error.
        let r2 = Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-a")
            .body(Body::empty())
            .unwrap();
        let resp = router.clone().oneshot(r2).await.unwrap();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(resp.headers().contains_key(header::RETRY_AFTER));
        let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "rate_limit_error");
        assert_eq!(body["error"]["code"], "rate_limit_exceeded");

        // Key B is isolated and still succeeds.
        let rb = Request::get("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sk-b")
            .body(Body::empty())
            .unwrap();
        assert_eq!(router.oneshot(rb).await.unwrap().status(), StatusCode::OK);
    }
}
