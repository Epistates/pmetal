//! Server setup and configuration.

use crate::anthropic;
use crate::continuous_batch::BatcherConfig;
use crate::engine::InferenceEngine;
use crate::error::{ErrorInfo, ServeError};
use crate::models::{ModelSlot, ServedModels};
use crate::routes::{self, AppState, ServingMetrics};
use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use std::net::SocketAddr;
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
            #[cfg(feature = "distributed")]
            disaggregated: crate::cluster::DisaggregatedServeRole::Standalone,
        }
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

fn build_router_for_with_state(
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
    let state = Arc::new(AppState {
        telemetry: crate::telemetry::Telemetry::new(&label),
        llm: models.llm,
        llm_pool: crate::models::LlmPool::new(config.max_models),
        peers: crate::lan::PeerRegistry::default(),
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
        adapters: crate::adapters::AdapterRegistry::with_max_loaded(config.max_adapters),
        adapter_ops: tokio::sync::Mutex::new(()),
        #[cfg(feature = "distributed")]
        cluster: crate::cluster::ClusterState::new(config.disaggregated.clone()),
        metrics: ServingMetrics::default(),
        request_permits: Arc::new(tokio::sync::Semaphore::new(permits)),
        configured_permits: permits,
        request_timeout: config.request_timeout,
        max_choices: config.max_choices.max(1),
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
        .route("/health", axum::routing::get(routes::health))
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
        .route("/v1/metrics", axum::routing::get(routes::serving_metrics))
        .route("/metrics", axum::routing::get(crate::telemetry::metrics))
        .route(
            "/v1/chat/completions",
            axum::routing::post(routes::chat_completions),
        )
        .route("/v1/completions", axum::routing::post(routes::completions))
        .route("/v1/embeddings", axum::routing::post(routes::embeddings))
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
            "/v1/systemone",
            axum::routing::post(crate::decision::not_a_decision_model),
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
    let router = harden(router, config)
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            crate::telemetry::track_http,
        ))
        .with_state(Arc::clone(&state));
    (router, state)
}

/// The layers every router of this server carries, outermost last: request
/// logging, CORS, spec-shaped errors, the body limit, the API key.
pub(crate) fn harden<S>(router: Router<S>, config: &ServeConfig) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let router = router.fallback(|| async { StatusCode::NOT_FOUND });
    let router = if config.api_keys.is_empty() {
        router
    } else {
        let keys: Arc<[String]> = config.api_keys.clone().into();
        router.layer(middleware::from_fn_with_state(keys, require_api_key))
    };
    let router = limit_request_bodies(router, config.max_body_bytes)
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
    let allow_origin = if origins.iter().any(|origin| origin == "*") {
        AllowOrigin::from(Any)
    } else {
        let list: Vec<HeaderValue> = origins
            .iter()
            .filter_map(|origin| HeaderValue::from_str(origin.trim_end_matches('/')).ok())
            .collect();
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
                header::HeaderName::from_static("anthropic-version"),
                header::HeaderName::from_static("anthropic-beta"),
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
    use sha2::{Digest, Sha256};
    let cand_hash = Sha256::digest(candidate.as_bytes());
    let mut found = false;
    for key in keys {
        let key_hash = Sha256::digest(key.as_bytes());
        let mut diff = 0u8;
        for (a, b) in key_hash.iter().zip(cand_hash.iter()) {
            diff |= a ^ b;
        }
        found |= diff == 0;
    }
    found
}

/// Refuse a request without one of the configured API keys. `/health` and
/// CORS preflights are open: a load balancer and a browser ask before they
/// can know the key.
async fn require_api_key(
    State(keys): State<Arc<[String]>>,
    request: Request,
    next: Next,
) -> Response {
    if request.uri().path() == "/health" || request.method() == Method::OPTIONS {
        return next.run(request).await;
    }
    let headers = request.headers();
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, token) = v.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then_some(token.trim())
        });
    let api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    if bearer
        .into_iter()
        .chain(api_key)
        .any(|key| key_matches(&keys, key))
    {
        return next.run(request).await;
    }
    let mut response = ServeError::Unauthorized(
        "Incorrect API key provided. Send one as `Authorization: Bearer <key>` or `x-api-key`."
            .into(),
    )
    .into_response();
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    response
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
        state
            .adapters
            .precheck_register(name, path, &base_model)
            .map_err(|e| anyhow::anyhow!("startup adapter '{name}': {e}"))?;
        let meta = engine
            .load_adapter(name, path)
            .map_err(|e| anyhow::anyhow!("loading startup adapter '{name}': {e}"))?;
        let info = state
            .adapters
            .register_loaded(name.clone(), path.clone(), base_model.clone(), meta)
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
    if let Ok(eng) = llm.get() {
        configure_engine_adapters(eng, &state, config.max_adapters, &config.startup_adapters)?;
    }
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    warn_if_exposed(&addr, &config);

    tracing::info!("Starting PMetal inference server on {}", addr);
    tracing::info!("OpenAI-compatible API available at http://{}/v1", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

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
    if config.lan_discovery {
        let advert_host = if addr.ip().is_unspecified() {
            "127.0.0.1".to_owned()
        } else {
            addr.ip().to_string()
        };
        crate::lan::spawn_lan_beacon(
            Arc::clone(&state),
            format!("http://{advert_host}:{}", addr.port()),
        );
    }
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
    if !addr.ip().is_loopback() && config.api_keys.is_empty() {
        tracing::warn!(
            "binding the server to a non-loopback address without an API key; \
             anyone who can reach {addr} can use it. Set an API key or expose it only on \
             trusted networks"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::key_matches;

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
}
