//! HTTP proxy server front-end for [`ModelRouter`].

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures::{StreamExt as _, TryStreamExt as _};
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::server::{SecurityPolicy, ServeConfig, harden_with_security, warn_if_exposed};
use crate::types::{ModelInfo, ModelListResponse};

use super::*;

// ---------------------------------------------------------------------------
// HTTP Proxy Server Front-End for ModelRouter
// ---------------------------------------------------------------------------

struct RouterHttpState<B: RouterBackend> {
    router: Arc<ModelRouter<B>>,
    client: reqwest::Client,
    security: SecurityPolicy,
}

impl<B: RouterBackend> Clone for RouterHttpState<B> {
    fn clone(&self) -> Self {
        Self {
            router: Arc::clone(&self.router),
            client: self.client.clone(),
            security: self.security.clone(),
        }
    }
}

/// Build an Axum HTTP router that proxies OpenAI, Anthropic, and Ollama
/// requests to process-isolated workers managed by `router`, holding a
/// [`RouterLease`] across the entire streaming response body.
pub fn build_model_router_app<B: RouterBackend>(
    router: Arc<ModelRouter<B>>,
    config: &ServeConfig,
) -> Router {
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let security = SecurityPolicy::from_config(config);

    let state = RouterHttpState {
        router,
        client,
        security: security.clone(),
    };

    let app = Router::new()
        .route("/health", get(health_handler::<B>))
        .route("/v1/models", get(list_models_handler::<B>))
        .route("/v1/models/{*id}", delete(unload_model_handler::<B>))
        .route("/v1/chat/completions", post(proxy_json_handler::<B>))
        .route("/v1/completions", post(proxy_json_handler::<B>))
        .route("/v1/embeddings", post(proxy_json_handler::<B>))
        .route("/v1/messages", post(proxy_json_handler::<B>))
        .route("/v1/responses", post(proxy_json_handler::<B>))
        .route("/api/chat", post(proxy_json_handler::<B>))
        .route("/api/generate", post(proxy_json_handler::<B>))
        .route("/api/embed", post(proxy_json_handler::<B>))
        .route("/api/embeddings", post(proxy_json_handler::<B>));

    harden_with_security(app, config, security).with_state(state)
}

/// Start the process-isolated router HTTP server with background idle/crash
/// sweeping and graceful shutdown on `SIGINT`/`SIGTERM`.
pub async fn run_router_server<B: RouterBackend>(
    router: Arc<ModelRouter<B>>,
    config: ServeConfig,
) -> anyhow::Result<()> {
    let app = build_model_router_app(Arc::clone(&router), &config);
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    warn_if_exposed(&addr, &config);

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let sweeper = router.spawn_idle_sweeper(shutdown_rx);

    tracing::info!(
        %addr,
        memory_floor_mb = router.config().memory_floor_bytes / (1024 * 1024),
        max_workers = router.config().max_workers,
        idle_unload_secs = ?router.config().idle_unload.map(|d| d.as_secs()),
        "Starting PMetal process-isolated model router"
    );

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(router_shutdown_signal())
        .await?;

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(2), sweeper).await;
    let errs = router.shutdown().await;
    for (model, err) in errs {
        tracing::warn!(model = %model, error = %err, "Error stopping worker during shutdown");
    }
    Ok(())
}

async fn router_shutdown_signal() {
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
        _ = ctrl_c => tracing::info!("Router received SIGINT; shutting down workers"),
        _ = terminate => tracing::info!("Router received SIGTERM; shutting down workers"),
    }
}

async fn health_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
) -> impl IntoResponse {
    let workers = state.router.list_workers();
    Json(json!({
        "status": "ok",
        "mode": "router",
        "loaded_workers": workers.len(),
        "available_memory_bytes": state.router.backend().available_memory_bytes(),
    }))
}

async fn list_models_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
) -> impl IntoResponse {
    let now = chrono::Utc::now().timestamp();
    let data = state
        .router
        .list_workers()
        .into_iter()
        .map(|w| ModelInfo {
            id: w.endpoint.model_id,
            object: "model".to_owned(),
            created: now,
            owned_by: "pmetal-router".to_owned(),
        })
        .collect();
    Json(ModelListResponse {
        object: "list".to_owned(),
        data,
    })
}

async fn unload_model_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
    headers: HeaderMap,
    AxumPath(model_id): AxumPath<String>,
) -> Result<impl IntoResponse, ServeError> {
    state.security.check_admin(&headers)?;
    let trimmed = model_id.trim_start_matches('/');
    state
        .router
        .unload(trimmed)
        .await
        .map_err(ServeError::from)?;
    Ok(Json(json!({ "unloaded": trimmed })))
}

async fn proxy_json_handler<B: RouterBackend>(
    State(state): State<RouterHttpState<B>>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response<Body>, ServeError> {
    let model_id = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ServeError::invalid("model", "request body must include a non-empty `model`")
        })?;

    let lease = state
        .router
        .acquire_lease(model_id)
        .await
        .map_err(ServeError::from)?;

    let path = uri.path();
    let url = format!("{}{}", lease.base_url(), path);
    let mut req = state.client.post(&url).json(&body);
    if let Some(token) = lease
        .endpoint()
        .auth_token
        .as_deref()
        .filter(|t| !t.is_empty())
    {
        req = req.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    if let Some(req_id) = headers.get("x-request-id") {
        req = req.header("x-request-id", req_id);
    }

    let upstream = req
        .send()
        .await
        .map_err(|e| ServeError::Internal(format!("router proxy to `{model_id}` failed: {e}")))?;

    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_owned();

    // Keep `lease` owned by the response body stream so streaming SSE/NDJSON
    // responses remain protected from idle-unload and eviction until complete.
    let stream = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(format!("worker stream error: {e}")))
        .inspect(move |_| {
            let _ = &lease;
        });

    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from_stream(stream))
        .map_err(|e| ServeError::Internal(e.to_string()))
}
