//! `POST /v1/systemone`: typed decisions from a decision model (Clef).
//!
//! A decision model does not generate, so it is served by its own router:
//! `GET /health`, `GET /v1/models` and `POST /v1/systemone`. The request and
//! response bodies are those of [`pmetal_models::decision::systemone`]; a
//! malformed request is a 400 carrying the same message the release's
//! reference code raises.
//!
//! The model lives on a [`ModelThread`] for its whole life, loaded there and
//! run there, one request at a time (see that module for why).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Json;
use pmetal_models::decision::{DecisionError, DecisionModel};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use serde_json::Value;
use tokio::sync::{Semaphore, oneshot};

use crate::error::{ServeError, ServeResult};
use crate::extract::ApiJson;
use crate::server::ServeConfig;
use crate::types::{ModelInfo, ModelListResponse};

/// A decision model on its own thread, behind the server.
pub struct DecisionEngine {
    model: ModelThread<DecisionModel>,
    max_length: usize,
    model_id: String,
    created_at: i64,
}

impl DecisionEngine {
    /// Load the decision model in `model_path` on a new thread and serve it as
    /// `model_id`, encoding prompts of up to `max_length` tokens. Returns once
    /// the model is loaded, or with the reason it could not be.
    pub fn load(model_path: PathBuf, model_id: String, max_length: usize) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-decision", move || DecisionModel::load(&model_path))
            .map_err(|e| match e {
                ModelThreadStartError::Init(e) => anyhow::Error::from(e),
                other => anyhow::anyhow!("{other}"),
            })?;
        Ok(Self {
            model,
            max_length,
            model_id,
            created_at: chrono::Utc::now().timestamp(),
        })
    }

    /// The id `GET /v1/models` reports.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Answer a `/v1/systemone` request body.
    pub async fn systemone(&self, request: Value) -> ServeResult<Value> {
        pmetal_models::decision::systemone::validate_request(&request).map_err(serve_error)?;
        let (reply, answer) = oneshot::channel();
        let max_length = self.max_length;
        self.model
            .submit(move |model| {
                let _ = reply.send(model.systemone(&request, max_length).map_err(serve_error));
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer.await.map_err(|_| ServeError::ModelNotLoaded)?
    }
}

fn serve_error(error: DecisionError) -> ServeError {
    match error {
        DecisionError::Request(message) | DecisionError::Unsupported(message) => {
            ServeError::BadRequest(message)
        }
        DecisionError::Tokenizer(message) => ServeError::Tokenizer(message),
        DecisionError::Model(exception) => ServeError::Model(exception),
        DecisionError::Load(message) => ServeError::Internal(message),
        // A failure the server has no better status for is its own fault.
        other => ServeError::Internal(other.to_string()),
    }
}

struct DecisionAppState {
    engine: DecisionEngine,
    request_permits: Arc<Semaphore>,
}

/// `POST /v1/systemone`.
async fn systemone(
    State(state): State<Arc<DecisionAppState>>,
    ApiJson(request): ApiJson<Value>,
) -> ServeResult<Json<Value>> {
    let _permit = Arc::clone(&state.request_permits)
        .try_acquire_owned()
        .map_err(|_| ServeError::Busy)?;
    Ok(Json(state.engine.systemone(request).await?))
}

/// `GET /v1/models`.
async fn list_models(State(state): State<Arc<DecisionAppState>>) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list".to_string(),
        data: vec![ModelInfo {
            id: state.engine.model_id.clone(),
            object: "model".to_string(),
            created: state.engine.created_at,
            owned_by: "pmetal".to_string(),
        }],
    })
}

/// `POST /v1/systemone` on a server whose model is not a decision model.
pub(crate) async fn not_a_decision_model() -> ServeError {
    ServeError::BadRequest(
        "the served model is not a decision model; /v1/systemone needs a Clef release \
         (joint_head_config.json + joint_head.safetensors)"
            .into(),
    )
}

/// The router for a decision model, under the default configuration.
pub fn build_decision_router(engine: DecisionEngine, max_concurrent: usize) -> Router {
    build_decision_router_with(
        engine,
        &ServeConfig {
            max_concurrent,
            ..ServeConfig::default()
        },
    )
}

/// The router for a decision model, under `config`.
pub fn build_decision_router_with(engine: DecisionEngine, config: &ServeConfig) -> Router {
    let state = Arc::new(DecisionAppState {
        engine,
        request_permits: Arc::new(Semaphore::new(config.max_concurrent.max(1))),
    });
    let router = Router::new()
        .route("/health", axum::routing::get(crate::routes::health))
        .route("/v1/models", axum::routing::get(list_models))
        .route("/v1/systemone", axum::routing::post(systemone));
    crate::server::harden(router, config).with_state(state)
}

/// Serve a decision model until the process exits.
pub async fn run_decision_server(
    engine: DecisionEngine,
    config: ServeConfig,
) -> anyhow::Result<()> {
    let router = build_decision_router_with(engine, &config);
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    crate::server::warn_if_exposed(&addr, &config);
    tracing::info!("Decision API available at http://{}/v1/systemone", addr);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, router).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_error_maps_decision_variants_to_expected_http_statuses() {
        use axum::http::StatusCode;
        assert_eq!(
            serve_error(DecisionError::Request("bad field".into()))
                .describe()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            serve_error(DecisionError::Unsupported("bad mode".into()))
                .describe()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            serve_error(DecisionError::Load("missing weights".into()))
                .describe()
                .status,
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            serve_error(DecisionError::Tokenizer("encode failed".into()))
                .describe()
                .status,
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[tokio::test]
    async fn not_a_decision_model_returns_bad_request() {
        let err = not_a_decision_model().await;
        let desc = err.describe();
        assert_eq!(desc.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(desc.message.contains("/v1/systemone"));
    }
}
