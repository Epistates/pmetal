//! `POST /v1/systemone` (and aliases `/v1/decisions`, `/systemone`, `/decisions`):
//! typed decisions from a decision model (Clef).
//!
//! Serving contract highlights:
//! - Mounts all four route aliases (`/v1/systemone`, `/v1/decisions`,
//!   `/systemone`, `/decisions`), plus `/health`, `/api/hello`, `/v1/models`,
//!   and `/v1/metrics`.
//! - Accepts optional `model` (defaults to the served `model_id`) and optional
//!   `state` (defaults to `""`, also accepts `"input"` alias) so standard
//!   decision and semantic-router payloads work seamlessly.
//! - Computes normalized Shannon entropy confidence (`1 - H(p)/ln(K)`)
//!   alongside max-probability confidence: surfaced as
//!   `entropy_confidence` on every answer and promoted into `confidence` when
//!   `confidence_mode: "entropy"` (body) or `x-pmetal-confidence-mode: entropy`
//!   (header) is supplied.
//! - Enforces formal exactness floor headers (`X-PMetal-Min-Exactness`)
//!   and stamps `X-PMetal-Exactness`, `X-PMetal-Taint`, `X-PMetal-Engine`, and
//!   `X-PMetal-Latency-Ms` on every decision response.
//!
//! The model lives on a [`ModelThread`] for its whole life, loaded there and
//! run there, one request at a time (see that module for why).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::{IntoResponse, Json, Response};
use pmetal_models::decision::{DecisionError, DecisionModel};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use serde_json::{Number, Value, json};
use tokio::sync::{Semaphore, oneshot};

use crate::contracts::{
    ExactnessCertificate, ExactnessFloorRequest, ProvenanceTaint, SamplingModeClass,
    ServingEngineKind, attach_contract_headers,
};
use crate::error::{ServeError, ServeResult};
use crate::extract::ApiJson;
use crate::server::ServeConfig;
use crate::types::{ModelInfo, ModelListResponse};

/// Optional request header selecting `"max"` (PMetal/Clef default) or
/// `"entropy"` (normalized Shannon entropy `1 - H(p)/ln(K)`) for the
/// primary `confidence` field.
pub const X_PMETAL_CONFIDENCE_MODE: &str = "x-pmetal-confidence-mode";

/// Response header carrying end-to-end decision inference latency in milliseconds.
pub const X_PMETAL_LATENCY_MS: &str = "x-pmetal-latency-ms";

/// How `confidence` is computed for `choice` and `score` SystemOne answers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ConfidenceMode {
    /// Maximum option probability `max_i p_i` (Clef reference default).
    #[default]
    MaxProb,
    /// Normalized Shannon entropy certainty `1 - H(p) / ln(K)`.
    Entropy,
}

impl ConfidenceMode {
    fn parse(raw: &str) -> Result<Self, ServeError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "max" | "max_prob" | "max-prob" | "clef" => Ok(Self::MaxProb),
            "entropy" | "shannon" => Ok(Self::Entropy),
            other => Err(ServeError::invalid(
                "confidence_mode",
                format!("unknown confidence_mode `{other}` (expected `max` or `entropy`)"),
            )),
        }
    }
}

/// Round to 4 decimal places matching `pmetal_models::decision::systemone::round4`.
fn round4_value(value: f64) -> Value {
    let clamped = if value.is_finite() { value } else { 0.0 };
    let rounded: f64 = format!("{clamped:.4}").parse().unwrap_or(clamped);
    Number::from_f64(rounded).map_or(Value::Null, Value::Number)
}

/// Normalized Shannon entropy confidence `1 - H(p) / ln(K)` in `[0.0, 1.0]`.
///
/// Returns `1.0` for degenerate single-option or certainty distributions and
/// `0.0` for a uniform distribution across `K >= 2` options.
#[must_use]
pub fn normalized_entropy_confidence(probs: &[f64]) -> f64 {
    let k = probs.len();
    if k <= 1 {
        return 1.0;
    }
    let max_entropy = (k as f64).ln();
    if max_entropy <= 0.0 {
        return 1.0;
    }
    let mut entropy = 0.0f64;
    for &p in probs {
        if p > 0.0 && p.is_finite() {
            entropy -= p * p.ln();
        }
    }
    (1.0 - entropy / max_entropy).clamp(0.0, 1.0)
}

/// Normalize an incoming SystemOne / Decisions payload before passing it to
/// `pmetal_models::decision::systemone::validate_request`:
/// - Fills missing / `null` / empty `model` with `default_model`.
/// - Maps `"input"` alias to `"state"` when `"state"` is absent, and
///   defaults missing `"state"` to `""`.
/// - Extracts and removes optional `"confidence_mode"` (header overrides body
///   only when body omits it).
pub fn normalize_systemone_request(
    mut request: Value,
    default_model: &str,
    header_confidence_mode: Option<&str>,
) -> ServeResult<(Value, ConfidenceMode)> {
    let obj = request
        .as_object_mut()
        .ok_or_else(|| ServeError::BadRequest("request body must be a JSON object".to_string()))?;

    let needs_model = match obj.get("model") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.trim().is_empty(),
        _ => false,
    };
    if needs_model {
        obj.insert(
            "model".to_string(),
            Value::String(default_model.to_string()),
        );
    }

    if !obj.contains_key("state") {
        if let Some(input) = obj.remove("input") {
            obj.insert("state".to_string(), input);
        } else {
            obj.insert("state".to_string(), Value::String(String::new()));
        }
    }

    let body_mode = match obj.remove("confidence_mode") {
        Some(Value::String(s)) => Some(ConfidenceMode::parse(&s)?),
        Some(Value::Null) | None => None,
        Some(_) => {
            return Err(ServeError::invalid(
                "confidence_mode",
                "`confidence_mode` must be a string (`max` or `entropy`)",
            ));
        }
    };
    let mode = match body_mode {
        Some(m) => m,
        None => match header_confidence_mode {
            Some(h) => ConfidenceMode::parse(h)?,
            None => ConfidenceMode::MaxProb,
        },
    };

    Ok((request, mode))
}

/// Enrich a SystemOne response with normalized Shannon `entropy_confidence` on
/// every answer (promoting it to `confidence` when `ConfidenceMode::Entropy` is
/// active) plus `pmetal_contract` metadata.
pub fn enrich_systemone_response(
    response: &mut Value,
    mode: ConfidenceMode,
    cert: &ExactnessCertificate,
) {
    if let Some(answers) = response.get_mut("answers").and_then(Value::as_object_mut) {
        for answer in answers.values_mut() {
            let Some(ans_obj) = answer.as_object_mut() else {
                continue;
            };
            let kind = ans_obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            match kind.as_str() {
                "choice" | "score" => {
                    if let Some(prob_map) = ans_obj.get("probabilities").and_then(Value::as_object)
                    {
                        let probs: Vec<f64> = prob_map.values().filter_map(Value::as_f64).collect();
                        let ent = normalized_entropy_confidence(&probs);
                        let ent_val = round4_value(ent);
                        ans_obj.insert("entropy_confidence".to_string(), ent_val.clone());
                        if mode == ConfidenceMode::Entropy {
                            ans_obj.insert("confidence".to_string(), ent_val);
                        }
                    }
                }
                "noul" => {
                    if let Some(p) = ans_obj.get("noul").and_then(Value::as_f64) {
                        let p_clamped = p.clamp(0.0, 1.0);
                        let ent = normalized_entropy_confidence(&[p_clamped, 1.0 - p_clamped]);
                        ans_obj.insert("entropy_confidence".to_string(), round4_value(ent));
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(root) = response.as_object_mut()
        && let Ok(meta) = serde_json::to_value(cert.to_metadata())
    {
        root.insert("pmetal_contract".to_string(), meta);
    }
}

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

    /// Formal [`ExactnessCertificate`] issued for deterministic Clef decisions.
    #[must_use]
    pub fn certificate(&self) -> ExactnessCertificate {
        ExactnessCertificate::certify(
            ServingEngineKind::DecisionClef,
            SamplingModeClass::Greedy,
            ProvenanceTaint::NONE,
            None,
        )
    }

    /// Answer a `/v1/systemone` or `/v1/decisions` request body.
    pub async fn systemone(&self, request: Value) -> ServeResult<Value> {
        let (normalized, mode) = normalize_systemone_request(request, &self.model_id, None)?;
        self.systemone_normalized(normalized, mode).await
    }

    async fn systemone_normalized(
        &self,
        request: Value,
        mode: ConfidenceMode,
    ) -> ServeResult<Value> {
        pmetal_models::decision::systemone::validate_request(&request).map_err(serve_error)?;
        let (reply, answer) = oneshot::channel();
        let max_length = self.max_length;
        self.model
            .submit(move |model| {
                let _ = reply.send(model.systemone(&request, max_length).map_err(serve_error));
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        let mut response = answer.await.map_err(|_| ServeError::ModelNotLoaded)??;
        let cert = self.certificate();
        enrich_systemone_response(&mut response, mode, &cert);
        Ok(response)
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

#[derive(Default)]
struct DecisionMetrics {
    total_requests: AtomicU64,
    sum_latency_us: AtomicU64,
}

struct DecisionAppState {
    engine: DecisionEngine,
    request_permits: Arc<Semaphore>,
    metrics: DecisionMetrics,
}

/// `POST /v1/systemone`, `/v1/decisions`, `/systemone`, `/decisions`.
async fn systemone(
    State(state): State<Arc<DecisionAppState>>,
    headers: HeaderMap,
    ApiJson(request): ApiJson<Value>,
) -> ServeResult<Response> {
    let floor = ExactnessFloorRequest::from_headers(&headers)?;
    let cert = state.engine.certificate();
    cert.verify_floor(floor)?;

    let header_mode = headers
        .get(X_PMETAL_CONFIDENCE_MODE)
        .and_then(|v| v.to_str().ok());
    let (normalized, mode) =
        normalize_systemone_request(request, state.engine.model_id(), header_mode)?;

    let _permit = Arc::clone(&state.request_permits)
        .try_acquire_owned()
        .map_err(|_| ServeError::Busy)?;

    let started = Instant::now();
    let body = state.engine.systemone_normalized(normalized, mode).await?;
    let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
    let latency_ms = elapsed_us as f64 / 1000.0;

    state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
    state
        .metrics
        .sum_latency_us
        .fetch_add(elapsed_us, Ordering::Relaxed);

    let mut response = Json(body).into_response();
    attach_contract_headers(&mut response, &cert);
    if let Ok(val) = HeaderValue::from_str(&format!("{latency_ms:.3}")) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(X_PMETAL_LATENCY_MS), val);
    }
    Ok(response)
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

/// `GET /v1/metrics` on the decision router.
async fn decision_metrics(State(state): State<Arc<DecisionAppState>>) -> impl IntoResponse {
    let total = state.metrics.total_requests.load(Ordering::Relaxed);
    let sum_us = state.metrics.sum_latency_us.load(Ordering::Relaxed);
    let avg_ms = if total > 0 {
        (sum_us as f64 / total as f64) / 1000.0
    } else {
        0.0
    };
    Json(json!({
        "engine": ServingEngineKind::DecisionClef.as_str(),
        "model": state.engine.model_id(),
        "total_requests": total,
        "avg_latency_ms": avg_ms,
        "exactness": state.engine.certificate().granted_class.as_str(),
    }))
}

/// `GET`/`HEAD /api/hello` — lightweight readiness handshake.
pub(crate) async fn api_hello() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "engine": "pmetal",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

/// `POST /v1/systemone` (or `/v1/decisions`) on a server whose model is not a decision model.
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
        metrics: DecisionMetrics::default(),
    });
    let router = Router::new()
        .route("/health", axum::routing::get(crate::routes::health))
        .route("/api/hello", axum::routing::get(api_hello).head(api_hello))
        .route("/v1/models", axum::routing::get(list_models))
        .route("/v1/metrics", axum::routing::get(decision_metrics))
        .route("/v1/systemone", axum::routing::post(systemone))
        .route("/v1/decisions", axum::routing::post(systemone))
        .route("/systemone", axum::routing::post(systemone))
        .route("/decisions", axum::routing::post(systemone));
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
    tracing::info!(
        "Decision API available at http://{}/v1/systemone (aliases: /v1/decisions, /systemone, /decisions)",
        addr
    );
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

    #[test]
    fn normalize_systemone_request_fills_optional_model_state_and_input_alias() {
        // Minimal payload omitting both `model` and `state`.
        let raw = json!({
            "questions": {"route": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}
        });
        let (norm, mode) = normalize_systemone_request(raw, "clef-default", None).unwrap();
        assert_eq!(norm["model"], "clef-default");
        assert_eq!(norm["state"], "");
        assert_eq!(mode, ConfidenceMode::MaxProb);
        assert!(pmetal_models::decision::systemone::validate_request(&norm).is_ok());

        // `input` alias maps to `state` and `confidence_mode` is extracted and stripped.
        let with_input = json!({
            "input": {"prompt": "route me"},
            "confidence_mode": "entropy",
            "questions": {"q": {"type": "noul"}}
        });
        let (norm2, mode2) = normalize_systemone_request(with_input, "clef-default", None).unwrap();
        assert_eq!(norm2["state"], json!({"prompt": "route me"}));
        assert!(norm2.get("input").is_none());
        assert!(norm2.get("confidence_mode").is_none());
        assert_eq!(mode2, ConfidenceMode::Entropy);
        assert!(pmetal_models::decision::systemone::validate_request(&norm2).is_ok());

        // Header fallback for confidence_mode works when body omits it.
        let minimal = json!({"questions": {"q": {"type": "noul"}}});
        let (_, mode3) =
            normalize_systemone_request(minimal, "clef-default", Some("entropy")).unwrap();
        assert_eq!(mode3, ConfidenceMode::Entropy);
    }

    #[test]
    fn normalized_entropy_confidence_matches_shannon_formula() {
        // Uniform over K=2 or K=4 => 0.0 confidence.
        assert!((normalized_entropy_confidence(&[0.5, 0.5]) - 0.0).abs() < 1e-9);
        assert!((normalized_entropy_confidence(&[0.25, 0.25, 0.25, 0.25]) - 0.0).abs() < 1e-9);
        // Certainty => 1.0 confidence.
        assert!((normalized_entropy_confidence(&[1.0, 0.0, 0.0]) - 1.0).abs() < 1e-9);
        // Peaked distribution lies strictly between 0 and 1.
        let peaked = normalized_entropy_confidence(&[0.9, 0.1]);
        assert!(peaked > 0.5 && peaked < 0.6, "got {peaked}");
    }

    #[test]
    fn enrich_systemone_response_adds_entropy_confidence_and_contract_metadata() {
        let cert = ExactnessCertificate::certify(
            ServingEngineKind::DecisionClef,
            SamplingModeClass::Greedy,
            ProvenanceTaint::NONE,
            None,
        );
        let mut resp = json!({
            "model": "clef-1",
            "answers": {
                "route": {
                    "type": "choice",
                    "choice": "fast",
                    "confidence": 0.5,
                    "probabilities": {"fast": 0.5, "deep": 0.5}
                },
                "flag": {
                    "type": "noul",
                    "noul": 1.0
                }
            },
            "usage": {"input_tokens": 12, "output_tokens": 0}
        });

        // Default MaxProb keeps Clef's max(p) in `confidence` and adds `entropy_confidence`.
        let mut resp_max = resp.clone();
        enrich_systemone_response(&mut resp_max, ConfidenceMode::MaxProb, &cert);
        assert_eq!(resp_max["answers"]["route"]["confidence"], 0.5);
        assert_eq!(resp_max["answers"]["route"]["entropy_confidence"], 0.0);
        assert_eq!(resp_max["answers"]["flag"]["entropy_confidence"], 1.0);
        assert_eq!(
            resp_max["pmetal_contract"]["exactness"],
            "seed_path_invariant"
        );
        assert_eq!(resp_max["pmetal_contract"]["engine"], "decision-clef");

        // Entropy mode promotes normalized Shannon certainty into `confidence`.
        enrich_systemone_response(&mut resp, ConfidenceMode::Entropy, &cert);
        assert_eq!(resp["answers"]["route"]["confidence"], 0.0);
        assert_eq!(resp["answers"]["route"]["entropy_confidence"], 0.0);
    }
}
