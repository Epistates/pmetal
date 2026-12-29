//! Ollama-compatible HTTP API (`/api/*` and `/ollama/api/*`).
//!
//! Enables drop-in compatibility with OpenWebUI, Continue, Zed, LangChain, and
//! Ollama CLI tooling while running natively on PMetal's Rust/Axum engine with
//! continuous batching, prefix caching, adaptive speculative decoding, and
//! hot-registered LoRA adapters.
//!
//! # Supported Endpoints (mounted under both `/api/*` and `/ollama/api/*`)
//!
//! - `GET  /api/version`  — server version
//! - `GET  /api/tags`     — list served base model + registered LoRA adapters
//! - `GET  /api/ps`       — currently loaded resident model & Metal memory usage
//! - `POST /api/show`     — model metadata and capabilities
//! - `POST /api/chat`     — chat completion (NDJSON streaming or single JSON)
//! - `POST /api/generate` — raw text completion (NDJSON streaming or single JSON)

use crate::assemble::{ChoiceEvent, Piece};
use crate::engine::RequestMetrics;
use crate::error::ServeError;
use crate::extract::ApiJson;
use crate::generate;
use crate::request::{SamplingRequest, resolve_stop_sequences};
use crate::routes::AppState;
use crate::tools::{ParsedCall, ToolChoice, ToolPlan};
use crate::types::{ChatMessage, JsonSchemaSpec, ResponseFormat};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use chrono::Utc;
use futures::StreamExt;
use pmetal_data::chat_templates::{ChatTemplateKwargs, ToolDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

/// Maximum simultaneous Ollama model downloads (`POST /api/pull`).
pub const MAX_CONCURRENT_PULLS: usize = 2;

// ────────────────────────────────────────────────────────────────────────────
// Request & response wire types (Ollama API schema)
// ────────────────────────────────────────────────────────────────────────────

/// Sampling overrides nested under `options` in Ollama chat/generate requests.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct OllamaOptions {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub num_predict: Option<i64>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
}

impl OllamaOptions {
    /// Map Ollama's `num_predict` to `max_tokens`:
    /// - `Some(n)` with `n > 0`: exact cap `Some(n as usize)`.
    /// - `Some(-1)` (infinite) or `Some(-2)` (fill context): remaining context room.
    /// - `None` or `Some(0)`: server default.
    fn max_tokens(&self, context_room: usize) -> Option<usize> {
        match self.num_predict {
            Some(n) if n > 0 => Some(n as usize),
            Some(-1) | Some(-2) if context_room > 0 => Some(context_room),
            _ => None,
        }
    }

    fn to_sampling_request(&self, context_room: usize) -> SamplingRequest<'static> {
        SamplingRequest {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            max_tokens: self.max_tokens(context_room),
            repetition_penalty: self.repeat_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            logit_bias: None,
            logprobs_top_n: None,
            prompt_logprobs_top_n: None,
            thinking_budget: None,
        }
    }
}

/// Incoming Ollama tool call attached to an assistant history message.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaToolCallIn {
    #[serde(default)]
    pub id: Option<String>,
    pub function: OllamaToolFunctionIn,
}

/// Incoming function invocation inside [`OllamaToolCallIn`].
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaToolFunctionIn {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// Ollama chat message.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub images: Option<Vec<String>>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OllamaToolCallIn>>,
}

/// `POST /api/chat` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaChatRequest {
    pub model: String,
    pub messages: Vec<OllamaMessage>,
    #[serde(default = "default_stream_true")]
    pub stream: bool,
    #[serde(default)]
    pub options: Option<OllamaOptions>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub format: Option<Value>,
    #[serde(default)]
    pub keep_alive: Option<Value>,
}

/// `POST /api/generate` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaGenerateRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default = "default_stream_true")]
    pub stream: bool,
    #[serde(default)]
    pub raw: bool,
    #[serde(default)]
    pub options: Option<OllamaOptions>,
    #[serde(default)]
    pub images: Option<Vec<String>>,
    #[serde(default)]
    pub format: Option<Value>,
    #[serde(default)]
    pub keep_alive: Option<Value>,
}

/// Parse Ollama's `format` field (`"json"` or a JSON Schema object) into a
/// [`ResponseFormat`].
pub(crate) fn parse_ollama_format(
    format: Option<&Value>,
) -> Result<Option<ResponseFormat>, ServeError> {
    let Some(val) = format else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::String(s) if s.trim().is_empty() => Ok(None),
        Value::String(s) if s.trim().eq_ignore_ascii_case("json") => {
            Ok(Some(ResponseFormat::JsonObject))
        }
        Value::Object(_) => Ok(Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: "ollama_format".to_owned(),
                description: None,
                schema: Some(val.clone()),
                strict: Some(true),
            },
        })),
        other => Err(ServeError::invalid(
            "format",
            format!(
                "unsupported `format` value {other}; expected \"json\" or a JSON schema object"
            ),
        )),
    }
}

/// Return `true` when Ollama's `keep_alive` asks for immediate unload (`0`,
/// `0.0`, `"0"`, `"0s"`, `"0m"`, `"0h"`).
pub(crate) fn is_zero_keep_alive(keep_alive: Option<&Value>) -> bool {
    match keep_alive {
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v == 0.0),
        Some(Value::String(s)) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "0s" | "0m" | "0h" | "0ms"
        ),
        _ => false,
    }
}

fn ollama_message_to_chat(m: &OllamaMessage) -> ChatMessage {
    let mut msg = ChatMessage::text(m.role.clone(), m.content.clone());
    msg.reasoning_content = m.thinking.clone();
    msg.tool_call_id = m.tool_name.clone();
    if let Some(images) = m.images.as_ref().filter(|v| !v.is_empty()) {
        let mut parts = Vec::with_capacity(images.len() + 1);
        if !m.content.is_empty() {
            parts.push(json!({ "type": "text", "text": m.content }));
        }
        for raw in images {
            let trimmed = raw.trim();
            let url = if trimmed.starts_with("data:") {
                trimmed.to_owned()
            } else {
                format!("data:image/png;base64,{trimmed}")
            };
            parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
        }
        msg.parts = Some(parts);
    }
    if let Some(calls) = m.tool_calls.as_ref().filter(|v| !v.is_empty()) {
        msg.tool_calls = Some(
            calls
                .iter()
                .map(|c| pmetal_data::chat_templates::ToolCall {
                    id: c.id.clone(),
                    tool_type: "function".to_owned(),
                    function: pmetal_data::chat_templates::FunctionCall {
                        name: c.function.name.clone(),
                        arguments: c.function.arguments.clone(),
                    },
                })
                .collect(),
        );
    }
    msg
}

/// `POST /api/show` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaShowRequest {
    #[serde(alias = "name")]
    pub model: String,
}

fn default_stream_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
struct OllamaToolCallOut {
    function: OllamaToolFunctionOut,
}

#[derive(Debug, Clone, Serialize)]
struct OllamaToolFunctionOut {
    name: String,
    arguments: Value,
}

fn format_tool_calls(calls: &[ParsedCall]) -> Vec<OllamaToolCallOut> {
    calls
        .iter()
        .map(|call| {
            let arguments = serde_json::from_str::<Value>(&call.arguments)
                .unwrap_or_else(|_| Value::String(call.arguments.clone()));
            OllamaToolCallOut {
                function: OllamaToolFunctionOut {
                    name: call.name.clone(),
                    arguments,
                },
            }
        })
        .collect()
}

fn map_done_reason(reason: &str) -> &'static str {
    match reason {
        "length" => "length",
        "tool_calls" => "tool_call",
        _ => "stop",
    }
}

struct OllamaDone<'a> {
    model: &'a str,
    prompt_tokens: usize,
    started: Instant,
    finish_reason: &'a str,
    completion_tokens: usize,
    metrics: Option<&'a RequestMetrics>,
}

fn ollama_done_body(
    done: OllamaDone<'_>,
    payload_key: &str,
    payload_val: Value,
    thinking: Option<&str>,
) -> Value {
    let total_ns = done.started.elapsed().as_nanos() as u64;
    let eval_ns = done
        .metrics
        .map(|m| ((m.total_latency_ms - m.first_token_latency_ms).max(0.0) * 1e6) as u64)
        .unwrap_or(total_ns);
    let mut body = json!({
        "model": done.model,
        "created_at": Utc::now().to_rfc3339(),
        "done": true,
        "done_reason": map_done_reason(done.finish_reason),
        "total_duration": total_ns,
        "load_duration": 0u64,
        "prompt_eval_count": done.prompt_tokens,
        "prompt_eval_duration": total_ns.saturating_sub(eval_ns),
        "eval_count": done.completion_tokens,
        "eval_duration": eval_ns,
    });
    body[payload_key] = payload_val;
    if let Some(t) = thinking.filter(|s| !s.is_empty()) {
        body["thinking"] = json!(t);
    }
    body
}

fn ndjson_response(
    stream: impl futures::Stream<Item = Result<String, std::io::Error>> + Send + 'static,
) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(stream))
        .expect("valid ndjson response")
}

// ────────────────────────────────────────────────────────────────────────────
// Discovery & status handlers
// ────────────────────────────────────────────────────────────────────────────

/// `GET /api/version` & `GET /ollama/api/version`
pub async fn version() -> impl IntoResponse {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

/// `GET /api/tags` & `GET /ollama/api/tags`
pub async fn tags(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut models = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let now = Utc::now().to_rfc3339();
    let push_engine = |models: &mut Vec<Value>,
                       seen: &mut std::collections::HashSet<String>,
                       id: &str,
                       engine: &crate::engine::InferenceEngine| {
        if seen.insert(id.to_owned()) {
            let meta = engine.model_metadata();
            models.push(json!({
                "name": id,
                "model": id,
                "modified_at": now,
                "size": meta.model_size_bytes,
                "digest": format!("pmetal:{id}"),
                "details": {
                    "format": "mlx",
                    "family": meta.family,
                    "parameter_size": meta.parameter_size,
                    "quantization_level": meta.quantization_level,
                }
            }));
        }
    };
    if let Ok(engine) = state.llm() {
        push_engine(&mut models, &mut seen, engine.model_id(), engine);
        let meta = engine.model_metadata();
        let adapters = state.adapters.list();
        let adapter_sizes: Vec<u64> = if adapters.is_empty() {
            Vec::new()
        } else {
            let paths: Vec<std::path::PathBuf> = adapters.iter().map(|a| a.path.clone()).collect();
            tokio::task::spawn_blocking(move || {
                paths
                    .iter()
                    .map(|path| model_footprint_bytes(path))
                    .collect()
            })
            .await
            .unwrap_or_else(|_| vec![0u64; adapters.len()])
        };
        for (adapter, size_bytes) in adapters.into_iter().zip(adapter_sizes) {
            if seen.insert(adapter.name.clone()) {
                models.push(json!({
                    "name": adapter.name,
                    "model": adapter.name,
                    "modified_at": now,
                    "size": size_bytes,
                    "digest": format!("pmetal-adapter:{}", adapter.name),
                    "details": {
                        "parent_model": adapter.base_model,
                        "format": "lora",
                        "family": meta.family,
                        "parameter_size": format!("r={}", adapter.rank.unwrap_or(0)),
                        "quantization_level": "adapter",
                    }
                }));
            }
        }
    }
    for (id, engine) in state.llm_pool.list_loaded() {
        push_engine(&mut models, &mut seen, &id, &engine);
    }
    if state.llm_pool.has_loader() {
        let cached_models = tokio::task::spawn_blocking(|| {
            pmetal_hub::list_cached_models()
                .into_iter()
                .map(|cached| {
                    let size = model_footprint_bytes(&cached.snapshot);
                    (cached.repo_id, size)
                })
                .collect::<Vec<_>>()
        })
        .await
        .unwrap_or_default();
        for (repo_id, size_bytes) in cached_models {
            if seen.insert(repo_id.clone()) {
                models.push(json!({
                    "name": repo_id,
                    "model": repo_id,
                    "modified_at": now,
                    "size": size_bytes,
                    "digest": format!("pmetal-cached:{repo_id}"),
                    "details": {
                        "format": "mlx",
                        "family": "llm",
                        "parameter_size": "",
                        "quantization_level": "",
                    }
                }));
            }
        }
    }
    for remote in state.peers.advertised_models() {
        if seen.insert(remote.id.clone()) {
            models.push(json!({
                "name": remote.id,
                "model": remote.id,
                "modified_at": now,
                "size": 0u64,
                "digest": format!("pmetal-lan:{}", remote.id),
                "details": {
                    "format": "lan",
                    "family": remote.owned_by,
                    "parameter_size": "",
                    "quantization_level": "",
                }
            }));
        }
    }
    Json(json!({ "models": models }))
}

/// Measure a cached model or adapter's on-disk footprint in bytes.
fn model_footprint_bytes(path: &std::path::Path) -> u64 {
    pmetal_hub::local::dir_size(path)
}

/// `GET /api/ps` & `GET /ollama/api/ps`
pub async fn ps(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut models = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |id: &str, engine: &crate::engine::InferenceEngine| {
        if seen.insert(id.to_owned()) {
            let meta = engine.model_metadata();
            let size_bytes = meta.model_size_bytes;
            models.push(json!({
                "name": id,
                "model": id,
                "size": size_bytes,
                "size_vram": size_bytes,
                "digest": format!("pmetal:{id}"),
                "details": {
                    "format": "mlx",
                    "family": meta.family,
                    "parameter_size": meta.parameter_size,
                    "quantization_level": meta.quantization_level,
                }
            }));
        }
    };
    if let Ok(engine) = state.llm() {
        push(engine.model_id(), engine);
    }
    for (id, engine) in state.llm_pool.list_loaded() {
        push(&id, &engine);
    }
    Json(json!({ "models": models }))
}

/// `POST /api/show` & `POST /ollama/api/show`
pub async fn show(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaShowRequest>,
) -> Result<impl IntoResponse, ServeError> {
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    let meta = engine.model_metadata();
    let mut capabilities = vec!["completion", "tools"];
    if meta.has_thinking {
        capabilities.push("thinking");
    }
    if meta.has_vision {
        capabilities.push("vision");
    }
    Ok(Json(json!({
        "modelfile": format!("FROM {}", resolved.model_id),
        "parameters": "",
        "template": "",
        "details": {
            "format": "mlx",
            "family": meta.family,
            "parameter_size": meta.parameter_size,
            "quantization_level": meta.quantization_level,
            "parent_model": engine.model_id(),
        },
        "model_info": {
            "general.architecture": meta.architecture,
            "general.context_length": engine.room_after(0).unwrap_or(0),
            "general.load_duration_ns": meta.load_duration_ns,
        },
        "capabilities": capabilities,
    })))
}

// ────────────────────────────────────────────────────────────────────────────
// Chat & raw generation handlers
// ────────────────────────────────────────────────────────────────────────────

/// Verify that a caller requesting immediate model unload (`keep_alive: 0`)
/// satisfies admin authorization (and carries `ApiKeyScope::ADMIN` when a
/// scoped key authenticated the request).
fn check_keep_alive_unload(
    state: &AppState,
    headers: &HeaderMap,
    auth: Option<&crate::auth_scope::AuthenticatedKey>,
) -> Result<(), ServeError> {
    state.security.check_admin(headers)?;
    if let Some(caller) = auth
        && !caller
            .scopes
            .contains(crate::auth_scope::ApiKeyScope::ADMIN)
    {
        return Err(ServeError::Unauthorized(
            "Admin API key required to unload a model via keep_alive=0.".into(),
        ));
    }
    Ok(())
}

/// `POST /api/chat` & `POST /ollama/api/chat`
pub async fn chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    crate::auth_scope::MaybeAuth(auth): crate::auth_scope::MaybeAuth,
    ApiJson(req): ApiJson<OllamaChatRequest>,
) -> Result<Response, ServeError> {
    let unload_after = is_zero_keep_alive(req.keep_alive.as_ref());
    if unload_after {
        check_keep_alive_unload(&state, &headers, auth.as_ref())?;
    }
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    let served_model = resolved.model_id;
    let permit = state.try_acquire_request_permit()?;

    if req.messages.is_empty() {
        return Err(ServeError::invalid(
            "messages",
            "`messages` must contain at least one message",
        ));
    }

    let messages: Vec<ChatMessage> = req.messages.iter().map(ollama_message_to_chat).collect();
    let response_format = parse_ollama_format(req.format.as_ref())?;

    let tool_plan = match req.tools {
        Some(tools) if !tools.is_empty() => {
            ToolPlan::new(tools, ToolChoice::Auto, false, engine.tool_format())
                .map_err(|msg| ServeError::invalid("tools", msg))?
        }
        _ => ToolPlan::none(),
    };

    let mut kwargs = ChatTemplateKwargs::new();
    if let Some(think) = req.think {
        kwargs.set(ChatTemplateKwargs::ENABLE_THINKING, think);
    }

    let opts = req.options.unwrap_or_default();
    let stops = resolve_stop_sequences(opts.stop.as_deref(), None, &engine)?;
    let sampling = opts.to_sampling_request(engine.room_after(0).unwrap_or(0));

    let mut prepared = generate::prepare(
        &engine,
        &messages,
        &tool_plan,
        &kwargs,
        &sampling,
        &stops,
        response_format.as_ref(),
        resolved.adapter,
    )
    .await?;
    prepared
        .prompt
        .set_cache_salt(state.derive_cache_salt(&headers, auth.as_ref()));
    let cache_why_slot = prepared.prompt.attach_cache_why();
    let prompt_tokens = prepared.prompt.input_ids.len();
    let event_stream = generate::start_choice(
        &state,
        &engine,
        &prepared.prompt,
        &prepared.params,
        Some(&tool_plan),
        false,
    )?;
    let started = Instant::now();

    if !req.stream {
        let collected = generate::collect(event_stream).await?;
        drop(permit);
        drop(engine);
        if unload_after {
            let _ = state.unload_model(&served_model).await;
        }
        let cache_why = crate::routes::record_cache_why_slot(&state.telemetry, &cache_why_slot);
        let mut message = json!({
            "role": "assistant",
            "content": collected.content,
        });
        if !collected.reasoning.is_empty() {
            message["thinking"] = json!(collected.reasoning);
        }
        if !collected.tool_calls.is_empty() {
            message["tool_calls"] = json!(format_tool_calls(&collected.tool_calls));
        }
        let body = ollama_done_body(
            OllamaDone {
                model: &served_model,
                prompt_tokens,
                started,
                finish_reason: collected.finish_reason(),
                completion_tokens: collected.completion_tokens(),
                metrics: collected.done.as_ref().and_then(|d| d.metrics.as_ref()),
            },
            "message",
            message,
            None,
        );
        let mut response = Json(body).into_response();
        crate::routes::attach_cache_why_header(&mut response, cache_why);
        return Ok(response);
    }

    Ok(ndjson_response(async_stream_ndjson(
        NdjsonStreamMeta {
            mode: OllamaStreamMode::Chat,
            model: served_model,
            prompt_tokens,
            started,
            permit,
            app_state: Arc::clone(&state),
            cache_why_slot,
            unload_after,
        },
        event_stream,
    )))
}

/// `POST /api/generate` & `POST /ollama/api/generate`
pub async fn generate_text(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    crate::auth_scope::MaybeAuth(auth): crate::auth_scope::MaybeAuth,
    ApiJson(req): ApiJson<OllamaGenerateRequest>,
) -> Result<Response, ServeError> {
    let unload_after = is_zero_keep_alive(req.keep_alive.as_ref());
    if unload_after {
        check_keep_alive_unload(&state, &headers, auth.as_ref())?;
    }
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    let served_model = resolved.model_id;
    let permit = state.try_acquire_request_permit()?;

    if req.prompt.is_empty() {
        return Err(ServeError::invalid("prompt", "`prompt` must not be empty"));
    }

    let opts = req.options.unwrap_or_default();
    let stops = resolve_stop_sequences(opts.stop.as_deref(), None, &engine)?;
    let sampling = opts.to_sampling_request(engine.room_after(0).unwrap_or(0));
    let response_format = parse_ollama_format(req.format.as_ref())?;

    let mut prepared = if req.raw {
        let ids = engine.tokenize(&req.prompt)?;
        generate::prepare_raw(&engine, ids, &sampling, &stops, resolved.adapter)?
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = req.system.as_deref()
            && !sys.is_empty()
        {
            msgs.push(ChatMessage::text("system", sys));
        }
        let user_msg = ollama_message_to_chat(&OllamaMessage {
            role: "user".to_owned(),
            content: req.prompt.clone(),
            thinking: None,
            tool_name: None,
            images: req.images.clone(),
            tool_calls: None,
        });
        msgs.push(user_msg);
        let plan = ToolPlan::none();
        generate::prepare(
            &engine,
            &msgs,
            &plan,
            &ChatTemplateKwargs::new(),
            &sampling,
            &stops,
            response_format.as_ref(),
            resolved.adapter,
        )
        .await?
    };

    prepared
        .prompt
        .set_cache_salt(state.derive_cache_salt(&headers, auth.as_ref()));
    let cache_why_slot = prepared.prompt.attach_cache_why();
    let prompt_tokens = prepared.prompt.input_ids.len();
    let event_stream = generate::start_choice(
        &state,
        &engine,
        &prepared.prompt,
        &prepared.params,
        None,
        false,
    )?;
    let started = Instant::now();

    if !req.stream {
        let collected = generate::collect(event_stream).await?;
        drop(permit);
        drop(engine);
        if unload_after {
            let _ = state.unload_model(&served_model).await;
        }
        let cache_why = crate::routes::record_cache_why_slot(&state.telemetry, &cache_why_slot);
        let body = ollama_done_body(
            OllamaDone {
                model: &served_model,
                prompt_tokens,
                started,
                finish_reason: collected.finish_reason(),
                completion_tokens: collected.completion_tokens(),
                metrics: collected.done.as_ref().and_then(|d| d.metrics.as_ref()),
            },
            "response",
            json!(collected.content),
            Some(&collected.reasoning),
        );
        let mut response = Json(body).into_response();
        crate::routes::attach_cache_why_header(&mut response, cache_why);
        return Ok(response);
    }

    Ok(ndjson_response(async_stream_ndjson(
        NdjsonStreamMeta {
            mode: OllamaStreamMode::Generate,
            model: served_model,
            prompt_tokens,
            started,
            permit,
            app_state: Arc::clone(&state),
            cache_why_slot,
            unload_after,
        },
        event_stream,
    )))
}

#[derive(Clone, Copy)]
enum OllamaStreamMode {
    Chat,
    Generate,
}

fn ndjson_line(value: &Value) -> Result<String, std::io::Error> {
    let mut line = serde_json::to_string(value)
        .map_err(|e| std::io::Error::other(format!("json encode: {e}")))?;
    line.push('\n');
    Ok(line)
}

struct NdjsonStreamMeta {
    mode: OllamaStreamMode,
    model: String,
    prompt_tokens: usize,
    started: Instant,
    permit: tokio::sync::OwnedSemaphorePermit,
    app_state: Arc<AppState>,
    cache_why_slot: Arc<std::sync::atomic::AtomicU8>,
    unload_after: bool,
}

fn async_stream_ndjson(
    meta: NdjsonStreamMeta,
    events: impl futures::Stream<Item = ChoiceEvent> + Send + 'static,
) -> impl futures::Stream<Item = Result<String, std::io::Error>> + Send + 'static {
    let mode = meta.mode;
    let unload_after = meta.unload_after;
    let state = (
        Box::pin(events),
        meta.model,
        meta.prompt_tokens,
        meta.started,
        Some(meta.permit),
        meta.app_state,
        meta.cache_why_slot,
        std::collections::HashMap::<usize, (String, String)>::new(),
        false,
    );
    futures::stream::unfold(
        state,
        move |(
            mut events,
            model,
            prompt_tokens,
            started,
            permit,
            app_state,
            cache_why_slot,
            mut in_flight_calls,
            done,
        )| async move {
            if done {
                return None;
            }
            while let Some(ev) = events.next().await {
                let line = match (mode, ev) {
                    (OllamaStreamMode::Chat, ChoiceEvent::Piece(Piece::Reasoning(thinking))) => {
                        ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": { "role": "assistant", "content": "", "thinking": thinking },
                            "done": false,
                        }))
                    }
                    (OllamaStreamMode::Chat, ChoiceEvent::Piece(Piece::Content { text, .. })) => {
                        ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": { "role": "assistant", "content": text },
                            "done": false,
                        }))
                    }
                    (OllamaStreamMode::Chat, ChoiceEvent::Piece(Piece::ToolCall(call))) => {
                        ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": format_tool_calls(&[call]),
                            },
                            "done": false,
                        }))
                    }
                    (
                        OllamaStreamMode::Chat,
                        ChoiceEvent::Piece(Piece::ToolCallStart { index, name }),
                    ) => {
                        in_flight_calls.insert(index, (name, String::new()));
                        continue;
                    }
                    (
                        OllamaStreamMode::Chat,
                        ChoiceEvent::Piece(Piece::ToolCallArgDelta { index, delta }),
                    ) => {
                        if let Some((_, args)) = in_flight_calls.get_mut(&index) {
                            args.push_str(&delta);
                        }
                        continue;
                    }
                    (OllamaStreamMode::Chat, ChoiceEvent::Piece(Piece::ToolCallEnd { index })) => {
                        let Some((name, arguments)) = in_flight_calls.remove(&index) else {
                            continue;
                        };
                        let arguments = if arguments.is_empty() {
                            "{}".to_string()
                        } else {
                            arguments
                        };
                        let call = crate::tools::ParsedCall { name, arguments };
                        ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": format_tool_calls(&[call]),
                            },
                            "done": false,
                        }))
                    }
                    (
                        OllamaStreamMode::Generate,
                        ChoiceEvent::Piece(Piece::Reasoning(thinking)),
                    ) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "response": "",
                        "thinking": thinking,
                        "done": false,
                    })),
                    (
                        OllamaStreamMode::Generate,
                        ChoiceEvent::Piece(Piece::Content { text, .. }),
                    ) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "response": text,
                        "done": false,
                    })),
                    (
                        OllamaStreamMode::Generate,
                        ChoiceEvent::Piece(
                            Piece::ToolCall(_)
                            | Piece::ToolCallStart { .. }
                            | Piece::ToolCallArgDelta { .. }
                            | Piece::ToolCallEnd { .. },
                        ),
                    )
                    | (_, ChoiceEvent::PromptLogprobs(_)) => continue,
                    (mode, ChoiceEvent::Done(fin)) => {
                        drop(permit);
                        crate::routes::record_cache_why_slot(&app_state.telemetry, &cache_why_slot);
                        // `unload_after` was authorized via `check_keep_alive_unload` before starting the stream.
                        if unload_after {
                            let _ = app_state.unload_model(&model).await;
                        }
                        let (payload_key, payload_val) = match mode {
                            OllamaStreamMode::Chat => {
                                ("message", json!({ "role": "assistant", "content": "" }))
                            }
                            OllamaStreamMode::Generate => ("response", json!("")),
                        };
                        let line = ndjson_line(&ollama_done_body(
                            OllamaDone {
                                model: &model,
                                prompt_tokens,
                                started,
                                finish_reason: fin.finish.reason,
                                completion_tokens: fin.finish.completion_tokens,
                                metrics: fin.metrics.as_ref(),
                            },
                            payload_key,
                            payload_val,
                            None,
                        ));
                        return Some((
                            line,
                            (
                                events,
                                model,
                                prompt_tokens,
                                started,
                                None,
                                app_state,
                                cache_why_slot,
                                in_flight_calls,
                                true,
                            ),
                        ));
                    }
                    (_, ChoiceEvent::Failed(fail)) => {
                        drop(permit);
                        crate::routes::record_cache_why_slot(&app_state.telemetry, &cache_why_slot);
                        let msg = match &fail {
                            crate::assemble::Failure::Timeout(secs) => {
                                format!("request timed out after {secs} seconds")
                            }
                            crate::assemble::Failure::Engine(detail) => {
                                tracing::error!("Ollama stream generation failed: {detail}");
                                "internal generation error".to_owned()
                            }
                        };
                        let line = ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "error": msg,
                            "done": true,
                            "done_reason": "error",
                        }));
                        return Some((
                            line,
                            (
                                events,
                                model,
                                prompt_tokens,
                                started,
                                None,
                                app_state,
                                cache_why_slot,
                                in_flight_calls,
                                true,
                            ),
                        ));
                    }
                };
                return Some((
                    line,
                    (
                        events,
                        model,
                        prompt_tokens,
                        started,
                        permit,
                        app_state,
                        cache_why_slot,
                        in_flight_calls,
                        false,
                    ),
                ));
            }
            drop(permit);
            None
        },
    )
}

// ────────────────────────────────────────────────────────────────────────────
// Embeddings, pull & delete
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OllamaEmbedInput {
    Single(String),
    Multiple(Vec<String>),
}

/// `POST /api/embed` request body (and legacy `/api/embeddings` with `prompt`).
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaEmbedRequest {
    pub model: String,
    #[serde(default, alias = "prompt")]
    pub input: Option<OllamaEmbedInput>,
    #[serde(default = "default_truncate_true")]
    pub truncate: bool,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

fn default_truncate_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct OllamaPullRequest {
    #[serde(alias = "name")]
    pub model: String,
    #[serde(default = "default_stream_true")]
    pub stream: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OllamaDeleteRequest {
    #[serde(alias = "name")]
    pub model: String,
}

async fn run_ollama_embed(
    state: &Arc<AppState>,
    req: OllamaEmbedRequest,
) -> Result<(String, Vec<Vec<f32>>, usize, u64), ServeError> {
    let started = Instant::now();
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    let inputs = match req.input {
        Some(OllamaEmbedInput::Single(s)) => vec![crate::types::EmbeddingItem::Text(s)],
        Some(OllamaEmbedInput::Multiple(v)) => v
            .into_iter()
            .map(crate::types::EmbeddingItem::Text)
            .collect(),
        None => {
            return Err(ServeError::invalid(
                "input",
                "`input` (or `prompt`) must be provided",
            ));
        }
    };
    let (vectors, prompt_tokens) = crate::routes::compute_embeddings(
        state,
        &engine,
        resolved.adapter,
        inputs,
        crate::routes::EmbeddingOptions {
            dimensions: req.dimensions,
            truncate: req.truncate,
            ..Default::default()
        },
    )
    .await?;
    Ok((
        resolved.model_id,
        vectors,
        prompt_tokens,
        started.elapsed().as_nanos() as u64,
    ))
}

/// `POST /api/embed` & `POST /ollama/api/embed`
pub async fn embed(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaEmbedRequest>,
) -> Result<impl IntoResponse, ServeError> {
    let (model, embeddings, prompt_eval_count, total_duration) =
        run_ollama_embed(&state, req).await?;
    Ok(Json(json!({
        "model": model,
        "embeddings": embeddings,
        "total_duration": total_duration,
        "load_duration": 0u64,
        "prompt_eval_count": prompt_eval_count,
    })))
}

/// Select the first embedding vector for legacy `/api/embeddings` responses.
fn first_embedding(embeddings: Vec<Vec<f32>>) -> Vec<f32> {
    embeddings.into_iter().next().unwrap_or_default()
}

/// `POST /api/embeddings` & `POST /ollama/api/embeddings` (legacy single-vector shape)
pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaEmbedRequest>,
) -> Result<impl IntoResponse, ServeError> {
    let (_, embeddings, _, _) = run_ollama_embed(&state, req).await?;
    let embedding = first_embedding(embeddings);
    Ok(Json(json!({ "embedding": embedding })))
}

fn validate_pull_repo_id(model: &str) -> Result<String, ServeError> {
    let trimmed = model.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed.contains("..")
        || trimmed.contains('\0')
        || trimmed.starts_with('/')
    {
        return Err(ServeError::invalid(
            "model",
            "`model` must be a valid repository identifier",
        ));
    }
    Ok(trimmed.to_owned())
}

/// NDJSON stream for `POST /api/pull` that cancels and aborts the underlying
/// download task (and releases its concurrency permit) immediately when the
/// client disconnects or drops the response body.
struct CancellablePullStream {
    rx: tokio::sync::mpsc::Receiver<Result<String, std::io::Error>>,
    cancel_tx: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl futures::Stream for CancellablePullStream {
    type Item = Result<String, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.rx).poll_recv(cx)
    }
}

impl Drop for CancellablePullStream {
    fn drop(&mut self) {
        if let Some(tx) = self.cancel_tx.take() {
            let _ = tx.send(());
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// `POST /api/pull` & `POST /ollama/api/pull`
pub async fn pull(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ApiJson(req): ApiJson<OllamaPullRequest>,
) -> Result<Response, ServeError> {
    state.security.check_admin(&headers)?;
    let repo_id = validate_pull_repo_id(&req.model)?;
    let permit = Arc::clone(&state.pull_permits)
        .try_acquire_owned()
        .map_err(|_| ServeError::Busy)?;
    if !req.stream {
        let _permit = permit;
        pmetal_hub::download_model(&repo_id, None, None)
            .await
            .map_err(|e| {
                tracing::warn!(model = %repo_id, error = %e, "Ollama pull failed");
                ServeError::Internal("model pull failed".into())
            })?;
        return Ok(Json(json!({ "status": "success" })).into_response());
    }
    let stream = async_stream_pull(repo_id, permit, |id| async move {
        pmetal_hub::download_model(&id, None, None)
            .await
            .map(|_| ())
            .map_err(|e| e.to_string())
    });
    Ok(ndjson_response(stream))
}

fn async_stream_pull<F, Fut>(
    repo_id: String,
    permit: tokio::sync::OwnedSemaphorePermit,
    downloader: F,
) -> CancellablePullStream
where
    F: FnOnce(String) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<(), String>> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, std::io::Error>>(8);
    let (cancel_tx, mut cancel_rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        let _permit = permit;
        if tx
            .send(ndjson_line(&json!({ "status": "pulling manifest" })))
            .await
            .is_err()
        {
            return;
        }
        tokio::select! {
            biased;
            _ = &mut cancel_rx => {
                tracing::info!(model = %repo_id, "Ollama pull cancelled by client disconnect");
            }
            result = downloader(repo_id.clone()) => {
                match result {
                    Ok(()) => {
                        let _ = tx.send(ndjson_line(&json!({ "status": "success" }))).await;
                    }
                    Err(err) => {
                        tracing::warn!(model = %repo_id, error = %err, "Ollama pull failed");
                        let _ = tx
                            .send(ndjson_line(&json!({ "error": "model pull failed" })))
                            .await;
                    }
                }
            }
        }
    });
    CancellablePullStream {
        rx,
        cancel_tx: Some(cancel_tx),
        task: Some(task),
    }
}

/// `DELETE /api/delete` & `DELETE /ollama/api/delete`
pub async fn delete_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ApiJson(req): ApiJson<OllamaDeleteRequest>,
) -> Result<impl IntoResponse, ServeError> {
    state.security.check_admin(&headers)?;
    let model = req.model.trim();
    if model.is_empty() {
        return Err(ServeError::invalid("model", "`model` must not be empty"));
    }
    let unloaded = state.unload_model(model).await;
    let model_owned = model.to_owned();
    let evicted = match tokio::task::spawn_blocking(move || pmetal_hub::evict_model(&model_owned))
        .await
    {
        Ok(Ok(())) => true,
        Ok(Err(err)) => {
            tracing::warn!(model = %model, error = %err, "Ollama delete cache eviction skipped/failed");
            false
        }
        Err(err) => {
            tracing::warn!(model = %model, error = %err, "Ollama delete cache eviction task failed");
            false
        }
    };
    if unloaded || evicted {
        Ok(StatusCode::OK)
    } else {
        Err(ServeError::ModelNotFound(model.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ServeConfig;

    #[tokio::test]
    async fn cancellable_pull_stream_redacts_internal_errors_and_releases_permit_on_drop() {
        let sem = Arc::new(tokio::sync::Semaphore::new(1));

        // 1. Error redaction: internal token/path details never appear in NDJSON output.
        let permit = Arc::clone(&sem).try_acquire_owned().unwrap();
        let mut err_stream = async_stream_pull("org/model".into(), permit, |_| async {
            Err("secret internal fs error at /Users/private/token=hf_12345".to_owned())
        });
        let first = err_stream.next().await.unwrap().unwrap();
        assert!(first.contains("pulling manifest"));
        let second = err_stream.next().await.unwrap().unwrap();
        assert!(second.contains("model pull failed"), "{second}");
        assert!(
            !second.contains("hf_12345"),
            "internal error leaked: {second}"
        );
        assert!(!second.contains("/Users/private"), "path leaked: {second}");
        drop(err_stream);
        assert_eq!(sem.available_permits(), 1);

        // 2. Dropping the stream mid-flight cancels the task and releases the permit.
        let permit2 = Arc::clone(&sem).try_acquire_owned().unwrap();
        assert_eq!(sem.available_permits(), 0);
        let mut pending_stream = async_stream_pull("org/slow".into(), permit2, |_| async {
            std::future::pending::<Result<(), String>>().await
        });
        let _ = pending_stream.next().await.unwrap().unwrap();
        drop(pending_stream);
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn ollama_pull_and_delete_refuse_unauth_remote_and_keyless_cross_origin() {
        let remote_cfg = ServeConfig::builder().host("0.0.0.0").port(8080).build();
        let remote_router =
            crate::server::build_router_for(crate::models::ServedModels::default(), &remote_cfg);
        for (method, path) in [("POST", "/api/pull"), ("DELETE", "/api/delete")] {
            let req = axum::http::Request::builder()
                .method(method)
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"model":"org/test"}"#))
                .unwrap();
            let resp = tower::ServiceExt::oneshot(remote_router.clone(), req)
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {path} must reject unauthenticated remote"
            );
        }

        // Key-less loopback with cross-origin header refused even with --cors-origin *.
        let loopback_cfg = ServeConfig::builder()
            .host("127.0.0.1")
            .port(8080)
            .cors_allowed_origins(vec!["*".into()])
            .build();
        let loopback_router =
            crate::server::build_router_for(crate::models::ServedModels::default(), &loopback_cfg);
        for (method, path) in [("POST", "/api/pull"), ("DELETE", "/api/delete")] {
            let req = axum::http::Request::builder()
                .method(method)
                .uri(path)
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::ORIGIN, "https://evil.example")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"model":"org/test"}"#))
                .unwrap();
            let resp = tower::ServiceExt::oneshot(loopback_router.clone(), req)
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {path} must reject key-less cross-origin"
            );
        }
    }

    #[tokio::test]
    async fn ollama_keep_alive_zero_requires_admin() {
        let remote_cfg = ServeConfig::builder().host("0.0.0.0").port(8080).build();
        let remote_router =
            crate::server::build_router_for(crate::models::ServedModels::default(), &remote_cfg);
        for (path, body) in [
            (
                "/api/chat",
                r#"{"model":"org/test","messages":[{"role":"user","content":"hi"}],"keep_alive":0}"#,
            ),
            (
                "/api/generate",
                r#"{"model":"org/test","prompt":"hi","keep_alive":"0s"}"#,
            ),
        ] {
            let req = axum::http::Request::builder()
                .method("POST")
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap();
            let resp = tower::ServiceExt::oneshot(remote_router.clone(), req)
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{path} keep_alive=0 must reject unauthenticated remote"
            );
        }

        // Scoped non-admin inference key must be rejected on keep_alive=0.
        let scoped_cfg = ServeConfig::builder()
            .host("127.0.0.1")
            .port(8080)
            .api_keys(vec!["sk-infer-only".into()])
            .admin_api_keys(vec!["sk-admin".into()])
            .build();
        let scoped_router =
            crate::server::build_router_for(crate::models::ServedModels::default(), &scoped_cfg);
        let req_non_admin = axum::http::Request::builder()
            .method("POST")
            .uri("/api/chat")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::AUTHORIZATION, "Bearer sk-infer-only")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"model":"org/test","messages":[{"role":"user","content":"hi"}],"keep_alive":0}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(scoped_router.clone(), req_non_admin)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Admin key passes check_keep_alive_unload (reaches model resolution, not 401).
        let req_admin = axum::http::Request::builder()
            .method("POST")
            .uri("/api/chat")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::AUTHORIZATION, "Bearer sk-admin")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"model":"org/test","messages":[{"role":"user","content":"hi"}],"keep_alive":0}"#,
            ))
            .unwrap();
        let resp_admin = tower::ServiceExt::oneshot(scoped_router, req_admin)
            .await
            .unwrap();
        assert_ne!(resp_admin.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn legacy_embeddings_selects_first_vector_not_last() {
        let first = vec![1.0_f32, 2.0, 3.0];
        let second = vec![9.0_f32, 8.0, 7.0];
        assert_eq!(first_embedding(vec![first.clone(), second]), first);
        assert!(first_embedding(Vec::new()).is_empty());
    }

    #[test]
    fn model_footprint_bytes_reports_actual_disk_size() {
        let dir = std::env::temp_dir().join(format!("pmetal-ollama-size-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let file_a = dir.join("model.safetensors");
        let file_b = dir.join("config.json");
        std::fs::write(&file_a, vec![0u8; 384]).unwrap();
        std::fs::write(&file_b, vec![0u8; 128]).unwrap();

        assert_eq!(model_footprint_bytes(&file_a), 384);
        assert_eq!(model_footprint_bytes(&dir), 512);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ollama_format_keep_alive_and_message_parity() {
        assert!(parse_ollama_format(None).unwrap().is_none());
        assert!(matches!(
            parse_ollama_format(Some(&json!("json"))).unwrap(),
            Some(ResponseFormat::JsonObject)
        ));
        assert!(matches!(
            parse_ollama_format(Some(&json!({"type": "object"}))).unwrap(),
            Some(ResponseFormat::JsonSchema { .. })
        ));
        assert!(parse_ollama_format(Some(&json!("xml"))).is_err());

        assert!(is_zero_keep_alive(Some(&json!(0))));
        assert!(is_zero_keep_alive(Some(&json!("0s"))));
        assert!(!is_zero_keep_alive(Some(&json!("5m"))));
        assert!(!is_zero_keep_alive(None));

        let msg = ollama_message_to_chat(&OllamaMessage {
            role: "user".into(),
            content: "describe".into(),
            thinking: None,
            tool_name: None,
            images: Some(vec!["AAAA".into()]),
            tool_calls: None,
        });
        let parts = msg.parts.expect("images converted to parts");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,AAAA");
    }
}
