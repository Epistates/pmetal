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
use crate::types::ChatMessage;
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
    let active_bytes = pmetal_runtime::inline_array::get_active_memory();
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
                "size": active_bytes,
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
        for adapter in state.adapters.list() {
            if seen.insert(adapter.name.clone()) {
                models.push(json!({
                    "name": adapter.name,
                    "model": adapter.name,
                    "modified_at": now,
                    "size": active_bytes,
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
        for cached in pmetal_hub::list_cached_models() {
            if seen.insert(cached.repo_id.clone()) {
                models.push(json!({
                    "name": cached.repo_id,
                    "model": cached.repo_id,
                    "modified_at": now,
                    "size": 0u64,
                    "digest": format!("pmetal-cached:{}", cached.repo_id),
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

/// `GET /api/ps` & `GET /ollama/api/ps`
pub async fn ps(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut models = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let active_bytes = pmetal_runtime::inline_array::get_active_memory();
    let mut push = |id: &str, engine: &crate::engine::InferenceEngine| {
        if seen.insert(id.to_owned()) {
            let meta = engine.model_metadata();
            models.push(json!({
                "name": id,
                "model": id,
                "size": active_bytes,
                "size_vram": active_bytes,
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

/// `POST /api/chat` & `POST /ollama/api/chat`
pub async fn chat(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaChatRequest>,
) -> Result<Response, ServeError> {
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    let served_model = resolved.model_id;
    let permit = state.try_acquire_request_permit()?;

    if req.messages.is_empty() {
        return Err(ServeError::invalid(
            "messages",
            "`messages` must contain at least one message",
        ));
    }

    let messages: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|m| {
            let mut msg = ChatMessage::text(m.role.clone(), m.content.clone());
            msg.reasoning_content = m.thinking.clone();
            msg.tool_call_id = m.tool_name.clone();
            msg
        })
        .collect();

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

    let prepared = generate::prepare(
        &engine,
        &messages,
        &tool_plan,
        &kwargs,
        &sampling,
        &stops,
        None,
        resolved.adapter,
    )
    .await?;
    let prompt_tokens = prepared.prompt.input_ids.len();
    let event_stream = generate::start_choice(
        &state,
        &engine,
        &prepared.prompt,
        &prepared.params,
        Some(&tool_plan),
    );
    let started = Instant::now();

    if !req.stream {
        let collected = generate::collect(event_stream).await?;
        drop(permit);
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
        return Ok(Json(body).into_response());
    }

    Ok(ndjson_response(async_stream_ndjson(
        OllamaStreamMode::Chat,
        served_model,
        prompt_tokens,
        started,
        permit,
        event_stream,
    )))
}

/// `POST /api/generate` & `POST /ollama/api/generate`
pub async fn generate_text(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaGenerateRequest>,
) -> Result<Response, ServeError> {
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    let served_model = resolved.model_id;
    let permit = state.try_acquire_request_permit()?;

    if req.prompt.is_empty() {
        return Err(ServeError::invalid("prompt", "`prompt` must not be empty"));
    }

    let opts = req.options.unwrap_or_default();
    let stops = resolve_stop_sequences(opts.stop.as_deref(), None, &engine)?;
    let sampling = opts.to_sampling_request(engine.room_after(0).unwrap_or(0));

    let prepared = if req.raw {
        let ids = engine.tokenize(&req.prompt)?;
        generate::prepare_raw(&engine, ids, &sampling, &stops, resolved.adapter)?
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = req.system.as_deref()
            && !sys.is_empty()
        {
            msgs.push(ChatMessage::text("system", sys));
        }
        msgs.push(ChatMessage::text("user", req.prompt.clone()));
        let plan = ToolPlan::none();
        generate::prepare(
            &engine,
            &msgs,
            &plan,
            &ChatTemplateKwargs::new(),
            &sampling,
            &stops,
            None,
            resolved.adapter,
        )
        .await?
    };

    let prompt_tokens = prepared.prompt.input_ids.len();
    let event_stream =
        generate::start_choice(&state, &engine, &prepared.prompt, &prepared.params, None);
    let started = Instant::now();

    if !req.stream {
        let collected = generate::collect(event_stream).await?;
        drop(permit);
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
        return Ok(Json(body).into_response());
    }

    Ok(ndjson_response(async_stream_ndjson(
        OllamaStreamMode::Generate,
        served_model,
        prompt_tokens,
        started,
        permit,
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

fn async_stream_ndjson(
    mode: OllamaStreamMode,
    model: String,
    prompt_tokens: usize,
    started: Instant,
    permit: tokio::sync::OwnedSemaphorePermit,
    events: impl futures::Stream<Item = ChoiceEvent> + Send + 'static,
) -> impl futures::Stream<Item = Result<String, std::io::Error>> + Send + 'static {
    let state = (
        Box::pin(events),
        model,
        prompt_tokens,
        started,
        Some(permit),
        false,
    );
    futures::stream::unfold(
        state,
        move |(mut events, model, prompt_tokens, started, permit, done)| async move {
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
                    (OllamaStreamMode::Generate, ChoiceEvent::Piece(Piece::ToolCall(_)))
                    | (_, ChoiceEvent::PromptLogprobs(_)) => continue,
                    (mode, ChoiceEvent::Done(fin)) => {
                        drop(permit);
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
                        return Some((line, (events, model, prompt_tokens, started, None, true)));
                    }
                    (_, ChoiceEvent::Failed(fail)) => {
                        drop(permit);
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
                        return Some((line, (events, model, prompt_tokens, started, None, true)));
                    }
                };
                return Some((line, (events, model, prompt_tokens, started, permit, false)));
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
        req.dimensions,
        None,
        req.truncate,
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

/// `POST /api/embeddings` & `POST /ollama/api/embeddings` (legacy single-vector shape)
pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaEmbedRequest>,
) -> Result<impl IntoResponse, ServeError> {
    let (_, mut embeddings, _, _) = run_ollama_embed(&state, req).await?;
    let embedding = embeddings.pop().unwrap_or_default();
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
    let evicted = match pmetal_hub::evict_model(model) {
        Ok(()) => true,
        Err(err) => {
            tracing::warn!(model = %model, error = %err, "Ollama delete cache eviction skipped/failed");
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
}
