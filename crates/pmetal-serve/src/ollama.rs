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

use crate::assemble::{Assembler, AssemblerConfig, ChoiceEvent, Piece};
use crate::engine::PreparedPrompt;
use crate::error::ServeError;
use crate::extract::ApiJson;
use crate::generate;
use crate::request::{SamplingRequest, resolve_stop_sequences, sampling_params};
use crate::routes::AppState;
use crate::tools::{ParsedCall, ToolChoice, ToolPlan};
use crate::types::ChatMessage;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use chrono::Utc;
use futures::StreamExt;
use pmetal_data::chat_templates::{ChatTemplateKwargs, ToolDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;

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
    fn max_tokens(&self) -> Option<usize> {
        match self.num_predict {
            Some(n) if n > 0 => Some(n as usize),
            _ => None,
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

fn resolve_requested_model(
    state: &AppState,
    requested: &str,
) -> Result<crate::adapters::ResolvedModel, ServeError> {
    let engine = state.llm()?;
    state.resolve_model(requested, engine)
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
    let now = Utc::now().to_rfc3339();
    if let Ok(engine) = state.llm() {
        let active_bytes = pmetal_runtime::inline_array::get_active_memory();
        models.push(json!({
            "name": engine.model_id(),
            "model": engine.model_id(),
            "modified_at": now,
            "size": active_bytes,
            "digest": format!("pmetal:{}", engine.model_id()),
            "details": {
                "format": "mlx",
                "family": "pmetal",
                "parameter_size": "unknown",
                "quantization_level": "native",
            }
        }));
        for adapter in state.adapters.list() {
            models.push(json!({
                "name": adapter.name,
                "model": adapter.name,
                "modified_at": now,
                "size": active_bytes,
                "digest": format!("pmetal-adapter:{}", adapter.name),
                "details": {
                    "parent_model": adapter.base_model,
                    "format": "lora",
                    "family": "pmetal",
                    "parameter_size": format!("r={}", adapter.rank.unwrap_or(0)),
                    "quantization_level": "adapter",
                }
            }));
        }
    }
    Json(json!({ "models": models }))
}

/// `GET /api/ps` & `GET /ollama/api/ps`
pub async fn ps(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut models = Vec::new();
    if let Ok(engine) = state.llm() {
        let active_bytes = pmetal_runtime::inline_array::get_active_memory();
        models.push(json!({
            "name": engine.model_id(),
            "model": engine.model_id(),
            "size": active_bytes,
            "size_vram": active_bytes,
            "digest": format!("pmetal:{}", engine.model_id()),
            "details": {
                "format": "mlx",
                "family": "pmetal",
            }
        }));
    }
    Json(json!({ "models": models }))
}

/// `POST /api/show` & `POST /ollama/api/show`
pub async fn show(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaShowRequest>,
) -> Result<impl IntoResponse, ServeError> {
    let resolved = resolve_requested_model(&state, &req.model)?;
    let engine = state.llm()?;
    Ok(Json(json!({
        "modelfile": format!("FROM {}", resolved.model_id),
        "parameters": "",
        "template": "",
        "details": {
            "format": "mlx",
            "family": "pmetal",
            "parent_model": engine.model_id(),
        },
        "model_info": {
            "general.architecture": "pmetal",
            "general.context_length": engine.room_after(0).unwrap_or(0),
        },
        "capabilities": ["completion", "tools", "thinking"],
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
    let resolved = resolve_requested_model(&state, &req.model)?;
    let served_model = resolved.model_id;
    let engine = Arc::clone(state.llm()?);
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
    let sampling = SamplingRequest {
        temperature: opts.temperature,
        top_p: opts.top_p,
        top_k: opts.top_k,
        min_p: opts.min_p,
        max_tokens: opts.max_tokens(),
        repetition_penalty: opts.repeat_penalty,
        frequency_penalty: opts.frequency_penalty,
        presence_penalty: opts.presence_penalty,
        seed: opts.seed,
        logit_bias: None,
        logprobs_top_n: None,
        prompt_logprobs_top_n: None,
    };

    let mut prepared = generate::prepare(
        &engine, &messages, &tool_plan, &kwargs, &sampling, &stops, None,
    )
    .await?;
    prepared.params.adapter = resolved.adapter;
    let prompt_tokens = prepared.prompt.input_ids.len();
    let prompt_ids = prepared.prompt.input_ids.clone();
    let stop_seqs = stops.sequences.clone();

    let mut streams = generate::start_choices(
        &state,
        &engine,
        &prepared.prompt,
        &prepared.params,
        1,
        |_| {
            Assembler::new(AssemblerConfig {
                tokenizer: engine.tokenizer_arc(),
                prompt: prompt_ids.clone(),
                stops: stop_seqs.clone(),
                tools: tool_plan.parse.clone(),
                single_tool_call: tool_plan.single_call,
            })
        },
    );
    let event_stream = streams.pop().expect("requested 1 choice");
    let started = Instant::now();

    if !req.stream {
        let collected = generate::collect(event_stream).await?;
        drop(permit);
        let total_ns = started.elapsed().as_nanos() as u64;
        let eval_ns = collected
            .done
            .as_ref()
            .and_then(|d| d.metrics.as_ref())
            .map(|m| ((m.total_latency_ms - m.first_token_latency_ms).max(0.0) * 1e6) as u64)
            .unwrap_or(total_ns);
        let prompt_eval_ns = total_ns.saturating_sub(eval_ns);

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
        return Ok(Json(json!({
            "model": served_model,
            "created_at": Utc::now().to_rfc3339(),
            "message": message,
            "done": true,
            "done_reason": map_done_reason(collected.finish_reason()),
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": prompt_eval_ns,
            "eval_count": collected.completion_tokens(),
            "eval_duration": eval_ns,
        }))
        .into_response());
    }

    // Streaming NDJSON response (`application/x-ndjson`).
    let ndjson_stream =
        async_stream_ndjson_chat(served_model, prompt_tokens, started, permit, event_stream);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(ndjson_stream))
        .expect("valid ndjson response"))
}

/// `POST /api/generate` & `POST /ollama/api/generate`
pub async fn generate_text(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<OllamaGenerateRequest>,
) -> Result<Response, ServeError> {
    let resolved = resolve_requested_model(&state, &req.model)?;
    let served_model = resolved.model_id;
    let engine = Arc::clone(state.llm()?);
    let permit = state.try_acquire_request_permit()?;

    if req.prompt.is_empty() {
        return Err(ServeError::invalid("prompt", "`prompt` must not be empty"));
    }

    let opts = req.options.unwrap_or_default();
    let stops = resolve_stop_sequences(opts.stop.as_deref(), None, &engine)?;
    let sampling = SamplingRequest {
        temperature: opts.temperature,
        top_p: opts.top_p,
        top_k: opts.top_k,
        min_p: opts.min_p,
        max_tokens: opts.max_tokens(),
        repetition_penalty: opts.repeat_penalty,
        frequency_penalty: opts.frequency_penalty,
        presence_penalty: opts.presence_penalty,
        seed: opts.seed,
        logit_bias: None,
        logprobs_top_n: None,
        prompt_logprobs_top_n: None,
    };

    let (mut prepared, prompt_ids) = if req.raw {
        let ids = engine.tokenize(&req.prompt)?;
        let params = sampling_params(&engine, &sampling, &stops, false, ids.len())?;
        engine.validate_sampling_params(&params)?;
        (
            generate::Prepared {
                prompt: PreparedPrompt::from_tokens(ids.clone()),
                params,
            },
            ids,
        )
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = req.system.as_deref()
            && !sys.is_empty()
        {
            msgs.push(ChatMessage::text("system", sys));
        }
        msgs.push(ChatMessage::text("user", req.prompt.clone()));
        let plan = ToolPlan::none();
        let prep = generate::prepare(
            &engine,
            &msgs,
            &plan,
            &ChatTemplateKwargs::new(),
            &sampling,
            &stops,
            None,
        )
        .await?;
        let ids = prep.prompt.input_ids.clone();
        (prep, ids)
    };
    prepared.params.adapter = resolved.adapter;

    let prompt_tokens = prompt_ids.len();
    let stop_seqs = stops.sequences.clone();
    let mut streams = generate::start_choices(
        &state,
        &engine,
        &prepared.prompt,
        &prepared.params,
        1,
        |_| {
            Assembler::new(AssemblerConfig {
                tokenizer: engine.tokenizer_arc(),
                prompt: prompt_ids.clone(),
                stops: stop_seqs.clone(),
                tools: None,
                single_tool_call: false,
            })
        },
    );
    let event_stream = streams.pop().expect("requested 1 choice");
    let started = Instant::now();

    if !req.stream {
        let collected = generate::collect(event_stream).await?;
        drop(permit);
        let total_ns = started.elapsed().as_nanos() as u64;
        let eval_ns = collected
            .done
            .as_ref()
            .and_then(|d| d.metrics.as_ref())
            .map(|m| ((m.total_latency_ms - m.first_token_latency_ms).max(0.0) * 1e6) as u64)
            .unwrap_or(total_ns);
        let prompt_eval_ns = total_ns.saturating_sub(eval_ns);
        let mut body = json!({
            "model": served_model,
            "created_at": Utc::now().to_rfc3339(),
            "response": collected.content,
            "done": true,
            "done_reason": map_done_reason(collected.finish_reason()),
            "total_duration": total_ns,
            "load_duration": 0u64,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": prompt_eval_ns,
            "eval_count": collected.completion_tokens(),
            "eval_duration": eval_ns,
        });
        if !collected.reasoning.is_empty() {
            body["thinking"] = json!(collected.reasoning);
        }
        return Ok(Json(body).into_response());
    }

    let ndjson_stream =
        async_stream_ndjson_generate(served_model, prompt_tokens, started, permit, event_stream);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(ndjson_stream))
        .expect("valid ndjson response"))
}

fn ndjson_line(value: &Value) -> Result<String, std::io::Error> {
    let mut line = serde_json::to_string(value)
        .map_err(|e| std::io::Error::other(format!("json encode: {e}")))?;
    line.push('\n');
    Ok(line)
}

fn async_stream_ndjson_chat(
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
        |(mut events, model, prompt_tokens, started, permit, done)| async move {
            if done {
                return None;
            }
            while let Some(ev) = events.next().await {
                let line = match ev {
                    ChoiceEvent::Piece(Piece::Reasoning(thinking)) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "message": { "role": "assistant", "content": "", "thinking": thinking },
                        "done": false,
                    })),
                    ChoiceEvent::Piece(Piece::Content { text, .. }) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "message": { "role": "assistant", "content": text },
                        "done": false,
                    })),
                    ChoiceEvent::Piece(Piece::ToolCall(call)) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": format_tool_calls(&[call]),
                        },
                        "done": false,
                    })),
                    ChoiceEvent::PromptLogprobs(_) => continue,
                    ChoiceEvent::Done(fin) => {
                        drop(permit);
                        let total_ns = started.elapsed().as_nanos() as u64;
                        let eval_ns = fin
                            .metrics
                            .as_ref()
                            .map(|m| {
                                ((m.total_latency_ms - m.first_token_latency_ms).max(0.0) * 1e6)
                                    as u64
                            })
                            .unwrap_or(total_ns);
                        let line = ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": { "role": "assistant", "content": "" },
                            "done": true,
                            "done_reason": map_done_reason(fin.finish.reason),
                            "total_duration": total_ns,
                            "load_duration": 0u64,
                            "prompt_eval_count": prompt_tokens,
                            "prompt_eval_duration": total_ns.saturating_sub(eval_ns),
                            "eval_count": fin.finish.completion_tokens,
                            "eval_duration": eval_ns,
                        }));
                        return Some((line, (events, model, prompt_tokens, started, None, true)));
                    }
                    ChoiceEvent::Failed(fail) => {
                        drop(permit);
                        let msg = match &fail {
                            crate::assemble::Failure::Timeout(secs) => {
                                format!("request timed out after {secs} seconds")
                            }
                            crate::assemble::Failure::Engine(detail) => {
                                tracing::error!("Ollama chat stream generation failed: {detail}");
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

fn async_stream_ndjson_generate(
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
        |(mut events, model, prompt_tokens, started, permit, done)| async move {
            if done {
                return None;
            }
            while let Some(ev) = events.next().await {
                let line = match ev {
                    ChoiceEvent::Piece(Piece::Reasoning(thinking)) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "response": "",
                        "thinking": thinking,
                        "done": false,
                    })),
                    ChoiceEvent::Piece(Piece::Content { text, .. }) => ndjson_line(&json!({
                        "model": model,
                        "created_at": Utc::now().to_rfc3339(),
                        "response": text,
                        "done": false,
                    })),
                    ChoiceEvent::Piece(Piece::ToolCall(_)) | ChoiceEvent::PromptLogprobs(_) => {
                        continue;
                    }
                    ChoiceEvent::Done(fin) => {
                        drop(permit);
                        let total_ns = started.elapsed().as_nanos() as u64;
                        let eval_ns = fin
                            .metrics
                            .as_ref()
                            .map(|m| {
                                ((m.total_latency_ms - m.first_token_latency_ms).max(0.0) * 1e6)
                                    as u64
                            })
                            .unwrap_or(total_ns);
                        let line = ndjson_line(&json!({
                            "model": model,
                            "created_at": Utc::now().to_rfc3339(),
                            "response": "",
                            "done": true,
                            "done_reason": map_done_reason(fin.finish.reason),
                            "total_duration": total_ns,
                            "load_duration": 0u64,
                            "prompt_eval_count": prompt_tokens,
                            "prompt_eval_duration": total_ns.saturating_sub(eval_ns),
                            "eval_count": fin.finish.completion_tokens,
                            "eval_duration": eval_ns,
                        }));
                        return Some((line, (events, model, prompt_tokens, started, None, true)));
                    }
                    ChoiceEvent::Failed(fail) => {
                        drop(permit);
                        let msg = match &fail {
                            crate::assemble::Failure::Timeout(secs) => {
                                format!("request timed out after {secs} seconds")
                            }
                            crate::assemble::Failure::Engine(detail) => {
                                tracing::error!("Ollama chat stream generation failed: {detail}");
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
