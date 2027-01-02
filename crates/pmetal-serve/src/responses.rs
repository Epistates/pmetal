//! OpenAI Responses API: `POST /v1/responses`.
//!
//! A response is a list of output items, not a single message: the model's
//! reasoning, its answer as a `message` item of `output_text`, and each tool
//! call as a `function_call` item. The request side is items too: a string, or
//! a list of messages, earlier calls (`function_call`) and their results
//! (`function_call_output`), and reasoning to carry over. All of it maps onto
//! the same chat template, assembler, tool parsers and grammars as
//! `/v1/chat/completions`; only the wire differs, including the streaming
//! events (`response.created`, `response.output_item.added`,
//! `response.output_text.delta`, ..., `response.completed`).
//!
//! Scope: text and image input, function tools, `tool_choice`, `text.format`
//! (`json_object`, `json_schema`), `reasoning.effort`, `max_output_tokens`,
//! sampling, and tenant-scoped in-memory `previous_response_id` chaining
//! (controlled by `store`, defaulting to `true`). `conversation`,
//! `background`, `prompt`, `context_management`, `top_logprobs`, and
//! built-in server-side tools are refused by name rather than ignored.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Request, State};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Json, Response};
use chrono::Utc;
use pmetal_data::chat_templates::{FunctionCall, FunctionDefinition, ToolCall, ToolDefinition};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const MAX_CACHED_RESPONSES: usize = 256;
const MAX_TRACKED_TENANTS: usize = 256;
/// Global RAM ceiling across all tenants for cached `previous_response_id` conversations (256 MiB).
pub const DEFAULT_MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Default expiration time for cached `previous_response_id` conversations (1 hour).
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(3600);

/// Maximum number of concurrent `/v1/responses` WebSocket connections.
pub const MAX_CONCURRENT_WS_CONNECTIONS: usize = 64;

/// Idle read timeout per WebSocket connection on `GET /v1/responses`.
const WS_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

fn estimate_message_bytes(msg: &ChatMessage) -> usize {
    let mut bytes = std::mem::size_of::<ChatMessage>()
        + msg.role.len()
        + msg.content.len()
        + msg.reasoning_content.as_deref().map_or(0, str::len)
        + msg.tool_call_id.as_deref().map_or(0, str::len);
    if let Some(ref calls) = msg.tool_calls {
        for call in calls {
            bytes = bytes
                .saturating_add(std::mem::size_of::<ToolCall>())
                .saturating_add(call.id.as_deref().map_or(0, str::len))
                .saturating_add(call.tool_type.len())
                .saturating_add(call.function.name.len())
                .saturating_add(estimate_json_bytes(&call.function.arguments));
        }
    }
    if let Some(ref parts) = msg.parts {
        for part in parts {
            bytes = bytes.saturating_add(estimate_json_bytes(part));
        }
    }
    bytes
}

fn estimate_json_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(_) => 5,
        Value::Number(_) => 16,
        Value::String(s) => s.len(),
        Value::Array(items) => items.iter().map(estimate_json_bytes).sum(),
        Value::Object(map) => map
            .iter()
            .map(|(k, v)| k.len().saturating_add(estimate_json_bytes(v)))
            .sum(),
    }
}

fn estimate_conversation_bytes(conversation: &[ChatMessage]) -> usize {
    conversation.iter().fold(0usize, |acc, m| {
        acc.saturating_add(estimate_message_bytes(m))
    })
}

struct CachedConversation {
    messages: Vec<ChatMessage>,
    approx_bytes: usize,
    inserted_at: Instant,
}

#[derive(Default)]
struct TenantHistory {
    order: VecDeque<String>,
    entries: HashMap<String, CachedConversation>,
    total_bytes: usize,
}

impl TenantHistory {
    fn evict_expired(&mut self, now: Instant, ttl: Duration) -> usize {
        let mut freed = 0usize;
        self.order.retain(|id| {
            let expired = self
                .entries
                .get(id)
                .is_some_and(|e| now.saturating_duration_since(e.inserted_at) >= ttl);
            if expired && let Some(removed) = self.entries.remove(id) {
                freed = freed.saturating_add(removed.approx_bytes);
                false
            } else {
                self.entries.contains_key(id)
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        freed
    }

    fn pop_oldest(&mut self) -> Option<usize> {
        while let Some(oldest) = self.order.pop_front() {
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
                return Some(removed.approx_bytes);
            }
        }
        None
    }

    fn insert(
        &mut self,
        id: String,
        messages: Vec<ChatMessage>,
        approx_bytes: usize,
        now: Instant,
    ) -> isize {
        let mut delta: isize = approx_bytes as isize;
        if let Some(prev) = self.entries.remove(&id) {
            delta -= prev.approx_bytes as isize;
            self.total_bytes = self.total_bytes.saturating_sub(prev.approx_bytes);
            self.order.retain(|existing| existing != &id);
        }
        while self.order.len() >= MAX_CACHED_RESPONSES {
            if let Some(freed) = self.pop_oldest() {
                delta -= freed as isize;
            } else {
                break;
            }
        }
        self.order.push_back(id.clone());
        self.total_bytes = self.total_bytes.saturating_add(approx_bytes);
        self.entries.insert(
            id,
            CachedConversation {
                messages,
                approx_bytes,
                inserted_at: now,
            },
        );
        delta
    }
}

struct MultiTenantResponseCache {
    tenant_order: VecDeque<[u8; 32]>,
    tenants: HashMap<[u8; 32], TenantHistory>,
    total_bytes: usize,
    max_bytes: usize,
    ttl: Duration,
}

impl Default for MultiTenantResponseCache {
    fn default() -> Self {
        Self::with_limits(DEFAULT_MAX_CACHE_BYTES, DEFAULT_CACHE_TTL)
    }
}

impl MultiTenantResponseCache {
    fn with_limits(max_bytes: usize, ttl: Duration) -> Self {
        Self {
            tenant_order: VecDeque::new(),
            tenants: HashMap::new(),
            total_bytes: 0,
            max_bytes,
            ttl,
        }
    }

    fn touch_tenant(&mut self, tenant: [u8; 32]) {
        if let Some(pos) = self.tenant_order.iter().position(|t| *t == tenant) {
            self.tenant_order.remove(pos);
        }
        self.tenant_order.push_back(tenant);
    }

    fn evict_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let mut empty_tenants = Vec::new();
        for (&tenant, history) in &mut self.tenants {
            let freed = history.evict_expired(now, ttl);
            self.total_bytes = self.total_bytes.saturating_sub(freed);
            if history.entries.is_empty() {
                empty_tenants.push(tenant);
            }
        }
        for tenant in empty_tenants {
            self.tenants.remove(&tenant);
            self.tenant_order.retain(|t| *t != tenant);
        }
    }

    fn get(&mut self, tenant: &[u8; 32], id: &str) -> Option<Vec<ChatMessage>> {
        let now = Instant::now();
        let ttl = self.ttl;
        let history = self.tenants.get_mut(tenant)?;
        let entry = history.entries.get(id)?;
        if now.saturating_duration_since(entry.inserted_at) >= ttl {
            if let Some(removed) = history.entries.remove(id) {
                history.total_bytes = history.total_bytes.saturating_sub(removed.approx_bytes);
                self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
                history.order.retain(|k| k != id);
            }
            if history.entries.is_empty() {
                self.tenants.remove(tenant);
                self.tenant_order.retain(|t| t != tenant);
            }
            return None;
        }
        Some(entry.messages.clone())
    }

    fn per_tenant_cap(&self, tenant: &[u8; 32]) -> usize {
        let active_tenants = self.tenants.len() + usize::from(!self.tenants.contains_key(tenant));
        if active_tenants <= 1 {
            self.max_bytes
        } else {
            (self.max_bytes / active_tenants.clamp(2, 4)).max(1)
        }
    }

    fn insert(&mut self, tenant: [u8; 32], id: String, conversation: Vec<ChatMessage>) {
        let now = Instant::now();
        self.evict_expired(now);
        let approx_bytes = estimate_conversation_bytes(&conversation);
        if self.max_bytes == 0 || approx_bytes > self.max_bytes {
            return;
        }
        let tenant_cap = self.per_tenant_cap(&tenant);
        if approx_bytes > tenant_cap {
            return;
        }
        if !self.tenants.contains_key(&tenant) {
            while self.tenant_order.len() >= MAX_TRACKED_TENANTS {
                if let Some(oldest_tenant) = self.tenant_order.pop_front()
                    && let Some(removed) = self.tenants.remove(&oldest_tenant)
                {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.total_bytes);
                }
            }
        }
        self.touch_tenant(tenant);
        let delta =
            self.tenants
                .entry(tenant)
                .or_default()
                .insert(id, conversation, approx_bytes, now);
        if delta >= 0 {
            self.total_bytes = self.total_bytes.saturating_add(delta as usize);
        } else {
            self.total_bytes = self.total_bytes.saturating_sub(delta.unsigned_abs());
        }
        // Evict the inserting tenant's own oldest entries first to enforce its
        // per-tenant byte cap before touching any other tenant.
        if let Some(history) = self.tenants.get_mut(&tenant) {
            while history.total_bytes > tenant_cap {
                if let Some(freed) = history.pop_oldest() {
                    self.total_bytes = self.total_bytes.saturating_sub(freed);
                } else {
                    break;
                }
            }
            if history.entries.is_empty() {
                self.tenants.remove(&tenant);
                self.tenant_order.retain(|t| *t != tenant);
            }
        }
        while self.total_bytes > self.max_bytes {
            // Prefer evicting from the tenant holding the most bytes before
            // evicting smaller tenants.
            let target_tenant = self
                .tenants
                .iter()
                .max_by_key(|(_, h)| h.total_bytes)
                .map(|(&t, _)| t)
                .or_else(|| self.tenant_order.front().copied());
            let Some(victim_tenant) = target_tenant else {
                self.total_bytes = 0;
                break;
            };
            let Some(history) = self.tenants.get_mut(&victim_tenant) else {
                self.tenant_order.retain(|t| *t != victim_tenant);
                continue;
            };
            if let Some(freed) = history.pop_oldest() {
                self.total_bytes = self.total_bytes.saturating_sub(freed);
                if history.entries.is_empty() {
                    self.tenants.remove(&victim_tenant);
                    self.tenant_order.retain(|t| *t != victim_tenant);
                }
            } else {
                self.tenants.remove(&victim_tenant);
                self.tenant_order.retain(|t| *t != victim_tenant);
            }
        }
    }
}

/// Bounded, tenant-isolated in-memory conversation store enabling stateful
/// `previous_response_id` chaining across both HTTP `POST /v1/responses` and
/// WebSocket `GET /v1/responses`.
///
/// Entries are partitioned by the caller's SHA-256 API-key hash (or
/// [`crate::auth_scope::ANONYMOUS_KEY_HASH`] on unauthenticated listeners) so
/// one tenant can neither read nor evict another tenant's response history, and
/// bounded by a global byte budget + TTL to prevent RAM exhaustion.
#[derive(Default)]
pub struct ResponseHistory {
    cache: Mutex<MultiTenantResponseCache>,
}

impl ResponseHistory {
    /// Construct a cache with explicit global RAM byte budget and entry TTL.
    pub fn with_limits(max_bytes: usize, ttl: Duration) -> Self {
        Self {
            cache: Mutex::new(MultiTenantResponseCache::with_limits(max_bytes, ttl)),
        }
    }

    /// Current approximate RAM bytes occupied across all tenants.
    pub fn total_bytes(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    /// Retrieve a stored conversation scoped to `tenant_key_hash`.
    pub fn get_for_tenant(&self, tenant_key_hash: &[u8; 32], id: &str) -> Option<Vec<ChatMessage>> {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(tenant_key_hash, id)
    }

    /// Persist a conversation scoped to `tenant_key_hash`.
    pub fn insert_for_tenant(
        &self,
        tenant_key_hash: [u8; 32],
        id: String,
        conversation: Vec<ChatMessage>,
    ) {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(tenant_key_hash, id, conversation);
    }

    /// Retrieve from the anonymous tenant bucket.
    pub fn get(&self, id: &str) -> Option<Vec<ChatMessage>> {
        self.get_for_tenant(&crate::auth_scope::ANONYMOUS_KEY_HASH, id)
    }

    /// Persist into the anonymous tenant bucket.
    pub fn insert(&self, id: String, conversation: Vec<ChatMessage>) {
        self.insert_for_tenant(crate::auth_scope::ANONYMOUS_KEY_HASH, id, conversation);
    }
}

use crate::assemble::{ChoiceDone, ChoiceEvent, Failure, Piece};
use crate::error::ServeError;
use crate::extract::ApiJson;
use crate::generate;
use crate::request::{ResolvedStops, SamplingRequest, reject_unsupported};
use crate::routes::{AppState, StreamTotals, merged_sse, new_call_id, sse_response};
use crate::tools::{ToolChoice, ToolPlan};
use crate::types::{ChatMessage, JsonSchemaSpec, ResponseFormat};

/// `input`: a string (one user message) or a list of items.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<Value>),
}

/// The `text` field: the output's format.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct TextConfig {
    #[serde(default)]
    pub format: Option<Value>,
}

/// The `reasoning` field.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ReasoningConfig {
    #[serde(default)]
    pub effort: Option<String>,
}

/// `POST /v1/responses` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub text: Option<TextConfig>,
    #[serde(default)]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default)]
    pub include: Option<Vec<String>>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Fields of the Responses API that change what is generated or kept, and
/// that this server does not implement.
const UNSUPPORTED: &[(&str, &str)] = &[
    (
        "conversation",
        "conversations are not stored; send the whole conversation as `input`",
    ),
    (
        "background",
        "responses run in the request, not in the background",
    ),
    ("prompt", "stored prompts are not implemented"),
    (
        "context_management",
        "context compaction is not implemented",
    ),
    (
        "top_logprobs",
        "log-probabilities are not reported on this endpoint",
    ),
];

fn bad_item(index: usize, why: impl std::fmt::Display) -> ServeError {
    ServeError::invalid(format!("input.{index}"), why.to_string())
}

/// One `content` of an input message as the chat message parser takes it: a
/// string, or parts of `text` and `image_url`.
fn content_value(index: usize, content: &Value) -> Result<Value, ServeError> {
    let parts = match content {
        Value::String(_) | Value::Null => return Ok(content.clone()),
        Value::Array(parts) => parts,
        _ => return Err(bad_item(index, "`content` is a string or a list of parts")),
    };
    let converted = parts
        .iter()
        .enumerate()
        .map(|(j, part)| match part["type"].as_str() {
            Some("input_text" | "output_text" | "text") => Ok(json!({
                "type": "text",
                "text": part["text"].as_str().unwrap_or_default(),
            })),
            Some("input_image") => Ok(part.clone()),
            Some("refusal") => Ok(json!({
                "type": "text",
                "text": part["refusal"].as_str().unwrap_or_default(),
            })),
            Some(other) => Err(ServeError::unsupported(
                format!("input.{index}.content.{j}.type"),
                format!("`{other}` content is not supported"),
            )),
            None => Err(bad_item(index, "a content part needs a `type`")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Value::Array(converted))
}

fn message_from(value: Value) -> Result<ChatMessage, ServeError> {
    serde_json::from_value(value).map_err(|e| ServeError::BadRequest(e.to_string()))
}

/// The request's `instructions` and `input` as chat messages.
fn input_messages(
    instructions: Option<&str>,
    input: &ResponsesInput,
) -> Result<Vec<ChatMessage>, ServeError> {
    let mut messages = Vec::new();
    if let Some(instructions) = instructions.filter(|i| !i.is_empty()) {
        messages.push(ChatMessage::text("system", instructions));
    }
    let items = match input {
        ResponsesInput::Text(text) => {
            messages.push(ChatMessage::text("user", text.clone()));
            return Ok(messages);
        }
        ResponsesInput::Items(items) => items,
    };
    // Reasoning items ride on the assistant turn that follows them.
    let mut pending_reasoning = String::new();
    for (i, item) in items.iter().enumerate() {
        let kind = item["type"].as_str().unwrap_or("message");
        match kind {
            "message" => {
                let role = match item["role"].as_str() {
                    Some("developer") => "system",
                    Some(role @ ("user" | "assistant" | "system")) => role,
                    other => return Err(bad_item(i, format!("a message's role is not {other:?}"))),
                };
                let mut message = message_from(json!({
                    "role": role,
                    "content": content_value(i, &item["content"])?,
                }))?;
                if role == "assistant" && !pending_reasoning.is_empty() {
                    message.reasoning_content = Some(std::mem::take(&mut pending_reasoning));
                }
                messages.push(message);
            }
            "function_call" => {
                let call = json!({
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                });
                // Calls made together are one assistant turn.
                let joins = messages.last().is_some_and(|m| {
                    m.role == "assistant" && m.tool_calls.is_some() && m.content.is_empty()
                });
                let call = serde_json::from_value(call)
                    .map_err(|e| bad_item(i, format!("a function_call item: {e}")))?;
                if joins {
                    if let Some(calls) = messages.last_mut().and_then(|m| m.tool_calls.as_mut()) {
                        calls.push(call);
                    }
                } else {
                    let mut message = ChatMessage::text("assistant", "");
                    message.tool_calls = Some(vec![call]);
                    if !pending_reasoning.is_empty() {
                        message.reasoning_content = Some(std::mem::take(&mut pending_reasoning));
                    }
                    messages.push(message);
                }
            }
            "function_call_output" => {
                let output = match &item["output"] {
                    Value::String(text) => text.clone(),
                    Value::Array(parts) => parts
                        .iter()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n"),
                    other => other.to_string(),
                };
                let mut message = ChatMessage::text("tool", output);
                message.tool_call_id = item["call_id"].as_str().map(str::to_owned);
                messages.push(message);
            }
            "reasoning" => {
                let texts = item["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .chain(item["summary"].as_array().into_iter().flatten())
                    .filter_map(|p| p["text"].as_str());
                for text in texts {
                    pending_reasoning.push_str(text);
                }
            }
            other => {
                return Err(ServeError::unsupported(
                    format!("input.{i}.type"),
                    format!("`{other}` items are not supported"),
                ));
            }
        }
    }
    if messages.is_empty() {
        return Err(ServeError::invalid("input", "`input` holds no messages"));
    }
    Ok(messages)
}

/// The function tools of a request (the Responses shape is flat: `name`,
/// `description`, `parameters` beside `type`).
fn function_tools(tools: &[Value]) -> Result<Vec<ToolDefinition>, ServeError> {
    tools
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            if tool["type"] != "function" {
                return Err(ServeError::unsupported(
                    format!("tools.{i}.type"),
                    format!(
                        "`{}` tools are not implemented; only `function`",
                        tool["type"].as_str().unwrap_or("?")
                    ),
                ));
            }
            let name = tool["name"].as_str().ok_or_else(|| {
                ServeError::invalid(format!("tools.{i}.name"), "a function tool needs a `name`")
            })?;
            Ok(ToolDefinition {
                tool_type: "function".into(),
                function: FunctionDefinition {
                    name: name.to_owned(),
                    description: tool["description"].as_str().map(str::to_owned),
                    parameters: tool.get("parameters").filter(|p| !p.is_null()).cloned(),
                },
            })
        })
        .collect()
}

/// `text.format` as a chat completions `response_format`.
fn response_format(text: Option<&TextConfig>) -> Result<Option<ResponseFormat>, ServeError> {
    let Some(format) = text.and_then(|t| t.format.as_ref()) else {
        return Ok(None);
    };
    match format["type"].as_str() {
        Some("text") | None => Ok(None),
        Some("json_object") => Ok(Some(ResponseFormat::JsonObject)),
        Some("json_schema") => Ok(Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: format["name"].as_str().unwrap_or("response").to_owned(),
                description: format["description"].as_str().map(str::to_owned),
                schema: format.get("schema").cloned(),
                strict: format["strict"].as_bool(),
            },
        })),
        Some(other) => Err(ServeError::invalid_with_code(
            "text.format.type",
            "invalid_value",
            format!("`text.format.type` is text, json_object or json_schema, not `{other}`"),
        )),
    }
}

fn tool_plan(
    req: &ResponsesRequest,
    tools: Vec<ToolDefinition>,
    format: crate::tools::ToolFormat,
) -> Result<ToolPlan, ServeError> {
    let bad = |why: String| ServeError::invalid_with_code("tool_choice", "invalid_value", why);
    let choice = match &req.tool_choice {
        None => ToolChoice::Auto,
        Some(Value::String(mode)) => match mode.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => {
                return Err(bad(format!(
                    "`tool_choice` is auto, none, required or a function, not `{other}`"
                )));
            }
        },
        Some(object) => match object["type"].as_str() {
            Some("function") => ToolChoice::Named(
                object["name"]
                    .as_str()
                    .ok_or_else(|| bad("a named `tool_choice` needs `name`".into()))?
                    .to_owned(),
            ),
            other => {
                return Err(bad(format!(
                    "`tool_choice.type` must be `function`, not {other:?}"
                )));
            }
        },
    };
    ToolPlan::new(
        tools,
        choice,
        req.parallel_tool_calls == Some(false),
        format,
    )
    .map_err(|why| ServeError::invalid("tool_choice", why))
}

// ────────────────────────────────────────────────────────────────────────────
// The response and its events
// ────────────────────────────────────────────────────────────────────────────

/// What the response says back about the request.
#[derive(Debug, Clone)]
struct Echo {
    model: String,
    instructions: Option<String>,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    parallel_tool_calls: bool,
    tool_choice: Value,
    tools: Value,
    text: Value,
    reasoning_effort: Option<String>,
    previous_response_id: Option<String>,
}

enum Open {
    Reasoning {
        id: String,
        text: String,
        index: usize,
    },
    Message {
        id: String,
        text: String,
        index: usize,
    },
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        index: usize,
    },
}

/// Builds the response and its streaming events from a choice's pieces; the
/// non-streaming reply is the same run, kept as its last state.
struct ResponseBuilder {
    id: String,
    created_at: i64,
    echo: Echo,
    output: Vec<Value>,
    open: Option<Open>,
    /// Call index for an open live-streamed `Open::FunctionCall`.
    open_call_index: Option<usize>,
    sequence: u64,
    previous_response_id: Option<String>,
    store: bool,
}

fn item_id(prefix: &str) -> String {
    format!(
        "{prefix}_{}",
        &uuid::Uuid::new_v4().simple().to_string()[..24]
    )
}

impl ResponseBuilder {
    fn new(echo: Echo, store: bool) -> Self {
        let previous_response_id = echo.previous_response_id.clone();
        Self {
            id: item_id("resp"),
            created_at: Utc::now().timestamp(),
            echo,
            output: Vec::new(),
            open: None,
            open_call_index: None,
            sequence: 0,
            previous_response_id,
            store,
        }
    }

    /// The event `name` with `fields`, numbered.
    fn event(&mut self, name: &str, fields: Value) -> (String, Value) {
        let mut body = json!({"type": name, "sequence_number": self.sequence});
        self.sequence += 1;
        if let (Value::Object(into), Value::Object(from)) = (&mut body, fields) {
            into.extend(from);
        }
        (name.to_string(), body)
    }

    /// The response object in `status`.
    fn object(
        &self,
        status: &str,
        usage: Option<Value>,
        incomplete: Option<&str>,
        error: Option<Value>,
    ) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": error,
            "incomplete_details": incomplete.map(|reason| json!({"reason": reason})),
            "instructions": self.echo.instructions,
            "max_output_tokens": self.echo.max_output_tokens,
            "model": self.echo.model,
            "output": self.output,
            "parallel_tool_calls": self.echo.parallel_tool_calls,
            "previous_response_id": self.previous_response_id,
            "reasoning": {"effort": self.echo.reasoning_effort, "summary": null},
            "store": self.store,
            "temperature": self.echo.temperature,
            "text": self.echo.text,
            "tool_choice": self.echo.tool_choice,
            "tools": self.echo.tools,
            "top_p": self.echo.top_p,
            "truncation": "disabled",
            "usage": usage,
            "metadata": {},
        })
    }

    fn start(&mut self) -> Vec<(String, Value)> {
        let response = self.object("in_progress", None, None, None);
        vec![
            self.event("response.created", json!({"response": response.clone()})),
            self.event("response.in_progress", json!({"response": response})),
        ]
    }

    /// Close the open reasoning, message, or function_call item.
    fn close(&mut self) -> Vec<(String, Value)> {
        let mut events = Vec::new();
        self.open_call_index = None;
        match self.open.take() {
            Some(Open::Reasoning { id, text, index }) => {
                events.push(self.event(
                    "response.reasoning_text.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "text": text}),
                ));
                let item = json!({
                    "id": id, "type": "reasoning", "summary": [],
                    "content": [{"type": "reasoning_text", "text": text}],
                });
                self.output.push(item.clone());
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
            }
            Some(Open::Message { id, text, index }) => {
                let part =
                    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []});
                events.push(self.event(
                    "response.output_text.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0,
                           "text": text, "logprobs": []}),
                ));
                events.push(self.event(
                    "response.content_part.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "part": part.clone()}),
                ));
                let item = json!({
                    "id": id, "type": "message", "status": "completed", "role": "assistant",
                    "content": [part],
                });
                self.output.push(item.clone());
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
            }
            Some(Open::FunctionCall {
                id,
                call_id,
                name,
                arguments,
                index,
            }) => {
                let arguments = if arguments.is_empty() {
                    "{}".to_string()
                } else {
                    arguments
                };
                events.push(self.event(
                    "response.function_call_arguments.done",
                    json!({"item_id": id, "output_index": index, "name": name,
                           "arguments": arguments}),
                ));
                let item = json!({
                    "id": id, "type": "function_call", "status": "completed",
                    "call_id": call_id, "name": name, "arguments": arguments,
                });
                self.output.push(item.clone());
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
            }
            None => {}
        }
        events
    }

    /// Open the answer's `message` item unless it is open.
    fn open_message(&mut self) -> Vec<(String, Value)> {
        if matches!(self.open, Some(Open::Message { .. })) {
            return Vec::new();
        }
        let mut events = self.close();
        let (id, index) = (item_id("msg"), self.output.len());
        events.push(self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": {
                "id": id, "type": "message", "status": "in_progress",
                "role": "assistant", "content": []}}),
        ));
        events.push(self.event(
            "response.content_part.added",
            json!({"item_id": id, "output_index": index, "content_index": 0,
                   "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}}),
        ));
        self.open = Some(Open::Message {
            id,
            text: String::new(),
            index,
        });
        events
    }

    fn piece(&mut self, piece: Piece) -> Vec<(String, Value)> {
        let mut events = Vec::new();
        match piece {
            Piece::Reasoning(delta) => {
                if !matches!(self.open, Some(Open::Reasoning { .. })) {
                    events.extend(self.close());
                    let (id, index) = (item_id("rs"), self.output.len());
                    events.push(self.event(
                        "response.output_item.added",
                        json!({"output_index": index,
                               "item": {"id": id, "type": "reasoning", "summary": [], "content": []}}),
                    ));
                    self.open = Some(Open::Reasoning {
                        id,
                        text: String::new(),
                        index,
                    });
                }
                if let Some(Open::Reasoning { id, text, index }) = &mut self.open {
                    text.push_str(&delta);
                    let (id, index) = (id.clone(), *index);
                    events.push(self.event(
                        "response.reasoning_text.delta",
                        json!({"item_id": id, "output_index": index, "content_index": 0, "delta": delta}),
                    ));
                }
            }
            Piece::Content { text: delta, .. } => {
                events.extend(self.open_message());
                if let Some(Open::Message { id, text, index }) = &mut self.open {
                    text.push_str(&delta);
                    let (id, index) = (id.clone(), *index);
                    if !delta.is_empty() {
                        events.push(self.event(
                            "response.output_text.delta",
                            json!({"item_id": id, "output_index": index, "content_index": 0,
                                   "delta": delta, "logprobs": []}),
                        ));
                    }
                }
            }
            Piece::ToolCall(call) => {
                events.extend(self.close());
                let (id, index) = (item_id("fc"), self.output.len());
                let call_id = new_call_id();
                events.push(self.event(
                    "response.output_item.added",
                    json!({"output_index": index, "item": {
                        "id": id, "type": "function_call", "status": "in_progress",
                        "call_id": call_id, "name": call.name, "arguments": ""}}),
                ));
                events.push(self.event(
                    "response.function_call_arguments.delta",
                    json!({"item_id": id, "output_index": index, "delta": call.arguments}),
                ));
                events.push(self.event(
                    "response.function_call_arguments.done",
                    json!({"item_id": id, "output_index": index, "name": call.name,
                           "arguments": call.arguments}),
                ));
                let item = json!({
                    "id": id, "type": "function_call", "status": "completed",
                    "call_id": call_id, "name": call.name, "arguments": call.arguments,
                });
                self.output.push(item.clone());
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
            }
            Piece::ToolCallStart {
                index: call_idx,
                name,
            } => {
                events.extend(self.close());
                let (id, index) = (item_id("fc"), self.output.len());
                let call_id = new_call_id();
                events.push(self.event(
                    "response.output_item.added",
                    json!({"output_index": index, "item": {
                        "id": id, "type": "function_call", "status": "in_progress",
                        "call_id": call_id, "name": name, "arguments": ""}}),
                ));
                self.open_call_index = Some(call_idx);
                self.open = Some(Open::FunctionCall {
                    id,
                    call_id,
                    name,
                    arguments: String::new(),
                    index,
                });
            }
            Piece::ToolCallArgDelta {
                index: call_idx,
                delta,
            } => {
                if self.open_call_index == Some(call_idx)
                    && !delta.is_empty()
                    && let Some(Open::FunctionCall {
                        id,
                        arguments,
                        index,
                        ..
                    }) = &mut self.open
                {
                    arguments.push_str(&delta);
                    let (id, index) = (id.clone(), *index);
                    events.push(self.event(
                        "response.function_call_arguments.delta",
                        json!({"item_id": id, "output_index": index, "delta": delta}),
                    ));
                }
            }
            Piece::ToolCallEnd { index: call_idx } => {
                if self.open_call_index == Some(call_idx) {
                    events.extend(self.close());
                }
            }
        }
        events
    }

    /// The choice ended: close its last item and say how the response ended.
    fn finish(&mut self, done: &ChoiceDone, prompt_tokens: usize) -> Vec<(String, Value)> {
        // A reply with nothing in it (a budget spent on text that decodes to
        // nothing) is still a message, as it is in OpenAI's API.
        let mut events = if self.output.is_empty() && self.open.is_none() {
            self.open_message()
        } else {
            Vec::new()
        };
        events.extend(self.close());
        let usage = json!({
            "input_tokens": prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": done.metrics.as_ref().map_or(0, |m| m.cached_prompt_tokens)
            },
            "output_tokens": done.finish.completion_tokens,
            "output_tokens_details": {"reasoning_tokens": done.finish.reasoning_tokens},
            "total_tokens": prompt_tokens + done.finish.completion_tokens,
        });
        let (name, status, incomplete) = if done.finish.reason == "length" {
            (
                "response.incomplete",
                "incomplete",
                Some("max_output_tokens"),
            )
        } else {
            ("response.completed", "completed", None)
        };
        let response = self.object(status, Some(usage), incomplete, None);
        events.push(self.event(name, json!({"response": response})));
        events
    }

    fn fail(&mut self, failure: &Failure) -> Vec<(String, Value)> {
        let error = match failure {
            Failure::Timeout(secs) => ServeError::Timeout(*secs),
            Failure::Engine(message) => {
                tracing::error!("Responses generation error: {message}");
                ServeError::Internal(message.clone())
            }
        };
        let info = error.describe();
        let response = self.object(
            "failed",
            None,
            None,
            Some(json!({"code": info.kind, "message": info.message})),
        );
        vec![self.event("response.failed", json!({"response": response}))]
    }
}

fn sse_event((name, body): (String, Value)) -> Event {
    Event::default().event(name).data(body.to_string())
}

// ────────────────────────────────────────────────────────────────────────────
// Handler
// ────────────────────────────────────────────────────────────────────────────

/// `POST /v1/responses`.
pub async fn responses(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    crate::auth_scope::MaybeAuth(auth): crate::auth_scope::MaybeAuth,
    ApiJson(req): ApiJson<ResponsesRequest>,
) -> Result<Response, ServeError> {
    let exactness_floor = crate::contracts::ExactnessFloorRequest::from_headers(&headers)?;
    let tenant_key_hash = crate::auth_scope::tenant_key_hash_from_headers(&headers, auth.as_ref());
    let cache_salt = state.derive_cache_salt(&headers, auth.as_ref());
    let run = prepare_responses_run(&state, req, tenant_key_hash, cache_salt).await?;
    let will_batch = crate::routes::will_use_continuous_batching(
        &run.engine,
        &run.prepared.prompt,
        &run.prepared.params,
    );
    let preview_cert = run.engine.certify_request_preview(
        &run.prepared.params,
        run.prepared.prompt.has_media(),
        will_batch,
    );
    preview_cert.verify_floor(exactness_floor)?;
    let stream = run.stream;
    let prompt_tokens = run.prompt_tokens;
    let permit = run.permit;
    let mut builder = run.builder;
    let cache_why_slot = run.cache_why_slot;
    let history = Arc::clone(&state);
    let base_messages = run.messages;

    let choice = generate::start_choice(
        &state,
        &run.engine,
        &run.prepared.prompt,
        &run.prepared.params,
        Some(&run.plan),
        stream,
    )?;

    if stream {
        let opening: Vec<Event> = builder.start().into_iter().map(sse_event).collect();
        let convert = move |_: usize, event: ChoiceEvent, _: &mut StreamTotals| -> Vec<Event> {
            let events = match event {
                ChoiceEvent::Piece(piece) => builder.piece(piece),
                ChoiceEvent::PromptLogprobs(_) => Vec::new(),
                ChoiceEvent::Done(done) => {
                    // Close open message/reasoning items into `builder.output` BEFORE persisting.
                    let events = builder.finish(&done, prompt_tokens);
                    persist_response_turn(
                        &history.response_history,
                        tenant_key_hash,
                        &builder,
                        &base_messages,
                    );
                    events
                }
                ChoiceEvent::Failed(failure) => builder.fail(&failure),
            };
            events.into_iter().map(sse_event).collect()
        };
        let state_for_closing = Arc::clone(&state);
        let closing = move |_: &StreamTotals| -> Vec<Event> {
            crate::routes::record_cache_why_slot(&state_for_closing.telemetry, &cache_why_slot);
            Vec::new()
        };
        // The Responses stream has no `[DONE]`: `response.completed` ends it.
        let body = merged_sse(permit, opening, vec![choice], 1, convert, closing);
        let mut response = sse_response(body);
        crate::contracts::attach_contract_headers(&mut response, &preview_cert);
        return Ok(response);
    }

    let _ = builder.start();
    let done = generate::drain_choice(choice, |piece| {
        let _ = builder.piece(piece);
    })
    .await?;
    let actual_cert = done
        .metrics
        .as_ref()
        .map(|m| m.exactness.clone())
        .unwrap_or(preview_cert);
    let events = builder.finish(&done, prompt_tokens);
    let cache_why = crate::routes::record_cache_why_slot(&state.telemetry, &cache_why_slot);
    let response = events
        .into_iter()
        .last()
        .map(|(_, body)| body["response"].clone())
        .unwrap_or(Value::Null);
    persist_response_turn(
        &state.response_history,
        tenant_key_hash,
        &builder,
        &base_messages,
    );
    let mut http_response = Json(response).into_response();
    crate::routes::attach_cache_why_header(&mut http_response, cache_why);
    crate::contracts::attach_contract_headers(&mut http_response, &actual_cert);
    Ok(http_response)
}

/// `GET /v1/responses` — OpenAI Responses API over RFC 6455 WebSocket.
///
/// Clients send either `{"type": "response.create", "response": {...}}` or a
/// top-level `ResponsesRequest` JSON text frame and receive exact Responses
/// lifecycle frames (`response.created`, deltas, `response.completed`).
///
/// Enforces Host DNS-rebinding & Origin CSWSH checks matching the server's
/// loopback/CORS policy, caps concurrent WebSocket connections via
/// `AppState::ws_permits`, requires RFC 6455 client masking and cumulative
/// frame-size bounds, and immediately cancels in-flight generation on incoming
/// `Close` frames.
pub async fn responses_ws(
    State(state): State<Arc<AppState>>,
    mut req: Request,
) -> Result<Response, ServeError> {
    if let Err(reason) = state.security.check_host(req.headers()) {
        tracing::warn!(
            reason,
            "blocked WebSocket upgrade with disallowed Host header"
        );
        return Ok(crate::server::forbidden_response(reason));
    }
    if let Err(reason) = state.security.check_origin(req.headers()) {
        tracing::warn!(
            origin = ?req.headers().get(axum::http::header::ORIGIN),
            reason,
            "blocked cross-origin WebSocket upgrade (CSWSH protection)"
        );
        return Ok(crate::server::forbidden_response(reason));
    }
    if !crate::websocket::is_upgrade_request(req.headers()) {
        return Err(ServeError::BadRequest(
            "GET /v1/responses requires WebSocket upgrade headers (`Upgrade: websocket`)".into(),
        ));
    }
    let key = req
        .headers()
        .get("sec-websocket-key")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .ok_or_else(|| ServeError::BadRequest("missing Sec-WebSocket-Key".into()))?;
    let ws_permit = Arc::clone(&state.ws_permits)
        .try_acquire_owned()
        .map_err(|_| ServeError::Busy)?;
    let auth = req
        .extensions()
        .get::<crate::auth_scope::AuthenticatedKey>()
        .cloned();
    let tenant_key_hash =
        crate::auth_scope::tenant_key_hash_from_headers(req.headers(), auth.as_ref());
    let cache_salt = state.derive_cache_salt(req.headers(), auth.as_ref());
    let on_upgrade = hyper::upgrade::on(&mut req);
    tokio::spawn(async move {
        let _ws_permit = ws_permit;
        let Ok(upgraded) = on_upgrade.await else {
            return;
        };
        let io = hyper_util::rt::TokioIo::new(upgraded);
        let (ws_read, mut ws_write) = tokio::io::split(io);
        let generating = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (mut frame_rx, reader_task) =
            spawn_ws_reader_task(ws_read, WS_IDLE_TIMEOUT, Arc::clone(&generating));

        while let Some(incoming) = frame_rx.recv().await {
            match incoming {
                Ok(frame) => match frame.opcode {
                    crate::websocket::Opcode::Close => {
                        let _ = crate::websocket::write_close(
                            &mut ws_write,
                            crate::websocket::CLOSE_NORMAL,
                            "",
                        )
                        .await;
                        break;
                    }
                    crate::websocket::Opcode::Ping => {
                        if crate::websocket::write_frame(
                            &mut ws_write,
                            crate::websocket::Opcode::Pong,
                            &frame.payload,
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                    }
                    crate::websocket::Opcode::Text => {
                        if matches!(
                            handle_ws_text_frame(
                                &state,
                                &mut frame_rx,
                                &mut ws_write,
                                &generating,
                                &frame.payload,
                                tenant_key_hash,
                                cache_salt,
                            )
                            .await,
                            WsLoopAction::Break
                        ) {
                            break;
                        }
                    }
                    _ => {}
                },
                Err(crate::websocket::WsError::Protocol { code, reason }) => {
                    let _ = crate::websocket::write_close(&mut ws_write, code, reason).await;
                    break;
                }
                Err(crate::websocket::WsError::IdleTimeout) => {
                    let _ = crate::websocket::write_close(
                        &mut ws_write,
                        crate::websocket::CLOSE_NORMAL,
                        "idle timeout",
                    )
                    .await;
                    break;
                }
                Err(crate::websocket::WsError::Timeout) => {
                    let _ = crate::websocket::write_close(
                        &mut ws_write,
                        crate::websocket::CLOSE_PROTOCOL_ERROR,
                        "frame read timeout",
                    )
                    .await;
                    break;
                }
                Err(crate::websocket::WsError::Io(_)) => break,
            }
        }
        reader_task.abort();
    });
    Ok(crate::websocket::switching_protocols_response(&key))
}

/// Dedicated cancel-safe WebSocket frame reader task.
///
/// Preserves [`crate::websocket::FragmentState`] across interleaved Ping/Pong
/// control frames and ignores between-frame [`crate::websocket::WsError::IdleTimeout`]
/// while `generating` is `true` so long-running streaming generations are never
/// killed by a passive client, while still aborting immediately on `Close`,
/// mid-frame stalls (`Timeout`), protocol violations, or EOF.
fn spawn_ws_reader_task<R>(
    mut ws_read: R,
    idle_timeout: std::time::Duration,
    generating: Arc<std::sync::atomic::AtomicBool>,
) -> (
    tokio::sync::mpsc::Receiver<Result<crate::websocket::Frame, crate::websocket::WsError>>,
    tokio::task::JoinHandle<()>,
)
where
    R: tokio::io::AsyncReadExt + Unpin + Send + 'static,
{
    let (frame_tx, frame_rx) = tokio::sync::mpsc::channel(8);
    let handle = tokio::spawn(async move {
        let mut frag_state = crate::websocket::FragmentState::default();
        loop {
            match crate::websocket::read_client_frame(&mut ws_read, &mut frag_state, idle_timeout)
                .await
            {
                Ok(Some(frame)) => {
                    if frame_tx.send(Ok(frame)).await.is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(crate::websocket::WsError::IdleTimeout) => {
                    if generating.load(std::sync::atomic::Ordering::Acquire) {
                        continue;
                    }
                    let _ = frame_tx
                        .send(Err(crate::websocket::WsError::IdleTimeout))
                        .await;
                    break;
                }
                Err(err) => {
                    let _ = frame_tx.send(Err(err)).await;
                    break;
                }
            }
        }
    });
    (frame_rx, handle)
}

struct GeneratingGuard(Arc<std::sync::atomic::AtomicBool>);

impl GeneratingGuard {
    fn enter(flag: &Arc<std::sync::atomic::AtomicBool>) -> Self {
        flag.store(true, std::sync::atomic::Ordering::Release);
        Self(Arc::clone(flag))
    }
}

impl Drop for GeneratingGuard {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WsLoopAction {
    Continue,
    Break,
}

async fn drive_ws_generation_stream<S, W, F>(
    frame_rx: &mut tokio::sync::mpsc::Receiver<
        Result<crate::websocket::Frame, crate::websocket::WsError>,
    >,
    writer: &mut W,
    mut stream: std::pin::Pin<Box<S>>,
    mut on_event: F,
) -> WsLoopAction
where
    S: futures::Stream<Item = ChoiceEvent> + Send,
    W: tokio::io::AsyncWriteExt + Unpin,
    F: FnMut(ChoiceEvent) -> Vec<(String, Value)>,
{
    loop {
        tokio::select! {
            biased;
            incoming = frame_rx.recv() => {
                match incoming {
                    Some(Ok(frame)) => match frame.opcode {
                        crate::websocket::Opcode::Close => {
                            let _ = crate::websocket::write_close(
                                writer,
                                crate::websocket::CLOSE_NORMAL,
                                "",
                            )
                            .await;
                            return WsLoopAction::Break;
                        }
                        crate::websocket::Opcode::Ping => {
                            if crate::websocket::write_frame(
                                writer,
                                crate::websocket::Opcode::Pong,
                                &frame.payload,
                            )
                            .await
                            .is_err()
                            {
                                return WsLoopAction::Break;
                            }
                        }
                        crate::websocket::Opcode::Pong => {}
                        crate::websocket::Opcode::Text | crate::websocket::Opcode::Binary => {
                            let err = json!({
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "code": "response_in_progress",
                                    "message": "cannot submit a new request while a response stream is in progress",
                                }
                            });
                            if crate::websocket::write_text(writer, &err.to_string())
                                .await
                                .is_err()
                            {
                                return WsLoopAction::Break;
                            }
                        }
                        _ => {}
                    },
                    Some(Err(crate::websocket::WsError::Protocol { code, reason })) => {
                        let _ = crate::websocket::write_close(writer, code, reason).await;
                        return WsLoopAction::Break;
                    }
                    Some(Err(crate::websocket::WsError::IdleTimeout)) => {
                        let _ = crate::websocket::write_close(
                            writer,
                            crate::websocket::CLOSE_NORMAL,
                            "idle timeout",
                        )
                        .await;
                        return WsLoopAction::Break;
                    }
                    Some(Err(crate::websocket::WsError::Timeout)) => {
                        let _ = crate::websocket::write_close(
                            writer,
                            crate::websocket::CLOSE_PROTOCOL_ERROR,
                            "frame read timeout",
                        )
                        .await;
                        return WsLoopAction::Break;
                    }
                    Some(Err(crate::websocket::WsError::Io(_))) | None => {
                        return WsLoopAction::Break;
                    }
                }
            }
            maybe_ev = futures::StreamExt::next(&mut stream) => {
                let Some(ev) = maybe_ev else {
                    return WsLoopAction::Continue;
                };
                for (_, body) in on_event(ev) {
                    if crate::websocket::write_text(writer, &body.to_string())
                        .await
                        .is_err()
                    {
                        return WsLoopAction::Break;
                    }
                }
            }
        }
    }
}

async fn handle_ws_text_frame<W: tokio::io::AsyncWriteExt + Unpin>(
    state: &Arc<AppState>,
    frame_rx: &mut tokio::sync::mpsc::Receiver<
        Result<crate::websocket::Frame, crate::websocket::WsError>,
    >,
    writer: &mut W,
    generating: &Arc<std::sync::atomic::AtomicBool>,
    payload: &[u8],
    tenant_key_hash: [u8; 32],
    cache_salt: u64,
) -> WsLoopAction {
    let val: Value = match serde_json::from_slice(payload) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({"type": "error", "error": {"message": format!("invalid JSON: {e}")}});
            return match crate::websocket::write_text(writer, &err.to_string()).await {
                Ok(()) => WsLoopAction::Continue,
                Err(_) => WsLoopAction::Break,
            };
        }
    };
    let req_val = if val.get("type").and_then(|v| v.as_str()) == Some("response.create") {
        val.get("response").cloned().unwrap_or(val)
    } else {
        val
    };
    let parsed: ResponsesRequest = match serde_json::from_value(req_val) {
        Ok(r) => r,
        Err(e) => {
            let err =
                json!({"type": "error", "error": {"message": format!("invalid request: {e}")}});
            return match crate::websocket::write_text(writer, &err.to_string()).await {
                Ok(()) => WsLoopAction::Continue,
                Err(_) => WsLoopAction::Break,
            };
        }
    };
    let _generating_guard = GeneratingGuard::enter(generating);
    let mut run = match prepare_responses_run(state, parsed, tenant_key_hash, cache_salt).await {
        Ok(r) => r,
        Err(e) => {
            let info = e.describe();
            let err =
                json!({"type": "error", "error": {"code": info.kind, "message": info.message}});
            return match crate::websocket::write_text(writer, &err.to_string()).await {
                Ok(()) => WsLoopAction::Continue,
                Err(_) => WsLoopAction::Break,
            };
        }
    };
    let choice = match generate::start_choice(
        state,
        &run.engine,
        &run.prepared.prompt,
        &run.prepared.params,
        Some(&run.plan),
        true,
    ) {
        Ok(choice) => Box::pin(choice),
        Err(e) => {
            let info = e.describe();
            let err =
                json!({"type": "error", "error": {"code": info.kind, "message": info.message}});
            return match crate::websocket::write_text(writer, &err.to_string()).await {
                Ok(()) => WsLoopAction::Continue,
                Err(_) => WsLoopAction::Break,
            };
        }
    };
    for (_, ev) in run.builder.start() {
        if crate::websocket::write_text(writer, &ev.to_string())
            .await
            .is_err()
        {
            return WsLoopAction::Break;
        }
    }
    let _permit = run.permit;
    let prompt_tokens = run.prompt_tokens;
    let base_messages = run.messages;
    let cache_why_slot = run.cache_why_slot;
    let action = drive_ws_generation_stream(frame_rx, writer, choice, |ev| match ev {
        ChoiceEvent::Piece(piece) => run.builder.piece(piece),
        ChoiceEvent::PromptLogprobs(_) => Vec::new(),
        ChoiceEvent::Done(done) => {
            // Close open message/reasoning items into `run.builder.output` BEFORE persisting.
            let events = run.builder.finish(&done, prompt_tokens);
            persist_response_turn(
                &state.response_history,
                tenant_key_hash,
                &run.builder,
                &base_messages,
            );
            events
        }
        ChoiceEvent::Failed(fail) => run.builder.fail(&fail),
    })
    .await;
    crate::routes::record_cache_why_slot(&state.telemetry, &cache_why_slot);
    action
}

struct PreparedResponsesRun {
    engine: Arc<crate::engine::InferenceEngine>,
    messages: Vec<ChatMessage>,
    plan: ToolPlan,
    prepared: generate::Prepared,
    prompt_tokens: usize,
    permit: tokio::sync::OwnedSemaphorePermit,
    builder: ResponseBuilder,
    cache_why_slot: Arc<std::sync::atomic::AtomicU8>,
    stream: bool,
}

async fn prepare_responses_run(
    state: &Arc<AppState>,
    req: ResponsesRequest,
    tenant_key_hash: [u8; 32],
    cache_salt: u64,
) -> Result<PreparedResponsesRun, ServeError> {
    let (engine, resolved) = state.resolve_llm_or_load(&req.model).await?;
    reject_unsupported(&req.other, UNSUPPORTED)?;
    if req.include.as_ref().is_some_and(|i| !i.is_empty()) {
        return Err(ServeError::unsupported(
            "include",
            "no extra output (logprobs, encrypted reasoning, search results) can be included",
        ));
    }
    let mut messages = Vec::new();
    if let Some(ref prev_id) = req.previous_response_id {
        let history = state
            .response_history
            .get_for_tenant(&tenant_key_hash, prev_id)
            .ok_or_else(|| {
                ServeError::invalid(
                    "previous_response_id",
                    format!(
                        "unknown `previous_response_id` `{prev_id}`; no response with that id is cached"
                    ),
                )
            })?;
        messages.extend(history);
    }
    let new_messages = input_messages(req.instructions.as_deref(), &req.input)?;
    if let Some(first_new) = new_messages.first()
        && first_new.role == "system"
        && let Some(first_prev) = messages.first_mut()
        && first_prev.role == "system"
    {
        // Replace the prior system instructions rather than injecting a
        // duplicate mid-conversation `system` message when chaining
        // `previous_response_id` with updated `instructions`.
        *first_prev = first_new.clone();
        messages.extend(new_messages.into_iter().skip(1));
    } else {
        messages.extend(new_messages);
    }
    let tools = function_tools(req.tools.as_deref().unwrap_or_default())?;
    let plan = tool_plan(&req, tools, engine.tool_format())?;
    let format = response_format(req.text.as_ref())?;
    let stream = req.stream.unwrap_or(false);
    let store = req.store.unwrap_or(true);
    let permit = state.try_acquire_request_permit()?;

    let mut kwargs = pmetal_data::chat_templates::ChatTemplateKwargs::new();
    if let Some(effort) = req.reasoning.as_ref().and_then(|r| r.effort.as_deref()) {
        kwargs.set_default(
            pmetal_data::chat_templates::ChatTemplateKwargs::REASONING_EFFORT,
            effort,
        );
    }
    let mut prepared = generate::prepare(
        &engine,
        &messages,
        &plan,
        &kwargs,
        &SamplingRequest {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            max_tokens: req.max_output_tokens,
            ..SamplingRequest::default()
        },
        &ResolvedStops::default(),
        format.as_ref(),
        resolved.adapter,
    )
    .await?;
    prepared.prompt.set_cache_salt(cache_salt);
    let cache_why_slot = prepared.prompt.attach_cache_why();
    let prompt_tokens = prepared.prompt.input_ids.len();

    let echo = Echo {
        model: resolved.model_id,
        instructions: req.instructions.clone(),
        max_output_tokens: req.max_output_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        parallel_tool_calls: req.parallel_tool_calls != Some(false),
        tool_choice: req.tool_choice.clone().unwrap_or_else(|| json!("auto")),
        tools: Value::Array(req.tools.clone().unwrap_or_default()),
        text: json!({"format": req.text.as_ref().and_then(|t| t.format.clone()).unwrap_or_else(|| json!({"type": "text"}))}),
        reasoning_effort: req.reasoning.as_ref().and_then(|r| r.effort.clone()),
        previous_response_id: req.previous_response_id.clone(),
    };
    Ok(PreparedResponsesRun {
        engine,
        messages,
        plan,
        prepared,
        prompt_tokens,
        permit,
        builder: ResponseBuilder::new(echo, store),
        cache_why_slot,
        stream,
    })
}

/// Convert a completed Responses `output` item array into a replayable
/// assistant [`ChatMessage`], preserving `message` text, `reasoning` items,
/// and `function_call` items.
///
/// Returns `None` only when the assistant produced neither text, nor
/// reasoning, nor any tool calls (preventing empty assistant turns from being
/// persisted).
fn output_items_to_assistant_message(output: &[Value]) -> Option<ChatMessage> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    for item in output {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    for part in parts {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            content.push_str(text);
                        }
                    }
                }
            }
            Some("reasoning") => {
                let parts = item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .chain(
                        item.get("summary")
                            .and_then(Value::as_array)
                            .into_iter()
                            .flatten(),
                    );
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        reasoning.push_str(text);
                    }
                }
            }
            Some("function_call") => {
                if let Some(name) = item
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let arguments = item
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new()));
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    tool_calls.push(ToolCall {
                        id: call_id,
                        tool_type: "function".to_owned(),
                        function: FunctionCall {
                            name: name.to_owned(),
                            arguments,
                        },
                    });
                }
            }
            _ => {}
        }
    }

    if content.is_empty() && tool_calls.is_empty() && reasoning.is_empty() {
        return None;
    }

    let mut message = ChatMessage::text("assistant", content);
    if !tool_calls.is_empty() {
        message.tool_calls = Some(tool_calls);
    }
    if !reasoning.is_empty() {
        message.reasoning_content = Some(reasoning);
    }
    Some(message)
}

/// Persist the completed assistant turn to `history` when `builder.store` is
/// enabled and the assistant emitted at least one non-empty text, reasoning,
/// or `function_call` item.
fn persist_response_turn(
    history: &ResponseHistory,
    tenant_key_hash: [u8; 32],
    builder: &ResponseBuilder,
    base_messages: &[ChatMessage],
) {
    if !builder.store {
        return;
    }
    if let Some(assistant_msg) = output_items_to_assistant_message(&builder.output) {
        let mut full = base_messages.to_vec();
        full.push(assistant_msg);
        history.insert_for_tenant(tenant_key_hash, builder.id.clone(), full);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ServedModels;
    use crate::server::{ServeConfig, build_router_for};
    use axum::body::Body;
    use axum::http::{StatusCode, header};
    use tower::ServiceExt as _;

    #[tokio::test]
    async fn responses_ws_blocks_cswsh_origin_and_allows_same_origin() {
        let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
        let router = build_router_for(ServedModels::default(), &cfg);

        // Cross-origin WebSocket upgrade attempt (CSWSH) must be rejected with 403.
        let evil_ws = axum::http::Request::get("/v1/responses")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "https://evil.example")
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow (RFC 6455 sample nonce)
            .body(Body::empty())
            .unwrap();
        let resp = router.clone().oneshot(evil_ws).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Same-origin WebSocket upgrade succeeds with 101 Switching Protocols.
        let ok_ws = axum::http::Request::get("/v1/responses")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "http://localhost:8080")
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow (RFC 6455 sample nonce)
            .body(Body::empty())
            .unwrap();
        let ok_resp = router.oneshot(ok_ws).await.unwrap();
        assert_eq!(ok_resp.status(), StatusCode::SWITCHING_PROTOCOLS);
    }

    #[tokio::test]
    async fn ws_generation_cancels_immediately_on_incoming_close_frame() {
        let (frame_tx, mut frame_rx) = tokio::sync::mpsc::channel(4);
        let (mut client_read, mut server_write) = tokio::io::duplex(4096);

        // Generation stream that never yields a token (simulates slow prefill/decode).
        let stalled_stream = Box::pin(futures::stream::pending::<ChoiceEvent>());

        frame_tx
            .send(Ok(crate::websocket::Frame {
                opcode: crate::websocket::Opcode::Close,
                payload: Vec::new(),
            }))
            .await
            .unwrap();

        let action = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            drive_ws_generation_stream(&mut frame_rx, &mut server_write, stalled_stream, |_| {
                Vec::new()
            }),
        )
        .await
        .expect("Close frame must cancel stalled generation immediately");
        assert_eq!(action, WsLoopAction::Break);

        // Server replied with Close 1000.
        let mut state = crate::websocket::FragmentState::default();
        let reply = crate::websocket::read_server_frame(
            &mut client_read,
            &mut state,
            std::time::Duration::from_secs(1),
        )
        .await
        .unwrap()
        .expect("server close reply");
        assert_eq!(reply.opcode, crate::websocket::Opcode::Close);
        assert_eq!(
            u16::from_be_bytes([reply.payload[0], reply.payload[1]]),
            crate::websocket::CLOSE_NORMAL
        );
    }

    #[tokio::test]
    async fn responses_ws_enforces_max_concurrent_connection_semaphore() {
        let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
        let (router, state) =
            crate::server::build_router_for_with_state(ServedModels::default(), &cfg);

        // Exhaust all WebSocket connection permits.
        let _held = Arc::clone(&state.ws_permits)
            .try_acquire_many_owned(MAX_CONCURRENT_WS_CONNECTIONS as u32)
            .unwrap();

        let ws_req = axum::http::Request::get("/v1/responses")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "http://localhost:8080")
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow (RFC 6455 sample nonce)
            .body(Body::empty())
            .unwrap();
        let resp = router.oneshot(ws_req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "1");
    }

    #[tokio::test]
    async fn ws_reader_survives_idle_timeout_while_generating_and_closes_when_idle() {
        let (_client_write, server_read) = tokio::io::duplex(4096);
        let (mut client_read, mut server_write) = tokio::io::duplex(4096);
        let generating = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let guard = GeneratingGuard::enter(&generating);
        let (mut frame_rx, reader_task) = spawn_ws_reader_task(
            server_read,
            std::time::Duration::from_millis(25),
            Arc::clone(&generating),
        );

        // 1. Active generation exceeding 3x the idle timeout must NOT be aborted.
        let slow_stream = Box::pin(futures::stream::unfold(0u8, |step| async move {
            if step == 0 {
                tokio::time::sleep(std::time::Duration::from_millis(90)).await;
                Some((
                    ChoiceEvent::Piece(Piece::Content {
                        text: "hello".into(),
                        logprobs: Vec::new(),
                    }),
                    1,
                ))
            } else {
                None
            }
        }));
        let action = drive_ws_generation_stream(
            &mut frame_rx,
            &mut server_write,
            slow_stream,
            |ev| match ev {
                ChoiceEvent::Piece(Piece::Content { text, .. }) => {
                    vec![("delta".into(), json!({ "delta": text }))]
                }
                _ => Vec::new(),
            },
        )
        .await;
        assert_eq!(
            action,
            WsLoopAction::Continue,
            "active streaming generation must survive past idle timeout"
        );
        drop(guard);

        // Verify the streamed token frame arrived cleanly.
        let mut frag = crate::websocket::FragmentState::default();
        let out = crate::websocket::read_server_frame(
            &mut client_read,
            &mut frag,
            std::time::Duration::from_secs(1),
        )
        .await
        .unwrap()
        .expect("token frame");
        assert_eq!(out.opcode, crate::websocket::Opcode::Text);
        assert!(String::from_utf8(out.payload).unwrap().contains("hello"));

        // 2. Once generation finishes (`generating == false`), idle socket reports IdleTimeout.
        let idle_res = tokio::time::timeout(std::time::Duration::from_millis(200), frame_rx.recv())
            .await
            .expect("idle non-generating connection must time out")
            .expect("idle timeout event");
        assert!(matches!(
            idle_res,
            Err(crate::websocket::WsError::IdleTimeout)
        ));
        reader_task.abort();
    }

    fn dummy_echo() -> Echo {
        Echo {
            model: "test-model".into(),
            instructions: None,
            max_output_tokens: Some(64),
            temperature: Some(0.0),
            top_p: None,
            parallel_tool_calls: true,
            tool_choice: json!("auto"),
            tools: json!([]),
            text: json!({"format": {"type": "text"}}),
            reasoning_effort: None,
            previous_response_id: None,
        }
    }

    fn dummy_done() -> ChoiceDone {
        ChoiceDone {
            finish: crate::assemble::Finish {
                reason: "stop",
                stop_sequence: None,
                completion_tokens: 4,
                reasoning_tokens: 2,
            },
            metrics: None,
        }
    }

    #[test]
    fn output_items_preserve_function_calls_reasoning_and_skip_empty_turns() {
        // 1. Tool-call-only reply must preserve function_call rather than dropping it.
        let mut builder = ResponseBuilder::new(dummy_echo(), true);
        let _ = builder.start();
        let _ = builder.piece(Piece::Reasoning("Need to check weather.".into()));
        let _ = builder.piece(Piece::ToolCall(crate::tools::ParsedCall {
            name: "get_weather".into(),
            arguments: r#"{"city":"SF"}"#.into(),
        }));
        let events = builder.finish(&dummy_done(), 12);
        let completed = events.last().unwrap().1["response"].clone();
        assert_eq!(completed["store"], true);

        let msg = output_items_to_assistant_message(&builder.output)
            .expect("tool-only + reasoning turn must produce an assistant message");
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.content, "");
        assert_eq!(
            msg.reasoning_content.as_deref(),
            Some("Need to check weather.")
        );
        let calls = msg.tool_calls.expect("function_call preserved");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, json!(r#"{"city":"SF"}"#));
        assert!(calls[0].id.as_deref().unwrap().starts_with("call_"));

        // 2. Plain text reply after finish() closes Open::Message into output.
        let mut text_builder = ResponseBuilder::new(dummy_echo(), true);
        let _ = text_builder.start();
        let _ = text_builder.piece(Piece::Content {
            text: "Sunny in SF.".into(),
            logprobs: Vec::new(),
        });
        let _ = text_builder.finish(&dummy_done(), 10);
        let text_msg =
            output_items_to_assistant_message(&text_builder.output).expect("text reply preserved");
        assert_eq!(text_msg.content, "Sunny in SF.");
        assert!(text_msg.tool_calls.is_none());

        // 3. Completely empty reply produces None (never stores empty assistant turns).
        let mut empty_builder = ResponseBuilder::new(dummy_echo(), true);
        let _ = empty_builder.start();
        let _ = empty_builder.finish(&dummy_done(), 10);
        assert!(output_items_to_assistant_message(&empty_builder.output).is_none());
    }

    #[test]
    fn response_history_isolates_tenants_and_prevents_cross_tenant_eviction() {
        let history = ResponseHistory::default();
        let tenant_a = crate::auth_scope::sha256_key("sk-tenant-a");
        let tenant_b = crate::auth_scope::sha256_key("sk-tenant-b");

        history.insert_for_tenant(
            tenant_a,
            "resp_alpha".into(),
            vec![
                ChatMessage::text("user", "secret A"),
                ChatMessage::text("assistant", "reply A"),
            ],
        );

        // Tenant B cannot read Tenant A's response ID.
        assert!(history.get_for_tenant(&tenant_b, "resp_alpha").is_none());
        assert!(history.get("resp_alpha").is_none());
        assert_eq!(
            history
                .get_for_tenant(&tenant_a, "resp_alpha")
                .unwrap()
                .len(),
            2
        );

        // Tenant B flooding beyond MAX_CACHED_RESPONSES must NOT evict Tenant A's entries.
        for i in 0..(MAX_CACHED_RESPONSES + 64) {
            history.insert_for_tenant(
                tenant_b,
                format!("resp_b_{i}"),
                vec![ChatMessage::text("user", format!("msg {i}"))],
            );
        }
        assert!(
            history.get_for_tenant(&tenant_a, "resp_alpha").is_some(),
            "tenant B inserts must not evict tenant A history"
        );
        // Tenant B's own oldest entry was evicted to stay bounded.
        assert!(history.get_for_tenant(&tenant_b, "resp_b_0").is_none());
        assert!(
            history
                .get_for_tenant(&tenant_b, &format!("resp_b_{}", MAX_CACHED_RESPONSES + 63))
                .is_some()
        );
    }

    #[test]
    fn store_flag_controls_persistence_and_wire_field() {
        let history = ResponseHistory::default();
        let tenant = crate::auth_scope::sha256_key("sk-store-test");
        let base = vec![ChatMessage::text("user", "hello")];

        // store = false -> wire says false and nothing persisted.
        let mut no_store = ResponseBuilder::new(dummy_echo(), false);
        let _ = no_store.start();
        let _ = no_store.piece(Piece::Content {
            text: "ephemeral".into(),
            logprobs: Vec::new(),
        });
        let events = no_store.finish(&dummy_done(), 5);
        assert_eq!(events.last().unwrap().1["response"]["store"], false);
        persist_response_turn(&history, tenant, &no_store, &base);
        assert!(history.get_for_tenant(&tenant, &no_store.id).is_none());

        // store = true -> wire says true and full conversation persisted.
        let mut with_store = ResponseBuilder::new(dummy_echo(), true);
        let _ = with_store.start();
        let _ = with_store.piece(Piece::Content {
            text: "persisted".into(),
            logprobs: Vec::new(),
        });
        let events = with_store.finish(&dummy_done(), 5);
        assert_eq!(events.last().unwrap().1["response"]["store"], true);
        persist_response_turn(&history, tenant, &with_store, &base);
        let stored = history
            .get_for_tenant(&tenant, &with_store.id)
            .expect("response persisted when store=true");
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[1].content, "persisted");
    }

    #[test]
    fn response_history_enforces_byte_budget_and_ttl() {
        let history = ResponseHistory::with_limits(512, Duration::from_secs(60));
        let tenant = [7u8; 32];
        let mk = |fill: usize| vec![ChatMessage::text("user", "x".repeat(fill))];

        history.insert_for_tenant(tenant, "r1".into(), mk(180));
        history.insert_for_tenant(tenant, "r2".into(), mk(180));
        assert!(history.total_bytes() <= 512);
        // Inserting a third entry must evict the oldest to honor the byte cap.
        history.insert_for_tenant(tenant, "r3".into(), mk(180));
        assert!(history.total_bytes() <= 512);
        assert!(history.get_for_tenant(&tenant, "r1").is_none());
        assert!(history.get_for_tenant(&tenant, "r3").is_some());
        // Single entry exceeding max_bytes is rejected without OOMing.
        history.insert_for_tenant(tenant, "huge".into(), mk(2048));
        assert!(history.get_for_tenant(&tenant, "huge").is_none());

        // TTL expiry removes stale entries.
        let expiring = ResponseHistory::with_limits(4096, Duration::from_millis(1));
        expiring.insert_for_tenant(tenant, "old".into(), mk(16));
        std::thread::sleep(Duration::from_millis(10));
        assert!(expiring.get_for_tenant(&tenant, "old").is_none());
        assert_eq!(expiring.total_bytes(), 0);
    }

    #[test]
    fn response_history_caps_per_tenant_bytes_before_cross_tenant_eviction() {
        let history = ResponseHistory::with_limits(2048, Duration::from_secs(60));
        let tenant_a = crate::auth_scope::sha256_key("sk-victim-a");
        let tenant_b = crate::auth_scope::sha256_key("sk-flood-b");
        let mk = |fill: usize| vec![ChatMessage::text("user", "y".repeat(fill))];

        // Tenant A stores a single modest entry.
        history.insert_for_tenant(tenant_a, "victim".into(), mk(64));
        // Tenant B floods far more than max_bytes with many medium entries.
        for i in 0..32 {
            history.insert_for_tenant(tenant_b, format!("flood_{i}"), mk(128));
        }
        // Tenant B must also be unable to evict Tenant A with an oversized single entry.
        history.insert_for_tenant(tenant_b, "oversized".into(), mk(1500));

        assert!(history.total_bytes() <= 2048);
        assert!(
            history.get_for_tenant(&tenant_a, "victim").is_some(),
            "tenant B byte flood must evict its own oldest entries, not tenant A"
        );
        assert!(history.get_for_tenant(&tenant_b, "flood_0").is_none());
        assert!(history.get_for_tenant(&tenant_b, "oversized").is_none());
        assert!(history.get_for_tenant(&tenant_b, "flood_31").is_some());
    }

    #[test]
    fn responses_streams_live_function_call_deltas_and_closes_on_finish() {
        let tok = Arc::new(pmetal_data::tokenizer::testing::byte_level_bpe(
            &[],
            &["<|im_start|>", "<tool_call>", "</tool_call>"],
            None,
        ));
        let prompt = tok.encode_with_special_tokens("<|im_start|>").unwrap();
        let mut asm = crate::assemble::Assembler::new(crate::assemble::AssemblerConfig {
            tokenizer: Arc::clone(&tok),
            prompt,
            stops: Vec::new(),
            tools: Some((
                crate::tools::ToolFormat::Hermes,
                crate::tools::ToolSet::default(),
            )),
            single_tool_call: false,
            stream_tool_calls: true,
        });
        let mut builder = ResponseBuilder::new(dummy_echo(), true);
        let _ = builder.start();
        let mut early = Vec::new();
        for id in tok
            .encode_with_special_tokens(
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Ber",
            )
            .unwrap()
        {
            for piece in asm.push(id, None) {
                early.extend(builder.piece(piece));
            }
        }
        assert!(
            early
                .iter()
                .any(|(name, _)| name == "response.output_item.added")
        );
        let early_args: String = early
            .iter()
            .filter(|(name, _)| name == "response.function_call_arguments.delta")
            .filter_map(|(_, body)| body["delta"].as_str())
            .collect();
        assert!(
            early_args.contains("Ber"),
            "expected live function_call_arguments.delta before </tool_call>, got {early:?}"
        );
        let mut tail = Vec::new();
        for id in tok
            .encode_with_special_tokens("lin\"}}</tool_call>")
            .unwrap()
        {
            for piece in asm.push(id, None) {
                tail.extend(builder.piece(piece));
            }
        }
        let (rest, fin) = asm.finish("stop");
        for piece in rest {
            tail.extend(builder.piece(piece));
        }
        assert_eq!(fin.reason, "tool_calls");
        assert!(tail.iter().any(|(name, body)| {
            name == "response.function_call_arguments.done"
                && body["arguments"].as_str() == Some(r#"{"city":"Berlin"}"#)
        }));
        assert!(
            tail.iter()
                .any(|(name, _)| name == "response.output_item.done")
        );
        let msg = output_items_to_assistant_message(&builder.output).expect("call persisted");
        assert_eq!(
            msg.tool_calls.unwrap()[0].function.arguments,
            json!(r#"{"city":"Berlin"}"#)
        );

        // Truncated function_call closes cleanly on finish().
        let mut trunc = ResponseBuilder::new(dummy_echo(), false);
        let _ = trunc.start();
        let _ = trunc.piece(Piece::ToolCallStart {
            index: 0,
            name: "ping".into(),
        });
        let fin_evs = trunc.finish(&dummy_done(), 5);
        assert!(fin_evs.iter().any(|(n, b)| {
            n == "response.function_call_arguments.done" && b["arguments"] == "{}"
        }));
        assert!(
            fin_evs
                .iter()
                .any(|(n, _)| n == "response.output_item.done")
        );
    }
}
