//! Enterprise drop-in API compatibility routes:
//!
//! - `POST /v1/tokenize` & `POST /tokenize`
//! - `POST /v1/detokenize` & `POST /detokenize`
//! - `POST /v1/apply-template` & `POST /apply-template`
//! - `GET/POST /v1/files`, `GET/DELETE /v1/files/{id}`, `GET /v1/files/{id}/content`
//! - `GET/POST /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel`
//! - `GET /props`
//! - `GET /slots`, `POST /slots/{id}` (`save` / `restore` / `erase`)
//! - `POST /v1/models/load`, `POST /v1/models/unload`
//! - `POST /v1/stream`, `GET /v1/stream/{id}`, `GET /v1/streams/lookup` (resumable SSE)

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use futures::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::error::ServeError;
use crate::routes::AppState;
use crate::types::ChatMessage;

/// Maximum bytes retained per uploaded file in [`EnterpriseState`].
const MAX_UPLOAD_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of retained uploaded files.
const MAX_FILES: usize = 128;
/// Maximum number of retained batch jobs.
const MAX_BATCHES: usize = 256;
/// Maximum number of retained resumable SSE streams.
const MAX_STREAMS: usize = 128;
/// Maximum buffered SSE events retained per resumable stream.
const MAX_STREAM_EVENTS: usize = 1024;
/// Maximum saved slot snapshots retained in memory.
const MAX_SLOT_SNAPSHOTS: usize = 32;

mod files_batches;
mod streams;
#[cfg(test)]
mod tests;

pub use files_batches::{
    CreateBatchRequest, cancel_batch, create_batch, create_file, delete_file, get_batch, get_file,
    get_file_content, list_batches, list_files,
};
pub use streams::{
    CreateStreamRequest, StreamLookupQuery, create_stream, lookup_streams, resume_stream,
};

/// Stored file object (OpenAI Files API shape).
#[derive(Debug, Clone, Serialize)]
pub struct FileRecord {
    pub id: String,
    pub object: &'static str,
    pub bytes: usize,
    pub created_at: i64,
    pub filename: String,
    pub purpose: String,
}

#[derive(Debug, Clone)]
struct StoredFile {
    meta: FileRecord,
    content: Vec<u8>,
}

/// Stored batch job object (OpenAI Batches API shape).
#[derive(Debug, Clone, Serialize)]
pub struct BatchRecord {
    pub id: String,
    pub object: &'static str,
    pub endpoint: String,
    pub input_file_id: String,
    pub completion_window: String,
    pub status: String,
    pub created_at: i64,
    pub output_file_id: Option<String>,
    pub metadata: Option<Value>,
}

/// One event frame stored inside a resumable SSE stream.
#[derive(Debug, Clone, Serialize)]
pub struct StreamEventFrame {
    pub seq: u64,
    pub event: String,
    pub data: String,
}

#[derive(Debug, Clone)]
struct ResumableStream {
    id: String,
    model: Option<String>,
    created_at: i64,
    finished: bool,
    next_seq: u64,
    events: VecDeque<StreamEventFrame>,
}

/// Snapshot metadata recorded by `POST /slots/{id}?action=save`.
#[derive(Debug, Clone, Serialize)]
pub struct SlotSnapshot {
    pub slot_id: usize,
    pub filename: String,
    pub saved_at: i64,
    pub n_ctx: usize,
    pub note: String,
}

/// Thread-safe in-memory backing store for enterprise drop-in endpoints.
#[derive(Debug, Default)]
pub struct EnterpriseState {
    next_id: AtomicU64,
    files: Mutex<HashMap<String, StoredFile>>,
    batches: Mutex<HashMap<String, BatchRecord>>,
    streams: Mutex<HashMap<String, ResumableStream>>,
    slot_snapshots: Mutex<HashMap<String, SlotSnapshot>>,
}

impl EnterpriseState {
    fn gen_id(&self, prefix: &str) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        format!(
            "{prefix}_{n}_{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        )
    }

    /// Create a new resumable stream and return its unique ID.
    pub fn create_stream(&self, model: Option<String>) -> String {
        let id = self.gen_id("str");
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        if streams.len() >= MAX_STREAMS
            && let Some(oldest) = streams
                .iter()
                .min_by_key(|(_, s)| s.created_at)
                .map(|(k, _)| k.clone())
        {
            streams.remove(&oldest);
        }
        streams.insert(
            id.clone(),
            ResumableStream {
                id: id.clone(),
                model,
                created_at: Utc::now().timestamp(),
                finished: false,
                next_seq: 1,
                events: VecDeque::new(),
            },
        );
        id
    }

    /// Append one event frame to a resumable stream, returning its sequence number.
    pub fn append_stream_event(&self, id: &str, event: &str, data: &str) -> Option<u64> {
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let stream = streams.get_mut(id)?;
        let seq = stream.next_seq;
        stream.next_seq += 1;
        if stream.events.len() >= MAX_STREAM_EVENTS {
            stream.events.pop_front();
        }
        stream.events.push_back(StreamEventFrame {
            seq,
            event: event.to_string(),
            data: data.to_string(),
        });
        Some(seq)
    }

    /// Mark a resumable stream completed.
    pub fn finish_stream(&self, id: &str) {
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(stream) = streams.get_mut(id) {
            stream.finished = true;
        }
    }
}

fn sanitize_safe_id(raw: &str) -> Result<String, ServeError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err(ServeError::BadRequest(format!(
            "invalid identifier `{trimmed}`"
        )));
    }
    Ok(trimmed.to_string())
}

// ────────────────────────────────────────────────────────────────────────────
// /v1/tokenize, /v1/detokenize, /v1/apply-template
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub add_special: bool,
}

/// `POST /v1/tokenize` (and `/tokenize`).
pub async fn tokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<Value>, ServeError> {
    let text =
        req.content.or(req.text).or(req.prompt).ok_or_else(|| {
            ServeError::BadRequest("missing `content`, `text`, or `prompt`".into())
        })?;
    let engine = state.llm()?;
    let tokenizer = engine.tokenizer_arc();
    let ids = tokenizer
        .encode_with_special_tokens(&text)
        .map_err(|e| ServeError::Internal(format!("tokenize failed: {e}")))?;
    let _ = req.add_special;
    Ok(Json(json!({
        "tokens": ids,
        "count": ids.len(),
    })))
}

#[derive(Debug, Deserialize)]
pub struct DetokenizeRequest {
    pub tokens: Vec<u32>,
}

/// `POST /v1/detokenize` (and `/detokenize`).
pub async fn detokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<Value>, ServeError> {
    let engine = state.llm()?;
    let content = engine.decode(&req.tokens)?;
    Ok(Json(json!({
        "content": content,
        "text": content,
    })))
}

#[derive(Debug, Deserialize)]
pub struct ApplyTemplateRequest {
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<pmetal_data::chat_templates::ToolDefinition>>,
    #[serde(default = "default_true")]
    pub add_generation_prompt: bool,
}

fn default_true() -> bool {
    true
}

/// `POST /v1/apply-template` (and `/apply-template`).
pub async fn apply_template(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ApplyTemplateRequest>,
) -> Result<Json<Value>, ServeError> {
    let engine = state.llm()?;
    let mut kwargs = pmetal_data::chat_templates::ChatTemplateKwargs::new();
    let _ = req.add_generation_prompt;
    let prompt = engine
        .prepare_chat(&req.messages, req.tools.as_deref(), &kwargs)
        .await?;
    let _ = &mut kwargs;
    let text = engine.decode_with_special_tokens(&prompt.input_ids)?;
    Ok(Json(json!({
        "prompt": text,
        "token_count": prompt.input_ids.len(),
    })))
}

/// `GET /props`
pub async fn props(State(state): State<Arc<AppState>>) -> Json<Value> {
    let engine = state.llm().ok();
    let max_slots = engine.map_or(1, |e| e.continuous_batching_capacity().max(1));
    let model_alias = engine.map(|e| e.model_id().to_string()).unwrap_or_default();
    let has_vision = false;
    #[cfg(feature = "speech")]
    let has_audio = state.speech.is_some() || state.transcription.is_some();
    #[cfg(not(feature = "speech"))]
    let has_audio = false;
    Json(json!({
        "default_generation_settings": {
            "n_ctx": 4096,
            "model": model_alias,
        },
        "total_slots": max_slots,
        "model_alias": model_alias,
        "modalities": {
            "vision": has_vision,
            "audio": has_audio,
        },
        "build_info": format!("pmetal-serve {}", env!("CARGO_PKG_VERSION")),
    }))
}

/// `GET /slots`
pub async fn list_slots(State(state): State<Arc<AppState>>) -> Json<Value> {
    let engine = state.llm().ok();
    let (active_slots, queued) = engine.map_or((0, 0), |e| e.continuous_batching_depth());
    let max_slots = engine.map_or(1, |e| e.continuous_batching_capacity().max(1));
    let slots: Vec<Value> = (0..max_slots)
        .map(|id| {
            json!({
                "id": id,
                "is_processing": id < active_slots,
                "n_ctx": 4096,
                "queued_requests": queued,
            })
        })
        .collect();
    Json(Value::Array(slots))
}

#[derive(Debug, Default, Deserialize)]
pub struct SlotActionQuery {
    #[serde(default)]
    pub action: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct SlotActionBody {
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub filename: Option<String>,
}

/// `POST /slots/{id}` — save / restore / erase slot snapshot metadata.
pub async fn slot_action(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<usize>,
    Query(query): Query<SlotActionQuery>,
    body: Option<Json<SlotActionBody>>,
) -> Result<Response, ServeError> {
    state.security.check_admin(&headers)?;
    let body = body.map(|b| b.0).unwrap_or_default();
    let action = query
        .action
        .or(body.action)
        .unwrap_or_else(|| "save".to_string())
        .to_ascii_lowercase();
    let raw_filename = body.filename.unwrap_or_else(|| format!("slot-{id}.bin"));
    let filename = sanitize_safe_id(&raw_filename)?;
    let mut snaps = state
        .enterprise
        .slot_snapshots
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match action.as_str() {
        "save" => {
            if snaps.len() >= MAX_SLOT_SNAPSHOTS && !snaps.contains_key(&filename) {
                return Err(ServeError::Busy);
            }
            let snap = SlotSnapshot {
                slot_id: id,
                filename: filename.clone(),
                saved_at: Utc::now().timestamp(),
                n_ctx: 4096,
                note: "metadata_snapshot".to_string(),
            };
            snaps.insert(filename.clone(), snap.clone());
            Ok(Json(json!({
                "id_slot": id,
                "filename": snap.filename,
                "saved_at": snap.saved_at,
                "status": "saved",
            }))
            .into_response())
        }
        "restore" => {
            let snap = snaps.get(&filename).ok_or_else(|| {
                ServeError::NotServed(format!("slot snapshot `{filename}` not found"))
            })?;
            Ok(Json(json!({
                "id_slot": id,
                "filename": snap.filename,
                "saved_at": snap.saved_at,
                "status": "restored",
            }))
            .into_response())
        }
        "erase" => {
            let removed = snaps.remove(&filename).is_some();
            Ok(Json(json!({
                "id_slot": id,
                "filename": filename,
                "erased": removed,
                "status": "erased",
            }))
            .into_response())
        }
        other => Err(ServeError::BadRequest(format!(
            "unsupported slot action `{other}` (expected save, restore, or erase)"
        ))),
    }
}

// ────────────────────────────────────────────────────────────────────────────
// POST /v1/models/load & POST /v1/models/unload
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct ModelLoadRequest {
    pub model: String,
}

/// `POST /v1/models/load` — load a model into `state.llm_pool` via the configured loader.
pub async fn load_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ModelLoadRequest>,
) -> Result<Response, ServeError> {
    state.security.check_admin(&headers)?;
    let model = req.model.trim();
    if model.is_empty() {
        return Err(ServeError::BadRequest("`model` must not be empty".into()));
    }
    if state
        .llm
        .as_ref()
        .is_some_and(|slot| slot.id() == model && slot.is_ready())
        || state.llm_pool.contains(model)
    {
        return Ok(Json(json!({
            "model": model,
            "status": "already_loaded",
        }))
        .into_response());
    }
    let _engine = state.llm_pool.get_or_load(model).await?;
    Ok(Json(json!({
        "model": model,
        "status": "loaded",
    }))
    .into_response())
}

/// `POST /v1/models/unload` — unload a pooled model from `state.llm_pool`.
pub async fn unload_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ModelLoadRequest>,
) -> Result<Response, ServeError> {
    state.security.check_admin(&headers)?;
    let model = req.model.trim();
    if model.is_empty() {
        return Err(ServeError::BadRequest("`model` must not be empty".into()));
    }
    if state.llm_pool.active_requests(model) > 0 {
        return Err(ServeError::Busy);
    }
    if !state.llm_pool.unload(model).await {
        return Err(ServeError::NotServed(format!(
            "pooled model `{model}` is not loaded"
        )));
    }
    Ok(Json(json!({
        "model": model,
        "status": "unloaded",
    }))
    .into_response())
}

// ────────────────────────────────────────────────────────────────────────────
// Resumable SSE: POST /v1/stream, GET /v1/stream/{id}, GET /v1/streams/lookup
// ────────────────────────────────────────────────────────────────────────────
