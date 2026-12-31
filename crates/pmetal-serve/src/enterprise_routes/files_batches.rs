use super::*;

// ────────────────────────────────────────────────────────────────────────────
// /v1/files
// ────────────────────────────────────────────────────────────────────────────

/// `GET /v1/files`
pub async fn list_files(State(state): State<Arc<AppState>>) -> Json<Value> {
    let files = state
        .enterprise
        .files
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut data: Vec<FileRecord> = files.values().map(|f| f.meta.clone()).collect();
    data.sort_by_key(|f| std::cmp::Reverse(f.created_at));
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

/// `POST /v1/files` — accepts raw JSON (`{"filename","purpose","content"}`) or raw bytes.
pub async fn create_file(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<FileRecord>), ServeError> {
    if body.len() > MAX_UPLOAD_FILE_BYTES {
        return Err(ServeError::BadRequest(format!(
            "file payload exceeds {MAX_UPLOAD_FILE_BYTES} bytes limit"
        )));
    }
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let (filename, purpose, content) = if content_type.contains("application/json") {
        let val: Value = serde_json::from_slice(&body)
            .map_err(|e| ServeError::BadRequest(format!("invalid JSON body: {e}")))?;
        let fname = val
            .get("filename")
            .and_then(Value::as_str)
            .unwrap_or("upload.jsonl")
            .to_string();
        let purpose = val
            .get("purpose")
            .and_then(Value::as_str)
            .unwrap_or("batch")
            .to_string();
        let content = val
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .as_bytes()
            .to_vec();
        (fname, purpose, content)
    } else {
        ("upload.bin".to_string(), "batch".to_string(), body.to_vec())
    };
    let safe_name = sanitize_safe_id(
        std::path::Path::new(&filename)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("upload.jsonl"),
    )?;
    let id = state.enterprise.gen_id("file");
    let meta = FileRecord {
        id: id.clone(),
        object: "file",
        bytes: content.len(),
        created_at: Utc::now().timestamp(),
        filename: safe_name,
        purpose,
    };
    let mut files = state
        .enterprise
        .files
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if files.len() >= MAX_FILES
        && let Some(oldest) = files
            .iter()
            .min_by_key(|(_, f)| f.meta.created_at)
            .map(|(k, _)| k.clone())
    {
        files.remove(&oldest);
    }
    files.insert(
        id,
        StoredFile {
            meta: meta.clone(),
            content,
        },
    );
    Ok((StatusCode::CREATED, Json(meta)))
}

/// `GET /v1/files/{id}`
pub async fn get_file(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<FileRecord>, ServeError> {
    let id = sanitize_safe_id(&id)?;
    let files = state
        .enterprise
        .files
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let file = files
        .get(&id)
        .ok_or_else(|| ServeError::NotServed(format!("file `{id}` not found")))?;
    Ok(Json(file.meta.clone()))
}

/// `GET /v1/files/{id}/content`
pub async fn get_file_content(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Response, ServeError> {
    let id = sanitize_safe_id(&id)?;
    let files = state
        .enterprise
        .files
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let file = files
        .get(&id)
        .ok_or_else(|| ServeError::NotServed(format!("file `{id}` not found")))?;
    Ok((
        [(header::CONTENT_TYPE, "application/octet-stream")],
        file.content.clone(),
    )
        .into_response())
}

/// `DELETE /v1/files/{id}`
pub async fn delete_file(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ServeError> {
    let id = sanitize_safe_id(&id)?;
    let mut files = state
        .enterprise
        .files
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let deleted = files.remove(&id).is_some();
    if !deleted {
        return Err(ServeError::NotServed(format!("file `{id}` not found")));
    }
    Ok(Json(json!({
        "id": id,
        "object": "file",
        "deleted": true,
    })))
}

// ────────────────────────────────────────────────────────────────────────────
// /v1/batches
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct CreateBatchRequest {
    pub input_file_id: String,
    pub endpoint: String,
    #[serde(default = "default_window")]
    pub completion_window: String,
    #[serde(default)]
    pub metadata: Option<Value>,
}

pub(super) fn default_window() -> String {
    "24h".to_string()
}

/// `GET /v1/batches`
pub async fn list_batches(State(state): State<Arc<AppState>>) -> Json<Value> {
    let batches = state
        .enterprise
        .batches
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut data: Vec<BatchRecord> = batches.values().cloned().collect();
    data.sort_by_key(|b| std::cmp::Reverse(b.created_at));
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

/// `POST /v1/batches`
pub async fn create_batch(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateBatchRequest>,
) -> Result<(StatusCode, Json<BatchRecord>), ServeError> {
    let file_id = sanitize_safe_id(&req.input_file_id)?;
    {
        let files = state
            .enterprise
            .files
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !files.contains_key(&file_id) {
            return Err(ServeError::NotServed(format!(
                "input_file_id `{file_id}` not found"
            )));
        }
    }
    let id = state.enterprise.gen_id("batch");
    let record = BatchRecord {
        id: id.clone(),
        object: "batch",
        endpoint: req.endpoint,
        input_file_id: file_id,
        completion_window: req.completion_window,
        status: "validating".to_string(),
        created_at: Utc::now().timestamp(),
        output_file_id: None,
        metadata: req.metadata,
    };
    let mut batches = state
        .enterprise
        .batches
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if batches.len() >= MAX_BATCHES
        && let Some(oldest) = batches
            .iter()
            .min_by_key(|(_, b)| b.created_at)
            .map(|(k, _)| k.clone())
    {
        batches.remove(&oldest);
    }
    batches.insert(id, record.clone());
    Ok((StatusCode::CREATED, Json(record)))
}

/// `GET /v1/batches/{id}`
pub async fn get_batch(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<BatchRecord>, ServeError> {
    let id = sanitize_safe_id(&id)?;
    let batches = state
        .enterprise
        .batches
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    batches
        .get(&id)
        .cloned()
        .map(Json)
        .ok_or_else(|| ServeError::NotServed(format!("batch `{id}` not found")))
}

/// `POST /v1/batches/{id}/cancel`
pub async fn cancel_batch(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<BatchRecord>, ServeError> {
    let id = sanitize_safe_id(&id)?;
    let mut batches = state
        .enterprise
        .batches
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let batch = batches
        .get_mut(&id)
        .ok_or_else(|| ServeError::NotServed(format!("batch `{id}` not found")))?;
    batch.status = "cancelled".to_string();
    Ok(Json(batch.clone()))
}

// ────────────────────────────────────────────────────────────────────────────
// /props & /slots (llama.cpp compatible)
// ────────────────────────────────────────────────────────────────────────────
