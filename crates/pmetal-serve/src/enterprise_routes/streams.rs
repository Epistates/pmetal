use super::*;

#[derive(Debug, Deserialize)]
pub struct CreateStreamRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub event: Option<String>,
    #[serde(default)]
    pub data: Option<Value>,
}

/// `POST /v1/stream` — create or seed a resumable SSE stream handle.
pub async fn create_stream(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateStreamRequest>,
) -> (StatusCode, Json<Value>) {
    let id = state.enterprise.create_stream(req.model.clone());
    if let Some(data) = req.data {
        let ev = req.event.as_deref().unwrap_or("message");
        state
            .enterprise
            .append_stream_event(&id, ev, &data.to_string());
    }
    (
        StatusCode::CREATED,
        Json(json!({
            "id": id,
            "model": req.model,
            "object": "resumable_stream",
        })),
    )
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamLookupQuery {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub after_seq: Option<u64>,
}

/// `GET /v1/streams/lookup` — inspect resumable streams or lookup one by `?id=`.
pub async fn lookup_streams(
    State(state): State<Arc<AppState>>,
    Query(query): Query<StreamLookupQuery>,
) -> Result<Json<Value>, ServeError> {
    let streams = state
        .enterprise
        .streams
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(id) = query.id {
        let id = sanitize_safe_id(&id)?;
        let s = streams
            .get(&id)
            .ok_or_else(|| ServeError::NotServed(format!("stream `{id}` not found")))?;
        let last_seq = s.events.back().map_or(0, |e| e.seq);
        return Ok(Json(json!({
            "id": s.id,
            "model": s.model,
            "finished": s.finished,
            "last_seq": last_seq,
            "buffered_events": s.events.len(),
        })));
    }
    let data: Vec<Value> = streams
        .values()
        .map(|s| {
            json!({
                "id": s.id,
                "model": s.model,
                "finished": s.finished,
                "last_seq": s.events.back().map_or(0, |e| e.seq),
                "buffered_events": s.events.len(),
            })
        })
        .collect();
    Ok(Json(json!({
        "object": "list",
        "data": data,
    })))
}

/// `GET /v1/stream/{id}` — replay resumable SSE events strictly after
/// `Last-Event-ID` header or `?after_seq=` cursor.
pub async fn resume_stream(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Query(query): Query<StreamLookupQuery>,
) -> Result<Sse<impl futures::Stream<Item = Result<Event, Infallible>>>, ServeError> {
    let id = sanitize_safe_id(&id)?;
    let header_cursor = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    let after_seq = header_cursor.or(query.after_seq).unwrap_or(0);
    let frames: Vec<StreamEventFrame> = {
        let streams = state
            .enterprise
            .streams
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let s = streams
            .get(&id)
            .ok_or_else(|| ServeError::NotServed(format!("stream `{id}` not found")))?;
        s.events
            .iter()
            .filter(|f| f.seq > after_seq)
            .cloned()
            .collect()
    };
    let ev_stream = stream::iter(frames.into_iter().map(|f| {
        Ok(Event::default()
            .id(f.seq.to_string())
            .event(f.event)
            .data(f.data))
    }));
    Ok(Sse::new(ev_stream).keep_alive(KeepAlive::default()))
}
