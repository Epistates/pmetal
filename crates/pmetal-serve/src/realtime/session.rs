use super::*;

pub(super) struct SessionDriver {
    session_id: String,
    settings: SessionSettings,
    backend: Box<dyn RealtimeBackend>,
    audio_buffer_16k: Vec<f32>,
    pending_image: Option<Vec<u8>>,
    pending_text: Option<String>,
    pending_tool_responses: Vec<(String, String)>,
    unit_count: usize,
    active_response_id: Option<String>,
    transcript_acc: String,
    backend_opened: bool,
}

impl SessionDriver {
    pub(super) fn new(
        session_id: String,
        settings: SessionSettings,
        backend: Box<dyn RealtimeBackend>,
    ) -> Self {
        Self {
            session_id,
            settings,
            backend,
            audio_buffer_16k: Vec::new(),
            pending_image: None,
            pending_text: None,
            pending_tool_responses: Vec::new(),
            unit_count: 0,
            active_response_id: None,
            transcript_acc: String::new(),
            backend_opened: false,
        }
    }

    pub(super) async fn ensure_opened(&mut self) -> Result<(), String> {
        if !self.backend_opened {
            self.backend.open_or_update(&self.settings).await?;
            self.backend_opened = true;
        }
        Ok(())
    }

    pub(super) fn emit_error(code: &str, message: &str) -> Value {
        json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": message,
            }
        })
    }

    pub(super) fn emit_unit_events(&mut self, out: BackendUnitOutput, events: &mut Vec<Value>) {
        if out.barge_in_triggered {
            events.push(json!({ "type": "input_audio_buffer.speech_started" }));
            if let Some(prev_id) = self.active_response_id.take() {
                events.push(json!({
                    "type": "response.done",
                    "response": { "id": prev_id, "status": "cancelled" }
                }));
                self.transcript_acc.clear();
            }
        }
        if out.is_listen && out.tool_calls.is_empty() {
            return;
        }

        let response_id = match self.active_response_id.clone() {
            Some(id) => id,
            None => {
                let id = format!("resp_{}", uuid::Uuid::new_v4().simple());
                events.push(json!({
                    "type": "response.created",
                    "response": { "id": id, "status": "in_progress" }
                }));
                self.active_response_id = Some(id.clone());
                id
            }
        };

        if !out.text.is_empty() {
            self.transcript_acc.push_str(&out.text);
            events.push(json!({
                "type": "response.audio_transcript.delta",
                "response_id": response_id,
                "delta": out.text,
            }));
            events.push(json!({
                "type": "response.text.delta",
                "response_id": response_id,
                "delta": out.text,
            }));
        }
        if let Some(ref pcm) = out.audio_24k
            && !pcm.is_empty()
        {
            events.push(json!({
                "type": "response.audio.delta",
                "response_id": response_id,
                "delta": encode_pcm16_le_base64(pcm),
            }));
        }
        for tc in out.tool_calls {
            let item_id = format!("item_{}", uuid::Uuid::new_v4().simple());
            events.push(json!({
                "type": "response.output_item.added",
                "response_id": response_id,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "call_id": tc.call_id,
                    "name": tc.name,
                }
            }));
            events.push(json!({
                "type": "response.function_call_arguments.done",
                "response_id": response_id,
                "item_id": item_id,
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": tc.arguments,
            }));
            events.push(json!({
                "type": "response.output_item.done",
                "response_id": response_id,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": tc.call_id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            }));
        }
        if out.end_of_turn {
            if !self.transcript_acc.is_empty() {
                events.push(json!({
                    "type": "response.audio_transcript.done",
                    "response_id": response_id,
                    "transcript": std::mem::take(&mut self.transcript_acc),
                }));
            }
            if out.audio_24k.is_some() {
                events.push(json!({
                    "type": "response.audio.done",
                    "response_id": response_id,
                }));
            }
            events.push(json!({
                "type": "response.done",
                "response": { "id": response_id, "status": "completed" }
            }));
            self.active_response_id = None;
        }
    }

    pub(super) async fn run_one_unit(
        &mut self,
        audio_chunk: Option<Vec<f32>>,
        events: &mut Vec<Value>,
    ) {
        if let Err(err) = self.ensure_opened().await {
            events.push(Self::emit_error("session_init_error", &err));
            return;
        }
        let unit = BackendUnitInput {
            audio_16k: audio_chunk,
            image_bytes: self.pending_image.take(),
            text: self.pending_text.take(),
            tool_responses: std::mem::take(&mut self.pending_tool_responses),
            barge_in: false,
        };
        self.unit_count += 1;
        match self.backend.step_unit(unit).await {
            Ok(out) => self.emit_unit_events(out, events),
            Err(err) => events.push(Self::emit_error("generation_error", &err)),
        }
    }

    pub(super) async fn handle_client_json(&mut self, raw: &[u8]) -> Vec<Value> {
        let mut events = Vec::new();
        let val: Value = match serde_json::from_slice(raw) {
            Ok(v) => v,
            Err(e) => {
                events.push(Self::emit_error(
                    "invalid_json",
                    &format!("invalid JSON: {e}"),
                ));
                return events;
            }
        };
        let Some(ev_type) = val.get("type").and_then(Value::as_str) else {
            events.push(Self::emit_error(
                "missing_type",
                "event missing string `type` field",
            ));
            return events;
        };

        match ev_type {
            "session.update" => {
                let Some(patch) = val.get("session") else {
                    events.push(Self::emit_error(
                        "missing_session",
                        "session.update missing `session` object",
                    ));
                    return events;
                };
                if let Err(err) = self.settings.apply_update(patch) {
                    events.push(Self::emit_error("invalid_session", &err));
                    return events;
                }
                if let Err(err) = self.backend.open_or_update(&self.settings).await {
                    events.push(Self::emit_error("session_update_failed", &err));
                    return events;
                }
                self.backend_opened = true;
                events.push(json!({
                    "type": "session.updated",
                    "session": self.settings.to_json(&self.session_id),
                }));
            }
            "input_audio_buffer.append" => {
                let Some(b64) = val.get("audio").and_then(Value::as_str) else {
                    events.push(Self::emit_error(
                        "missing_audio",
                        "input_audio_buffer.append missing `audio` string",
                    ));
                    return events;
                };
                let pcm = match decode_pcm16_le_base64(b64) {
                    Ok(p) => p,
                    Err(e) => {
                        events.push(Self::emit_error("invalid_audio", &e));
                        return events;
                    }
                };
                let pcm_16k = resample_mono_linear(
                    &pcm,
                    self.settings.input_audio_sample_rate,
                    TARGET_INPUT_SAMPLE_RATE,
                );
                if self.audio_buffer_16k.len() + pcm_16k.len() > MAX_BUFFERED_SAMPLES {
                    events.push(Self::emit_error(
                        "audio_buffer_overflow",
                        "buffered input audio exceeded 32 MiB limit",
                    ));
                    return events;
                }
                let stream_res = match self.backend.push_audio_streaming(&pcm_16k, &mut events) {
                    Some(fut) => Some(fut.await),
                    None => None,
                };
                if let Some(res) = stream_res {
                    if let Err(err) = res {
                        events.push(Self::emit_error("voice_pipeline_error", &err));
                    }
                    return events;
                }
                self.audio_buffer_16k.extend_from_slice(&pcm_16k);
                loop {
                    let threshold = if self.unit_count == 0 {
                        FIRST_UNIT_SAMPLES
                    } else {
                        STEADY_UNIT_SAMPLES
                    };
                    if self.audio_buffer_16k.len() < threshold {
                        break;
                    }
                    let chunk: Vec<f32> = self.audio_buffer_16k.drain(..threshold).collect();
                    self.run_one_unit(Some(chunk), &mut events).await;
                }
            }
            "input_audio_buffer.commit" => {
                events.push(json!({ "type": "input_audio_buffer.committed" }));
                let chunk = if self.audio_buffer_16k.is_empty() {
                    None
                } else {
                    Some(std::mem::take(&mut self.audio_buffer_16k))
                };
                self.run_one_unit(chunk, &mut events).await;
            }
            "input_audio_buffer.clear" => {
                self.audio_buffer_16k.clear();
                events.push(json!({ "type": "input_audio_buffer.cleared" }));
            }
            "conversation.item.create" => {
                let Some(item) = val.get("item") else {
                    events.push(Self::emit_error(
                        "missing_item",
                        "conversation.item.create missing `item`",
                    ));
                    return events;
                };
                let item_type = item
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("message");
                if item_type == "function_call_output" {
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let output = item
                        .get("output")
                        .map(|v| match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        })
                        .unwrap_or_default();
                    if call_id.is_empty() {
                        events.push(Self::emit_error(
                            "missing_call_id",
                            "function_call_output requires `call_id`",
                        ));
                        return events;
                    }
                    self.pending_tool_responses.push((call_id, output));
                } else if let Some(content) = item.get("content").and_then(Value::as_array) {
                    for part in content {
                        match part.get("type").and_then(Value::as_str) {
                            Some("input_text") | Some("text") => {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    match self.pending_text.as_mut() {
                                        Some(existing) => existing.push_str(t),
                                        None => self.pending_text = Some(t.to_string()),
                                    }
                                }
                            }
                            Some("input_image") => {
                                let uri =
                                    part.get("image_url").and_then(Value::as_str).or_else(|| {
                                        part.get("image_url")
                                            .and_then(|o| o.get("url"))
                                            .and_then(Value::as_str)
                                    });
                                match uri.map(decode_data_uri_image) {
                                    Some(Ok(bytes)) => self.pending_image = Some(bytes),
                                    Some(Err(e)) => {
                                        events.push(Self::emit_error("invalid_image", &e));
                                        return events;
                                    }
                                    None => {
                                        events.push(Self::emit_error(
                                            "missing_image_url",
                                            "input_image requires `image_url` data URI",
                                        ));
                                        return events;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                events.push(json!({
                    "type": "conversation.item.created",
                    "item": item,
                }));
            }
            "response.create" => {
                let chunk = if self.audio_buffer_16k.is_empty() {
                    None
                } else {
                    Some(std::mem::take(&mut self.audio_buffer_16k))
                };
                self.run_one_unit(chunk, &mut events).await;
            }
            "response.cancel" => {
                let _ = self.backend.barge_in().await;
                self.transcript_acc.clear();
                let resp_id = self
                    .active_response_id
                    .take()
                    .unwrap_or_else(|| format!("resp_{}", uuid::Uuid::new_v4().simple()));
                events.push(json!({
                    "type": "response.done",
                    "response": { "id": resp_id, "status": "cancelled" }
                }));
            }
            other => {
                events.push(Self::emit_error(
                    "unknown_event_type",
                    &format!("unsupported realtime client event `{other}`"),
                ));
            }
        }
        events
    }
}

impl Drop for SessionDriver {
    fn drop(&mut self) {
        self.backend.close();
    }
}

pub(super) async fn run_realtime_loop<R, W>(
    mut reader: R,
    mut writer: W,
    mut driver: SessionDriver,
    idle_timeout: Duration,
) where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let created = json!({
        "type": "session.created",
        "session": driver.settings.to_json(&driver.session_id),
    });
    if write_text(&mut writer, &created.to_string()).await.is_err() {
        return;
    }

    let mut frag = FragmentState::default();
    loop {
        match read_client_frame(&mut reader, &mut frag, idle_timeout).await {
            Ok(Some(frame)) => match frame.opcode {
                Opcode::Close => {
                    let _ = write_close(&mut writer, CLOSE_NORMAL, "").await;
                    break;
                }
                Opcode::Ping => {
                    if write_frame(&mut writer, Opcode::Pong, &frame.payload)
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Opcode::Pong => {}
                Opcode::Text => {
                    let out_events = driver.handle_client_json(&frame.payload).await;
                    for ev in out_events {
                        if write_text(&mut writer, &ev.to_string()).await.is_err() {
                            return;
                        }
                    }
                }
                _ => {
                    let err = SessionDriver::emit_error(
                        "unsupported_opcode",
                        "expected JSON text frame on /v1/realtime",
                    );
                    if write_text(&mut writer, &err.to_string()).await.is_err() {
                        break;
                    }
                }
            },
            Ok(None) => break,
            Err(WsError::Protocol { code, reason }) => {
                let _ = write_close(&mut writer, code, reason).await;
                break;
            }
            Err(WsError::IdleTimeout) => {
                let _ = write_close(&mut writer, CLOSE_NORMAL, "idle timeout").await;
                break;
            }
            Err(WsError::Timeout) => {
                let _ = write_close(&mut writer, CLOSE_PROTOCOL_ERROR, "frame read timeout").await;
                break;
            }
            Err(WsError::Io(_)) => break,
        }
    }
}
