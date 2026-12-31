use super::*;

#[cfg(feature = "speech")]
pub(super) struct MiniCpmORealtimeBackend {
    pub(super) engine: Arc<InferenceEngine>,
    pub(super) session_id: String,
    pub(super) opened: bool,
}

#[cfg(feature = "speech")]
impl RealtimeBackend for MiniCpmORealtimeBackend {
    fn open_or_update<'a>(
        &'a mut self,
        cfg: &'a SessionSettings,
    ) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            self.engine
                .realtime_open_session(
                    self.session_id.clone(),
                    crate::engine::RealtimeSessionConfig {
                        instructions: cfg.instructions.clone(),
                        tools: cfg.tools.clone(),
                        voice: cfg.voice.clone(),
                        speak_threshold: cfg.speak_threshold,
                        generate_audio: cfg.wants_audio(),
                        temperature: cfg.temperature,
                        max_tokens: cfg.max_response_output_tokens,
                    },
                )
                .await
                .map_err(|e| e.to_string())?;
            self.opened = true;
            Ok(())
        })
    }

    fn step_unit<'a>(
        &'a mut self,
        unit: BackendUnitInput,
    ) -> BoxFuture<'a, Result<BackendUnitOutput, String>> {
        Box::pin(async move {
            if !self.opened {
                return Err("realtime session not initialized".into());
            }
            let reply = self
                .engine
                .realtime_step_unit(
                    self.session_id.clone(),
                    crate::engine::RealtimeUnitRequest {
                        audio_16k: unit.audio_16k,
                        image_bytes: unit.image_bytes,
                        text: unit.text,
                        tool_responses: unit.tool_responses,
                        barge_in: unit.barge_in,
                    },
                )
                .await
                .map_err(|e| e.to_string())?;
            Ok(BackendUnitOutput {
                is_listen: reply.is_listen,
                end_of_turn: reply.end_of_turn,
                barge_in_triggered: reply.barge_in_triggered,
                text: reply.text,
                audio_24k: reply.audio_24k,
                tool_calls: reply
                    .tool_calls
                    .into_iter()
                    .map(|tc| BackendToolCall {
                        call_id: tc.call_id,
                        name: tc.name,
                        arguments: tc.arguments,
                    })
                    .collect(),
            })
        })
    }

    fn barge_in<'a>(&'a mut self) -> BoxFuture<'a, Result<bool, String>> {
        Box::pin(async move {
            if !self.opened {
                return Ok(false);
            }
            self.engine
                .realtime_barge_in(self.session_id.clone())
                .await
                .map_err(|e| e.to_string())
        })
    }

    fn close(&mut self) {
        if self.opened {
            self.engine.realtime_close_session(self.session_id.clone());
            self.opened = false;
        }
    }
}

pub(super) struct TextFallbackBackend {
    engine: Arc<InferenceEngine>,
    history: Vec<ChatMessage>,
    instructions: Option<String>,
    temperature: f32,
    max_tokens: usize,
}

impl TextFallbackBackend {
    pub(super) fn new(engine: Arc<InferenceEngine>) -> Self {
        Self {
            engine,
            history: Vec::new(),
            instructions: None,
            temperature: 0.7,
            max_tokens: 256,
        }
    }
}

impl RealtimeBackend for TextFallbackBackend {
    fn open_or_update<'a>(
        &'a mut self,
        cfg: &'a SessionSettings,
    ) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            self.instructions = cfg.instructions.clone();
            self.temperature = cfg.temperature;
            if let Some(m) = cfg.max_response_output_tokens {
                self.max_tokens = m;
            }
            Ok(())
        })
    }

    fn step_unit<'a>(
        &'a mut self,
        unit: BackendUnitInput,
    ) -> BoxFuture<'a, Result<BackendUnitOutput, String>> {
        Box::pin(async move {
            if unit.audio_16k.is_some() {
                return Err(
                    "this model does not support realtime audio input; load MiniCPM-o 5.5".into(),
                );
            }
            let Some(text) = unit.text.filter(|t| !t.is_empty()) else {
                return Ok(BackendUnitOutput {
                    is_listen: true,
                    ..Default::default()
                });
            };
            let mut msgs = Vec::new();
            if let Some(ref sys) = self.instructions {
                msgs.push(ChatMessage::text("system", sys.clone()));
            }
            msgs.extend(self.history.clone());
            msgs.push(ChatMessage::text("user", text.clone()));

            let prompt = self
                .engine
                .prepare_chat(
                    &msgs,
                    None,
                    &pmetal_data::chat_templates::ChatTemplateKwargs::new(),
                )
                .await
                .map_err(|e| e.to_string())?;
            let (tokens, _, _, _) = self
                .engine
                .generate_prompt(
                    &prompt,
                    SamplingParams {
                        max_tokens: self.max_tokens,
                        temperature: self.temperature,
                        ..SamplingParams::default()
                    },
                )
                .await
                .map_err(|e| e.to_string())?;
            let reply = self.engine.decode(&tokens).unwrap_or_default();
            self.history.push(ChatMessage::text("user", text));
            self.history
                .push(ChatMessage::text("assistant", reply.clone()));
            Ok(BackendUnitOutput {
                is_listen: false,
                end_of_turn: true,
                text: reply,
                ..Default::default()
            })
        })
    }

    fn barge_in<'a>(&'a mut self) -> BoxFuture<'a, Result<bool, String>> {
        Box::pin(async { Ok(false) })
    }

    fn close(&mut self) {}
}

// ────────────────────────────────────────────────────────────────────────────
// Composable low-latency voice orchestrator:
//   VAD (32 ms / 512 samples @ 16 kHz) → streaming STT → LLM TTFT → chunked TTS
//   + instant barge-in cancellation for arbitrary models.
// ────────────────────────────────────────────────────────────────────────────

/// Split streaming LLM text into speakable sentence/clause chunks.
#[cfg(feature = "speech")]
pub(super) fn pop_ready_tts_chunk(buffer: &mut String, flush: bool) -> Option<String> {
    let trimmed_len = buffer.trim().len();
    if trimmed_len == 0 {
        if flush {
            buffer.clear();
        }
        return None;
    }
    if flush {
        return Some(std::mem::take(buffer).trim().to_string());
    }
    let mut split_at = None;
    for (idx, ch) in buffer.char_indices() {
        let is_sentence = matches!(ch, '.' | '!' | '?' | '\n');
        let is_clause = matches!(ch, ',' | ';' | ':' | '—') && idx >= 24;
        if is_sentence || is_clause {
            split_at = Some(idx + ch.len_utf8());
            break;
        }
    }
    let at = split_at?;
    let head = buffer[..at].trim().to_string();
    buffer.drain(..at);
    (!head.is_empty()).then_some(head)
}

/// Pluggable stages for the composable low-latency voice orchestrator.
#[cfg(feature = "speech")]
pub(crate) trait VoicePipelineStages: Send {
    /// Transcribe a finalized speech utterance (16 kHz mono PCM) into text.
    fn transcribe<'a>(&'a mut self, pcm_16k: Vec<f32>) -> BoxFuture<'a, Result<String, String>>;

    /// Generate assistant text chunks incrementally from user text, respecting `cancel`.
    fn stream_llm<'a>(
        &'a mut self,
        user_text: String,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> BoxFuture<'a, Result<Vec<String>, String>>;

    /// Synthesize one clause/sentence chunk to mono PCM chunks (emitted at `sample_rate`),
    /// aborting immediately if `cancel` flips `true`.
    fn synthesize_chunk<'a>(
        &'a mut self,
        text_chunk: String,
        voice: String,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>>;
}

/// Production [`VoicePipelineStages`] wiring any served LLM, optional STT, and optional TTS.
#[cfg(feature = "speech")]
pub(super) struct LiveVoiceStages {
    pub(super) engine: Arc<InferenceEngine>,
    pub(super) stt: Option<Arc<crate::transcription::TranscriptionEngine>>,
    pub(super) tts: Option<Arc<crate::speech::SpeechEngine>>,
    pub(super) history: Vec<ChatMessage>,
    pub(super) instructions: Option<String>,
    pub(super) temperature: f32,
    pub(super) max_tokens: usize,
}

#[cfg(feature = "speech")]
impl VoicePipelineStages for LiveVoiceStages {
    fn transcribe<'a>(&'a mut self, pcm_16k: Vec<f32>) -> BoxFuture<'a, Result<String, String>> {
        let stt = self.stt.clone();
        Box::pin(async move {
            let Some(stt) = stt else {
                return Err("realtime audio transcription requires a loaded --stt-model".into());
            };
            stt.transcribe_pcm16k(pcm_16k, None)
                .await
                .map_err(|e| e.to_string())
        })
    }

    fn stream_llm<'a>(
        &'a mut self,
        user_text: String,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> BoxFuture<'a, Result<Vec<String>, String>> {
        Box::pin(async move {
            let mut msgs = Vec::new();
            if let Some(ref sys) = self.instructions {
                msgs.push(ChatMessage::text("system", sys.clone()));
            }
            msgs.extend(self.history.clone());
            msgs.push(ChatMessage::text("user", user_text.clone()));

            let prompt = self
                .engine
                .prepare_chat(
                    &msgs,
                    None,
                    &pmetal_data::chat_templates::ChatTemplateKwargs::new(),
                )
                .await
                .map_err(|e| e.to_string())?;
            let mut rx = crate::routes::stream_tokens(
                &self.engine,
                &prompt,
                SamplingParams {
                    max_tokens: self.max_tokens,
                    temperature: self.temperature,
                    ..SamplingParams::default()
                },
            )
            .map_err(|e| e.to_string())?;
            let mut acc_ids = Vec::new();
            let mut emitted_len = 0usize;
            let mut chunks = Vec::new();
            let mut clause_buf = String::new();
            while let Some(ev) = rx.recv().await {
                if cancel.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                match ev {
                    crate::engine::TokenEvent::Token { id, .. } => {
                        acc_ids.push(id);
                        if let Ok(full) = self.engine.decode(&acc_ids)
                            && full.len() > emitted_len
                        {
                            let delta = &full[emitted_len..];
                            emitted_len = full.len();
                            clause_buf.push_str(delta);
                            while let Some(piece) = pop_ready_tts_chunk(&mut clause_buf, false) {
                                chunks.push(piece);
                            }
                        }
                    }
                    crate::engine::TokenEvent::Done { .. } => break,
                    crate::engine::TokenEvent::Error(e) => return Err(e),
                    _ => {}
                }
            }
            if !cancel.load(std::sync::atomic::Ordering::Acquire) {
                if let Some(tail) = pop_ready_tts_chunk(&mut clause_buf, true) {
                    chunks.push(tail);
                }
                let reply = chunks.join(" ");
                self.history.push(ChatMessage::text("user", user_text));
                self.history.push(ChatMessage::text("assistant", reply));
            }
            Ok(chunks)
        })
    }

    fn synthesize_chunk<'a>(
        &'a mut self,
        text_chunk: String,
        voice: String,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>> {
        let tts = self.tts.clone();
        Box::pin(async move {
            let Some(tts) = tts else {
                return Ok(Vec::new());
            };
            let resolved_voice = if voice.is_empty() || voice == "en" {
                tts.voices()
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "default".to_string())
            } else {
                voice
            };
            let mut rx = tts
                .stream_pcm_chunks(text_chunk, resolved_voice, "auto".to_string())
                .map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            while let Some(item) = rx.recv().await {
                if cancel.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                out.push(item?);
            }
            Ok(out)
        })
    }
}

/// Composable 32 ms VAD → STT → LLM → chunked TTS realtime backend with instant barge-in.
#[cfg(feature = "speech")]
pub(crate) struct ComposableVoiceBackend {
    vad: pmetal_speech::vad::VadProcessor,
    stages: Box<dyn VoicePipelineStages>,
    utterance_16k: Vec<f32>,
    voice: String,
    cancel_flag: Arc<std::sync::atomic::AtomicBool>,
    active_turn: bool,
}

#[cfg(feature = "speech")]
impl ComposableVoiceBackend {
    pub(crate) fn new(
        stages: Box<dyn VoicePipelineStages>,
        vad_config: pmetal_speech::vad::VadConfig,
    ) -> Self {
        Self {
            vad: pmetal_speech::vad::VadProcessor::with_adaptive_energy(vad_config),
            stages,
            utterance_16k: Vec::new(),
            voice: "default".to_string(),
            cancel_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            active_turn: false,
        }
    }

    pub(super) async fn run_turn(
        &mut self,
        user_text: String,
    ) -> Result<BackendUnitOutput, String> {
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.cancel_flag = Arc::clone(&cancel);
        self.active_turn = true;
        let text_chunks = self
            .stages
            .stream_llm(user_text, Arc::clone(&cancel))
            .await?;
        let mut combined_text = String::new();
        let mut combined_audio = Vec::new();
        for piece in text_chunks {
            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                self.active_turn = false;
                return Ok(BackendUnitOutput {
                    barge_in_triggered: true,
                    text: combined_text,
                    audio_24k: (!combined_audio.is_empty()).then_some(combined_audio),
                    ..Default::default()
                });
            }
            if !combined_text.is_empty() {
                combined_text.push(' ');
            }
            combined_text.push_str(&piece);
            let pcm_chunks = self
                .stages
                .synthesize_chunk(piece, self.voice.clone(), Arc::clone(&cancel))
                .await?;
            for c in pcm_chunks {
                if cancel.load(std::sync::atomic::Ordering::Acquire) {
                    self.active_turn = false;
                    return Ok(BackendUnitOutput {
                        barge_in_triggered: true,
                        text: combined_text,
                        audio_24k: (!combined_audio.is_empty()).then_some(combined_audio),
                        ..Default::default()
                    });
                }
                combined_audio.extend_from_slice(&c);
            }
        }
        self.active_turn = false;
        Ok(BackendUnitOutput {
            is_listen: false,
            end_of_turn: true,
            text: combined_text,
            audio_24k: (!combined_audio.is_empty()).then_some(combined_audio),
            ..Default::default()
        })
    }
}

#[cfg(feature = "speech")]
impl RealtimeBackend for ComposableVoiceBackend {
    fn open_or_update<'a>(
        &'a mut self,
        cfg: &'a SessionSettings,
    ) -> BoxFuture<'a, Result<(), String>> {
        if let Some(ref v) = cfg.voice {
            self.voice = v.clone();
        }
        Box::pin(async { Ok(()) })
    }

    fn push_audio_streaming<'a>(
        &'a mut self,
        audio_16k: &'a [f32],
        events: &'a mut Vec<Value>,
    ) -> Option<BoxFuture<'a, Result<(), String>>> {
        Some(Box::pin(async move {
            let vad_events = self.vad.push_samples(audio_16k);
            // Keep audio during active speech for STT.
            let was_in_speech = self.vad.in_speech();
            if was_in_speech
                || vad_events.iter().any(|e| {
                    matches!(
                        e,
                        pmetal_speech::vad::VadEvent::SpeechStart { .. }
                            | pmetal_speech::vad::VadEvent::SpeechEnd { .. }
                    )
                })
            {
                self.utterance_16k.extend_from_slice(audio_16k);
            }
            for ev in vad_events {
                match ev {
                    pmetal_speech::vad::VadEvent::SpeechStart {
                        timestamp_ms, prob, ..
                    } => {
                        // Instant barge-in cancellation on detected user speech.
                        if self.active_turn {
                            self.cancel_flag
                                .store(true, std::sync::atomic::Ordering::Release);
                            self.active_turn = false;
                        }
                        events.push(json!({
                            "type": "input_audio_buffer.speech_started",
                            "audio_start_ms": timestamp_ms,
                            "probability": prob,
                        }));
                    }
                    pmetal_speech::vad::VadEvent::SpeechEnd {
                        timestamp_ms,
                        duration_ms,
                        ..
                    } => {
                        events.push(json!({
                            "type": "input_audio_buffer.speech_stopped",
                            "audio_end_ms": timestamp_ms,
                            "duration_ms": duration_ms,
                        }));
                        let pcm = std::mem::take(&mut self.utterance_16k);
                        if !pcm.is_empty() {
                            let transcript = self.stages.transcribe(pcm).await?;
                            if !transcript.trim().is_empty() {
                                events.push(json!({
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": transcript,
                                }));
                                let out = self.run_turn(transcript).await?;
                                let resp_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
                                events.push(json!({
                                    "type": "response.created",
                                    "response": { "id": resp_id, "status": "in_progress" }
                                }));
                                if !out.text.is_empty() {
                                    events.push(json!({
                                        "type": "response.audio_transcript.delta",
                                        "response_id": resp_id,
                                        "delta": out.text,
                                    }));
                                }
                                if let Some(ref audio) = out.audio_24k {
                                    events.push(json!({
                                        "type": "response.audio.delta",
                                        "response_id": resp_id,
                                        "delta": encode_pcm16_le_base64(audio),
                                    }));
                                }
                                events.push(json!({
                                    "type": "response.done",
                                    "response": {
                                        "id": resp_id,
                                        "status": if out.barge_in_triggered { "cancelled" } else { "completed" }
                                    }
                                }));
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }))
    }

    fn step_unit<'a>(
        &'a mut self,
        unit: BackendUnitInput,
    ) -> BoxFuture<'a, Result<BackendUnitOutput, String>> {
        Box::pin(async move {
            let user_text = if let Some(t) = unit.text.filter(|s| !s.trim().is_empty()) {
                t
            } else if let Some(pcm) = unit.audio_16k.filter(|a| !a.is_empty()) {
                self.stages.transcribe(pcm).await?
            } else if !self.utterance_16k.is_empty() {
                let pcm = std::mem::take(&mut self.utterance_16k);
                self.stages.transcribe(pcm).await?
            } else {
                return Ok(BackendUnitOutput {
                    is_listen: true,
                    ..Default::default()
                });
            };
            self.run_turn(user_text).await
        })
    }

    fn barge_in<'a>(&'a mut self) -> BoxFuture<'a, Result<bool, String>> {
        let was_active = self.active_turn;
        self.cancel_flag
            .store(true, std::sync::atomic::Ordering::Release);
        self.active_turn = false;
        self.utterance_16k.clear();
        Box::pin(async move { Ok(was_active) })
    }

    fn close(&mut self) {
        self.cancel_flag
            .store(true, std::sync::atomic::Ordering::Release);
        self.active_turn = false;
        self.utterance_16k.clear();
        self.vad.reset();
    }
}
