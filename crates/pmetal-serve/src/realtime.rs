//! OpenAI Realtime-compatible WebSocket endpoint: `GET /v1/realtime`.
//!
//! Built directly on the server's pure-Rust RFC 6455 [`crate::websocket`]
//! transport (zero `unsafe`, zero extra WebSocket crate dependencies).
//!
//! Routes MiniCPM-o 5.5 models to a live full-duplex 1-second TDM session on
//! the model thread (`FcDuplexSession` / `MiniCpmODuplexSession`), and falls
//! back cleanly to text-only turn handling for standard LLM checkpoints.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::response::Response;
use base64::Engine as _;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::engine::{InferenceEngine, SamplingParams};
use crate::error::ServeError;
use crate::routes::AppState;
use crate::types::ChatMessage;
use crate::websocket::{
    CLOSE_NORMAL, CLOSE_PROTOCOL_ERROR, FragmentState, Opcode, WsError, is_upgrade_request,
    read_client_frame, switching_protocols_response, write_close, write_frame, write_text,
};

/// Maximum PCM16 bytes decoded per `input_audio_buffer.append` frame (32 MiB).
const MAX_AUDIO_BUFFER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum buffered 16 kHz mono f32 samples before refusing appends (~8.7 min).
const MAX_BUFFERED_SAMPLES: usize = MAX_AUDIO_BUFFER_BYTES / 4;
/// Target input audio sample rate for MiniCPM-o streaming Whisper (16 kHz).
const TARGET_INPUT_SAMPLE_RATE: u32 = 16_000;
/// Output PCM16 sample rate emitted in `response.audio.delta` (24 kHz).
const OUTPUT_SAMPLE_RATE: u32 = 24_000;
/// Unit 0 sample count (1035 ms at 16 kHz).
const FIRST_UNIT_SAMPLES: usize = 16_560;
/// Steady-state unit sample count (1000 ms at 16 kHz).
const STEADY_UNIT_SAMPLES: usize = 16_000;
/// Idle read timeout between incoming client WebSocket frames.
const REALTIME_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// Decode base64-encoded little-endian PCM16 mono audio into normalized `[-1.0, 1.0]` floats.
pub fn decode_pcm16_le_base64(b64: &str) -> Result<Vec<f32>, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| format!("invalid base64 audio payload: {e}"))?;
    if bytes.len() > MAX_AUDIO_BUFFER_BYTES {
        return Err(format!(
            "audio chunk ({} bytes) exceeds 32 MiB limit",
            bytes.len()
        ));
    }
    if !bytes.len().is_multiple_of(2) {
        return Err("PCM16 audio payload must have an even byte count".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes(*pair);
        out.push(f32::from(sample) / 32_768.0);
    }
    Ok(out)
}

/// Encode normalized mono `[-1.0, 1.0]` samples as base64 little-endian PCM16 bytes.
pub fn encode_pcm16_le_base64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Linearly resample mono PCM samples from `src_sr` to `dst_sr`.
pub fn resample_mono_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 || src_sr == dst_sr {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f64) * (dst_sr as f64) / (src_sr as f64))
        .round()
        .max(1.0) as usize;
    if samples.len() == 1 {
        return vec![samples[0]; out_len];
    }
    let scale = (samples.len() - 1) as f64 / (out_len.saturating_sub(1).max(1)) as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * scale;
        let idx = (pos.floor() as usize).min(samples.len() - 2);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
    }
    out
}

fn parse_query_param(query: Option<&str>, name: &str) -> Option<String> {
    let q = query?;
    for pair in q.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == name && !v.is_empty() {
            return Some(v.to_string());
        }
    }
    None
}

fn decode_data_uri_image(uri: &str) -> Result<Vec<u8>, String> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Err("only base64 data: URIs are accepted for realtime input_image".into());
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err("malformed data: URI for input_image".into());
    };
    if !meta.ends_with(";base64") {
        return Err("input_image data: URI must be base64-encoded".into());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| format!("invalid base64 image data: {e}"))?;
    if bytes.len() > MAX_AUDIO_BUFFER_BYTES {
        return Err("input_image exceeds 32 MiB limit".into());
    }
    Ok(bytes)
}

#[derive(Debug, Clone)]
struct SessionSettings {
    model: String,
    instructions: Option<String>,
    modalities: Vec<String>,
    tools: Vec<Value>,
    voice: Option<String>,
    speak_threshold: f32,
    input_audio_sample_rate: u32,
    temperature: f32,
    max_response_output_tokens: Option<usize>,
}

impl SessionSettings {
    fn new(model: String) -> Self {
        Self {
            model,
            instructions: None,
            modalities: vec!["text".into(), "audio".into()],
            tools: Vec::new(),
            voice: Some("en".into()),
            speak_threshold: 0.3,
            input_audio_sample_rate: OUTPUT_SAMPLE_RATE,
            temperature: 0.7,
            max_response_output_tokens: None,
        }
    }

    #[cfg_attr(not(feature = "speech"), allow(dead_code))]
    fn wants_audio(&self) -> bool {
        self.modalities.iter().any(|m| m == "audio")
    }

    fn apply_update(&mut self, patch: &Value) -> Result<(), String> {
        if let Some(inst) = patch.get("instructions").and_then(Value::as_str) {
            self.instructions = Some(inst.to_string());
        }
        if let Some(mods) = patch.get("modalities").and_then(Value::as_array) {
            self.modalities = mods
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
        }
        if let Some(tools) = patch.get("tools").and_then(Value::as_array) {
            self.tools = tools.clone();
        }
        if let Some(voice) = patch.get("voice").and_then(Value::as_str) {
            self.voice = Some(voice.to_string());
        }
        if let Some(td) = patch.get("turn_detection")
            && let Some(th) = td.get("threshold").and_then(Value::as_f64)
        {
            if !(0.0..=1.0).contains(&th) {
                return Err("turn_detection.threshold must be within [0, 1]".into());
            }
            self.speak_threshold = th as f32;
        }
        if let Some(sr) = patch.get("input_audio_sample_rate").and_then(Value::as_u64) {
            if !(8_000..=48_000).contains(&sr) {
                return Err("input_audio_sample_rate must be within [8000, 48000]".into());
            }
            self.input_audio_sample_rate = sr as u32;
        }
        if let Some(temp) = patch.get("temperature").and_then(Value::as_f64) {
            if !(0.0..=2.0).contains(&temp) {
                return Err("temperature must be within [0, 2]".into());
            }
            self.temperature = temp as f32;
        }
        if let Some(mt) = patch
            .get("max_response_output_tokens")
            .and_then(Value::as_u64)
        {
            self.max_response_output_tokens = Some(mt as usize);
        }
        Ok(())
    }

    fn to_json(&self, session_id: &str) -> Value {
        json!({
            "id": session_id,
            "model": self.model,
            "instructions": self.instructions,
            "modalities": self.modalities,
            "voice": self.voice,
            "tools": self.tools,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_sample_rate": self.input_audio_sample_rate,
            "turn_detection": {
                "type": "server_vad",
                "threshold": self.speak_threshold,
            },
            "temperature": self.temperature,
            "max_response_output_tokens": self.max_response_output_tokens,
        })
    }
}

#[derive(Debug, Clone, Default)]
#[cfg_attr(not(feature = "speech"), allow(dead_code))]
struct BackendUnitInput {
    audio_16k: Option<Vec<f32>>,
    image_bytes: Option<Vec<u8>>,
    text: Option<String>,
    tool_responses: Vec<(String, String)>,
    barge_in: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BackendToolCall {
    call_id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone, Default)]
struct BackendUnitOutput {
    is_listen: bool,
    end_of_turn: bool,
    barge_in_triggered: bool,
    text: String,
    audio_24k: Option<Vec<f32>>,
    tool_calls: Vec<BackendToolCall>,
}

type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

trait RealtimeBackend: Send {
    fn open_or_update<'a>(
        &'a mut self,
        cfg: &'a SessionSettings,
    ) -> BoxFuture<'a, Result<(), String>>;
    fn step_unit<'a>(
        &'a mut self,
        unit: BackendUnitInput,
    ) -> BoxFuture<'a, Result<BackendUnitOutput, String>>;
    fn barge_in<'a>(&'a mut self) -> BoxFuture<'a, Result<bool, String>>;
    /// Optional 32 ms streaming audio ingest hook for composable VAD pipelines.
    /// When `Some`, raw resampled 16 kHz samples flow straight to the backend
    /// without waiting for 1-second TDM unit buffering.
    fn push_audio_streaming<'a>(
        &'a mut self,
        _audio_16k: &'a [f32],
        _events: &'a mut Vec<Value>,
    ) -> Option<BoxFuture<'a, Result<(), String>>> {
        None
    }
    fn close(&mut self);
}

#[cfg(feature = "speech")]
struct MiniCpmORealtimeBackend {
    engine: Arc<InferenceEngine>,
    session_id: String,
    opened: bool,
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

struct TextFallbackBackend {
    engine: Arc<InferenceEngine>,
    history: Vec<ChatMessage>,
    instructions: Option<String>,
    temperature: f32,
    max_tokens: usize,
}

impl TextFallbackBackend {
    fn new(engine: Arc<InferenceEngine>) -> Self {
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
fn pop_ready_tts_chunk(buffer: &mut String, flush: bool) -> Option<String> {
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
struct LiveVoiceStages {
    engine: Arc<InferenceEngine>,
    stt: Option<Arc<crate::transcription::TranscriptionEngine>>,
    tts: Option<Arc<crate::speech::SpeechEngine>>,
    history: Vec<ChatMessage>,
    instructions: Option<String>,
    temperature: f32,
    max_tokens: usize,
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

    async fn run_turn(&mut self, user_text: String) -> Result<BackendUnitOutput, String> {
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

struct SessionDriver {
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
    fn new(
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

    async fn ensure_opened(&mut self) -> Result<(), String> {
        if !self.backend_opened {
            self.backend.open_or_update(&self.settings).await?;
            self.backend_opened = true;
        }
        Ok(())
    }

    fn emit_error(code: &str, message: &str) -> Value {
        json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": message,
            }
        })
    }

    fn emit_unit_events(&mut self, out: BackendUnitOutput, events: &mut Vec<Value>) {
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

    async fn run_one_unit(&mut self, audio_chunk: Option<Vec<f32>>, events: &mut Vec<Value>) {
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

    async fn handle_client_json(&mut self, raw: &[u8]) -> Vec<Value> {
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

async fn run_realtime_loop<R, W>(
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

/// `GET /v1/realtime` — OpenAI Realtime-compatible full-duplex WebSocket endpoint.
///
/// Reuses the server's pure-Rust RFC 6455 transport, enforces Host DNS-rebinding
/// and Origin CSWSH protections, and caps concurrent connections via `AppState::ws_permits`.
pub async fn realtime_ws(
    State(state): State<Arc<AppState>>,
    mut req: Request,
) -> Result<Response, ServeError> {
    if let Err(reason) = state.security.check_host(req.headers()) {
        tracing::warn!(
            reason,
            "blocked /v1/realtime WebSocket upgrade with disallowed Host header"
        );
        return Ok(crate::server::forbidden_response(reason));
    }
    if let Err(reason) = state.security.check_origin(req.headers()) {
        tracing::warn!(
            origin = ?req.headers().get(axum::http::header::ORIGIN),
            reason,
            "blocked cross-origin /v1/realtime WebSocket upgrade (CSWSH protection)"
        );
        return Ok(crate::server::forbidden_response(reason));
    }
    if !is_upgrade_request(req.headers()) {
        return Err(ServeError::BadRequest(
            "GET /v1/realtime requires WebSocket upgrade headers (`Upgrade: websocket`)".into(),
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

    let requested_model = parse_query_param(req.uri().query(), "model");
    let model_name = requested_model
        .or_else(|| state.llm.as_ref().map(|s| s.id().to_string()))
        .ok_or(ServeError::ModelNotLoaded)?;
    let (engine, resolved) = state.resolve_llm_or_load(&model_name).await?;
    let session_id = format!("sess_{}", uuid::Uuid::new_v4().simple());

    #[cfg(feature = "speech")]
    let backend: Box<dyn RealtimeBackend> = if engine.supports_minicpmo_realtime() {
        Box::new(MiniCpmORealtimeBackend {
            engine,
            session_id: session_id.clone(),
            opened: false,
        })
    } else if state.transcription.is_some() || state.speech.is_some() {
        let stt = state
            .transcription
            .as_ref()
            .and_then(|s| s.get().ok().cloned());
        let tts = state.speech.as_ref().and_then(|s| s.get().ok().cloned());
        Box::new(ComposableVoiceBackend::new(
            Box::new(LiveVoiceStages {
                engine,
                stt,
                tts,
                history: Vec::new(),
                instructions: None,
                temperature: 0.7,
                max_tokens: 256,
            }),
            pmetal_speech::vad::VadConfig::default(),
        ))
    } else {
        Box::new(TextFallbackBackend::new(engine))
    };
    #[cfg(not(feature = "speech"))]
    let backend: Box<dyn RealtimeBackend> = Box::new(TextFallbackBackend::new(engine));

    let settings = SessionSettings::new(resolved.model_id);
    let driver = SessionDriver::new(session_id, settings, backend);
    let on_upgrade = hyper::upgrade::on(&mut req);
    tokio::spawn(async move {
        let _ws_permit = ws_permit;
        let Ok(upgraded) = on_upgrade.await else {
            return;
        };
        let io = hyper_util::rt::TokioIo::new(upgraded);
        let (ws_read, ws_write) = tokio::io::split(io);
        run_realtime_loop(ws_read, ws_write, driver, REALTIME_IDLE_TIMEOUT).await;
    });
    Ok(switching_protocols_response(&key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ServedModels;
    use crate::responses::MAX_CONCURRENT_WS_CONNECTIONS;
    use crate::server::{ServeConfig, build_router_for, build_router_for_with_state};
    use axum::body::Body;
    use axum::http::{StatusCode, header};
    use tower::ServiceExt as _;

    fn encode_client_masked(opcode: Opcode, payload: &[u8]) -> Vec<u8> {
        let mask = [0x37u8, 0xFA, 0x21, 0x3D];
        let mut wire = Vec::with_capacity(14 + payload.len());
        let op_byte = match opcode {
            Opcode::Continuation => 0x0,
            Opcode::Text => 0x1,
            Opcode::Binary => 0x2,
            Opcode::Close => 0x8,
            Opcode::Ping => 0x9,
            Opcode::Pong => 0xA,
        };
        wire.push(0x80 | op_byte);
        let len = payload.len();
        if len <= 125 {
            wire.push(0x80 | len as u8);
        } else if len <= u16::MAX as usize {
            wire.push(0x80 | 126);
            wire.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            wire.push(0x80 | 127);
            wire.extend_from_slice(&(len as u64).to_be_bytes());
        }
        wire.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            wire.push(b ^ mask[i % 4]);
        }
        wire
    }

    struct MockRealtimeBackend {
        opened: usize,
        barge_ins: usize,
        closed: bool,
        units: Vec<BackendUnitInput>,
    }

    impl RealtimeBackend for MockRealtimeBackend {
        fn open_or_update<'a>(
            &'a mut self,
            _cfg: &'a SessionSettings,
        ) -> BoxFuture<'a, Result<(), String>> {
            self.opened += 1;
            Box::pin(async { Ok(()) })
        }

        fn step_unit<'a>(
            &'a mut self,
            unit: BackendUnitInput,
        ) -> BoxFuture<'a, Result<BackendUnitOutput, String>> {
            let had_tool_resp = !unit.tool_responses.is_empty();
            self.units.push(unit);
            Box::pin(async move {
                if had_tool_resp {
                    Ok(BackendUnitOutput {
                        is_listen: false,
                        end_of_turn: true,
                        text: "It is 18C.".into(),
                        audio_24k: Some(vec![0.1f32; 4]),
                        ..Default::default()
                    })
                } else {
                    Ok(BackendUnitOutput {
                        is_listen: false,
                        end_of_turn: true,
                        text: "Checking.".into(),
                        audio_24k: Some(vec![0.25f32; 4]),
                        tool_calls: vec![BackendToolCall {
                            call_id: "call_abc".into(),
                            name: "get_weather".into(),
                            arguments: r#"{"city":"SF"}"#.into(),
                        }],
                        ..Default::default()
                    })
                }
            })
        }

        fn barge_in<'a>(&'a mut self) -> BoxFuture<'a, Result<bool, String>> {
            self.barge_ins += 1;
            Box::pin(async { Ok(true) })
        }

        fn close(&mut self) {
            self.closed = true;
        }
    }

    #[test]
    fn pcm16_base64_and_resampler_roundtrip() {
        let input = vec![0.0f32, 0.5, -0.5, 1.0, -1.0];
        let b64 = encode_pcm16_le_base64(&input);
        let decoded = decode_pcm16_le_base64(&b64).expect("decode");
        assert_eq!(decoded.len(), input.len());
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        let odd_b64 = base64::engine::general_purpose::STANDARD.encode([1u8, 2, 3]);
        assert!(decode_pcm16_le_base64(&odd_b64).is_err());

        // 24 kHz (240 samples = 10 ms) -> 16 kHz (160 samples = 10 ms).
        let sine: Vec<f32> = (0..240)
            .map(|i| (i as f32 / 240.0 * std::f32::consts::TAU).sin())
            .collect();
        let resampled = resample_mono_linear(&sine, 24_000, 16_000);
        assert_eq!(resampled.len(), 160);
        assert_eq!(resample_mono_linear(&sine, 16_000, 16_000).len(), 240);
    }

    #[tokio::test]
    async fn realtime_ws_blocks_cswsh_origin_and_enforces_semaphore() {
        let cfg = ServeConfig::builder().host("127.0.0.1").port(8080).build();
        let router = build_router_for(ServedModels::default(), &cfg);

        // Cross-origin attempt must be blocked with 403.
        let evil_ws = axum::http::Request::get("/v1/realtime")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "https://evil.example")
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.oneshot(evil_ws).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );

        // Exhausted semaphore must return 429 + Retry-After: 1.
        let (router2, state) = build_router_for_with_state(ServedModels::default(), &cfg);
        let _held = Arc::clone(&state.ws_permits)
            .try_acquire_many_owned(MAX_CONCURRENT_WS_CONNECTIONS as u32)
            .unwrap();
        let busy_ws = axum::http::Request::get("/v1/realtime")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "http://localhost:8080")
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==") // gitleaks:allow
            .body(Body::empty())
            .unwrap();
        let resp = router2.oneshot(busy_ws).await.unwrap();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "1");
    }

    #[tokio::test]
    async fn realtime_protocol_session_audio_tool_call_barge_in_and_errors() {
        let (mut client_write, server_read) = tokio::io::duplex(64 * 1024);
        let (mut client_read, server_write) = tokio::io::duplex(64 * 1024);

        let backend = MockRealtimeBackend {
            opened: 0,
            barge_ins: 0,
            closed: false,
            units: Vec::new(),
        };
        let driver = SessionDriver::new(
            "sess_test".into(),
            SessionSettings::new("mock-omni".into()),
            Box::new(backend),
        );
        let server_task = tokio::spawn(run_realtime_loop(
            server_read,
            server_write,
            driver,
            Duration::from_secs(5),
        ));

        async fn send_json(w: &mut tokio::io::DuplexStream, v: Value) {
            let wire = encode_client_masked(Opcode::Text, v.to_string().as_bytes());
            w.write_all(&wire).await.unwrap();
        }
        let mut frag = FragmentState::default();
        async fn read_json(r: &mut tokio::io::DuplexStream, f: &mut FragmentState) -> Value {
            let frame = crate::websocket::read_server_frame(r, f, Duration::from_secs(2))
                .await
                .unwrap()
                .expect("server frame");
            assert_eq!(frame.opcode, Opcode::Text);
            serde_json::from_slice::<Value>(&frame.payload).unwrap()
        }

        // 1. session.created
        let ev = read_json(&mut client_read, &mut frag).await;
        assert_eq!(ev["type"], "session.created");

        // 2. session.update
        send_json(
            &mut client_write,
            json!({
                "type": "session.update",
                "session": {
                    "instructions": "Be concise",
                    "turn_detection": { "threshold": 0.35 },
                    "input_audio_sample_rate": 16000
                }
            }),
        )
        .await;
        let ev = read_json(&mut client_read, &mut frag).await;
        assert_eq!(ev["type"], "session.updated");
        assert_eq!(ev["session"]["instructions"], "Be concise");

        // 3. input_audio_buffer.append + commit triggers tool call + audio delta
        let audio_b64 = encode_pcm16_le_base64(&vec![0.1f32; 160]);
        send_json(
            &mut client_write,
            json!({ "type": "input_audio_buffer.append", "audio": audio_b64 }),
        )
        .await;
        send_json(
            &mut client_write,
            json!({ "type": "input_audio_buffer.commit" }),
        )
        .await;
        let mut seen = Vec::new();
        loop {
            let e = read_json(&mut client_read, &mut frag).await;
            let ty = e["type"].as_str().unwrap().to_string();
            seen.push(ty.clone());
            if ty == "response.done" {
                break;
            }
        }
        assert!(seen.contains(&"input_audio_buffer.committed".to_string()));
        assert!(seen.contains(&"response.audio_transcript.delta".to_string()));
        assert!(seen.contains(&"response.audio.delta".to_string()));
        assert!(seen.contains(&"response.function_call_arguments.done".to_string()));

        // 4. function_call_output + response.create
        send_json(
            &mut client_write,
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "call_abc",
                    "output": "{\"temp\":18}"
                }
            }),
        )
        .await;
        assert_eq!(
            read_json(&mut client_read, &mut frag).await["type"],
            "conversation.item.created"
        );
        send_json(&mut client_write, json!({ "type": "response.create" })).await;
        loop {
            let e = read_json(&mut client_read, &mut frag).await;
            if e["type"] == "response.done" {
                break;
            }
        }

        // 5. response.cancel (barge-in)
        send_json(&mut client_write, json!({ "type": "response.cancel" })).await;
        let cancel_ev = read_json(&mut client_read, &mut frag).await;
        assert_eq!(cancel_ev["type"], "response.done");
        assert_eq!(cancel_ev["response"]["status"], "cancelled");

        // 6. Malformed JSON recovers cleanly with error event.
        let bad = encode_client_masked(Opcode::Text, b"{not json");
        client_write.write_all(&bad).await.unwrap();
        let err_ev = read_json(&mut client_read, &mut frag).await;
        assert_eq!(err_ev["type"], "error");
        assert_eq!(err_ev["error"]["code"], "invalid_json");

        // 7. Close(1000) cleanly shuts down.
        let close = encode_client_masked(Opcode::Close, &[]);
        client_write.write_all(&close).await.unwrap();
        let reply = crate::websocket::read_server_frame(
            &mut client_read,
            &mut frag,
            Duration::from_secs(1),
        )
        .await
        .unwrap()
        .expect("close reply");
        assert_eq!(reply.opcode, Opcode::Close);
        assert_eq!(
            u16::from_be_bytes([reply.payload[0], reply.payload[1]]),
            CLOSE_NORMAL
        );
        server_task.await.unwrap();
    }

    #[cfg(feature = "speech")]
    struct MockVoiceStages {
        barge_in_on_chunk: usize,
        tts_calls: usize,
    }

    #[cfg(feature = "speech")]
    impl VoicePipelineStages for MockVoiceStages {
        fn transcribe<'a>(
            &'a mut self,
            pcm_16k: Vec<f32>,
        ) -> BoxFuture<'a, Result<String, String>> {
            assert!(!pcm_16k.is_empty());
            Box::pin(async { Ok("Hello assistant.".to_string()) })
        }

        fn stream_llm<'a>(
            &'a mut self,
            user_text: String,
            _cancel: Arc<std::sync::atomic::AtomicBool>,
        ) -> BoxFuture<'a, Result<Vec<String>, String>> {
            assert_eq!(user_text, "Hello assistant.");
            Box::pin(async {
                Ok(vec![
                    "First sentence.".to_string(),
                    "Second sentence.".to_string(),
                ])
            })
        }

        fn synthesize_chunk<'a>(
            &'a mut self,
            _text_chunk: String,
            _voice: String,
            cancel: Arc<std::sync::atomic::AtomicBool>,
        ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, String>> {
            self.tts_calls += 1;
            let hit_cancel = self.barge_in_on_chunk == self.tts_calls;
            Box::pin(async move {
                if hit_cancel {
                    cancel.store(true, std::sync::atomic::Ordering::Release);
                }
                Ok(vec![vec![0.1f32; 240]])
            })
        }
    }

    #[cfg(feature = "speech")]
    #[tokio::test]
    async fn composable_voice_orchestrator_vad_stt_llm_tts_and_barge_in() {
        let vad_cfg = pmetal_speech::vad::VadConfig {
            min_speech_frames: 2,
            min_silence_frames: 2,
            ..Default::default()
        };
        let mut backend = ComposableVoiceBackend::new(
            Box::new(MockVoiceStages {
                barge_in_on_chunk: 0,
                tts_calls: 0,
            }),
            vad_cfg.clone(),
        );
        let quiet = vec![0.0005f32; 512];
        let speech: Vec<f32> = (0..512)
            .map(|i| (i as f32 / 16_000.0 * 440.0 * std::f32::consts::TAU).sin() * 0.3)
            .collect();
        let mut events = Vec::new();
        for _ in 0..3 {
            backend
                .push_audio_streaming(&quiet, &mut events)
                .unwrap()
                .await
                .unwrap();
        }
        for _ in 0..3 {
            backend
                .push_audio_streaming(&speech, &mut events)
                .unwrap()
                .await
                .unwrap();
        }
        for _ in 0..3 {
            backend
                .push_audio_streaming(&quiet, &mut events)
                .unwrap()
                .await
                .unwrap();
        }
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "input_audio_buffer.speech_started")
        );
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "input_audio_buffer.speech_stopped")
        );
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "conversation.item.input_audio_transcription.completed")
        );
        assert!(events.iter().any(|e| e["type"] == "response.audio.delta"));
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "response.done" && e["response"]["status"] == "completed")
        );

        // Verify barge-in cancels immediately between TTS chunks.
        let mut cancel_backend = ComposableVoiceBackend::new(
            Box::new(MockVoiceStages {
                barge_in_on_chunk: 1,
                tts_calls: 0,
            }),
            vad_cfg,
        );
        let out = cancel_backend
            .step_unit(BackendUnitInput {
                text: Some("Hello assistant.".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(out.barge_in_triggered);
    }
}
