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

mod backends;
mod session;
#[cfg(test)]
mod tests;

use backends::TextFallbackBackend;
#[cfg(all(test, feature = "speech"))]
pub(super) use backends::VoicePipelineStages;
#[cfg(feature = "speech")]
use backends::{ComposableVoiceBackend, LiveVoiceStages, MiniCpmORealtimeBackend};
use session::{SessionDriver, run_realtime_loop};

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
