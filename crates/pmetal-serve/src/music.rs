//! Text-to-song music generation: `POST /v1/audio/music`.
//!
//! Holds the loaded [`AceMusicPipeline`] on its own dedicated thread (see
//! [`ModelThread`]), streaming 48 kHz stereo 16-bit PCM chunks (`response_format: "pcm"`),
//! complete RIFF/WAVE files (`"wav"`, default), or JSON with metadata, ABC score,
//! semantic token count, and base64-encoded WAV (`"json"`).

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use pmetal_music::{
    AceMusicPipeline, DitSamplerKind, MusicEvent, MusicPipelineConfig, MusicPrecision, MusicReport,
    MusicRequest,
};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;

use crate::error::{ServeError, ServeResult};
use crate::extract::ApiJson;
use crate::routes::AppState;

const CHUNKS_IN_FLIGHT: usize = 16;

/// Text-to-song music generator driven by `/v1/audio/music`: [`AceMusicGenerator`]
/// or a mock generator in tests.
pub trait MusicGenerator: 'static {
    /// Compose a song from `request`, invoking `on_event` with streaming updates.
    fn compose(
        &mut self,
        request: &MusicRequest,
        on_event: &mut dyn FnMut(MusicEvent),
    ) -> pmetal_music::Result<MusicReport>;
}

/// Native Apple Silicon ACE-Music implementation of [`MusicGenerator`].
pub struct AceMusicGenerator {
    /// Warm loaded ACE-Music pipeline.
    pub pipeline: AceMusicPipeline,
}

impl MusicGenerator for AceMusicGenerator {
    fn compose(
        &mut self,
        request: &MusicRequest,
        on_event: &mut dyn FnMut(MusicEvent),
    ) -> pmetal_music::Result<MusicReport> {
        self.pipeline.compose(request, Some(on_event))
    }
}

/// A warm music generation model running on its own thread.
pub struct MusicEngine {
    model_id: String,
    created_at: i64,
    model: ModelThread<Box<dyn MusicGenerator>>,
}

enum MusicJobEvent {
    Pcm(Vec<i16>),
    Done(Box<MusicReport>),
    Failed(String),
}

impl MusicEngine {
    /// Spawn a model thread built by `load` and wait until it is ready.
    pub fn spawn(
        model_id: impl Into<String>,
        load: impl FnOnce() -> anyhow::Result<Box<dyn MusicGenerator>> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-music", load).map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;
        Ok(Self {
            model_id: model_id.into(),
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load an ACE-Music bundle directory onto a dedicated worker thread.
    pub fn load_ace_music(
        model_id: impl Into<String>,
        path: PathBuf,
        config: MusicPipelineConfig,
    ) -> anyhow::Result<Self> {
        Self::spawn(model_id, move || {
            let pipeline = AceMusicPipeline::from_dir(&path, config)?;
            Ok(Box::new(AceMusicGenerator { pipeline }) as Box<dyn MusicGenerator>)
        })
    }

    /// Load an ACE-Music bundle from string server flags (`--music-precision`, `--music-staged`).
    pub fn load_ace_music_with_options(
        model_id: impl Into<String>,
        path: PathBuf,
        precision_str: &str,
        staged: bool,
    ) -> anyhow::Result<Self> {
        let precision = parse_precision(precision_str)?;
        let config = MusicPipelineConfig {
            precision,
            staged,
            ..MusicPipelineConfig::default()
        };
        Self::load_ace_music(model_id, path, config)
    }

    /// The id requests name this model by.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// When the model became ready (Unix seconds).
    pub fn created_at(&self) -> i64 {
        self.created_at
    }
}

/// Request payload for `POST /v1/audio/music`.
#[derive(Debug, Deserialize)]
pub struct MusicHttpRequest {
    /// Served model ID.
    pub model: String,
    /// Musical style / instrumentation / mood description (`prompt` or `caption`).
    #[serde(alias = "prompt")]
    pub caption: String,
    /// Optional lyrics with section tags.
    #[serde(default)]
    pub lyrics: String,
    /// Optional duration override (`0.08..=600.0` seconds).
    pub duration: Option<f64>,
    /// Optional maximum duration ceiling (`<= 600.0` seconds).
    pub max_duration: Option<f64>,
    /// Optional BPM override (`0.08..=300.0`).
    pub bpm: Option<f64>,
    /// Optional key/scale override (e.g. `"C major"`).
    pub keyscale: Option<String>,
    /// Optional time signature numerator override (e.g. `"4"`).
    pub timesignature: Option<String>,
    /// Optional user-supplied ABC score (cover mode).
    pub score: Option<String>,
    /// Generate intermediate ABC score (`true` by default).
    pub abc: Option<bool>,
    /// Synthesize 25 Hz music tokens and 48 kHz audio (`true` by default).
    pub music: Option<bool>,
    /// Random seed (default `42`).
    pub seed: Option<u64>,
    /// Overlap crossfade frames (`12`, `16`, or `32`; default `16`).
    pub redo: Option<usize>,
    /// Flow ODE sampler (`midpoint`, `ab3`, or `euler`).
    pub sampler: Option<String>,
    /// DiT ODE steps (`1..=100`).
    pub steps: Option<usize>,
    /// Classifier-free guidance scale (`1.0..=20.0`).
    pub cfg_scale: Option<f32>,
    /// Streaming windowed DiT (`true`) vs full-song DiT (`false`).
    pub streaming: Option<bool>,
    /// Pad streaming windows to 768 frames (`false` by default).
    pub fixed_window: Option<bool>,
    /// Output encoding: `"wav"` (default), `"pcm"`, or `"json"`.
    pub response_format: Option<String>,
}

#[derive(Clone, Copy)]
enum OutputFormat {
    Wav,
    Pcm,
    Json,
}

impl OutputFormat {
    fn parse(raw: Option<&str>) -> ServeResult<Self> {
        match raw.unwrap_or("wav").trim().to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "pcm" => Ok(Self::Pcm),
            "json" => Ok(Self::Json),
            other => Err(ServeError::invalid(
                "response_format",
                format!("unsupported `response_format` `{other}`; expected wav, pcm, or json"),
            )),
        }
    }
}

/// Parse an HTTP music request and spawn synthesis on `POST /v1/audio/music`.
pub async fn music(
    State(state): State<Arc<AppState>>,
    ApiJson(body): ApiJson<MusicHttpRequest>,
) -> ServeResult<Response> {
    let engine = Arc::clone(state.music_model(&body.model)?);
    let _permit = state.try_acquire_request_permit()?;

    let format = OutputFormat::parse(body.response_format.as_deref())?;
    let mut request = MusicRequest::new(body.caption);
    request.lyrics = body.lyrics;
    request.duration = body.duration;
    request.max_duration = body.max_duration;
    request.bpm = body.bpm;
    request.keyscale = body.keyscale;
    request.timesignature = body.timesignature;
    request.score = body.score;
    if let Some(abc) = body.abc {
        request.abc = abc;
    }
    if let Some(music) = body.music {
        request.music = music;
    }
    if let Some(seed) = body.seed {
        request.seed = seed;
    }
    if let Some(redo) = body.redo {
        request.redo = redo;
    }
    if let Some(ref s) = body.sampler {
        request.sampler =
            DitSamplerKind::parse(s).map_err(|e| ServeError::invalid("sampler", e.to_string()))?;
    }
    request.steps = body.steps;
    if let Some(cfg) = body.cfg_scale {
        request.cfg_scale = cfg;
    }
    if let Some(streaming) = body.streaming {
        request.streaming = streaming;
    }
    if let Some(fixed) = body.fixed_window {
        request.fixed_window = fixed;
    }
    request
        .validate()
        .map_err(|e| ServeError::invalid("caption", e.to_string()))?;

    let (tx, mut rx) = mpsc::channel::<MusicJobEvent>(CHUNKS_IN_FLIGHT);
    engine
        .model
        .submit(move |generator| {
            let tx_chunk = tx.clone();
            let res = generator.compose(&request, &mut |ev| {
                if let MusicEvent::PcmChunk { samples, .. } = ev {
                    let _ = tx_chunk.blocking_send(MusicJobEvent::Pcm(samples));
                }
            });
            match res {
                Ok(report) => {
                    let _ = tx.blocking_send(MusicJobEvent::Done(Box::new(report)));
                }
                Err(e) => {
                    let _ = tx.blocking_send(MusicJobEvent::Failed(e.to_string()));
                }
            }
        })
        .map_err(|_| ServeError::Internal("music model worker exited".into()))?;

    match format {
        OutputFormat::Pcm => {
            let stream = async_stream_pcm(rx);
            let mut resp = Response::new(Body::from_stream(stream));
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/pcm"));
            resp.headers_mut().insert(
                header::HeaderName::from_static("x-sample-rate"),
                HeaderValue::from_static("48000"),
            );
            resp.headers_mut().insert(
                header::HeaderName::from_static("x-channels"),
                HeaderValue::from_static("2"),
            );
            Ok(resp)
        }
        OutputFormat::Wav | OutputFormat::Json => {
            let report = wait_for_report(&mut rx).await?;
            let wav = report
                .to_wav_bytes()
                .map_err(|e| ServeError::Internal(format!("wav encode: {e}")))?;
            if matches!(format, OutputFormat::Wav) {
                let mut resp = Response::new(Body::from(wav));
                resp.headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
                return Ok(resp);
            }
            let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
            let payload = json!({
                "model": body.model,
                "duration_seconds": report.duration_seconds(),
                "sample_rate": report.sample_rate,
                "channels": report.channels,
                "seconds_elapsed": report.seconds_elapsed,
                "metadata": report.metadata,
                "abc_score": report.abc_score,
                "music_token_count": report.music_tokens.len(),
                "audio_wav_base64": b64,
            });
            Ok(axum::Json(payload).into_response())
        }
    }
}

async fn wait_for_report(rx: &mut mpsc::Receiver<MusicJobEvent>) -> ServeResult<MusicReport> {
    while let Some(ev) = rx.recv().await {
        match ev {
            MusicJobEvent::Pcm(_) => {}
            MusicJobEvent::Done(report) => return Ok(*report),
            MusicJobEvent::Failed(err) => return Err(ServeError::Internal(err)),
        }
    }
    Err(ServeError::Internal(
        "music synthesis channel closed".into(),
    ))
}

fn async_stream_pcm(
    rx: mpsc::Receiver<MusicJobEvent>,
) -> impl futures::Stream<Item = std::result::Result<Bytes, std::io::Error>> + Send {
    futures::stream::unfold(Some(rx), |opt_rx| async move {
        let mut rx = opt_rx?;
        match rx.recv().await? {
            MusicJobEvent::Pcm(samples) => {
                let bytes: Vec<u8> = samples.into_iter().flat_map(i16::to_le_bytes).collect();
                Some((Ok(Bytes::from(bytes)), Some(rx)))
            }
            MusicJobEvent::Done(_) => None,
            MusicJobEvent::Failed(err) => Some((Err(std::io::Error::other(err)), None)),
        }
    })
}

/// Parse an ACE-Music precision string (`4bit`, `8bit`, `bf16`).
pub fn parse_precision(s: &str) -> anyhow::Result<MusicPrecision> {
    MusicPrecision::parse(s).map_err(anyhow::Error::msg)
}
