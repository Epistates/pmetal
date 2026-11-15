//! Text to speech: `POST /v1/audio/speech`, in OpenAI's shape.
//!
//! The model lives on its own thread (see [`ModelThread`]); a request is a
//! job there, and its audio comes back through a channel piece by piece. With
//! `response_format: "pcm"` the pieces are sent as they are synthesized
//! (16-bit little-endian mono at the model's rate, 24 kHz for Qwen3-TTS), so
//! playback starts before the line is finished; `"wav"` sends the whole clip
//! once it is done. A client that disconnects drops the channel, which stops
//! the synthesis at its next piece.

use crate::error::{ServeError, ServeResult};
use crate::extract::ApiJson;
use crate::routes::AppState;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use pmetal_speech::{
    Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions, SynthesisReport, TtsModelKind, Voice,
};
use serde::Deserialize;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

/// The longest `input`, in characters (OpenAI's limit).
pub const MAX_INPUT_CHARS: usize = 4096;

/// Audio pieces in flight between the model thread and the client.
const PIECES_IN_FLIGHT: usize = 16;

/// A text-to-speech model as the route drives it: pmetal-speech's
/// [`Qwen3Tts`], or a stand-in in tests.
pub trait Synthesizer: 'static {
    /// Speaker names a request may use.
    fn voices(&self) -> Vec<String>;
    /// Language names a request may use (`auto` among them).
    fn languages(&self) -> Vec<String>;
    /// Output sample rate in Hz.
    fn sample_rate(&self) -> u32;
    /// Speak `request`, handing each piece of audio (mono, `[-1, 1]`) to
    /// `on_audio`, which stops the clip by returning `Break`.
    fn synthesize(
        &mut self,
        request: &SpeechRequest<'_>,
        options: &SynthesisOptions,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport>;
}

impl Synthesizer for Qwen3Tts {
    fn voices(&self) -> Vec<String> {
        self.speakers().into_iter().map(str::to_owned).collect()
    }

    fn languages(&self) -> Vec<String> {
        Qwen3Tts::languages(self)
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    fn sample_rate(&self) -> u32 {
        Qwen3Tts::sample_rate(self).max(1) as u32
    }

    fn synthesize(
        &mut self,
        request: &SpeechRequest<'_>,
        options: &SynthesisOptions,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport> {
        Qwen3Tts::synthesize(self, request, options, on_audio)
    }
}

/// One speech request, owned, for the model thread.
struct SpeechJob {
    text: String,
    voice: String,
    language: String,
    instructions: Option<String>,
    seed: u64,
}

/// What the model thread sends back.
enum SpeechEvent {
    Audio(Vec<f32>),
    Done(SynthesisReport),
    Failed(String),
}

/// A text-to-speech model on its own thread.
pub struct SpeechEngine {
    model_id: String,
    voices: Vec<String>,
    languages: Vec<String>,
    sample_rate: u32,
    created_at: i64,
    model: ModelThread<Box<dyn Synthesizer>>,
}

impl SpeechEngine {
    /// Start a thread, build the model on it with `load`, and return once it
    /// is ready.
    pub fn spawn(
        model_id: impl Into<String>,
        load: impl FnOnce() -> anyhow::Result<Box<dyn Synthesizer>> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-speech", load).map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;
        let (voices, languages, sample_rate) = model
            .call(|tts| (tts.voices(), tts.languages(), tts.sample_rate()))
            .map_err(|_| anyhow::anyhow!("the speech model's thread exited"))?;
        Ok(Self {
            model_id: model_id.into(),
            voices,
            languages,
            sample_rate,
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load a Qwen3-TTS release from `path` and warm it up, so the first
    /// request is as quick as the rest.
    pub fn load_qwen3_tts(model_id: impl Into<String>, path: PathBuf) -> anyhow::Result<Self> {
        Self::spawn(model_id, move || {
            let mut tts = Qwen3Tts::from_dir(&path)?;
            if tts.kind() != TtsModelKind::CustomVoice {
                anyhow::bail!(
                    "{} is a {:?} model; the speech route serves CustomVoice models (named speakers)",
                    path.display(),
                    tts.kind()
                );
            }
            let voice = tts.speakers().first().map(|v| (*v).to_owned());
            if let Some(voice) = voice {
                tts.speak(
                    &SpeechRequest {
                        text: "Ready to speak.",
                        voice: Voice::Speaker(&voice),
                        language: "auto",
                        delivery: None,
                    },
                    &SynthesisOptions::default(),
                )?;
            }
            Ok(Box::new(tts) as Box<dyn Synthesizer>)
        })
    }

    /// The id requests name this model by.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// When the model became ready (Unix seconds).
    pub fn created_at(&self) -> i64 {
        self.created_at
    }

    /// Speaker names.
    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Queue `job`; its audio arrives on the returned channel. Dropping the
    /// receiver stops the synthesis at its next piece.
    fn start(&self, job: SpeechJob) -> ServeResult<mpsc::Receiver<SpeechEvent>> {
        let (tx, rx) = mpsc::channel(PIECES_IN_FLIGHT);
        self.model
            .submit(move |tts| {
                let request = SpeechRequest {
                    text: &job.text,
                    voice: Voice::Speaker(&job.voice),
                    language: &job.language,
                    delivery: job.instructions.as_deref(),
                };
                let options = SynthesisOptions {
                    seed: job.seed,
                    sampling: SpeechSampling::default(),
                    ..SynthesisOptions::default()
                };
                let sent = tx.clone();
                let result = tts.synthesize(&request, &options, &mut |piece| {
                    match sent.blocking_send(SpeechEvent::Audio(piece.to_vec())) {
                        Ok(()) => ControlFlow::Continue(()),
                        // The client went away.
                        Err(_) => ControlFlow::Break(()),
                    }
                });
                let _ = tx.blocking_send(match result {
                    Ok(report) => SpeechEvent::Done(report),
                    Err(e) => SpeechEvent::Failed(e.to_string()),
                });
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        Ok(rx)
    }
}

/// The body of `POST /v1/audio/speech`.
#[derive(Debug, Deserialize)]
pub struct SpeechBody {
    /// The speech model's id.
    pub model: String,
    /// The text to speak.
    pub input: String,
    /// A speaker name (case-insensitive).
    pub voice: String,
    /// `wav` (the default) or `pcm` (streamed).
    #[serde(default)]
    pub response_format: Option<String>,
    /// How to say it, in plain words.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Only 1.0.
    #[serde(default)]
    pub speed: Option<f64>,
    /// Only `audio`.
    #[serde(default)]
    pub stream_format: Option<String>,
    /// The reading: the same seed gives the same audio (an extension).
    #[serde(default)]
    pub seed: Option<u64>,
    /// A language, or `auto` (the default; an extension).
    #[serde(default)]
    pub language: Option<String>,
}

/// The output encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    /// A WAV file of the whole clip.
    Wav,
    /// Raw 16-bit little-endian mono, streamed as it is synthesized.
    Pcm,
}

fn validate(engine: &SpeechEngine, body: &SpeechBody) -> ServeResult<(Format, SpeechJob)> {
    let format = match body.response_format.as_deref().unwrap_or("wav") {
        "wav" => Format::Wav,
        "pcm" => Format::Pcm,
        other => {
            return Err(ServeError::invalid_with_code(
                "response_format",
                "unsupported_value",
                format!("`response_format` `{other}` is not supported; use `wav` or `pcm`"),
            ));
        }
    };
    if body.speed.is_some_and(|speed| (speed - 1.0).abs() > 1e-6) {
        return Err(ServeError::unsupported(
            "speed",
            "only 1.0; direct the pace in words with `instructions` (\"slowly\")",
        ));
    }
    if body.stream_format.as_deref().is_some_and(|f| f != "audio") {
        return Err(ServeError::unsupported(
            "stream_format",
            "only `audio`; stream raw audio with `response_format: \"pcm\"`",
        ));
    }
    let text = body.input.trim();
    if text.is_empty() {
        return Err(ServeError::invalid("input", "`input` is empty"));
    }
    if body.input.chars().count() > MAX_INPUT_CHARS {
        return Err(ServeError::invalid(
            "input",
            format!("`input` is longer than {MAX_INPUT_CHARS} characters"),
        ));
    }
    let voice = engine
        .voices
        .iter()
        .find(|v| v.eq_ignore_ascii_case(&body.voice))
        .ok_or_else(|| {
            ServeError::invalid(
                "voice",
                format!(
                    "`voice` `{}` is not one of this model's: {}",
                    body.voice,
                    engine.voices.join(", ")
                ),
            )
        })?;
    let language = body.language.as_deref().unwrap_or("auto");
    if !engine
        .languages
        .iter()
        .any(|l| l.eq_ignore_ascii_case(language))
    {
        return Err(ServeError::invalid(
            "language",
            format!(
                "`language` `{language}` is not one of this model's: {}",
                engine.languages.join(", ")
            ),
        ));
    }
    Ok((
        format,
        SpeechJob {
            text: text.to_owned(),
            voice: voice.clone(),
            language: language.to_lowercase(),
            instructions: body
                .instructions
                .as_deref()
                .map(str::trim)
                .filter(|i| !i.is_empty())
                .map(str::to_owned),
            seed: body.seed.unwrap_or(1),
        },
    ))
}

/// Samples in `[-1, 1]` as 16-bit PCM, rounded as libsndfile writes them.
fn pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16)
        .collect()
}

/// Samples in `[-1, 1]` as 16-bit little-endian PCM bytes.
fn pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    pcm16(samples)
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect()
}

/// A WAV file (16-bit PCM, mono) of `samples`.
fn wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    pmetal_vocoder::audio::write_wav_pcm16(&pcm16(samples), sample_rate)
}

/// `POST /v1/audio/speech`.
pub async fn speech(
    State(state): State<Arc<AppState>>,
    ApiJson(body): ApiJson<SpeechBody>,
) -> Result<Response, ServeError> {
    let engine = Arc::clone(state.speech_model(&body.model)?);
    let (format, job) = validate(&engine, &body)?;
    let permit = state.try_acquire_request_permit()?;
    let mut rx = engine.start(job)?;
    let rate = engine.sample_rate();

    match format {
        Format::Pcm => {
            let pieces = futures::stream::unfold((rx, permit), |(mut rx, permit)| async move {
                loop {
                    match rx.recv().await? {
                        SpeechEvent::Audio(samples) => {
                            let bytes = Bytes::from(pcm16_bytes(&samples));
                            return Some((Ok::<_, std::io::Error>(bytes), (rx, permit)));
                        }
                        SpeechEvent::Done(report) => {
                            tracing::info!(
                                frames = report.frames,
                                first_audio_ms = report.first_audio.map(|d| d.as_secs_f64() * 1e3),
                                "speech streamed"
                            );
                        }
                        SpeechEvent::Failed(e) => {
                            // The status is sent; cutting the body short is
                            // the only error a client can see now.
                            tracing::error!("speech failed mid-stream: {e}");
                            return Some((Err(std::io::Error::other(e)), (rx, permit)));
                        }
                    }
                }
            });
            let mut response = Body::from_stream(pieces).into_response();
            let headers = response.headers_mut();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/pcm"));
            if let Ok(rate) = HeaderValue::from_str(&rate.to_string()) {
                headers.insert("x-sample-rate", rate);
            }
            Ok(response)
        }
        Format::Wav => {
            let mut samples = Vec::new();
            while let Some(event) = rx.recv().await {
                match event {
                    SpeechEvent::Audio(piece) => samples.extend_from_slice(&piece),
                    SpeechEvent::Done(_) => break,
                    SpeechEvent::Failed(e) => return Err(ServeError::Internal(e)),
                }
            }
            drop(permit);
            Ok((
                [(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"))],
                wav_bytes(&samples, rate),
            )
                .into_response())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_is_little_endian_and_clamped() {
        let bytes = pcm16_bytes(&[0.0, 1.0, -1.0, 2.0, 0.5]);
        let values: Vec<i16> = bytes
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(values, vec![0, i16::MAX, -i16::MAX, i16::MAX, 16384]);
    }

    #[test]
    fn wav_header_describes_the_samples() {
        let wav = wav_bytes(&[0.0; 10], 24_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 20);
        assert_eq!(wav.len(), 44 + 20);
    }
}
