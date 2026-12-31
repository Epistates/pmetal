//! Speech to text: `POST /v1/audio/transcriptions`, in OpenAI's shape.
//!
//! The request is `multipart/form-data`: the audio as `file` (a WAV file at
//! any rate and with any number of channels; it is mixed to mono and
//! resampled to the model's 16 kHz), the model's id, and optionally `prompt`
//! (the words the audio is likely to hold, which steer the transcript),
//! `language` (an ISO 639 code or the model's name for it; the model tells it
//! otherwise) and `response_format` (`json`, `text` or `verbose_json`). With
//! `timestamp_granularities[]=word`, `verbose_json` times each word, which
//! takes a forced aligner beside the recognizer.
//!
//! The model lives on its own thread (see [`ModelThread`]); a request is a
//! job there.

use crate::error::{ServeError, ServeResult};
use crate::routes::AppState;
use axum::extract::multipart::{Field, MultipartRejection};
use axum::extract::{Multipart, State};
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use pmetal_speech::{
    AsrModelKind, CohereAsr, CohereTranscribeOptions, FishOmniThinker, Qwen3Asr,
    Qwen3ForcedAligner, TranscribeOptions, Transcription, WhisperAsr, WordTiming, detect_asr_kind,
};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::oneshot;

/// The largest upload, in bytes (OpenAI's limit).
pub const MAX_FILE_BYTES: usize = 25 * 1024 * 1024;
/// The longest recording the route decodes, in seconds: a small compressed
/// file may hold hours, and decoded audio takes far more memory than the file.
pub const MAX_AUDIO_SECONDS: f64 = 2.0 * 3600.0;

/// A speech-to-text model as the route drives it: Qwen3-ASR with an optional
/// Qwen3-ForcedAligner, or a stand-in in tests.
pub trait Transcriber: 'static {
    /// Whether words can be timed.
    fn aligns(&self) -> bool;
    /// Transcribe mono `audio` at `sample_rate` Hz, and time its words when
    /// `words` is set (and [`aligns`](Self::aligns)).
    fn transcribe(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        options: &TranscribeOptions,
        words: bool,
    ) -> pmetal_speech::Result<(Transcription, Option<Vec<WordTiming>>)>;
}

/// Qwen3-ASR, and the Qwen3-ForcedAligner that times its words when one is
/// served.
pub struct Qwen3Transcriber {
    /// The recognizer.
    pub asr: Qwen3Asr,
    /// The aligner, for word timestamps.
    pub aligner: Option<Qwen3ForcedAligner>,
}

/// Cohere Transcribe 2.0, with built-in 10 ms word-level timestamps.
pub struct CohereTranscriber {
    /// The recognizer.
    pub asr: CohereAsr,
}

/// Fish Audio Realtime1-Mini-Thinker (`fish_omni`).
pub struct FishOmniTranscriber {
    /// The multimodal audio-to-text thinker.
    pub thinker: FishOmniThinker,
}

/// OpenAI Whisper encoder-decoder ASR (`whisper`).
pub struct WhisperTranscriber {
    /// The Whisper recognizer.
    pub whisper: WhisperAsr,
}

impl Transcriber for WhisperTranscriber {
    fn aligns(&self) -> bool {
        true
    }

    fn transcribe(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        options: &TranscribeOptions,
        words: bool,
    ) -> pmetal_speech::Result<(Transcription, Option<Vec<WordTiming>>)> {
        let audio = pmetal_speech::stt::to_model_rate(audio, sample_rate)?;
        if words {
            let (tr, timed) = self.whisper.transcribe_timed(&audio, options)?;
            Ok((tr, Some(timed)))
        } else {
            Ok((self.whisper.transcribe(&audio, options)?, None))
        }
    }
}

impl Transcriber for FishOmniTranscriber {
    fn aligns(&self) -> bool {
        false
    }

    fn transcribe(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        options: &TranscribeOptions,
        words: bool,
    ) -> pmetal_speech::Result<(Transcription, Option<Vec<WordTiming>>)> {
        if words {
            return Err(pmetal_speech::SpeechError::Request(
                "word timestamps are not supported for FishOmni models".to_owned(),
            ));
        }
        let audio = pmetal_speech::stt::to_model_rate(audio, sample_rate)?;
        Ok((
            self.thinker
                .transcribe(&audio, options.context.as_deref())?,
            None,
        ))
    }
}

impl Transcriber for CohereTranscriber {
    fn aligns(&self) -> bool {
        self.asr.supports_alignment()
    }

    fn transcribe(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        options: &TranscribeOptions,
        words: bool,
    ) -> pmetal_speech::Result<(Transcription, Option<Vec<WordTiming>>)> {
        let audio = pmetal_speech::stt::to_model_rate(audio, sample_rate)?;
        if options.context.is_some() {
            tracing::warn!("Cohere Transcribe 2.0 ignores free-form prompt hints");
        }
        let cohere_opts = CohereTranscribeOptions {
            language: options.language.clone(),
            ..CohereTranscribeOptions::default()
        };
        if words {
            let (transcription, timed) = self.asr.transcribe_timed(&audio, &cohere_opts)?;
            Ok((transcription, Some(timed)))
        } else {
            Ok((self.asr.transcribe(&audio, &cohere_opts)?, None))
        }
    }
}

impl Transcriber for Qwen3Transcriber {
    fn aligns(&self) -> bool {
        self.aligner.is_some()
    }

    fn transcribe(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        options: &TranscribeOptions,
        words: bool,
    ) -> pmetal_speech::Result<(Transcription, Option<Vec<WordTiming>>)> {
        let audio = pmetal_speech::stt::to_model_rate(audio, sample_rate)?;
        match (words, self.aligner.as_mut()) {
            (true, Some(aligner)) => {
                let (transcription, words) = self.asr.transcribe_timed(aligner, &audio, options)?;
                Ok((transcription, Some(words)))
            }
            (true, None) => Err(pmetal_speech::SpeechError::Request(
                "this server serves no forced aligner".into(),
            )),
            (false, _) => Ok((self.asr.transcribe(&audio, options)?, None)),
        }
    }
}

/// One transcription request, owned, for the model thread.
struct TranscriptionJob {
    audio: Vec<f32>,
    sample_rate: u32,
    options: TranscribeOptions,
    words: bool,
}

/// A transcript and, when asked for, its words timed.
struct TranscriptionResult {
    transcription: Transcription,
    words: Option<Vec<WordTiming>>,
}

/// A speech-to-text model on its own thread.
pub struct TranscriptionEngine {
    model_id: String,
    aligns: bool,
    created_at: i64,
    model: ModelThread<Box<dyn Transcriber>>,
}

impl TranscriptionEngine {
    /// Start a thread, build the model on it with `load`, and return once it
    /// is ready.
    pub fn spawn(
        model_id: impl Into<String>,
        load: impl FnOnce() -> anyhow::Result<Box<dyn Transcriber>> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-transcription", load).map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;
        let aligns = model
            .call(|m| m.aligns())
            .map_err(|_| anyhow::anyhow!("the speech-to-text model's thread exited"))?;
        Ok(Self {
            model_id: model_id.into(),
            aligns,
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load either a Qwen3-ASR or Cohere Transcribe 2.0 release from `path`
    /// (with an optional Qwen3-ForcedAligner from `aligner` for Qwen3-ASR) and
    /// warm it up.
    pub fn load_asr(
        model_id: impl Into<String>,
        path: PathBuf,
        aligner: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        match detect_asr_kind(&path)? {
            AsrModelKind::CohereAsrV2 => Self::spawn(model_id, move || {
                let mut transcriber = CohereTranscriber {
                    asr: CohereAsr::from_dir(&path)?,
                };
                let second = vec![0.0f32; 16_000];
                let options = TranscribeOptions {
                    language: Some("en".into()),
                    context: None,
                    ..TranscribeOptions::default()
                };
                let align = transcriber.aligns();
                transcriber.transcribe(&second, 16_000, &options, align)?;
                Ok(Box::new(transcriber) as Box<dyn Transcriber>)
            }),
            AsrModelKind::Qwen3Asr => Self::load_qwen3_asr(model_id, path, aligner),
            AsrModelKind::FishOmni => Self::spawn(model_id, move || {
                let mut transcriber = FishOmniTranscriber {
                    thinker: FishOmniThinker::from_dir(&path)?,
                };
                let second = vec![0.0f32; 16_000];
                let options = TranscribeOptions::default();
                transcriber.transcribe(&second, 16_000, &options, false)?;
                Ok(Box::new(transcriber) as Box<dyn Transcriber>)
            }),
            AsrModelKind::Whisper => Self::spawn(model_id, move || {
                let mut transcriber = WhisperTranscriber {
                    whisper: WhisperAsr::from_dir(&path)?,
                };
                let second = vec![0.0f32; 16_000];
                let options = TranscribeOptions::default();
                transcriber.transcribe(&second, 16_000, &options, false)?;
                Ok(Box::new(transcriber) as Box<dyn Transcriber>)
            }),
        }
    }

    /// Load a Qwen3-ASR release from `path`, and a Qwen3-ForcedAligner from
    /// `aligner` if given, and warm both up, so the first request is as quick
    /// as the rest.
    pub fn load_qwen3_asr(
        model_id: impl Into<String>,
        path: PathBuf,
        aligner: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        Self::spawn(model_id, move || {
            let mut transcriber = Qwen3Transcriber {
                asr: Qwen3Asr::from_dir(&path)?,
                aligner: aligner
                    .as_deref()
                    .map(Qwen3ForcedAligner::from_dir)
                    .transpose()?,
            };
            let second = vec![0.0f32; 16_000];
            let options = TranscribeOptions {
                language: Some("en".into()),
                context: None,
                ..TranscribeOptions::default()
            };
            transcriber.transcribe(&second, 16_000, &options, false)?;
            if let Some(aligner) = transcriber.aligner.as_mut() {
                aligner.align(&second, "ready", Some("English"))?;
            }
            Ok(Box::new(transcriber) as Box<dyn Transcriber>)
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

    /// Whether words can be timed.
    pub fn aligns(&self) -> bool {
        self.aligns
    }

    /// Transcribe raw 16 kHz mono PCM samples for the realtime voice orchestrator.
    pub(crate) async fn transcribe_pcm16k(
        &self,
        audio_16k: Vec<f32>,
        language: Option<String>,
    ) -> ServeResult<String> {
        let job = TranscriptionJob {
            audio: audio_16k,
            sample_rate: 16_000,
            options: TranscribeOptions {
                language,
                ..TranscribeOptions::default()
            },
            words: false,
        };
        Ok(self.run(job).await?.transcription.text)
    }

    /// Run `job` on the model thread.
    async fn run(&self, job: TranscriptionJob) -> ServeResult<TranscriptionResult> {
        let (tx, rx) = oneshot::channel();
        self.model
            .submit(move |model| {
                let result = model
                    .transcribe(&job.audio, job.sample_rate, &job.options, job.words)
                    .map(|(transcription, words)| TranscriptionResult {
                        transcription,
                        words,
                    });
                let _ = tx.send(result);
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        match rx.await {
            Ok(Ok(result)) => Ok(result),
            Ok(Err(pmetal_speech::SpeechError::Request(message))) => {
                Err(ServeError::BadRequest(message))
            }
            Ok(Err(e)) => Err(ServeError::Internal(e.to_string())),
            Err(_) => Err(ServeError::ModelNotLoaded),
        }
    }
}

/// The output encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    /// `{"text"}`.
    Json,
    /// The transcript as plain text.
    Text,
    /// The task, language, duration and transcript, and the words when asked.
    VerboseJson,
}

/// The form of `POST /v1/audio/transcriptions`, read.
#[derive(Default)]
struct Form {
    file: Option<Vec<u8>>,
    model: Option<String>,
    prompt: Option<String>,
    language: Option<String>,
    response_format: Option<String>,
    temperature: Option<String>,
    stream: Option<String>,
    granularities: Vec<String>,
}

async fn text(field: Field<'_>) -> ServeResult<String> {
    let name = field.name().unwrap_or_default().to_owned();
    field
        .text()
        .await
        .map_err(|e| ServeError::invalid(name, format!("unreadable field: {e}")))
}

async fn read_form(mut multipart: Multipart) -> ServeResult<Form> {
    let mut form = Form::default();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ServeError::BadRequest(format!("the form is unreadable: {}", e.body_text())))?
    {
        match field.name().unwrap_or_default() {
            "file" => {
                let bytes = field.bytes().await.map_err(|e| {
                    ServeError::invalid("file", format!("unreadable file: {}", e.body_text()))
                })?;
                if bytes.len() > MAX_FILE_BYTES {
                    return Err(ServeError::PayloadTooLarge);
                }
                form.file = Some(bytes.to_vec());
            }
            "model" => form.model = Some(text(field).await?),
            "prompt" => form.prompt = Some(text(field).await?),
            "language" => form.language = Some(text(field).await?),
            "response_format" => form.response_format = Some(text(field).await?),
            "temperature" => form.temperature = Some(text(field).await?),
            "stream" => form.stream = Some(text(field).await?),
            "timestamp_granularities[]" | "timestamp_granularities" => {
                form.granularities.push(text(field).await?);
            }
            "include[]" | "include" => {
                return Err(ServeError::unsupported(
                    "include",
                    "log probabilities are not returned",
                ));
            }
            _ => {}
        }
    }
    Ok(form)
}

/// The checked request metadata and raw audio bytes (decoding happens off the
/// async runtime thread).
struct ValidatedForm {
    format: Format,
    file: Vec<u8>,
    options: TranscribeOptions,
    words: bool,
}

/// The checked request: the format, raw audio bytes, and options.
fn validate(engine: &TranscriptionEngine, form: Form) -> ServeResult<ValidatedForm> {
    let format = match form.response_format.as_deref().unwrap_or("json") {
        "json" => Format::Json,
        "text" => Format::Text,
        "verbose_json" => Format::VerboseJson,
        other => {
            return Err(ServeError::invalid_with_code(
                "response_format",
                "unsupported_value",
                format!(
                    "`response_format` `{other}` is not supported; use `json`, `text` or `verbose_json`"
                ),
            ));
        }
    };
    if form
        .temperature
        .as_deref()
        .is_some_and(|t| t.trim().parse::<f64>() != Ok(0.0))
    {
        return Err(ServeError::unsupported(
            "temperature",
            "only 0; the transcript is decoded greedily",
        ));
    }
    if form
        .stream
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("true"))
    {
        return Err(ServeError::unsupported(
            "stream",
            "the transcript is sent whole",
        ));
    }
    let mut words = false;
    for granularity in &form.granularities {
        match granularity.as_str() {
            "word" => words = true,
            other => {
                return Err(ServeError::unsupported(
                    "timestamp_granularities",
                    format!("`{other}`; only `word` timestamps are given"),
                ));
            }
        }
    }
    if words && format != Format::VerboseJson {
        return Err(ServeError::invalid(
            "timestamp_granularities",
            "word timestamps need `response_format: verbose_json`",
        ));
    }
    if words && !engine.aligns() {
        return Err(ServeError::invalid(
            "timestamp_granularities",
            "word timestamps need a forced aligner; start the server with `--stt-aligner`",
        ));
    }
    let file = form
        .file
        .ok_or_else(|| ServeError::invalid("file", "the form has no `file`"))?;
    let nonempty = |s: Option<String>| s.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    Ok(ValidatedForm {
        format,
        file,
        options: TranscribeOptions {
            language: nonempty(form.language),
            context: nonempty(form.prompt),
            ..TranscribeOptions::default()
        },
        words,
    })
}

/// `POST /v1/audio/transcriptions`.
pub async fn transcriptions(
    State(state): State<Arc<AppState>>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, ServeError> {
    let multipart = multipart.map_err(|_| ServeError::UnsupportedMediaType)?;
    let mut form = read_form(multipart).await?;
    let model = form
        .model
        .take()
        .ok_or_else(|| ServeError::invalid("model", "the form has no `model`"))?;
    let engine = Arc::clone(state.transcription_model(&model)?);
    let validated = validate(&engine, form)?;
    let permit = state.try_acquire_request_permit()?;
    // Decode audio off Tokio worker threads so CPU-bound codec work cannot
    // stall HTTP I/O.
    let raw_file = validated.file;
    let (sample_rate, audio) = tokio::task::spawn_blocking(move || -> ServeResult<(u32, Vec<f32>)> {
        let wav = pmetal_vocoder::audio::read_audio(&raw_file, MAX_AUDIO_SECONDS).map_err(|e| {
            ServeError::invalid(
                "file",
                format!(
                    "`file` is not audio this server reads ({e}); send WAV, FLAC, MP3, M4A, Opus in Ogg, AIFF or CAF"
                ),
            )
        })?;
        if wav.frames() == 0 {
            return Err(ServeError::invalid("file", "`file` holds no audio"));
        }
        Ok((wav.sample_rate, wav.mono()))
    })
    .await
    .map_err(|e| ServeError::Internal(format!("audio decode task failed: {e}")))??;
    let seconds = audio.len() as f64 / f64::from(sample_rate);
    let format = validated.format;
    let job = TranscriptionJob {
        audio,
        sample_rate,
        options: validated.options,
        words: validated.words,
    };
    let result = if let Some(limit) = state.request_timeout {
        tokio::time::timeout(limit, engine.run(job))
            .await
            .map_err(|_| ServeError::Timeout(limit.as_secs()))??
    } else {
        engine.run(job).await?
    };
    drop(permit);
    let TranscriptionResult {
        transcription,
        words,
    } = result;
    tracing::info!(seconds, words = words.as_ref().map(Vec::len), "transcribed");
    Ok(match format {
        Format::Json => axum::Json(json!({ "text": transcription.text })).into_response(),
        Format::Text => (
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            )],
            transcription.text,
        )
            .into_response(),
        Format::VerboseJson => {
            let mut body = json!({
                "task": "transcribe",
                "language": transcription.language.map(|l| l.to_lowercase()),
                "duration": seconds,
                "text": transcription.text,
            });
            if let Some(words) = words {
                body["words"] = words
                    .iter()
                    .map(|w| json!({ "word": w.word, "start": w.start, "end": w.end }))
                    .collect();
            }
            axum::Json(body).into_response()
        }
    })
}
