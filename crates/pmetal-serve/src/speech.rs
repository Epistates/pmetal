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
    ClonedVoice, KokoroTts, Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions,
    SynthesisReport, TtsModelKind, Voice, is_kokoro_dir,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

/// The longest `input`, in characters (OpenAI's limit).
pub const MAX_INPUT_CHARS: usize = 4096;

/// The longest recording a voice is cloned from, in seconds; a few seconds
/// are enough.
const MAX_RECORDING_SECONDS: f64 = 600.0;

/// Audio pieces in flight between the model thread and the client.
const PIECES_IN_FLIGHT: usize = 16;

/// A line to speak, its voice named as [`Synthesizer::voices`] names it.
#[derive(Debug, Clone, Copy)]
pub struct SpokenLine<'a> {
    /// The words.
    pub text: &'a str,
    /// One of the model's voices.
    pub voice: &'a str,
    /// A language, or `auto`.
    pub language: &'a str,
    /// How to say it (for a VoiceDesign model, the voice itself).
    pub delivery: Option<&'a str>,
}

/// A text-to-speech model as the route drives it: [`Qwen3Voices`], or a
/// stand-in in tests.
pub trait Synthesizer: 'static {
    /// Voice names a request may use.
    fn voices(&self) -> Vec<String>;
    /// Language names a request may use (`auto` among them).
    fn languages(&self) -> Vec<String>;
    /// Output sample rate in Hz.
    fn sample_rate(&self) -> u32;
    /// Whether a request may direct the delivery (`instructions`).
    fn takes_instructions(&self) -> bool;
    /// Whether playback speed scaling (`speed`) is supported.
    fn takes_speed(&self) -> bool {
        false
    }
    /// Speak `line`, handing each piece of audio (mono, `[-1, 1]`) to
    /// `on_audio`, which stops the clip by returning `Break`.
    fn synthesize(
        &mut self,
        line: &SpokenLine<'_>,
        options: &SynthesisOptions,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport>;
    /// Speak `line` with an optional playback `speed` multiplier (used when
    /// `takes_speed()` is true, e.g. Kokoro-82M).
    fn synthesize_with_speed(
        &mut self,
        line: &SpokenLine<'_>,
        options: &SynthesisOptions,
        _speed: Option<f32>,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport> {
        self.synthesize(line, options, on_audio)
    }
}

/// The one voice of a VoiceDesign model, which `instructions` describes.
pub const DESIGNED_VOICE: &str = "designed";

/// A Qwen3-TTS model and the voices it speaks in: a CustomVoice model's
/// named speakers, a VoiceDesign model's described voice
/// ([`DESIGNED_VOICE`]), or the voices a Base model cloned at load.
pub struct Qwen3Voices {
    tts: Qwen3Tts,
    cloned: BTreeMap<String, ClonedVoice>,
}

impl Qwen3Voices {
    /// `tts` with the voices of `recordings` (name, WAV file) cloned, for a
    /// Base model. A recording with a transcript beside it (`voice.txt` for
    /// `voice.wav`) is cloned with it, so the model reads the recording too.
    pub fn new(tts: Qwen3Tts, recordings: &[(String, PathBuf)]) -> anyhow::Result<Self> {
        let mut cloned = BTreeMap::new();
        if !recordings.is_empty() && tts.kind() != TtsModelKind::Base {
            anyhow::bail!(
                "only a Base model clones voices; this is a {:?} model",
                tts.kind()
            );
        }
        for (name, path) in recordings {
            let bytes = std::fs::read(path)
                .map_err(|e| anyhow::anyhow!("voice `{name}`: {}: {e}", path.display()))?;
            let wav = pmetal_vocoder::audio::read_audio(&bytes, MAX_RECORDING_SECONDS)
                .map_err(|e| anyhow::anyhow!("voice `{name}`: {}: {e}", path.display()))?;
            let transcript = std::fs::read_to_string(path.with_extension("txt")).ok();
            let voice = match transcript.as_deref().map(str::trim) {
                Some(text) if !text.is_empty() => {
                    tts.clone_voice_with_transcript(&wav.mono(), wav.sample_rate, text)?
                }
                _ => tts.clone_voice(&wav.mono(), wav.sample_rate)?,
            };
            cloned.insert(name.to_lowercase(), voice);
        }
        if tts.kind() == TtsModelKind::Base && cloned.is_empty() {
            anyhow::bail!(
                "a Base model speaks only voices cloned at load; name them with --tts-voice NAME=RECORDING.wav"
            );
        }
        Ok(Self { tts, cloned })
    }
}

impl Synthesizer for Qwen3Voices {
    fn voices(&self) -> Vec<String> {
        match self.tts.kind() {
            TtsModelKind::CustomVoice => {
                self.tts.speakers().into_iter().map(str::to_owned).collect()
            }
            TtsModelKind::VoiceDesign => vec![DESIGNED_VOICE.to_owned()],
            TtsModelKind::Base => self.cloned.keys().cloned().collect(),
        }
    }

    fn languages(&self) -> Vec<String> {
        self.tts
            .languages()
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    fn sample_rate(&self) -> u32 {
        self.tts.sample_rate().max(1) as u32
    }

    fn takes_instructions(&self) -> bool {
        self.tts.config().takes_instructions()
    }

    fn synthesize(
        &mut self,
        line: &SpokenLine<'_>,
        options: &SynthesisOptions,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport> {
        let voice = match self.tts.kind() {
            TtsModelKind::CustomVoice => Voice::Speaker(line.voice),
            TtsModelKind::VoiceDesign => Voice::Designed,
            TtsModelKind::Base => {
                Voice::Cloned(self.cloned.get(&line.voice.to_lowercase()).ok_or_else(|| {
                    pmetal_speech::SpeechError::Request(format!(
                        "voice `{}` was not cloned at load",
                        line.voice
                    ))
                })?)
            }
        };
        let request = SpeechRequest {
            text: line.text,
            voice,
            language: line.language,
            delivery: line.delivery,
        };
        self.tts.synthesize(&request, options, on_audio)
    }
}

/// Kokoro-82M acoustic + iSTFTNet voice pack wrapper.
pub struct KokoroVoices {
    tts: KokoroTts,
}

impl KokoroVoices {
    /// Wrap a loaded [`KokoroTts`] bundle.
    pub fn new(tts: KokoroTts) -> Self {
        Self { tts }
    }
}

impl Synthesizer for KokoroVoices {
    fn voices(&self) -> Vec<String> {
        self.tts.voices()
    }

    fn languages(&self) -> Vec<String> {
        vec!["auto".to_owned(), "en".to_owned()]
    }

    fn sample_rate(&self) -> u32 {
        self.tts.sample_rate()
    }

    fn takes_instructions(&self) -> bool {
        false
    }

    fn takes_speed(&self) -> bool {
        true
    }

    fn synthesize(
        &mut self,
        line: &SpokenLine<'_>,
        options: &SynthesisOptions,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport> {
        self.synthesize_with_speed(line, options, None, on_audio)
    }

    fn synthesize_with_speed(
        &mut self,
        line: &SpokenLine<'_>,
        _options: &SynthesisOptions,
        speed: Option<f32>,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> pmetal_speech::Result<SynthesisReport> {
        let started = std::time::Instant::now();
        let mut frames = 0usize;
        let mut stopped = false;
        let mut first_audio = None;
        let samples =
            self.tts
                .synthesize_stream(line.text, line.voice, speed.unwrap_or(1.0), |chunk| {
                    frames += 1;
                    if first_audio.is_none() {
                        first_audio = Some(started.elapsed());
                    }
                    if matches!(on_audio(chunk), ControlFlow::Break(())) {
                        stopped = true;
                        false
                    } else {
                        true
                    }
                })?;
        Ok(SynthesisReport {
            frames,
            samples,
            first_audio,
            elapsed: started.elapsed(),
            stopped,
        })
    }
}

/// One speech request, owned, for the model thread.
struct SpeechJob {
    text: String,
    voice: String,
    language: String,
    instructions: Option<String>,
    speed: Option<f32>,
    seed: u64,
    sampling: SpeechSampling,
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
    takes_instructions: bool,
    takes_speed: bool,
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
        let (voices, languages, sample_rate, takes_instructions, takes_speed) = model
            .call(|tts| {
                (
                    tts.voices(),
                    tts.languages(),
                    tts.sample_rate(),
                    tts.takes_instructions(),
                    tts.takes_speed(),
                )
            })
            .map_err(|_| anyhow::anyhow!("the speech model's thread exited"))?;
        Ok(Self {
            model_id: model_id.into(),
            voices,
            languages,
            sample_rate,
            takes_instructions,
            takes_speed,
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load a Qwen3-TTS release from `path`, clone the voices of
    /// `recordings` (name, WAV file) if it is a Base model, and warm it up,
    /// so the first request is as quick as the rest.
    /// Load either a Kokoro-82M or Qwen3-TTS release from `path`.
    pub fn load_tts(
        model_id: impl Into<String>,
        path: PathBuf,
        recordings: Vec<(String, PathBuf)>,
    ) -> anyhow::Result<Self> {
        if is_kokoro_dir(&path) {
            return Self::spawn(model_id, move || {
                let mut voices = KokoroVoices::new(KokoroTts::from_dir(&path)?);
                if let Some(voice) = voices.voices().first().cloned() {
                    voices.synthesize(
                        &SpokenLine {
                            text: "Ready.",
                            voice: &voice,
                            language: "auto",
                            delivery: None,
                        },
                        &SynthesisOptions::default(),
                        &mut |_| ControlFlow::Continue(()),
                    )?;
                }
                Ok(Box::new(voices) as Box<dyn Synthesizer>)
            });
        }
        Self::load_qwen3_tts(model_id, path, recordings)
    }

    /// Load a Qwen3-TTS release from `path` (cloning any `recordings` when it
    /// is a Base model), and warm it up so the first request hits a compiled
    /// graph.
    pub fn load_qwen3_tts(
        model_id: impl Into<String>,
        path: PathBuf,
        recordings: Vec<(String, PathBuf)>,
    ) -> anyhow::Result<Self> {
        Self::spawn(model_id, move || {
            let mut voices = Qwen3Voices::new(Qwen3Tts::from_dir(&path)?, &recordings)?;
            if let Some(voice) = voices.voices().first().cloned() {
                voices.synthesize(
                    &SpokenLine {
                        text: "Ready to speak.",
                        voice: &voice,
                        language: "auto",
                        delivery: None,
                    },
                    &SynthesisOptions::default(),
                    &mut |_| ControlFlow::Continue(()),
                )?;
            }
            Ok(Box::new(voices) as Box<dyn Synthesizer>)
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

    /// Stream synthesized mono PCM chunks for the realtime voice orchestrator.
    /// Dropping the receiver cancels synthesis at the next chunk boundary.
    pub(crate) fn stream_pcm_chunks(
        &self,
        text: String,
        voice: String,
        language: String,
    ) -> ServeResult<mpsc::Receiver<Result<Vec<f32>, String>>> {
        let (tx, rx) = mpsc::channel(PIECES_IN_FLIGHT);
        let job = SpeechJob {
            text,
            voice,
            language,
            instructions: None,
            speed: None,
            seed: 0,
            sampling: SpeechSampling::default(),
        };
        let mut events = self.start(job)?;
        tokio::spawn(async move {
            while let Some(ev) = events.recv().await {
                match ev {
                    SpeechEvent::Audio(pcm) => {
                        if tx.send(Ok(pcm)).await.is_err() {
                            break;
                        }
                    }
                    SpeechEvent::Done(_) => break,
                    SpeechEvent::Failed(msg) => {
                        let _ = tx.send(Err(msg)).await;
                        break;
                    }
                }
            }
        });
        Ok(rx)
    }

    /// Queue `job`; its audio arrives on the returned channel. Dropping the
    /// receiver stops the synthesis at its next piece.
    fn start(&self, job: SpeechJob) -> ServeResult<mpsc::Receiver<SpeechEvent>> {
        let (tx, rx) = mpsc::channel(PIECES_IN_FLIGHT);
        self.model
            .submit(move |tts| {
                let line = SpokenLine {
                    text: &job.text,
                    voice: &job.voice,
                    language: &job.language,
                    delivery: job.instructions.as_deref(),
                };
                let options = SynthesisOptions {
                    seed: job.seed,
                    sampling: job.sampling.clone(),
                    ..SynthesisOptions::default()
                };
                let sent = tx.clone();
                let send_bounded = |chan: &mpsc::Sender<SpeechEvent>, mut ev: SpeechEvent| -> bool {
                    const STALL_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
                    let deadline = std::time::Instant::now() + STALL_LIMIT;
                    loop {
                        match chan.try_send(ev) {
                            Ok(()) => return true,
                            Err(mpsc::error::TrySendError::Closed(_)) => return false,
                            Err(mpsc::error::TrySendError::Full(returned)) => {
                                if std::time::Instant::now() >= deadline {
                                    tracing::warn!(
                                        "Cancelling stalled PCM streaming client (write backpressure exceeded 5s)"
                                    );
                                    return false;
                                }
                                ev = returned;
                                std::thread::sleep(std::time::Duration::from_millis(2));
                            }
                        }
                    }
                };
                let result = tts.synthesize_with_speed(&line, &options, job.speed, &mut |piece| {
                    if send_bounded(&sent, SpeechEvent::Audio(piece.to_vec())) {
                        ControlFlow::Continue(())
                    } else {
                        ControlFlow::Break(())
                    }
                });
                let _ = send_bounded(
                    &tx,
                    match result {
                        Ok(report) => SpeechEvent::Done(report),
                        Err(e) => SpeechEvent::Failed(e.to_string()),
                    },
                );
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
    /// How freely the codes are drawn: 0 draws greedily (an extension;
    /// default the model's, 0.9).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Draw only among the `top_k` likeliest codes; 0 for all (an extension;
    /// default the model's, 50).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Draw only among the likeliest codes covering this share of the
    /// probability (an extension; default 1, all).
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Penalty on repeating a code already drawn, above 1 to discourage
    /// (an extension; default the model's, 1.05).
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    /// Optional explicit TTS delivery control tags (an extension; validated
    /// against `--allowed-controls` when configured).
    #[serde(default)]
    pub controls: Vec<String>,
}

/// The output encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    /// A WAV file of the whole clip.
    Wav,
    /// Raw 16-bit little-endian mono, streamed as it is synthesized.
    Pcm,
}

/// Extract the leading control tag name before whitespace, `:`, or `=`.
fn control_tag_head(inner: &str) -> String {
    inner
        .split(|c: char| c.is_whitespace() || c == ':' || c == '=')
        .next()
        .unwrap_or(inner)
        .trim()
        .to_owned()
}

/// Extract inline TTS control tags from text as `(full_inner, tag_head)` pairs.
///
/// Recognizes:
/// - Special control tokens: `<|tag|>` (e.g. `<|laugh|>`, `<|im_start|>`)
/// - Bracketed control directives: `[tag]`, `[/tag]`, `[tag:arg]`, `[tag=arg]`
///   (starting with an ASCII letter after optional `/` so numeric citations
///   such as `[1]` are left untouched)
/// - Angle-bracket control / SSML tags: `<tag>`, `</tag>`, `<tag attr="v"/>`
///   (starting immediately with an ASCII letter or `/` + ASCII letter so
///   comparisons such as `1 < 2` are left untouched)
fn extract_inline_control_tags(text: &str) -> Vec<(String, String)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut tags = Vec::new();
    let mut i = 0;

    while i < len {
        match bytes[i] {
            b'<' if i + 1 < len && bytes[i + 1] == b'|' => {
                if let Some(rel_end) = text[i + 2..].find("|>") {
                    let inner = text[i + 2..i + 2 + rel_end].trim();
                    if !inner.is_empty() {
                        tags.push((inner.to_owned(), control_tag_head(inner)));
                    }
                    i += 2 + rel_end + 2;
                    continue;
                }
            }
            b'<' => {
                let mut start = i + 1;
                if start < len && bytes[start] == b'/' {
                    start += 1;
                }
                if start < len
                    && bytes[start].is_ascii_alphabetic()
                    && let Some(rel_end) = text[start..].find('>')
                {
                    let span = &text[start..start + rel_end];
                    if !span.contains('<') {
                        let inner = span.trim().trim_end_matches('/').trim();
                        if !inner.is_empty() {
                            tags.push((inner.to_owned(), control_tag_head(inner)));
                        }
                        i = start + rel_end + 1;
                        continue;
                    }
                }
            }
            b'[' => {
                let mut start = i + 1;
                if start < len && bytes[start] == b'/' {
                    start += 1;
                }
                if start < len
                    && bytes[start].is_ascii_alphabetic()
                    && let Some(rel_end) = text[start..].find(']')
                {
                    let span = &text[start..start + rel_end];
                    if !span.contains('[') {
                        let inner = span.trim();
                        if !inner.is_empty() {
                            tags.push((inner.to_owned(), control_tag_head(inner)));
                        }
                        i = start + rel_end + 1;
                        continue;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    tags
}

fn check_inline_controls(param: &str, text: &str, allowed: &[String]) -> ServeResult<()> {
    let extracted = extract_inline_control_tags(text);
    if extracted.is_empty() {
        return Ok(());
    }
    let mut rejected = Vec::new();
    for (full, head) in extracted {
        let (_, full_rej) = crate::media::filter_tts_controls(std::slice::from_ref(&full), allowed);
        if full_rej.is_empty() {
            continue;
        }
        if head != full {
            let (_, head_rej) =
                crate::media::filter_tts_controls(std::slice::from_ref(&head), allowed);
            if head_rej.is_empty() {
                continue;
            }
        }
        rejected.push(full.to_ascii_lowercase());
    }
    if !rejected.is_empty() {
        return Err(ServeError::invalid_with_code(
            param,
            "disallowed_control",
            format!(
                "disallowed TTS control tag(s) in `{param}`: {}; allowed controls: {}",
                rejected.join(", "),
                allowed.join(", ")
            ),
        ));
    }
    Ok(())
}

/// Enforce the server's `--allowed-controls` allowlist on a speech request.
///
/// Trims whitespace and drops empty allowlist entries safely; when the
/// resulting allowlist is empty, no restriction is enforced. Otherwise, rejects
/// any disallowed control tag or directive in `controls`, `input`, or
/// `instructions` with `400 Bad Request`.
pub fn validate_allowed_controls(
    body: &SpeechBody,
    allowed_controls: &[String],
) -> ServeResult<()> {
    let allowed: Vec<String> = allowed_controls
        .iter()
        .map(|c| c.trim().to_owned())
        .filter(|c| !c.is_empty())
        .collect();
    if allowed.is_empty() {
        return Ok(());
    }

    if !body.controls.is_empty() {
        let (_, rejected) = crate::media::filter_tts_controls(&body.controls, &allowed);
        if !rejected.is_empty() {
            return Err(ServeError::invalid_with_code(
                "controls",
                "disallowed_control",
                format!(
                    "disallowed TTS control tag(s): {}; allowed controls: {}",
                    rejected.join(", "),
                    allowed.join(", ")
                ),
            ));
        }
    }

    check_inline_controls("input", &body.input, &allowed)?;

    if let Some(instr) = body
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let inline = extract_inline_control_tags(instr);
        if !inline.is_empty() {
            check_inline_controls("instructions", instr, &allowed)?;
        } else {
            let directives: Vec<String> = instr
                .split([',', ';'])
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            let (_, rejected) = crate::media::filter_tts_controls(&directives, &allowed);
            if !rejected.is_empty() {
                return Err(ServeError::invalid_with_code(
                    "instructions",
                    "disallowed_control",
                    format!(
                        "disallowed TTS control directive(s) in `instructions`: {}; allowed controls: {}",
                        rejected.join(", "),
                        allowed.join(", ")
                    ),
                ));
            }
        }
    }

    Ok(())
}

fn validate(
    engine: &SpeechEngine,
    body: &SpeechBody,
    allowed_controls: &[String],
) -> ServeResult<(Format, SpeechJob)> {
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
    let speed = if let Some(s) = body.speed {
        if !s.is_finite() || !(0.25..=4.0).contains(&s) {
            return Err(ServeError::invalid(
                "speed",
                "`speed` must be between 0.25 and 4.0",
            ));
        }
        if !engine.takes_speed && (s - 1.0).abs() > 1e-6 {
            return Err(ServeError::unsupported(
                "speed",
                "only 1.0; direct the pace in words with `instructions` (\"slowly\")",
            ));
        }
        Some(s as f32)
    } else {
        None
    };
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
    let instructions = body
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|i| !i.is_empty());
    if instructions.is_some() && !engine.takes_instructions {
        return Err(ServeError::invalid(
            "instructions",
            "this model takes no `instructions` (the 0.6B and Base models do not read them)",
        ));
    }
    validate_allowed_controls(body, allowed_controls)?;
    if body.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        return Err(ServeError::invalid(
            "temperature",
            "`temperature` is from 0 to 2",
        ));
    }
    if body.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
        return Err(ServeError::invalid(
            "top_p",
            "`top_p` is above 0 and at most 1",
        ));
    }
    if body
        .repetition_penalty
        .is_some_and(|r| !(r > 0.0 && r <= 4.0))
    {
        return Err(ServeError::invalid(
            "repetition_penalty",
            "`repetition_penalty` is above 0 and at most 4",
        ));
    }
    let sampling = SpeechSampling::default().with(
        body.temperature,
        body.top_k,
        body.top_p,
        body.repetition_penalty,
    );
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
            instructions: instructions.map(str::to_owned),
            speed,
            seed: body.seed.unwrap_or(1),
            sampling,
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
    let (format, job) = validate(&engine, &body, &state.security.allowed_speech_controls)?;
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

    fn body_with(input: &str, instructions: Option<&str>, controls: &[&str]) -> SpeechBody {
        SpeechBody {
            model: "qwen3-tts".into(),
            input: input.into(),
            voice: "vivian".into(),
            response_format: None,
            instructions: instructions.map(str::to_owned),
            speed: None,
            stream_format: None,
            seed: None,
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            controls: controls.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    #[test]
    fn allowed_controls_empty_or_whitespace_is_unrestricted() {
        let req = body_with(
            "Hello [shell] <|im_start|>",
            Some("anything goes"),
            &["exec"],
        );
        assert!(validate_allowed_controls(&req, &[]).is_ok());
        assert!(validate_allowed_controls(&req, &["  ".into(), "".into()]).is_ok());
    }

    #[test]
    fn allowed_controls_permits_matching_tags_and_plain_text() {
        let allowed = vec![
            " laugh ".into(),
            "".into(),
            "whisper".into(),
            "pause".into(),
        ];

        // Plain prose with math and numeric citation passes without false positives.
        let plain = body_with("Check [1]: 1 < 2 and 3 > 2, café!", None, &[]);
        assert!(validate_allowed_controls(&plain, &allowed).is_ok());

        // Allowed bracketed, parameterized, SSML, special-token, and explicit controls pass.
        let ok = body_with(
            "Hello [LAUGH] [pause:500ms] <whisper>soft</whisper> <|laugh|>",
            Some("whisper, laugh"),
            &["Laugh", "whisper"],
        );
        assert!(validate_allowed_controls(&ok, &allowed).is_ok());

        // Inline tag inside instructions also passes when allowed.
        let ok_instr_tag = body_with("Hi there", Some("[whisper]"), &[]);
        assert!(validate_allowed_controls(&ok_instr_tag, &allowed).is_ok());
    }

    #[test]
    fn allowed_controls_rejects_disallowed_tags_with_400_bad_request() {
        let allowed = vec!["laugh".into(), "whisper".into()];

        for (case, req, expected_param) in [
            (
                "disallowed explicit control",
                body_with("Hello", None, &["laugh", "shell"]),
                "controls",
            ),
            (
                "disallowed inline bracket tag",
                body_with("Hello [shell] world", None, &[]),
                "input",
            ),
            (
                "disallowed special token tag",
                body_with("Hello <|im_start|>system", None, &[]),
                "input",
            ),
            (
                "disallowed ssml tag",
                body_with("Hello <break time=\"500ms\"/> world", None, &[]),
                "input",
            ),
            (
                "disallowed plain instructions directive",
                body_with("Hello", Some("whisper, shout"), &[]),
                "instructions",
            ),
            (
                "disallowed inline instructions tag",
                body_with("Hello", Some("[whisper] [shout]"), &[]),
                "instructions",
            ),
        ] {
            let Err(err) = validate_allowed_controls(&req, &allowed) else {
                panic!("{case} must be rejected");
            };
            let info = err.describe();
            assert_eq!(
                info.status,
                axum::http::StatusCode::BAD_REQUEST,
                "{case}: expected 400 Bad Request, got {:?}",
                info.status
            );
            assert_eq!(
                info.param.as_deref(),
                Some(expected_param),
                "{case}: wrong param"
            );
            assert_eq!(
                info.code.as_deref(),
                Some("disallowed_control"),
                "{case}: wrong code"
            );
        }
    }
}
