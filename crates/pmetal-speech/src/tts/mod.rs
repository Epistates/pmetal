//! Text to speech with Qwen3-TTS.
//!
//! A Qwen3-TTS model is three networks: the talker (a Qwen3 decoder that
//! reads the text and draws each 80 ms frame's first codebook), the code
//! predictor (a small Qwen3 decoder that draws the frame's other codebooks)
//! and the 12 Hz codec decoder ([`pmetal_vocoder::codec::Qwen3TtsCodec`]) that
//! turns the codes into 24 kHz audio.
//!
//! Three kinds of release share them ([`TtsModelKind`]): CustomVoice models
//! speak with named speakers, VoiceDesign models with a voice described in
//! plain words, and Base models with a voice cloned from a recording of it
//! (a Base model's speaker encoder turns the recording into a speaker
//! vector).

mod config;
mod finetune;
mod generate;
pub mod kokoro;
mod model;
mod prompt;
mod speaker;

pub use crate::finetune::{FinetuneOptions, FinetuneReport};
pub use config::{CodePredictorConfig, Dialect, Qwen3TtsConfig, TalkerConfig, TtsModelKind};
pub use finetune::{SPEAKER_CODEC_ID, SpeakerData, SpeakerSample};
pub use generate::SpeechSampling;
pub use kokoro::{KokoroConfig, KokoroTts, english_to_ipa, is_kokoro_dir, split_speech_chunks};
pub(crate) use model::{CodePredictor, TextProjection};
pub use prompt::TextInput;
pub use speaker::{SPEAKER_SAMPLE_RATE, SpeakerEncoderConfig};

use crate::error::{Result, SpeechError};
use model::Qwen3TtsWeights;
use pmetal_data::Tokenizer;
use pmetal_models::loader::{LoadPolicy, assign_weights, load_weights};
use pmetal_runtime::compat::{Array, Dtype};
use pmetal_vocoder::codec::{Qwen3TtsCodec, Qwen3TtsCodecEncoder, Qwen3TtsCodecStream};
use prompt::{PromptParts, Reference, SpeakerSlot};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;
use std::time::{Duration, Instant};

/// What to say, by whom, and how.
#[derive(Debug, Clone, Copy)]
pub struct SpeechRequest<'a> {
    /// The words to speak.
    pub text: &'a str,
    /// Who speaks: the model's kind decides which voices it takes.
    pub voice: Voice<'a>,
    /// A language ([`Qwen3Tts::languages`]), or `auto` to let the model tell.
    pub language: &'a str,
    /// How to say it, in plain words ("quietly, almost a whisper"); for a
    /// VoiceDesign model, the voice itself ("a warm, low voice, unhurried").
    pub delivery: Option<&'a str>,
}

/// Who speaks.
#[derive(Debug, Clone, Copy)]
pub enum Voice<'a> {
    /// A CustomVoice model's named speaker ([`Qwen3Tts::speakers`]).
    Speaker(&'a str),
    /// A VoiceDesign model's voice, as the request's `delivery` describes it.
    Designed,
    /// A Base model's copy of a voice ([`Qwen3Tts::clone_voice`]).
    Cloned(&'a ClonedVoice),
}

/// A voice cloned from a recording of it, for [`Voice::Cloned`].
#[derive(Debug, Clone)]
pub struct ClonedVoice {
    /// The speaker vector `[hidden]` the talker reads.
    embedding: Array,
    /// The recording and its transcript, when the voice was cloned with one
    /// ([`Qwen3Tts::clone_voice_with_transcript`]).
    reference: Option<ClonedReference>,
}

/// A cloned voice's recording, as the talker reads it.
#[derive(Debug, Clone)]
struct ClonedReference {
    /// The recording's codes, `[frames][groups]`.
    codes: Vec<Vec<u32>>,
    /// The transcript's tokens.
    text_ids: Vec<u32>,
}

/// The recording a request's cloned voice reads, if any.
fn reference_of<'a>(request: &SpeechRequest<'a>) -> Option<&'a ClonedReference> {
    match request.voice {
        Voice::Cloned(voice) => voice.reference.as_ref(),
        _ => None,
    }
}

impl ClonedVoice {
    /// The speaker vector, `[hidden]`.
    pub fn embedding(&self) -> &Array {
        &self.embedding
    }

    /// Whether the voice was cloned with its recording's transcript, so the
    /// talker reads the recording too.
    pub fn has_transcript(&self) -> bool {
        self.reference.is_some()
    }
}

/// A checkpoint's speaker-encoder convolutions in MLX's `[out, kernel, in]`:
/// the official release stores PyTorch's `[out, in, kernel]`, an MLX
/// conversion MLX's own; each is taken as the parameter it fills is shaped.
fn speaker_encoder_layout(
    weights: &Qwen3TtsWeights,
    mut tensors: HashMap<String, Array>,
) -> HashMap<String, Array> {
    use pmetal_runtime::compat::ModuleParametersExt;
    if weights.speaker_encoder.is_none() {
        return tensors;
    }
    for (name, param) in weights.flatten_params() {
        let Some(tensor) = tensors.get_mut(&*name) else {
            continue;
        };
        if tensor.ndim() == 3 && tensor.shape() != param.shape() {
            let moved = tensor.transpose_axes(&[0, 2, 1]);
            if moved.shape() == param.shape() {
                *tensor = moved;
            }
        }
    }
    tensors
}

/// The talker and code predictor with their weights: codes from token ids.
pub(crate) struct TtsModel {
    pub(crate) config: Qwen3TtsConfig,
    weights: Qwen3TtsWeights,
    dtype: Dtype,
}

impl TtsModel {
    /// Build the model from `config` and a checkpoint's tensors, strictly:
    /// every tensor must be used and every parameter filled.
    pub(crate) fn from_tensors(
        config: Qwen3TtsConfig,
        tensors: HashMap<String, Array>,
    ) -> Result<Self> {
        let mut weights = Qwen3TtsWeights::new(&config)?;
        let tensors = speaker_encoder_layout(&weights, speaker::SpeakerEncoder::rename(tensors));
        assign_weights(&mut weights, tensors, &LoadPolicy::strict())?;
        let dtype = weights.talker.codec_head.weight.value.dtype();
        Ok(Self {
            config,
            weights,
            dtype,
        })
    }

    /// The prompt's embeddings, for the parity checks.
    #[cfg(test)]
    pub(crate) fn prompt_embeds(&self, parts: &PromptParts<'_>) -> Result<Array> {
        Ok(prompt::build(&self.weights.talker, &self.config, parts)?.embeds)
    }

    /// The talker's logits at every prompt position, for the parity checks.
    #[cfg(test)]
    pub(crate) fn prompt_logits(&mut self, parts: &PromptParts<'_>) -> Result<Array> {
        let prompt = prompt::build(&self.weights.talker, &self.config, parts)?;
        let talker = &mut self.weights.talker;
        let mut cache = talker.new_cache(&self.config, prompt.embeds.dim(1) as usize, self.dtype);
        talker.prefill_logits(&prompt.embeds.as_dtype(self.dtype), &mut cache)
    }

    pub(crate) fn generate(
        &mut self,
        parts: &PromptParts<'_>,
        sampling: &SpeechSampling,
        seed: u64,
        on_frame: impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> Result<Vec<Vec<u32>>> {
        let prompt = prompt::build(&self.weights.talker, &self.config, parts)?;
        generate::generate(
            &mut self.weights.talker,
            &self.config,
            &prompt,
            sampling,
            seed,
            self.dtype,
            on_frame,
        )
    }

    /// Several clips' codes at once: each line's prompt parts, sampling and
    /// seed.
    pub(crate) fn generate_batch(
        &mut self,
        lines: &[(PromptParts<'_>, &SpeechSampling, u64)],
        on_frame: impl FnMut(usize, &[u32]) -> ControlFlow<()>,
    ) -> Result<Vec<Vec<Vec<u32>>>> {
        let prompts = lines
            .iter()
            .map(|(parts, _, _)| prompt::build(&self.weights.talker, &self.config, parts))
            .collect::<Result<Vec<_>>>()?;
        let clips: Vec<_> = prompts
            .iter()
            .zip(lines)
            .map(|(prompt, (_, sampling, seed))| generate::BatchClip {
                prompt,
                sampling,
                seed: *seed,
            })
            .collect();
        generate::generate_batch(
            &mut self.weights.talker,
            &self.config,
            &clips,
            self.dtype,
            on_frame,
        )
    }
}

/// A Qwen3-TTS CustomVoice model: named speakers, directed in plain words.
pub struct Qwen3Tts {
    model: TtsModel,
    tokenizer: Tokenizer,
    codec: Qwen3TtsCodec,
    /// A Base model's codec encoder, for cloning with a transcript.
    codec_encoder: Option<Qwen3TtsCodecEncoder>,
    kind: TtsModelKind,
}

impl Qwen3Tts {
    /// Load a model from its directory: `config.json`, the weights, the
    /// tokenizer and `speech_tokenizer/` (the codec). The talker runs in the
    /// dtype its weights are stored in.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::load(dir, None)
    }

    /// [`from_dir`](Self::from_dir) with the talker's weights cast to `dtype`
    /// (float32 to reproduce the reference implementation's codes exactly).
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        Self::load(dir, Some(dtype))
    }

    fn load(dir: &Path, dtype: Option<Dtype>) -> Result<Self> {
        let config_path = dir.join("config.json");
        let json = std::fs::read_to_string(&config_path)
            .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
        let config = Qwen3TtsConfig::from_json(&json)?;
        let mut tensors = load_weights(dir)?;
        if let Some(dtype) = dtype {
            for tensor in tensors.values_mut() {
                *tensor = tensor.as_dtype(dtype);
            }
        }
        let kind = config.kind()?;
        let model = TtsModel::from_tensors(config, tensors)?;
        let tokenizer = Tokenizer::from_model_dir(dir)?;
        let codec = Qwen3TtsCodec::from_dir(&dir.join("speech_tokenizer"))?;
        let codec_encoder = match kind {
            TtsModelKind::Base => Qwen3TtsCodecEncoder::from_dir(&dir.join("speech_tokenizer"))?,
            _ => None,
        };
        Ok(Self {
            model,
            tokenizer,
            codec,
            codec_encoder,
            kind,
        })
    }

    /// The model's settings.
    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.model.config
    }

    /// What the model is for, and so which [`Voice`] it takes.
    pub fn kind(&self) -> TtsModelKind {
        self.kind
    }

    /// Clone the voice of a recording for [`Voice::Cloned`]: mono `audio` in
    /// `[-1, 1]` at `sample_rate` Hz, a few seconds of one speaker, clean.
    /// Base models only.
    pub fn clone_voice(&self, audio: &[f32], sample_rate: u32) -> Result<ClonedVoice> {
        let Some(encoder) = self.model.weights.speaker_encoder.as_ref() else {
            return Err(SpeechError::Request(format!(
                "only a Base model clones voices; this is a {:?} model",
                self.kind
            )));
        };
        let audio = to_speaker_rate(audio, sample_rate)?;
        if audio.len() < SPEAKER_SAMPLE_RATE as usize / 2 {
            return Err(SpeechError::Request(
                "a voice is cloned from at least half a second of it".into(),
            ));
        }
        Ok(ClonedVoice {
            embedding: encoder.embed(&audio, self.model.dtype)?,
            reference: None,
        })
    }

    /// [`clone_voice`](Self::clone_voice) with the recording's `transcript`:
    /// the talker reads the recording itself too, its codes and its words,
    /// and continues the voice from it (the reference's in-context mode).
    /// Base models only.
    pub fn clone_voice_with_transcript(
        &self,
        audio: &[f32],
        sample_rate: u32,
        transcript: &str,
    ) -> Result<ClonedVoice> {
        let Some(encoder) = self.codec_encoder.as_ref() else {
            return Err(SpeechError::Request(format!(
                "cloning with a transcript needs a Base model's codec encoder; this is a {:?} model",
                self.kind
            )));
        };
        if transcript.trim().is_empty() {
            return Err(SpeechError::Request("the transcript is empty".into()));
        }
        let mut voice = self.clone_voice(audio, sample_rate)?;
        let audio = to_speaker_rate(audio, sample_rate)?;
        let groups = self.model.config.talker_config.num_code_groups as usize;
        let codes = encoder.encode(&audio, groups)?;
        // `<|im_start|>assistant\n{transcript}<|im_end|>\n`, its role and end left out.
        let ids = self.tokenize(&format!("<|im_start|>assistant\n{transcript}<|im_end|>\n"))?;
        let text_ids = ids
            .get(3..ids.len().saturating_sub(2))
            .unwrap_or_default()
            .to_vec();
        voice.reference = Some(ClonedReference { codes, text_ids });
        Ok(voice)
    }

    /// Check `request` against what the model takes: its kind of voice, and
    /// a delivery only where the model reads one.
    fn check(&self, request: &SpeechRequest<'_>) -> Result<()> {
        let refused = match (self.kind, request.voice) {
            (TtsModelKind::CustomVoice, Voice::Speaker(_))
            | (TtsModelKind::VoiceDesign, Voice::Designed)
            | (TtsModelKind::Base, Voice::Cloned(_)) => None,
            (TtsModelKind::CustomVoice, _) => {
                Some("a CustomVoice model speaks with its named speakers (Voice::Speaker)")
            }
            (TtsModelKind::VoiceDesign, _) => Some(
                "a VoiceDesign model speaks with the voice its delivery describes (Voice::Designed)",
            ),
            (TtsModelKind::Base, _) => {
                Some("a Base model speaks with a cloned voice (Voice::Cloned, from clone_voice)")
            }
        };
        if let Some(refused) = refused {
            return Err(SpeechError::Request(refused.into()));
        }
        if request.delivery.is_some_and(|d| !d.trim().is_empty())
            && !self.model.config.takes_instructions()
        {
            return Err(SpeechError::Request(
                "this model takes no delivery instructions (the 0.6B and Base models do not read them)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// How the text reaches the talker unless a request says: a Base model's
    /// text a token a frame, the others' whole in the prompt, as the
    /// reference's defaults.
    pub fn default_text_input(&self) -> TextInput {
        match self.kind {
            TtsModelKind::Base => TextInput::Interleaved,
            _ => TextInput::Prompt,
        }
    }

    /// The named speakers, sorted.
    pub fn speakers(&self) -> Vec<&str> {
        self.model.config.speakers().collect()
    }

    /// The languages a request may name, `auto` first.
    pub fn languages(&self) -> Vec<&str> {
        self.model.config.languages().collect()
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> i32 {
        self.codec.sample_rate()
    }

    /// The codec that turns codes into audio.
    pub fn codec(&self) -> &Qwen3TtsCodec {
        &self.codec
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text)?)
    }

    /// The token ids of the turn and of the instruction.
    fn tokenize_request(
        &self,
        request: &SpeechRequest<'_>,
    ) -> Result<(Vec<u32>, Option<Vec<u32>>)> {
        let turn = self.tokenize(&format!(
            "<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n",
            request.text
        ))?;
        let instruct = request
            .delivery
            .filter(|d| !d.trim().is_empty())
            .map(|d| self.tokenize(&format!("<|im_start|>user\n{d}<|im_end|>\n")))
            .transpose()?;
        Ok((turn, instruct))
    }

    /// What the talker's prompt for `request` is built from.
    fn prompt_parts<'a>(
        &self,
        request: &SpeechRequest<'a>,
        options: &SynthesisOptions,
        turn: &'a [u32],
        instruct: Option<&'a [u32]>,
    ) -> PromptParts<'a> {
        PromptParts {
            turn_ids: turn,
            instruct_ids: instruct,
            speaker: speaker_slot(request),
            language: request.language,
            text_input: options.text_input.unwrap_or(self.default_text_input()),
            reference: reference_of(request).map(|r| Reference {
                text_ids: &r.text_ids,
                codes: &r.codes,
            }),
        }
    }

    /// Generate the codes of `request`, calling `on_frame` with each frame's
    /// codebooks as soon as it is complete (return [`ControlFlow::Break`] to
    /// stop early). The same request and options give the same codes;
    /// `options.chunking` plays no part.
    pub fn generate_codes(
        &mut self,
        request: &SpeechRequest<'_>,
        options: &SynthesisOptions,
        on_frame: impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> Result<Vec<Vec<u32>>> {
        self.check(request)?;
        let (turn, instruct) = self.tokenize_request(request)?;
        let parts = self.prompt_parts(request, options, &turn, instruct.as_deref());
        self.model
            .generate(&parts, &options.sampling, options.seed, on_frame)
    }

    /// Speak `request`, handing each piece of audio to `on_audio` as soon as
    /// it is decoded: mono samples in `[-1, 1]` at
    /// [`sample_rate`](Self::sample_rate). Return [`ControlFlow::Break`] to
    /// stop (generation stops with it). The pieces join into exactly the
    /// audio of decoding the whole clip at once.
    pub fn synthesize(
        &mut self,
        request: &SpeechRequest<'_>,
        options: &SynthesisOptions,
        mut on_audio: impl FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<SynthesisReport> {
        let start = Instant::now();
        self.check(request)?;
        let (turn, instruct) = self.tokenize_request(request)?;
        let parts = self.prompt_parts(request, options, &turn, instruct.as_deref());
        let groups = self.model.config.talker_config.num_code_groups as usize;
        let Self { model, codec, .. } = self;
        let mut audio = AudioStream {
            stream: codec.stream(1),
            groups,
            pending: Vec::new(),
            chunking: options.chunking,
            report: SynthesisReport::default(),
            start,
            stopped: false,
            error: None,
            skip: 0,
        };
        if let Some(reference) = reference_of(request) {
            audio.prime(&reference.codes)?;
        }
        model.generate(&parts, &options.sampling, options.seed, |frame| {
            audio.frame(frame, &mut on_audio)
        })?;
        audio.finish(&mut on_audio)
    }

    /// Speak `request` and return the whole clip, mono samples in `[-1, 1]`
    /// at [`sample_rate`](Self::sample_rate).
    pub fn speak(
        &mut self,
        request: &SpeechRequest<'_>,
        options: &SynthesisOptions,
    ) -> Result<Vec<f32>> {
        let mut samples = Vec::new();
        self.synthesize(request, options, |piece| {
            samples.extend_from_slice(piece);
            ControlFlow::Continue(())
        })?;
        Ok(samples)
    }

    /// Generate the codes of several lines at once, each as
    /// [`generate_codes`](Self::generate_codes) generates it alone (the
    /// same request and options give the same codes, in a batch or not):
    /// `on_frame(line, codes)` gets each frame as soon as it is complete,
    /// and [`ControlFlow::Break`] stops that line.
    pub fn generate_codes_batch(
        &mut self,
        lines: &[(SpeechRequest<'_>, &SynthesisOptions)],
        on_frame: impl FnMut(usize, &[u32]) -> ControlFlow<()>,
    ) -> Result<Vec<Vec<Vec<u32>>>> {
        let tokenized = lines
            .iter()
            .map(|(request, _)| {
                self.check(request)?;
                self.tokenize_request(request)
            })
            .collect::<Result<Vec<_>>>()?;
        let parts: Vec<_> = lines
            .iter()
            .zip(&tokenized)
            .map(|((request, options), (turn, instruct))| {
                (
                    self.prompt_parts(request, options, turn, instruct.as_deref()),
                    &options.sampling,
                    options.seed,
                )
            })
            .collect();
        self.model.generate_batch(&parts, on_frame)
    }

    /// Speak several lines at once, each as [`synthesize`](Self::synthesize)
    /// speaks it alone: `on_audio(line, piece)` gets each line's audio as it
    /// is decoded, and [`ControlFlow::Break`] stops that line. The talker
    /// and code predictor read their weights once a step for every line, so
    /// a batch takes little longer than its longest line alone. Returns each
    /// line's report.
    pub fn synthesize_batch(
        &mut self,
        lines: &[(SpeechRequest<'_>, &SynthesisOptions)],
        mut on_audio: impl FnMut(usize, &[f32]) -> ControlFlow<()>,
    ) -> Result<Vec<SynthesisReport>> {
        let start = Instant::now();
        let tokenized = lines
            .iter()
            .map(|(request, _)| {
                self.check(request)?;
                self.tokenize_request(request)
            })
            .collect::<Result<Vec<_>>>()?;
        let parts: Vec<_> = lines
            .iter()
            .zip(&tokenized)
            .map(|((request, options), (turn, instruct))| {
                (
                    self.prompt_parts(request, options, turn, instruct.as_deref()),
                    &options.sampling,
                    options.seed,
                )
            })
            .collect();
        let groups = self.model.config.talker_config.num_code_groups as usize;
        let Self { model, codec, .. } = self;
        let mut streams = Vec::with_capacity(lines.len());
        for (request, options) in lines {
            let mut audio = AudioStream {
                stream: codec.stream(1),
                groups,
                pending: Vec::new(),
                chunking: options.chunking,
                report: SynthesisReport::default(),
                start,
                stopped: false,
                error: None,
                skip: 0,
            };
            if let Some(reference) = reference_of(request) {
                audio.prime(&reference.codes)?;
            }
            streams.push(audio);
        }
        model.generate_batch(&parts, |line, frame| {
            streams[line].frame(frame, &mut |piece| on_audio(line, piece))
        })?;
        streams
            .into_iter()
            .enumerate()
            .map(|(line, audio)| audio.finish(&mut |piece| on_audio(line, piece)))
            .collect()
    }
}

/// How a clip is generated and handed over.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesisOptions {
    /// How the codes are drawn.
    pub sampling: SpeechSampling,
    /// The reading: the same seed gives the same audio, another seed another
    /// take.
    pub seed: u64,
    /// How many frames each piece of audio holds.
    pub chunking: AudioChunking,
    /// How the text reaches the talker; `None` takes the model's default
    /// ([`Qwen3Tts::default_text_input`]).
    pub text_input: Option<TextInput>,
}

impl Default for SynthesisOptions {
    fn default() -> Self {
        Self {
            sampling: SpeechSampling::default(),
            seed: 1,
            chunking: AudioChunking::default(),
            text_input: None,
        }
    }
}

/// Mono `audio` at `sample_rate` Hz, resampled to the 24 kHz the speaker
/// and codec encoders read.
fn to_speaker_rate(audio: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
    if sample_rate == SPEAKER_SAMPLE_RATE {
        return Ok(audio.to_vec());
    }
    let rate = i32::try_from(sample_rate)
        .map_err(|_| SpeechError::Request(format!("a sample rate of {sample_rate} Hz")))?;
    let resampler = pmetal_vocoder::audio::Resampler::new(rate, SPEAKER_SAMPLE_RATE as i32)?;
    Ok(resampler
        .forward(&Array::from_f32_slice(audio, &[audio.len() as i32]))?
        .as_dtype(Dtype::Float32)
        .as_slice::<f32>()
        .to_vec())
}

/// The prompt's speaker slot for `request`'s voice.
fn speaker_slot<'a>(request: &SpeechRequest<'a>) -> SpeakerSlot<'a> {
    match request.voice {
        Voice::Speaker(name) => SpeakerSlot::Named(name),
        Voice::Designed => SpeakerSlot::Empty,
        Voice::Cloned(voice) => SpeakerSlot::Vector(&voice.embedding),
    }
}

/// Frames (80 ms each) per piece of streamed audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioChunking {
    /// Frames in the first piece: few, so playback starts early.
    pub first: usize,
    /// Frames in each piece after it.
    pub rest: usize,
}

impl Default for AudioChunking {
    fn default() -> Self {
        Self { first: 2, rest: 6 }
    }
}

/// What a synthesis did and how fast.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SynthesisReport {
    /// Frames generated.
    pub frames: usize,
    /// Samples handed over.
    pub samples: usize,
    /// From the call to the first piece of audio.
    pub first_audio: Option<Duration>,
    /// From the call to the last piece of audio.
    pub elapsed: Duration,
    /// Whether the caller stopped the clip before its end.
    pub stopped: bool,
}

impl SynthesisReport {
    /// Seconds of audio per second of synthesis (above 1 is faster than real
    /// time), at `sample_rate`.
    pub fn speed(&self, sample_rate: i32) -> f64 {
        let audio = self.samples as f64 / f64::from(sample_rate.max(1));
        audio / self.elapsed.as_secs_f64().max(f64::MIN_POSITIVE)
    }
}

/// Frames on their way to audio, during [`Qwen3Tts::synthesize`].
struct AudioStream<'a> {
    stream: Qwen3TtsCodecStream<'a>,
    groups: usize,
    /// Codes of the frames not decoded yet, frame after frame.
    pending: Vec<u32>,
    chunking: AudioChunking,
    report: SynthesisReport,
    start: Instant,
    stopped: bool,
    error: Option<SpeechError>,
    /// Samples still to drop from the front: the cloned voice's recording,
    /// decoded first so the clip continues from it.
    skip: usize,
}

impl AudioStream<'_> {
    /// Decode a cloned voice's recording ahead of the clip, so the codec
    /// continues from it, and drop its audio: exactly its frames' samples.
    fn prime(&mut self, frames: &[Vec<u32>]) -> Result<()> {
        if frames.is_empty() {
            return Ok(());
        }
        let codes: Vec<i32> = frames.concat().iter().map(|&c| c as i32).collect();
        let n = frames.len() as i32;
        let codes = Array::from_i32_slice(&codes)
            .reshape(&[n, self.groups as i32])
            .transpose_axes(&[1, 0])
            .reshape(&[1, self.groups as i32, n]);
        let decoded = self.stream.push(&codes)?;
        self.skip = (frames.len() * pmetal_vocoder::codec::SAMPLES_PER_FRAME)
            .saturating_sub(decoded.size());
        Ok(())
    }

    fn frame(
        &mut self,
        frame: &[u32],
        on_audio: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        self.pending.extend_from_slice(frame);
        self.report.frames += 1;
        let due = if self.report.samples == 0 {
            self.chunking.first
        } else {
            self.chunking.rest
        };
        if self.pending.len() / self.groups < due.max(1) {
            return ControlFlow::Continue(());
        }
        self.flush(on_audio)
    }

    fn flush(&mut self, on_audio: &mut impl FnMut(&[f32]) -> ControlFlow<()>) -> ControlFlow<()> {
        let frames = self.pending.len() / self.groups;
        if frames == 0 {
            return ControlFlow::Continue(());
        }
        let codes: Vec<i32> = self.pending.drain(..).map(|c| c as i32).collect();
        let codes = Array::from_i32_slice(&codes)
            .reshape(&[frames as i32, self.groups as i32])
            .transpose_axes(&[1, 0])
            .reshape(&[1, self.groups as i32, frames as i32]);
        let audio = match self.stream.push(&codes) {
            Ok(audio) => audio,
            Err(e) => {
                self.error = Some(e.into());
                return ControlFlow::Break(());
            }
        };
        let samples = audio.as_slice::<f32>();
        let dropped = self.skip.min(samples.len());
        self.skip -= dropped;
        let samples = &samples[dropped..];
        if samples.is_empty() {
            return ControlFlow::Continue(());
        }
        self.report.samples += samples.len();
        self.report
            .first_audio
            .get_or_insert_with(|| self.start.elapsed());
        self.report.elapsed = self.start.elapsed();
        let flow = on_audio(samples);
        if flow.is_break() {
            self.stopped = true;
        }
        flow
    }

    fn finish(
        mut self,
        on_audio: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<SynthesisReport> {
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        if !self.stopped {
            // The last piece: the caller stopping on it changes nothing.
            let _ = self.flush(on_audio);
            if let Some(e) = self.error.take() {
                return Err(e);
            }
        }
        self.report.stopped = self.stopped;
        self.report.elapsed = self.start.elapsed();
        Ok(self.report)
    }
}

#[cfg(test)]
mod tests;
