//! Text to speech with Qwen3-TTS.
//!
//! A Qwen3-TTS model is three networks: the talker (a Qwen3 decoder that
//! reads the text and draws each 80 ms frame's first codebook), the code
//! predictor (a small Qwen3 decoder that draws the frame's other codebooks)
//! and the 12 Hz codec decoder ([`pmetal_vocoder::codec::Qwen3TtsCodec`]) that
//! turns the codes into 24 kHz audio.

mod config;
mod generate;
mod model;
mod prompt;

pub use config::{CodePredictorConfig, Dialect, Qwen3TtsConfig, TalkerConfig};
pub use generate::SpeechSampling;

use crate::error::{Result, SpeechError};
use model::Qwen3TtsWeights;
use pmetal_data::Tokenizer;
use pmetal_models::loader::{LoadPolicy, assign_weights, load_weights};
use pmetal_runtime::compat::{Array, Dtype};
use pmetal_vocoder::codec::{Qwen3TtsCodec, Qwen3TtsCodecStream};
use prompt::PromptParts;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;
use std::time::{Duration, Instant};

/// What to say, by whom, and how.
#[derive(Debug, Clone, Copy)]
pub struct SpeechRequest<'a> {
    /// The words to speak.
    pub text: &'a str,
    /// A named speaker of the model ([`Qwen3Tts::speakers`]).
    pub speaker: &'a str,
    /// A language ([`Qwen3Tts::languages`]), or `auto` to let the model tell.
    pub language: &'a str,
    /// How to say it, in plain words ("quietly, almost a whisper").
    pub delivery: Option<&'a str>,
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
}

/// A Qwen3-TTS CustomVoice model: named speakers, directed in plain words.
pub struct Qwen3Tts {
    model: TtsModel,
    tokenizer: Tokenizer,
    codec: Qwen3TtsCodec,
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
        if config
            .tts_model_type
            .as_deref()
            .is_some_and(|t| t != "custom_voice")
        {
            return Err(SpeechError::Config(format!(
                "{} is a `{}` model; only CustomVoice models (named speakers) are supported",
                dir.display(),
                config.tts_model_type.as_deref().unwrap_or_default()
            )));
        }
        let mut tensors = load_weights(dir)?;
        if let Some(dtype) = dtype {
            for tensor in tensors.values_mut() {
                *tensor = tensor.as_dtype(dtype);
            }
        }
        let model = TtsModel::from_tensors(config, tensors)?;
        let tokenizer = Tokenizer::from_model_dir(dir)?;
        let codec = Qwen3TtsCodec::from_dir(&dir.join("speech_tokenizer"))?;
        Ok(Self {
            model,
            tokenizer,
            codec,
        })
    }

    /// The model's settings.
    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.model.config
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

    /// Generate the codes of `request`, calling `on_frame` with each frame's
    /// codebooks as soon as it is complete (return [`ControlFlow::Break`] to
    /// stop early). The same request, `sampling` and `seed` give the same
    /// codes.
    pub fn generate_codes(
        &mut self,
        request: &SpeechRequest<'_>,
        sampling: &SpeechSampling,
        seed: u64,
        on_frame: impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> Result<Vec<Vec<u32>>> {
        let (turn, instruct) = self.tokenize_request(request)?;
        let parts = PromptParts {
            turn_ids: &turn,
            instruct_ids: instruct.as_deref(),
            speaker: Some(request.speaker),
            language: request.language,
        };
        self.model.generate(&parts, sampling, seed, on_frame)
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
        let (turn, instruct) = self.tokenize_request(request)?;
        let parts = PromptParts {
            turn_ids: &turn,
            instruct_ids: instruct.as_deref(),
            speaker: Some(request.speaker),
            language: request.language,
        };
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
        };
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
}

impl Default for SynthesisOptions {
    fn default() -> Self {
        Self {
            sampling: SpeechSampling::default(),
            seed: 1,
            chunking: AudioChunking::default(),
        }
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
}

impl AudioStream<'_> {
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
