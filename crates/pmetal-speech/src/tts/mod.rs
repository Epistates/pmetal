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
use pmetal_vocoder::codec::Qwen3TtsCodec;
use prompt::PromptParts;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;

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
        let turn = self.tokenize(&format!(
            "<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n",
            request.text
        ))?;
        let instruct = request
            .delivery
            .filter(|d| !d.trim().is_empty())
            .map(|d| self.tokenize(&format!("<|im_start|>user\n{d}<|im_end|>\n")))
            .transpose()?;
        let parts = PromptParts {
            turn_ids: &turn,
            instruct_ids: instruct.as_deref(),
            speaker: Some(request.speaker),
            language: request.language,
        };
        self.model.generate(&parts, sampling, seed, on_frame)
    }
}

#[cfg(test)]
mod tests;
