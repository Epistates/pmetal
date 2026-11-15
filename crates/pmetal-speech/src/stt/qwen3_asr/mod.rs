//! Speech to text with Qwen3-ASR.
//!
//! Qwen3-ASR encodes the audio, and a Qwen3 language model writes the
//! transcript after a prompt that holds the encoding: the system turn carries
//! a context (a vocabulary hint, "TurboClipboard mcpotion pmetal"),
//! the user turn the audio, and the reply starts `language English<asr_text>`
//! when the language is given (the model names it itself otherwise).
//!
//! The prompt is tokenized with the release's own pre-tokenizer, as the
//! reference's vLLM backend does. Its transformers wrapper loads the tokenizer
//! with `fix_mistral_regex=True`, which in transformers 4.57 swaps in
//! Mistral's pre-tokenizer for any release whose config 4.57.3 or later
//! wrote; that splits a hint's CamelCase words apart (`Turbo` `Clipboard`).

mod aligner;
mod chunks;
mod config;
#[cfg(any(feature = "japanese-word-timings", feature = "korean-word-timings"))]
mod dictionary;
mod encoder;
mod model;
mod repetition;
mod words;

pub use aligner::{Qwen3ForcedAligner, WordTiming};
pub use config::{AudioEncoderConfig, Qwen3AsrConfig, TextConfig, ThinkerConfig, audio_tokens};

use super::features::{LogMel, SAMPLE_RATE};
use crate::error::{Result, SpeechError};
use model::Qwen3AsrWeights;
use pmetal_data::Tokenizer;
use pmetal_models::loader::load_weights;
use pmetal_runtime::compat::{Array, Dtype};
use std::path::Path;

/// The marker between the language the model names and the transcript.
const TEXT_MARKER: &str = "<asr_text>";

/// The ISO 639 codes of the languages Qwen3-ASR names (639-1 where there is
/// one; Cantonese and Filipino have only longer codes, and Tagalog's `tl`
/// stands for Filipino as it does in Whisper's API).
const LANGUAGE_CODES: &[(&str, &str)] = &[
    ("ar", "Arabic"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fa", "Persian"),
    ("fi", "Finnish"),
    ("fil", "Filipino"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tl", "Filipino"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
    ("yue", "Cantonese"),
    ("zh", "Chinese"),
];

/// How to transcribe.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscribeOptions {
    /// The language spoken, as the model names it (`English`) or by its ISO
    /// 639 code (`en`); `None` lets the model tell.
    pub language: Option<String>,
    /// Words the audio is likely to hold, as plain text ("TurboClipboard
    /// mcpotion pmetal"): product names, people, jargon.
    pub context: Option<String>,
}

/// A transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    /// The words.
    pub text: String,
    /// The language: the one given, or the one the model named.
    pub language: Option<String>,
}

/// The encoder and language model with their weights: token ids out of
/// features and a prompt.
pub(crate) struct AsrModel {
    pub(crate) config: Qwen3AsrConfig,
    pub(crate) weights: Qwen3AsrWeights,
    dtype: Dtype,
}

impl AsrModel {
    pub(crate) fn from_tensors(
        config: Qwen3AsrConfig,
        tensors: std::collections::HashMap<String, Array>,
    ) -> Result<Self> {
        let weights = Qwen3AsrWeights::from_tensors(&config, tensors)?;
        Ok(Self::new(config, weights))
    }

    fn new(config: Qwen3AsrConfig, weights: Qwen3AsrWeights) -> Self {
        let dtype = weights.dtype();
        Self {
            config,
            weights,
            dtype,
        }
    }

    /// Encode log-mel `features` (`[n_mels, frames]`).
    pub(crate) fn encode(&self, features: &Array) -> Result<Array> {
        self.weights.thinker.audio_tower.forward(features)
    }

    /// The logits of every position of the prompt `ids`, whose audio
    /// placeholders take `audio`: `[ids.len(), head]`.
    pub(crate) fn prompt_logits(&mut self, ids: &[u32], audio: &Array) -> Result<Array> {
        let audio_token = self.config.thinker_config.audio_token_id;
        let thinker = &mut self.weights.thinker;
        let embeds = thinker.prompt_embeds(ids, audio_token, audio)?;
        let mut cache = thinker.new_cache(&self.config, ids.len(), self.dtype);
        let hidden = thinker.hidden(&embeds, &mut cache)?;
        Ok(thinker.logits(&hidden))
    }

    /// Greedy tokens after `ids` (whose audio placeholders take `audio`), up to
    /// `max_new` or a token of `stop`.
    pub(crate) fn generate(
        &mut self,
        ids: &[u32],
        audio: &Array,
        max_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>> {
        let audio_token = self.config.thinker_config.audio_token_id;
        let thinker = &mut self.weights.thinker;
        let embeds = thinker.prompt_embeds(ids, audio_token, audio)?;
        let mut cache = thinker.new_cache(&self.config, ids.len() + max_new + 1, self.dtype);
        let mut token = thinker.step(&embeds, &mut cache)?.argmax(-1);
        token.async_eval_ref();
        let mut tokens = Vec::new();
        for _ in 0..max_new {
            // The next step, queued on this token before it is read back, so
            // the GPU never waits on the host between steps.
            let next = thinker
                .step(&thinker.embed_token(&token), &mut cache)?
                .argmax(-1);
            next.async_eval_ref();
            let id = token.item_u32();
            if stop.contains(&id) {
                break;
            }
            tokens.push(id);
            token = next;
        }
        Ok(tokens)
    }
}

/// A release's model, tokenizer and front end, from its directory, its
/// weights cast to `dtype` if one is given.
fn load(dir: &Path, dtype: Option<Dtype>) -> Result<(AsrModel, Tokenizer, LogMel)> {
    let config_path = dir.join("config.json");
    let json = std::fs::read_to_string(&config_path)
        .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
    let config = Qwen3AsrConfig::from_json(&json)?;
    let front_end = LogMel::new(config.thinker_config.audio_config.num_mel_bins)?;
    let model = if config.quantization.is_some() {
        if dtype.is_some() {
            return Err(SpeechError::Config(format!(
                "{} is quantized, so it loads only as stored",
                dir.display()
            )));
        }
        let weights = Qwen3AsrWeights::from_quantized_dir(&config, dir)?;
        AsrModel::new(config, weights)
    } else {
        let mut tensors = load_weights(dir)?;
        if let Some(dtype) = dtype {
            for tensor in tensors.values_mut() {
                *tensor = tensor.as_dtype(dtype);
            }
        }
        AsrModel::from_tensors(config, tensors)?
    };
    let tokenizer = Tokenizer::from_model_dir(dir)?;
    Ok((model, tokenizer, front_end))
}

/// A Qwen3-ASR model ready to transcribe.
pub struct Qwen3Asr {
    model: AsrModel,
    tokenizer: Tokenizer,
    front_end: LogMel,
    stop: Vec<u32>,
}

/// The tokens that end a transcript: the release's `generation_config.json`
/// `eos_token_id`, or `<|im_end|>` and `<|endoftext|>`.
fn stop_tokens(dir: &Path, tokenizer: &Tokenizer) -> Vec<u32> {
    let from_config = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|json| serde_json::from_str::<serde_json::Value>(&json).ok())
        .and_then(|value| match value.get("eos_token_id")? {
            serde_json::Value::Number(n) => Some(vec![n.as_u64()? as u32]),
            serde_json::Value::Array(ids) => Some(
                ids.iter()
                    .filter_map(|id| Some(id.as_u64()? as u32))
                    .collect(),
            ),
            _ => None,
        });
    from_config.unwrap_or_else(|| {
        ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| tokenizer.inner().token_to_id(t))
            .collect()
    })
}

impl Qwen3Asr {
    /// Load a release from its directory: `config.json`, the weights (the
    /// official release's or an MLX conversion's) and the tokenizer.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_dir_with(dir, None)
    }

    /// [`from_dir`](Self::from_dir) with the weights cast to `dtype`
    /// (float32 to reproduce the reference implementation).
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        Self::from_dir_with(dir, Some(dtype))
    }

    fn from_dir_with(dir: &Path, dtype: Option<Dtype>) -> Result<Self> {
        let (model, tokenizer, front_end) = load(dir, dtype)?;
        if model.config.thinker_config.classify_num.is_some() {
            return Err(SpeechError::Config(format!(
                "{} is a forced aligner, not a recognizer",
                dir.display()
            )));
        }
        let stop = stop_tokens(dir, &tokenizer);
        Ok(Self {
            model,
            tokenizer,
            front_end,
            stop,
        })
    }

    /// The languages the model names.
    pub fn languages(&self) -> &[String] {
        &self.model.config.support_languages
    }

    /// The model's name for `asked`, a language it names (`English`, in any
    /// case) or its ISO 639 code (`en`).
    pub fn language(&self, asked: &str) -> Result<String> {
        let name = LANGUAGE_CODES
            .iter()
            .find(|(code, _)| code.eq_ignore_ascii_case(asked))
            .map_or(asked, |(_, name)| name);
        self.languages()
            .iter()
            .find(|l| l.eq_ignore_ascii_case(name))
            .cloned()
            .ok_or_else(|| {
                SpeechError::Request(format!(
                    "language `{asked}` is not one of this model's: {}",
                    self.languages().join(", ")
                ))
            })
    }

    /// Transcribe mono 16 kHz `audio`, in `[-1, 1]` (a recording whose peak
    /// lies beyond it is scaled down). A recording longer than 20 minutes is
    /// transcribed in chunks cut at quiet moments, and their transcripts
    /// joined; its language is then each chunk's, in order
    /// (`Chinese,English`).
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<Transcription> {
        let (transcription, _) = self.transcribe_chunks(audio, options, None)?;
        Ok(transcription)
    }

    /// [`transcribe`](Self::transcribe), and each word timed by `aligner`:
    /// the recording is cut into chunks of at most 3 minutes (the aligner's
    /// reach), each chunk's words aligned with its own transcript, and their
    /// times given from the start of the recording.
    pub fn transcribe_timed(
        &mut self,
        aligner: &mut Qwen3ForcedAligner,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        let (transcription, words) = self.transcribe_chunks(audio, options, Some(aligner))?;
        Ok((transcription, words.unwrap_or_default()))
    }

    fn transcribe_chunks(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
        mut aligner: Option<&mut Qwen3ForcedAligner>,
    ) -> Result<(Transcription, Option<Vec<WordTiming>>)> {
        let language = options
            .language
            .as_deref()
            .map(|asked| self.language(asked))
            .transpose()?;
        let audio = chunks::normalized(audio);
        let rate = SAMPLE_RATE as usize;
        let max_seconds = match aligner {
            Some(_) => chunks::MAX_TIMED_CHUNK_SECONDS,
            None => chunks::MAX_CHUNK_SECONDS,
        };
        let ranges = chunks::split(&audio, rate, max_seconds);
        let split = ranges.len() > 1;
        let (mut texts, mut languages) = (Vec::new(), Vec::new());
        let mut words = aligner.as_ref().map(|_| Vec::new());
        for range in ranges {
            let offset = range.start as f64 / rate as f64;
            let samples = chunks::chunk_samples(&audio, range, rate, split);
            let chunk =
                self.transcribe_chunk(&samples, options.context.as_deref(), language.as_deref())?;
            if let (Some(aligner), Some(words)) = (aligner.as_deref_mut(), words.as_mut()) {
                let timed = aligner.align(&samples, &chunk.text, chunk.language.as_deref())?;
                // To the millisecond, as the reference shifts them.
                let shift = |t: f64| ((t + offset) * 1000.0).round() / 1000.0;
                words.extend(timed.into_iter().map(|w| WordTiming {
                    start: shift(w.start),
                    end: shift(w.end),
                    ..w
                }));
            }
            texts.push(chunk.text);
            languages.push(chunk.language);
        }
        Ok((
            Transcription {
                text: chunks::join(&texts),
                language: chunks::merge_languages(&languages),
            },
            words,
        ))
    }

    /// One chunk's transcript. `language` is the model's name for the
    /// language spoken, if given.
    fn transcribe_chunk(
        &mut self,
        audio: &[f32],
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<Transcription> {
        if audio.len() < SAMPLE_RATE as usize / 100 {
            return Ok(Transcription {
                text: String::new(),
                language: language.map(str::to_owned),
            });
        }
        let waveform = Array::from_f32_slice(audio, &[audio.len() as i32]);
        let features = self.front_end.features(&waveform)?;
        let encoded = self.model.encode(&features)?;
        let audio_tokens = encoded.dim(0) as usize;
        let mut prompt = format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n<|audio_start|>{}<|audio_end|><|im_end|>\n<|im_start|>assistant\n",
            context.unwrap_or_default(),
            "<|audio_pad|>".repeat(audio_tokens),
        );
        if let Some(language) = language {
            prompt.push_str(&format!("language {language}{TEXT_MARKER}"));
        }
        let ids = self.tokenizer.encode(&prompt)?;
        // A transcript runs well under 20 tokens a second.
        let max_new = 32 + audio.len() / (SAMPLE_RATE as usize / 20);
        let tokens = self.model.generate(&ids, &encoded, max_new, &self.stop)?;
        let text = |tokens: &[u32]| -> Result<String> {
            Ok(repetition::fix_repetitions(
                self.tokenizer.decode(tokens)?.trim(),
            ))
        };
        if let Some(language) = language {
            return Ok(Transcription {
                text: text(&tokens)?,
                language: Some(language.to_owned()),
            });
        }
        // `language {name}<asr_text>{text}`: split at the marker's token,
        // which decoding would drop.
        let marker = self.tokenizer.inner().token_to_id(TEXT_MARKER);
        let Some(at) = marker.and_then(|m| tokens.iter().position(|&t| t == m)) else {
            return Ok(Transcription {
                text: text(&tokens)?,
                language: None,
            });
        };
        let named = self.tokenizer.decode(&tokens[..at])?;
        let named = named.trim().strip_prefix("language ").map(str::trim);
        Ok(Transcription {
            text: text(&tokens[at + 1..])?,
            // `language None`: the model heard no speech.
            language: named
                .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("none"))
                .map(str::to_owned),
        })
    }
}

#[cfg(test)]
mod tests;
