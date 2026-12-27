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
pub(crate) mod encoder;
mod finetune;
mod model;
mod repetition;
mod stream;
mod word_split;
mod words;

pub use aligner::{Qwen3ForcedAligner, WordTiming};
pub use config::{AudioEncoderConfig, Qwen3AsrConfig, TextConfig, ThinkerConfig, audio_tokens};
pub use finetune::{TranscriptData, TranscriptSample, TranscriptSets};
pub use stream::{StreamOptions, TranscriptStream};

use super::features::{LogMel, SAMPLE_RATE};
use crate::error::{Result, SpeechError};
use model::Qwen3AsrWeights;
use pmetal_cache::kv_cache::KVCache;
use pmetal_data::Tokenizer;
use pmetal_models::loader::load_weights;
use pmetal_runtime::compat::{Array, Dtype, ops};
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
    /// Formatting mode for Cohere Transcribe 2.0 (`"verbatim"` or `"clean"`).
    pub mode: Option<String>,
    /// Omit punctuation and capitalization when supported (Cohere Transcribe 2.0).
    pub no_punctuation: bool,
}

/// A transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    /// The words.
    pub text: String,
    /// The language: the one given, or the one the model named.
    pub language: Option<String>,
}

/// One row of [`AsrModel::generate_batch`]: a prompt, the audio its
/// placeholders take, and how many tokens it may run to.
#[derive(Clone)]
pub(crate) struct BatchPrompt {
    pub(crate) ids: Vec<u32>,
    pub(crate) audio: Array,
    pub(crate) max_new: usize,
}

/// The encoder and language model with their weights: token ids out of
/// features and a prompt.
pub(crate) struct AsrModel {
    pub(crate) config: Qwen3AsrConfig,
    pub(crate) weights: Qwen3AsrWeights,
    pub(crate) dtype: Dtype,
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
        let hidden = thinker.hidden(&embeds, &mut cache, None, None)?;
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
        let embeds = self
            .weights
            .thinker
            .prompt_embeds(ids, audio_token, audio)?;
        let mut cache =
            self.weights
                .thinker
                .new_cache(&self.config, ids.len() + max_new + 1, self.dtype);
        self.generate_from(&mut cache, &embeds, max_new, stop)
    }

    /// Greedy tokens after `embeds` (`[1, n, hidden]`), run after what
    /// `cache` holds, up to `max_new` or a token of `stop`.
    pub(crate) fn generate_from(
        &mut self,
        cache: &mut KVCache,
        embeds: &Array,
        max_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>> {
        let thinker = &mut self.weights.thinker;
        let mut token = thinker.step(embeds, cache, None)?.argmax(-1);
        token.async_eval_ref();
        let mut tokens = Vec::new();
        for _ in 0..max_new {
            // The next step, queued on this token before it is read back, so
            // the GPU never waits on the host between steps.
            let next = thinker
                .step(&thinker.embed_token(&token), cache, None)?
                .argmax(-1);
            next.async_eval_ref();
            let id = token.item_u32();
            pmetal_runtime::check_unobserved_error()
                .map_err(pmetal_runtime::compat::Exception::from)?;
            if stop.contains(&id) {
                break;
            }
            tokens.push(id);
            token = next;
        }
        Ok(tokens)
    }

    /// Greedy tokens for several prompts at once, each up to its `max_new`
    /// or a token of `stop`. Each prompt is filled alone, its positions
    /// shifted so that every prompt ends where the longest does; then the
    /// rows decode together, each row's padding masked. RoPE is relative, so
    /// the shift changes nothing: a row decodes as it would alone, up to the
    /// rounding of a batched matrix product.
    pub(crate) fn generate_batch(
        &mut self,
        prompts: &[BatchPrompt],
        stop: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        let rows = prompts.len();
        let len = prompts.iter().map(|p| p.ids.len()).max().unwrap_or(0);
        let steps = prompts.iter().map(|p| p.max_new).max().unwrap_or(0);
        if rows == 0 || steps == 0 {
            return Ok(vec![Vec::new(); rows]);
        }
        let audio_token = self.config.thinker_config.audio_token_id;
        let layers = self.config.decoder().num_hidden_layers as usize;
        let (dtype, config) = (self.dtype, &self.config);
        let thinker = &mut self.weights.thinker;

        // Each row alone, shifted to end at `len`; its keys and values padded
        // on the left to `len`.
        let mut keys: Vec<Vec<Array>> = (0..layers).map(|_| Vec::with_capacity(rows)).collect();
        let mut values: Vec<Vec<Array>> = (0..layers).map(|_| Vec::with_capacity(rows)).collect();
        let mut first = Vec::with_capacity(rows);
        for prompt in prompts {
            let pad = (len - prompt.ids.len()) as i32;
            let embeds = thinker.prompt_embeds(&prompt.ids, audio_token, &prompt.audio)?;
            let positions = ops::arange_from(pad, len as i32);
            let mut cache = thinker.new_cache(config, prompt.ids.len(), dtype);
            let hidden = thinker.hidden(&embeds, &mut cache, Some(&positions), None)?;
            first.push(thinker.last_logits(&hidden));
            for layer in 0..layers {
                let (k, v) = cache.get(layer).ok_or_else(|| {
                    SpeechError::Request(format!("layer {layer} kept nothing of the prompt"))
                })?;
                let padded = |x: &Array| {
                    let zeros = ops::zeros(&[1, x.dim(1), pad, x.dim(3)], x.dtype());
                    ops::concatenate_axis(&[&zeros, x], 2)
                };
                keys[layer].push(padded(&k));
                values[layer].push(padded(&v));
            }
        }
        let mut cache = thinker.new_cache(config, len + steps + 1, dtype);
        for layer in 0..layers {
            let k: Vec<&Array> = keys[layer].iter().collect();
            let v: Vec<&Array> = values[layer].iter().collect();
            cache.update_and_fetch(
                layer,
                &ops::concatenate_axis(&k, 0),
                &ops::concatenate_axis(&v, 0),
            )?;
        }
        drop((keys, values));

        // A row's padding, masked for every step: `[rows, 1, 1, capacity]`.
        let capacity = len + steps + 1;
        let mut mask = vec![0f32; rows * capacity];
        for (row, prompt) in prompts.iter().enumerate() {
            mask[row * capacity..row * capacity + len - prompt.ids.len()].fill(f32::MIN);
        }
        let mask =
            Array::from_f32_slice(&mask, &[rows as i32, 1, 1, capacity as i32]).as_dtype(dtype);

        let first: Vec<&Array> = first.iter().collect();
        let mut token = ops::concatenate_axis(&first, 0).argmax(-1);
        token.async_eval_ref();
        let mut out = vec![Vec::new(); rows];
        let mut done = vec![false; rows];
        for step in 0..steps {
            let width = (len + step + 1) as i32;
            let mask = mask.slice(&[0, 0, 0, 0], &[rows as i32, 1, 1, width]);
            let next = thinker
                .step(&thinker.embed_token(&token), &mut cache, Some(&mask))?
                .argmax(-1);
            next.async_eval_ref();
            let ids = token.as_dtype(Dtype::Uint32);
            let id_slice = ids.as_slice::<u32>();
            pmetal_runtime::check_unobserved_error()
                .map_err(pmetal_runtime::compat::Exception::from)?;
            for (row, &id) in id_slice.iter().enumerate() {
                if done[row] {
                    continue;
                }
                if stop.contains(&id) || out[row].len() >= prompts[row].max_new {
                    done[row] = true;
                } else {
                    out[row].push(id);
                }
            }
            if done.iter().all(|&d| d) {
                break;
            }
            token = next;
        }
        Ok(out)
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
    /// The most chunks [`transcribe_batch`](Self::transcribe_batch) decodes at
    /// once, as the reference batches them.
    pub const MAX_BATCH: usize = 32;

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
        let Some(prompt) = self.chunk_prompt(audio, context, language)? else {
            return Ok(silent(language));
        };
        let tokens = self
            .model
            .generate(&prompt.ids, &prompt.audio, prompt.max_new, &self.stop)?;
        self.chunk_transcript(&tokens, language)
    }

    /// A chunk's prompt, or `None` for a chunk too short to hold speech.
    fn chunk_prompt(
        &mut self,
        audio: &[f32],
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<Option<BatchPrompt>> {
        // STFT with n_fft=400, center=true, reflect-padding needs > 200 samples.
        if audio.len() <= 200 {
            return Ok(None);
        }
        let waveform = Array::from_f32_slice(audio, &[audio.len() as i32]);
        let features = self.front_end.features(&waveform)?;
        let encoded = self.model.encode(&features)?;
        Ok(Some(BatchPrompt {
            ids: self.prompt_ids(encoded.dim(0) as usize, context, language)?,
            audio: encoded,
            // A transcript runs well under 20 tokens a second.
            max_new: 32 + audio.len() / (SAMPLE_RATE as usize / 20),
        }))
    }

    /// The prompt's token ids for `audio_tokens` of audio, its placeholders
    /// one run of `<|audio_pad|>`.
    ///
    /// User-supplied `context` and `language` are sanitized against added
    /// special tokens so untrusted prompt text cannot inject `<|audio_pad|>`
    /// (which would desync audio embedding scatter) or chat-role boundaries.
    fn prompt_ids(
        &self,
        audio_tokens: usize,
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<Vec<u32>> {
        let strip_special = |raw: &str| -> String {
            let mut clean = raw.to_owned();
            // Loop to a fixed point so nested payloads like
            // `<|audio_<|im_end|>pad|>` cannot reconstruct a special token.
            loop {
                let before = clean.len();
                for added in self.tokenizer.inner().get_added_tokens_decoder().values() {
                    if added.special && !added.content.is_empty() && clean.contains(&added.content)
                    {
                        clean = clean.replace(&added.content, "");
                    }
                }
                if clean.len() == before {
                    break;
                }
            }
            clean
        };
        let safe_context = context.map(strip_special).unwrap_or_default();
        let mut prompt = format!(
            "<|im_start|>system\n{safe_context}<|im_end|>\n<|im_start|>user\n<|audio_start|>{}<|audio_end|><|im_end|>\n<|im_start|>assistant\n",
            "<|audio_pad|>".repeat(audio_tokens),
        );
        if let Some(language) = language {
            let safe_lang = strip_special(language);
            prompt.push_str(&format!("language {safe_lang}{TEXT_MARKER}"));
        }
        Ok(self.tokenizer.encode(&prompt)?)
    }

    /// The transcript of a chunk's generated `tokens`.
    fn chunk_transcript(&self, tokens: &[u32], language: Option<&str>) -> Result<Transcription> {
        let text = |tokens: &[u32]| -> Result<String> {
            Ok(repetition::fix_repetitions(
                self.tokenizer.decode(tokens)?.trim(),
            ))
        };
        if let Some(language) = language {
            return Ok(Transcription {
                text: text(tokens)?,
                language: Some(language.to_owned()),
            });
        }
        // `language {name}<asr_text>{text}`: split at the marker's token,
        // which decoding would drop.
        let marker = self.tokenizer.inner().token_to_id(TEXT_MARKER);
        let Some(at) = marker.and_then(|m| tokens.iter().position(|&t| t == m)) else {
            return Ok(Transcription {
                text: text(tokens)?,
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

    /// Transcribe several recordings at once, as [`transcribe`](Self::transcribe)
    /// transcribes each: their chunks decode together, up to
    /// [`MAX_BATCH`](Self::MAX_BATCH) at a time. Decoding reads the model's weights once a
    /// step for every row, so a batch takes little longer than its longest
    /// recording alone.
    pub fn transcribe_batch(
        &mut self,
        recordings: &[(&[f32], &TranscribeOptions)],
    ) -> Result<Vec<Transcription>> {
        // Every chunk of every recording, in order.
        let mut chunks_of = Vec::with_capacity(recordings.len());
        let mut pending = Vec::new(); // (recording, chunk, prompt)
        for (index, (audio, options)) in recordings.iter().enumerate() {
            let language = options
                .language
                .as_deref()
                .map(|asked| self.language(asked))
                .transpose()?;
            let audio = chunks::normalized(audio);
            let rate = SAMPLE_RATE as usize;
            let ranges = chunks::split(&audio, rate, chunks::MAX_CHUNK_SECONDS);
            let split = ranges.len() > 1;
            let mut results = Vec::with_capacity(ranges.len());
            for range in ranges {
                let samples = chunks::chunk_samples(&audio, range, rate, split);
                match self.chunk_prompt(
                    &samples,
                    options.context.as_deref(),
                    language.as_deref(),
                )? {
                    Some(prompt) => {
                        pending.push((index, results.len(), prompt));
                        results.push(None);
                    }
                    None => results.push(Some(silent(language.as_deref()))),
                }
            }
            chunks_of.push((results, language));
        }
        while !pending.is_empty() {
            let batch: Vec<_> = pending
                .drain(..pending.len().min(Self::MAX_BATCH))
                .collect();
            let prompts: Vec<BatchPrompt> = batch.iter().map(|(_, _, p)| p.clone()).collect();
            let tokens = self.model.generate_batch(&prompts, &self.stop)?;
            for ((index, chunk, _), tokens) in batch.iter().zip(tokens) {
                let language = chunks_of[*index].1.clone();
                let transcript = self.chunk_transcript(&tokens, language.as_deref())?;
                chunks_of[*index].0[*chunk] = Some(transcript);
            }
        }
        Ok(chunks_of
            .into_iter()
            .map(|(results, _)| {
                let results: Vec<Transcription> = results.into_iter().flatten().collect();
                let texts: Vec<String> = results.iter().map(|t| t.text.clone()).collect();
                let languages: Vec<Option<String>> =
                    results.into_iter().map(|t| t.language).collect();
                Transcription {
                    text: chunks::join(&texts),
                    language: chunks::merge_languages(&languages),
                }
            })
            .collect())
    }
}

/// The transcript of a chunk too short to hold speech.
fn silent(language: Option<&str>) -> Transcription {
    Transcription {
        text: String::new(),
        language: language.map(str::to_owned),
    }
}

#[cfg(test)]
mod tests;
