//! Word timings with Qwen3-ForcedAligner.
//!
//! The aligner is Qwen3-ASR's model with a head of time classes in place of
//! the vocabulary. The transcript follows the audio in the prompt, every word
//! followed by two `<timestamp>` tokens, and one pass over the prompt
//! classifies each `<timestamp>`: class `k` is `k` × 80 ms, the first of a
//! word's pair its start, the second its end. Times that run backwards are
//! then repaired as the reference repairs them.

use super::words::{fix_timestamps, words};
use super::{AsrModel, load};
use crate::error::{Result, SpeechError};
use crate::stt::features::{LogMel, SAMPLE_RATE};
use pmetal_data::Tokenizer;
use pmetal_runtime::compat::{Array, Dtype};
use std::path::Path;

/// A word and when it is spoken, in seconds from the start of the clip.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTiming {
    /// The word as the transcript writes it, without the punctuation around
    /// it.
    pub word: String,
    /// When it starts.
    pub start: f64,
    /// When it ends.
    pub end: f64,
}

/// A Qwen3-ForcedAligner model ready to time the words of a transcript.
pub struct Qwen3ForcedAligner {
    model: AsrModel,
    tokenizer: Tokenizer,
    front_end: LogMel,
    timestamp_token: u32,
    /// Milliseconds in a time class.
    segment_ms: f64,
    /// Time classes.
    classes: i32,
}

impl Qwen3ForcedAligner {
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
        let c = &model.config;
        let (Some(classes), Some(timestamp_token), Some(segment_ms)) = (
            c.thinker_config.classify_num,
            c.timestamp_token_id,
            c.timestamp_segment_time,
        ) else {
            return Err(SpeechError::Config(format!(
                "{} is not a forced aligner: its config names no time classes and `<timestamp>` token",
                dir.display()
            )));
        };
        Ok(Self {
            model,
            tokenizer,
            front_end,
            timestamp_token,
            segment_ms,
            classes,
        })
    }

    /// The longest clip the aligner can time, in seconds: its last time class.
    pub fn max_seconds(&self) -> f64 {
        f64::from(self.classes - 1) * self.segment_ms / 1000.0
    }

    /// Time each word of `transcript`, spoken in mono 16 kHz `audio`
    /// (samples in `[-1, 1]`). `language` is the transcript's, as Qwen3-ASR
    /// names it: the words of a language written with spaces, or of Chinese,
    /// are timed; Japanese and Korean, which need a dictionary to split into
    /// words, are refused.
    pub fn align(
        &mut self,
        audio: &[f32],
        transcript: &str,
        language: Option<&str>,
    ) -> Result<Vec<WordTiming>> {
        if let Some(language) = language
            && ["japanese", "korean"]
                .iter()
                .any(|l| language.eq_ignore_ascii_case(l))
        {
            return Err(SpeechError::Request(format!(
                "word timings for {language} are not supported: its words need a dictionary to split"
            )));
        }
        let words = words(transcript);
        if words.is_empty() || audio.len() < SAMPLE_RATE as usize / 100 {
            return Ok(Vec::new());
        }
        let seconds = audio.len() as f64 / f64::from(SAMPLE_RATE);
        if seconds > self.max_seconds() {
            return Err(SpeechError::Request(format!(
                "word timings cover clips of up to {:.0} s; this one is {seconds:.1} s",
                self.max_seconds()
            )));
        }

        let waveform = Array::from_f32_slice(audio, &[audio.len() as i32]);
        let encoded = self.model.encode(&self.front_end.features(&waveform)?)?;
        let prompt = format!(
            "<|audio_start|>{}<|audio_end|>{}<timestamp><timestamp>",
            "<|audio_pad|>".repeat(encoded.dim(0) as usize),
            words
                .iter()
                .map(|w| w.read.as_str())
                .collect::<Vec<_>>()
                .join("<timestamp><timestamp>"),
        );
        let ids = self.tokenizer.encode(&prompt)?;
        let times = raw_times(
            &mut self.model,
            &ids,
            &encoded,
            self.timestamp_token,
            self.segment_ms,
        )?;
        if times.len() != 2 * words.len() {
            return Err(SpeechError::Tokenizer(format!(
                "{} words made {} `<timestamp>` tokens, not two each",
                words.len(),
                times.len()
            )));
        }
        let fixed = fix_timestamps(&times);
        Ok(words
            .into_iter()
            .zip(fixed.as_chunks::<2>().0)
            .map(|(word, &[start, end])| WordTiming {
                word: word.written,
                start: start as f64 / 1000.0,
                end: end as f64 / 1000.0,
            })
            .collect())
    }
}

/// The times (ms) the aligner gives the `<timestamp>` tokens (`token`) of the
/// prompt `ids`, whose audio placeholders take `audio`, before any repair.
pub(crate) fn raw_times(
    model: &mut AsrModel,
    ids: &[u32],
    audio: &Array,
    token: u32,
    segment_ms: f64,
) -> Result<Vec<f64>> {
    let classes = model
        .prompt_logits(ids, audio)?
        .argmax(-1)
        .as_dtype(Dtype::Uint32);
    Ok(ids
        .iter()
        .zip(classes.as_slice::<u32>())
        .filter(|(id, _)| **id == token)
        .map(|(_, &class)| f64::from(class) * segment_ms)
        .collect())
}
