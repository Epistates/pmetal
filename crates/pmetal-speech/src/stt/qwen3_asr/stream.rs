//! Transcription as the audio arrives, as the reference's vLLM backend
//! streams it: every couple of seconds of new audio, everything heard so far
//! is transcribed again, the model continuing from the last transcript minus
//! its last few tokens, which the new audio may change.

use super::{Qwen3Asr, SAMPLE_RATE, TranscribeOptions, Transcription};
use crate::error::{Result, SpeechError};

/// How a [`TranscriptStream`] transcribes as the audio arrives. The defaults
/// are the reference's.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamOptions {
    /// The language and the likely words, as for a whole recording.
    pub transcribe: TranscribeOptions,
    /// Seconds of new audio between transcripts.
    pub chunk_seconds: f64,
    /// Transcripts made from scratch before the model continues from the
    /// last one: the first seconds of a stream say little.
    pub unfixed_chunks: usize,
    /// Tokens of the last transcript taken back each time, which the new
    /// audio may change.
    pub unfixed_tokens: usize,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            transcribe: TranscribeOptions::default(),
            chunk_seconds: 2.0,
            unfixed_chunks: 2,
            unfixed_tokens: 5,
        }
    }
}

/// A transcript kept up to date as audio arrives: from
/// [`Qwen3Asr::stream`], fed by [`push`](Self::push) and closed by
/// [`finish`](Self::finish). The model is passed to each call, so one model
/// serves any number of streams in turn.
#[derive(Debug, Clone)]
pub struct TranscriptStream {
    options: StreamOptions,
    /// The model's name for the language, if one was given.
    language: Option<String>,
    chunk_samples: usize,
    /// Audio not yet transcribed: less than a chunk.
    pending: Vec<f32>,
    /// Everything transcribed so far.
    heard: Vec<f32>,
    /// Transcripts made.
    updates: usize,
    /// The last transcript's tokens, as the model generated them (the
    /// language tag included when the model named it).
    tokens: Vec<u32>,
    transcript: Transcription,
}

impl Qwen3Asr {
    /// Start a stream of 16 kHz mono audio (see [`TranscriptStream`]).
    pub fn stream(&self, options: StreamOptions) -> Result<TranscriptStream> {
        if !(options.chunk_seconds > 0.0 && options.chunk_seconds.is_finite()) {
            return Err(SpeechError::Request(format!(
                "a stream's chunks run a positive number of seconds, not {}",
                options.chunk_seconds
            )));
        }
        let language = options
            .transcribe
            .language
            .as_deref()
            .map(|asked| self.language(asked))
            .transpose()?;
        let chunk_samples =
            ((options.chunk_seconds * f64::from(SAMPLE_RATE)).round() as usize).max(1);
        Ok(TranscriptStream {
            transcript: Transcription {
                text: String::new(),
                language: language.clone(),
            },
            options,
            language,
            chunk_samples,
            pending: Vec::new(),
            heard: Vec::new(),
            updates: 0,
            tokens: Vec::new(),
        })
    }
}

impl TranscriptStream {
    /// Hear more mono 16 kHz `audio`. Each time a chunk's worth has arrived,
    /// `asr` transcribes everything heard so far; the newest transcript is
    /// returned, or `None` when no chunk was complete.
    pub fn push(&mut self, asr: &mut Qwen3Asr, audio: &[f32]) -> Result<Option<&Transcription>> {
        self.pending.extend_from_slice(audio);
        let mut updated = false;
        while self.pending.len() >= self.chunk_samples {
            self.heard.extend(self.pending.drain(..self.chunk_samples));
            self.update(asr)?;
            updated = true;
        }
        Ok(updated.then_some(&self.transcript))
    }

    /// The end of the stream: the audio short of a chunk is transcribed with
    /// the rest, and the final transcript returned.
    pub fn finish(&mut self, asr: &mut Qwen3Asr) -> Result<&Transcription> {
        if !self.pending.is_empty() {
            self.heard.append(&mut self.pending);
            self.update(asr)?;
        }
        Ok(&self.transcript)
    }

    /// The newest transcript.
    pub fn transcript(&self) -> &Transcription {
        &self.transcript
    }

    /// Seconds of audio transcribed so far.
    pub fn seconds(&self) -> f64 {
        self.heard.len() as f64 / f64::from(SAMPLE_RATE)
    }

    /// Transcribe everything heard, continuing from the last transcript minus
    /// its unfixed tokens (none for the first few transcripts).
    fn update(&mut self, asr: &mut Qwen3Asr) -> Result<()> {
        let context = self.options.transcribe.context.as_deref();
        let Some(mut prompt) = asr.chunk_prompt(&self.heard, context, self.language.as_deref())?
        else {
            return Ok(());
        };
        let kept = if self.updates < self.options.unfixed_chunks {
            0
        } else {
            self.fixed_tokens(asr)?
        };
        let prefix = &self.tokens[..kept];
        prompt.ids.extend_from_slice(prefix);
        let max_new = prompt.max_new.saturating_sub(kept).max(32);
        let generated = asr
            .model
            .generate(&prompt.ids, &prompt.audio, max_new, &asr.stop)?;
        self.tokens.truncate(kept);
        self.tokens.extend(generated);
        self.transcript = asr.chunk_transcript(&self.tokens, self.language.as_deref())?;
        self.updates += 1;
        Ok(())
    }

    /// How many of the last transcript's tokens stand: all but the unfixed
    /// ones, and fewer while the rest would end inside a character (a
    /// multi-byte character split across tokens).
    fn fixed_tokens(&self, asr: &Qwen3Asr) -> Result<usize> {
        let mut back = self.options.unfixed_tokens;
        loop {
            let kept = self.tokens.len().saturating_sub(back);
            if kept == 0
                || !asr
                    .tokenizer
                    .decode(&self.tokens[..kept])?
                    .contains('\u{FFFD}')
            {
                return Ok(kept);
            }
            back += 1;
        }
    }
}
