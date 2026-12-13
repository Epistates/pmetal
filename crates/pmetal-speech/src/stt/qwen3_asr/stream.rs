//! Transcription as the audio arrives, as the reference's vLLM backend
//! streams it: every couple of seconds of new audio, everything heard so far
//! is transcribed again, the model continuing from the last transcript minus
//! its last few tokens, which the new audio may change.
//!
//! Unlike the reference, a stream does not encode and read everything again
//! each time. The encoder attends within windows of 8 s, so once a window's
//! audio is all heard its encoding can no longer change; the stream keeps
//! those encodings, and the decoder's cache through them, and each update
//! encodes and reads only the audio since. What still grows is the
//! transcript the model continues from, so a long stream is also closed off
//! in segments at a pause (after a minute by default), each segment's last
//! transcript kept as it stands.

use super::{Qwen3Asr, SAMPLE_RATE, TranscribeOptions, Transcription};
use crate::error::{Result, SpeechError};
use crate::stt::LogMel;
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, ops};

/// How far the clip's log-mel maximum may rise before what is settled is
/// encoded anew (log10 units): the features are floored at 8 below it.
const TOP_TOLERANCE: f32 = 1e-4;

/// Seconds past `segment_seconds` a segment waits for a pause before it is
/// closed anyway, where the audio has reached.
const MAX_SEGMENT_WAIT: f64 = 30.0;

/// A tail at the end of a stream quieter than this share of the last
/// segment's level is silence.
const SILENCE: f64 = 0.1;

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
    /// Seconds after which the stream closes its segment at the next pause
    /// (or, finding none in 30 s more, where the audio has reached), keeping
    /// the segment's transcript and starting the next from scratch. `None`
    /// never does, as the reference does not.
    pub segment_seconds: Option<f64>,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            transcribe: TranscribeOptions::default(),
            chunk_seconds: 2.0,
            unfixed_chunks: 2,
            unfixed_tokens: 5,
            segment_seconds: Some(60.0),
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
    settled: Settled,
    /// The finished segments' transcripts.
    segments: Vec<Transcription>,
    /// Samples of the finished segments.
    cut_samples: usize,
    /// The current segment's newest transcript.
    current: Transcription,
    /// How loud the last finished segment was (mean magnitude), against which
    /// a short tail at the end of the stream is silence or speech.
    last_level: f64,
}

/// What a stream keeps of the audio no more audio can change: the encoder's
/// output for its finished windows, and the decoder's cache through them.
#[derive(Debug, Clone, Default)]
struct Settled {
    /// The clip's log-mel maximum everything was encoded under. A louder
    /// moment raises every feature's floor, and all is encoded anew.
    top: Option<f32>,
    /// Mel frames of the finished windows.
    frames: usize,
    /// The encoder's output for them, `[tokens, hidden]`.
    audio: Option<Array>,
    /// The decoder's cache through the prompt's head and the first
    /// `cached` of those tokens.
    cache: Option<KVCache>,
    cached: usize,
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
        let empty = Transcription {
            text: String::new(),
            language: language.clone(),
        };
        Ok(TranscriptStream {
            transcript: empty.clone(),
            current: empty,
            options,
            language,
            chunk_samples,
            pending: Vec::new(),
            heard: Vec::new(),
            updates: 0,
            tokens: Vec::new(),
            settled: Settled::default(),
            segments: Vec::new(),
            cut_samples: 0,
            last_level: 0.0,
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
            if let Some(seconds) = self.options.segment_seconds {
                let rate = f64::from(SAMPLE_RATE);
                let heard = self.heard.len() as f64;
                // The newest transcript covers the segment, best to a pause.
                if heard > seconds * rate
                    && (self.ends_quietly() || heard > (seconds + MAX_SEGMENT_WAIT) * rate)
                {
                    self.close_segment();
                }
            }
            updated = true;
        }
        Ok(updated.then_some(&self.transcript))
    }

    /// The end of the stream: the audio short of a chunk is transcribed with
    /// the rest, and the final transcript returned.
    pub fn finish(&mut self, asr: &mut Qwen3Asr) -> Result<&Transcription> {
        if self.pending.is_empty() {
            return Ok(&self.transcript);
        }
        self.heard.append(&mut self.pending);
        let rate = SAMPLE_RATE as usize;
        let silent = !self.segments.is_empty()
            && self.heard.len() < 2 * rate
            && super::chunks::mean_level(&self.heard) < SILENCE * self.last_level;
        if silent {
            // The silence after the last words, which a forced language
            // would make the model put words to.
            self.cut_samples += self.heard.len();
            self.heard.clear();
        } else {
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
        (self.cut_samples + self.heard.len()) as f64 / f64::from(SAMPLE_RATE)
    }

    /// Whether the audio heard ends in a pause: its last 300 ms no louder
    /// than twice the quietest 100 ms of its last 5 seconds, or than a tenth
    /// of those seconds' level.
    fn ends_quietly(&self) -> bool {
        let rate = SAMPLE_RATE as usize;
        let len = self.heard.len();
        let Some(quiet) =
            super::chunks::quietest(&self.heard, len.saturating_sub(5 * rate)..len, rate)
        else {
            return false;
        };
        let around =
            |at: usize, half: usize| &self.heard[at.saturating_sub(half)..(at + half).min(len)];
        let floor = super::chunks::mean_level(around(quiet, rate / 20));
        let tail = super::chunks::mean_level(&self.heard[len.saturating_sub(3 * rate / 10)..]);
        let level = super::chunks::mean_level(&self.heard[len.saturating_sub(5 * rate)..]);
        tail <= (2.0 * floor).max(SILENCE * level) + 1e-4
    }

    /// Close the current segment with its newest transcript, which covers
    /// all of it, and start the next afresh.
    fn close_segment(&mut self) {
        let current = std::mem::replace(
            &mut self.current,
            Transcription {
                text: String::new(),
                language: self.language.clone(),
            },
        );
        self.segments.push(current);
        self.last_level = super::chunks::mean_level(&self.heard);
        self.cut_samples += self.heard.len();
        self.heard.clear();
        self.restart();
    }

    /// A new segment: nothing settled or transcribed yet.
    fn restart(&mut self) {
        self.settled = Settled::default();
        self.tokens.clear();
        self.updates = 0;
        self.current = Transcription {
            text: String::new(),
            language: self.language.clone(),
        };
        self.transcript = self.joined(None);
    }

    /// The finished segments' transcripts and `current`'s, as one.
    fn joined(&self, current: Option<&Transcription>) -> Transcription {
        let all: Vec<&Transcription> = self.segments.iter().chain(current).collect();
        let texts: Vec<String> = all.iter().map(|t| t.text.clone()).collect();
        let languages: Vec<Option<String>> = all.iter().map(|t| t.language.clone()).collect();
        Transcription {
            text: super::chunks::join(&texts),
            language: super::chunks::merge_languages(&languages).or_else(|| self.language.clone()),
        }
    }

    /// Transcribe everything heard, continuing from the last transcript minus
    /// its unfixed tokens (none for the first few transcripts): encode the
    /// audio since the settled windows, read it and the rest of the prompt
    /// after the decoder's settled state, and settle the windows now heard
    /// in full.
    fn update(&mut self, asr: &mut Qwen3Asr) -> Result<()> {
        if self.heard.len() <= 200 {
            return Ok(());
        }
        let waveform = Array::from_f32_slice(&self.heard, &[self.heard.len() as i32]);
        let log = asr.front_end.log_mel(&waveform)?;
        let frames = log.dim(1) as usize;
        if frames <= self.settled.frames {
            return Ok(());
        }
        let top = log.max(None).item_f32();
        match self.settled.top {
            Some(kept) if top <= kept + TOP_TOLERANCE => {}
            _ => {
                self.settled = Settled {
                    top: Some(top),
                    ..Settled::default()
                }
            }
        }
        let top = Array::from_f32(self.settled.top.unwrap_or(top));

        // The audio since the settled windows, encoded alone: windows start
        // at the same frames as they would in the whole clip.
        let open = ops::slice_axis(&log, 1, self.settled.frames as i32, frames as i32);
        let open = asr.model.encode(&LogMel::normalize(&open, &top))?;
        let settled_tokens = self.settled.audio.as_ref().map_or(0, |a| a.dim(0) as usize);
        let audio_tokens = settled_tokens + open.dim(0) as usize;

        let context = self.options.transcribe.context.as_deref();
        let ids = asr.prompt_ids(audio_tokens, context, self.language.as_deref())?;
        let audio_token = asr.model.config.thinker_config.audio_token_id;
        let head_len = ids
            .iter()
            .position(|&t| t == audio_token)
            .ok_or_else(|| SpeechError::Tokenizer("the prompt has no audio placeholder".into()))?;
        let (head, tail) = (&ids[..head_len], &ids[head_len + audio_tokens..]);

        // The decoder's state through the prompt's head and the settled audio.
        let (config, dtype) = (&asr.model.config, asr.model.dtype);
        let thinker = &mut asr.model.weights.thinker;
        let cache = match &mut self.settled.cache {
            Some(cache) => cache,
            empty => {
                // As long as the model reads: the cache grows as the stream does.
                let reach = config.thinker_config.text_config.max_position_embeddings as usize;
                let mut cache = thinker.new_cache(config, reach, dtype);
                thinker.hidden(&thinker.embed_ids(head), &mut cache, None, None)?;
                self.settled.cached = 0;
                empty.insert(cache)
            }
        };
        if let Some(audio) = &self.settled.audio
            && self.settled.cached < settled_tokens
        {
            let new = ops::slice_axis(audio, 0, self.settled.cached as i32, settled_tokens as i32)
                .as_dtype(dtype)
                .reshape(&[1, -1, audio.dim(1)]);
            thinker.hidden(&new, cache, None, None)?;
            self.settled.cached = settled_tokens;
        }

        // This transcript: the open audio, the prompt's tail and the kept
        // tokens, read after a copy of that state.
        let kept = if self.updates < self.options.unfixed_chunks {
            0
        } else {
            self.fixed_tokens(asr)?
        };
        let rest: Vec<u32> = tail.iter().chain(&self.tokens[..kept]).copied().collect();
        let thinker = &asr.model.weights.thinker;
        let embeds = ops::concatenate_axis(
            &[
                &open.as_dtype(dtype).reshape(&[1, -1, open.dim(1)]),
                &thinker.embed_ids(&rest),
            ],
            1,
        );
        let mut cache = self
            .settled
            .cache
            .clone()
            .expect("the settled state was just made");
        // A transcript runs well under 20 tokens a second.
        let budget = 32 + self.heard.len() / (SAMPLE_RATE as usize / 20);
        let max_new = budget.saturating_sub(kept).max(32);
        let generated = asr
            .model
            .generate_from(&mut cache, &embeds, max_new, &asr.stop)?;
        self.tokens.truncate(kept);
        self.tokens.extend(generated);
        self.current = asr.chunk_transcript(&self.tokens, self.language.as_deref())?;
        self.transcript = self.joined(Some(&self.current));
        self.updates += 1;

        // Settle the windows whose every frame is final.
        let a = &asr.model.config.thinker_config.audio_config;
        let window_frames = (a.chunk_frames() * (a.n_window_infer / a.chunk_frames())) as usize;
        let window_tokens = a.window_tokens() as usize;
        let final_frames = LogMel::final_frames(self.heard.len()).min(frames);
        let windows = final_frames.saturating_sub(self.settled.frames) / window_frames;
        if windows > 0 {
            let newly = ops::slice_axis(&open, 0, 0, (windows * window_tokens) as i32);
            self.settled.audio = Some(match &self.settled.audio {
                Some(audio) => ops::concatenate_axis(&[audio, &newly], 0),
                None => newly,
            });
            self.settled.frames += windows * window_frames;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_stream(chunk_seconds: f64, segment_seconds: Option<f64>) -> TranscriptStream {
        let empty = Transcription {
            text: String::new(),
            language: Some("English".into()),
        };
        TranscriptStream {
            options: StreamOptions {
                chunk_seconds,
                segment_seconds,
                ..StreamOptions::default()
            },
            language: Some("English".into()),
            chunk_samples: (chunk_seconds * f64::from(SAMPLE_RATE)).round() as usize,
            pending: Vec::new(),
            heard: Vec::new(),
            updates: 0,
            tokens: Vec::new(),
            transcript: empty.clone(),
            settled: Settled::default(),
            segments: Vec::new(),
            cut_samples: 0,
            current: empty,
            last_level: 0.0,
        }
    }

    #[test]
    fn stream_options_defaults_and_seconds_tracking() {
        let opts = StreamOptions::default();
        assert_eq!(opts.chunk_seconds, 2.0);
        assert_eq!(opts.unfixed_chunks, 2);
        assert_eq!(opts.unfixed_tokens, 5);
        assert_eq!(opts.segment_seconds, Some(60.0));

        let mut stream = empty_stream(2.0, Some(60.0));
        assert_eq!(stream.seconds(), 0.0);
        stream.cut_samples = SAMPLE_RATE as usize * 3;
        stream.heard = vec![0.1; SAMPLE_RATE as usize / 2];
        assert!((stream.seconds() - 3.5).abs() < 1e-6);
    }

    #[test]
    fn ends_quietly_distinguishes_trailing_pause_from_speech() {
        let rate = SAMPLE_RATE as usize;
        let mut quiet_tail = empty_stream(2.0, Some(60.0));
        quiet_tail.heard = vec![0.5; 5 * rate];
        quiet_tail.heard[5 * rate - 3 * rate / 10..].fill(0.0);
        assert!(quiet_tail.ends_quietly());

        let mut loud_tail = empty_stream(2.0, Some(60.0));
        loud_tail.heard = vec![0.05; 5 * rate];
        loud_tail.heard[4 * rate..].fill(0.8);
        assert!(!loud_tail.ends_quietly());
    }

    #[test]
    fn close_segment_archives_transcript_and_resets_cursor() {
        let mut stream = empty_stream(2.0, Some(60.0));
        stream.heard = vec![0.25; SAMPLE_RATE as usize * 2];
        stream.current = Transcription {
            text: "First sentence.".into(),
            language: Some("English".into()),
        };
        stream.tokens = vec![1, 2, 3];
        stream.updates = 2;

        stream.close_segment();

        assert_eq!(stream.segments.len(), 1);
        assert_eq!(stream.segments[0].text, "First sentence.");
        assert_eq!(stream.cut_samples, SAMPLE_RATE as usize * 2);
        assert!(stream.heard.is_empty());
        assert!(stream.tokens.is_empty());
        assert_eq!(stream.updates, 0);
        assert_eq!(stream.transcript().text, "First sentence.");
    }
}
