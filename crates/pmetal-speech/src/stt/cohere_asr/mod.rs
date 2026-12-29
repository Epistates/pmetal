//! Speech to text and forced alignment with Cohere Transcribe 2.0
//! (`CohereLabs/cohere-transcribe-2.0` and `cohere-transcribe-2.0-nano`).
//!
//! Architecture:
//! - FastConformer acoustic encoder (8x Conv2d subsampling, RoPE + QK RMSNorm,
//!   Macaron SwiGLU FFNs, depthwise Conv1d + BatchNorm1d)
//! - Transformer decoder (GQA self-attention with RoPE + QK RMSNorm, full-MHA
//!   cross-attention with QK RMSNorm and no RoPE, tied output projection)
//! - Built-in Float32 dual alignment heads: 80 ms CTC word-timestamp head and
//!   10 ms dilated-Conv1d word-boundary head

pub mod align;
pub mod config;
mod encoder;
pub mod features;

mod alignment_head;
mod decoder;
mod model;

pub use align::{AlignmentResult, UnalignedWord};
pub use config::{
    CohereAlignmentHeadConfig, CohereAsrConfig, CohereDecoderConfig, CohereEncoderConfig,
    CohereFeatureConfig, CohereProcessorConfig,
};

use crate::error::{Result, SpeechError};
use crate::stt::WordTiming;
use crate::stt::qwen3_asr::Transcription;
use align::ChunkAlignmentInputs;
use features::CohereFeatures;
use model::CohereAsrV2Model;
use pmetal_models::loader::load_weights;
use pmetal_runtime::compat::Dtype;
use std::path::Path;
use tokenizers::{DecodeOptions, Tokenizer};

/// Transcript formatting style for Cohere Transcribe 2.0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptMode {
    /// Keep spoken disfluencies such as fillers and repetitions.
    #[default]
    Verbatim,
    /// Omit fillers and repetitions (dictation mode).
    Clean,
}

impl TranscriptMode {
    fn token(self) -> &'static str {
        match self {
            Self::Verbatim => "<|verbatim|>",
            Self::Clean => "<|clean|>",
        }
    }
}

/// Options controlling Cohere Transcribe 2.0 inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereTranscribeOptions {
    /// Spoken language as an ISO 639-1 code (`"en"`, `"ja"`, ...) or English
    /// name (`"English"`, `"Japanese"`, ...). `None` enables automatic
    /// language detection (`<|unklang|>`).
    pub language: Option<String>,
    /// Verbatim (default) or clean dictation output.
    pub mode: TranscriptMode,
    /// Include punctuation and capitalization (`<|pnc|>`, default `true`) or
    /// disable them (`<|nopnc|>`).
    pub punctuation: bool,
}

impl Default for CohereTranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            mode: TranscriptMode::Verbatim,
            punctuation: true,
        }
    }
}

/// Supported `(iso_code, english_name)` pairs for Cohere Transcribe 2.0.
pub const COHERE_LANGUAGES: &[(&str, &str)] = &[
    ("ar", "Arabic"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("vi", "Vietnamese"),
    ("zh", "Chinese"),
];

const SUPPORTED_CODES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// A loaded Cohere Transcribe 2.0 model ready for transcription and alignment.
pub struct CohereAsr {
    model: CohereAsrV2Model,
    main_tokenizer: Tokenizer,
    align_tokenizer: Option<Tokenizer>,
    features: CohereFeatures,
    proc_config: CohereProcessorConfig,
    max_length: usize,
    eos_token_id: u32,
}

impl CohereAsr {
    /// Load a Cohere Transcribe 2.0 release from `dir` in the checkpoint's dtype
    /// (with the alignment heads kept in Float32).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_dir_with(dir, None)
    }

    /// Load a Cohere Transcribe 2.0 release from `dir` with encoder & decoder
    /// cast to `dtype` (alignment heads always stay in Float32).
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        Self::from_dir_with(dir, Some(dtype))
    }

    fn from_dir_with(dir: &Path, dtype: Option<Dtype>) -> Result<Self> {
        let config_path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&config_path)
            .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
        let config = CohereAsrConfig::from_json(&config_json)?;

        let proc_path = dir.join("processor_config.json");
        let proc_config = if proc_path.is_file() {
            let proc_json = std::fs::read_to_string(&proc_path)
                .map_err(|e| SpeechError::Config(format!("{}: {e}", proc_path.display())))?;
            CohereProcessorConfig::from_json(&proc_json)?
        } else {
            CohereProcessorConfig::default()
        };

        let gen_path = dir.join("generation_config.json");
        let (max_length, eos_override) = if gen_path.is_file() {
            let gen_json = std::fs::read_to_string(&gen_path)
                .map_err(|e| SpeechError::Config(format!("{}: {e}", gen_path.display())))?;
            let val: serde_json::Value = serde_json::from_str(&gen_json)
                .map_err(|e| SpeechError::Config(format!("{}: {e}", gen_path.display())))?;
            let max_len = val
                .get("max_length")
                .and_then(|v| v.as_u64())
                .map_or(512, |v| v as usize);
            let eos = val
                .get("eos_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            (max_len, eos)
        } else {
            (512, None)
        };

        let tok_path = dir.join("tokenizer.json");
        let main_tokenizer = tokenizers::from_file(&tok_path)
            .map_err(|e| SpeechError::Tokenizer(format!("{}: {e}", tok_path.display())))?;

        let align_tok_path = dir.join("alignment_tokenizer").join("tokenizer.json");
        let align_tokenizer = if align_tok_path.is_file() && config.alignment_head_config.is_some()
        {
            Some(tokenizers::from_file(&align_tok_path).map_err(|e| {
                SpeechError::Tokenizer(format!("{}: {e}", align_tok_path.display()))
            })?)
        } else {
            None
        };

        let features = CohereFeatures::new(proc_config.feature_extractor.clone())?;
        let tensors = load_weights(dir)?;
        let model = CohereAsrV2Model::from_tensors(&config, tensors, dtype)?;
        let eos_token_id = eos_override.unwrap_or(config.eos_token_id);

        Ok(Self {
            model,
            main_tokenizer,
            align_tokenizer,
            features,
            proc_config,
            max_length,
            eos_token_id,
        })
    }

    /// Supported ISO 639-1 language codes.
    pub fn languages(&self) -> &'static [&'static str] {
        SUPPORTED_CODES
    }

    /// Resolve a user-supplied language (ISO code or English name) to its
    /// canonical 2-letter code.
    pub fn resolve_language(&self, asked: &str) -> Result<&'static str> {
        let trimmed = asked.trim();
        for &(code, name) in COHERE_LANGUAGES {
            if code.eq_ignore_ascii_case(trimmed) || name.eq_ignore_ascii_case(trimmed) {
                return Ok(code);
            }
        }
        Err(SpeechError::Request(format!(
            "language `{asked}` is not supported by Cohere Transcribe 2.0 (supported: {})",
            SUPPORTED_CODES.join(", ")
        )))
    }

    /// Whether built-in word alignment is available on this loaded checkpoint.
    pub fn supports_alignment(&self) -> bool {
        self.model.alignment_head.is_some() && self.align_tokenizer.is_some()
    }

    /// Transcribe mono 16 kHz `audio` without word timestamps.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        options: &CohereTranscribeOptions,
    ) -> Result<Transcription> {
        let (transcription, _) = self.transcribe_inner(audio, options, false, false)?;
        Ok(transcription)
    }

    /// Transcribe mono 16 kHz `audio` with 10 ms word-level timestamps from the
    /// built-in CTC + word-boundary alignment heads in a single encoder pass.
    pub fn transcribe_timed(
        &mut self,
        audio: &[f32],
        options: &CohereTranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        let (transcription, words) = self.transcribe_inner(audio, options, true, true)?;
        Ok((transcription, words.unwrap_or_default()))
    }

    /// Transcribe mono 16 kHz `audio` with 80 ms word-level timestamps from the
    /// CTC word-timestamp head alone (skipping the word-boundary head).
    pub fn transcribe_timed_ctc(
        &mut self,
        audio: &[f32],
        options: &CohereTranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        let (transcription, words) = self.transcribe_inner(audio, options, true, false)?;
        Ok((transcription, words.unwrap_or_default()))
    }

    /// Force-align an existing `transcript` to mono 16 kHz `audio` of any length
    /// without running the decoder, returning 10 ms word timestamps.
    pub fn align(
        &mut self,
        audio: &[f32],
        transcript: &str,
        language: Option<&str>,
    ) -> Result<Vec<WordTiming>> {
        Ok(self
            .align_detailed(audio, transcript, language, true)?
            .words)
    }

    /// Detailed forced alignment returning timed words, unaligned words, and
    /// any diagnostic message.
    pub fn align_detailed(
        &mut self,
        audio: &[f32],
        transcript: &str,
        language: Option<&str>,
        use_boundary_head: bool,
    ) -> Result<AlignmentResult> {
        let lang_code = language.map(|l| self.resolve_language(l)).transpose()?;
        let align_tok = self
            .align_tokenizer
            .as_ref()
            .ok_or_else(|| SpeechError::Config("model has no alignment_tokenizer".to_owned()))?;
        let head = self
            .model
            .alignment_head
            .as_ref()
            .ok_or_else(|| SpeechError::Config("model has no alignment_head".to_owned()))?;

        let chunk_ranges = self.features.split_audio_chunks(audio);
        let mut chunk_inputs = Vec::with_capacity(chunk_ranges.len());
        let capture = self.model.encoder_capture_layers(true, use_boundary_head);

        for (start, end) in chunk_ranges {
            let mel = self.features.extract(&audio[start..end])?;
            let mel_frames = mel.dim(1) as usize;
            if mel_frames == 0 {
                continue;
            }
            let enc = self.model.encoder.forward(&mel, &capture);
            let ts_state = enc
                .captured
                .get(&head.word_timestamp_layer)
                .ok_or_else(|| {
                    SpeechError::Runtime(pmetal_runtime::compat::Exception::custom(
                        "missing captured word_timestamp_layer",
                    ))
                })?;
            let ctc_logits = head.ctc.forward(ts_state);
            let boundary_logits = if use_boundary_head {
                let wb_state = enc.captured.get(&head.word_boundary_layer).ok_or_else(|| {
                    SpeechError::Runtime(pmetal_runtime::compat::Exception::custom(
                        "missing captured word_boundary_layer",
                    ))
                })?;
                Some(head.boundary.forward(wb_state, &mel))
            } else {
                None
            };
            chunk_inputs.push(ChunkAlignmentInputs {
                mel_frames,
                ctc_logits,
                boundary_logits,
            });
        }

        align::align_across_chunks(
            transcript,
            lang_code,
            &chunk_inputs,
            &self.main_tokenizer,
            align_tok,
            &self.proc_config,
            self.features.hop_duration(),
        )
    }

    fn transcribe_inner(
        &mut self,
        audio: &[f32],
        options: &CohereTranscribeOptions,
        want_ctc: bool,
        want_boundary: bool,
    ) -> Result<(Transcription, Option<Vec<WordTiming>>)> {
        let lang_code = options
            .language
            .as_deref()
            .map(|l| self.resolve_language(l))
            .transpose()?;

        if want_ctc && !self.supports_alignment() {
            return Err(SpeechError::Config(
                "alignment heads or alignment_tokenizer missing from checkpoint".to_owned(),
            ));
        }

        let prompt_ids = self.prompt_ids(lang_code, options.mode, options.punctuation)?;
        let max_new = self.max_length.saturating_sub(prompt_ids.len()).max(1);
        let chunk_ranges = self.features.split_audio_chunks(audio);
        let capture = self.model.encoder_capture_layers(want_ctc, want_boundary);
        let hop_duration = self.features.hop_duration();

        let mut chunk_texts = Vec::with_capacity(chunk_ranges.len());
        let mut all_words = want_ctc.then(Vec::new);
        let mut offset_s = 0.0f64;

        for (start, end) in chunk_ranges {
            let mel = self.features.extract(&audio[start..end])?;
            let mel_frames = mel.dim(1) as usize;
            if mel_frames == 0 {
                continue;
            }
            let enc = self.model.encoder.forward(&mel, &capture);
            let tokens = self.model.decoder.generate(
                &prompt_ids,
                &enc.last_hidden_state,
                max_new,
                self.eos_token_id,
            )?;
            let text = self
                .main_tokenizer
                .decode(
                    &tokens,
                    &DecodeOptions::default().with_skip_special_tokens(true),
                )
                .map_err(|e| SpeechError::Tokenizer(format!("decode failed: {e}")))?
                .trim()
                .to_owned();

            if let (true, Some(words_acc)) = (want_ctc, all_words.as_mut()) {
                let head = self
                    .model
                    .alignment_head
                    .as_ref()
                    .expect("checked supports_alignment");
                let align_tok = self
                    .align_tokenizer
                    .as_ref()
                    .expect("checked supports_alignment");
                let ts_state = &enc.captured[&head.word_timestamp_layer];
                let ctc_logits = head.ctc.forward(ts_state);
                let boundary_logits = if want_boundary {
                    let wb_state = &enc.captured[&head.word_boundary_layer];
                    Some(head.boundary.forward(wb_state, &mel))
                } else {
                    None
                };
                let chunk_in = ChunkAlignmentInputs {
                    mel_frames,
                    ctc_logits,
                    boundary_logits,
                };
                let (timed, _, _) = align::align_single_chunk(
                    &text,
                    lang_code,
                    &chunk_in,
                    &self.main_tokenizer,
                    align_tok,
                    &self.proc_config,
                    hop_duration,
                )?;
                words_acc.extend(align::shift_chunk_words(timed, offset_s));
            }

            offset_s += mel_frames as f64 * hop_duration;
            chunk_texts.push(text);
        }

        let joined = reassemble_chunks(&chunk_texts, lang_code);
        let transcription = Transcription {
            text: joined,
            language: lang_code.map(str::to_owned),
        };
        Ok((transcription, all_words))
    }

    fn prompt_ids(
        &self,
        lang_code: Option<&str>,
        mode: TranscriptMode,
        punctuation: bool,
    ) -> Result<Vec<u32>> {
        let lookup = |tok: &str| -> Result<u32> {
            self.main_tokenizer.token_to_id(tok).ok_or_else(|| {
                SpeechError::Tokenizer(format!("tokenizer missing required token `{tok}`"))
            })
        };
        let pnc_tok = if punctuation { "<|pnc|>" } else { "<|nopnc|>" };
        let lang_tok = match lang_code {
            Some(code) => format!("<|{code}|>"),
            None => "<|unklang|>".to_owned(),
        };
        Ok(vec![
            self.model.config.decoder_start_token_id,
            lookup("<|startofcontext|>")?,
            lookup("<|startoftranscript|>")?,
            lookup(pnc_tok)?,
            lookup(mode.token())?,
            lookup(&lang_tok)?,
        ])
    }
}

fn reassemble_chunks(chunks: &[String], lang_code: Option<&str>) -> String {
    let non_empty: Vec<&str> = chunks
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.is_empty() {
        return String::new();
    }
    let unspaced = non_empty.concat();
    let no_space = matches!(lang_code, Some("ja" | "zh"))
        || (lang_code.is_none() && align::is_chinese_or_japanese_script(&unspaced));
    if no_space {
        unspaced
    } else {
        non_empty.join(" ")
    }
}

#[cfg(test)]
mod tests;
