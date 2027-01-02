//! `pmetal transcribe` — speech to text with a Qwen3-ASR model.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal transcribe`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Transcribe", subcommand = "transcribe")]
#[serde(rename_all = "snake_case")]
pub struct TranscribeSpec {
    #[job(
        label = "Transcription Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "asr",
        help = "An ASR model (CohereLabs/cohere-transcribe-2.0-nano, mlx-community/Qwen3-ASR-1.7B-8bit, Whisper, FishOmni)",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Use Epichord",
        group = "Model",
        argv = "--epichord",
        flag,
        default_bool = false,
        help = "Use Epichord for Cohere Transcribe 2.0 recognition"
    )]
    #[serde(default)]
    pub epichord: bool,

    #[job(
        label = "Recording",
        group = "Input",
        argv = "--input",
        kind = "path",
        widget = "audio_file",
        help = "The recording: WAV, FLAC, MP3, AAC or ALAC in M4A or MP4, Opus in Ogg, AIFF or CAF, at any rate",
        required
    )]
    #[serde(default)]
    pub input: String,

    #[job(
        label = "Language",
        group = "Input",
        argv = "--language",
        help = "The language spoken, as an ISO 639 code (en) or by name (English); left out, the model tells"
    )]
    #[serde(default)]
    pub language: Option<String>,

    #[job(
        label = "Likely Words",
        group = "Input",
        argv = "--prompt",
        widget = "textarea",
        visible_when = "epichord != true && model.supports_prompt",
        help = "Words or instructions the recording is likely to hold (Qwen3-ASR / FishOmni)"
    )]
    #[serde(default)]
    pub prompt: Option<String>,

    #[job(
        label = "Word Aligner",
        group = "Model",
        argv = "--aligner",
        kind = "model_picker",
        accepts = "aligner",
        visible_when = "epichord != true && model.supports_aligner",
        help = "A Qwen3-ForcedAligner model, to time each word (Qwen/Qwen3-ForcedAligner-0.6B)"
    )]
    #[serde(default)]
    pub aligner: Option<String>,

    #[job(
        label = "Dictation Mode",
        group = "Input",
        argv = "--mode",
        kind = "enum",
        enum_options = ["verbatim", "clean"],
        visible_when = "epichord || model.supports_dictation_mode",
        help = "Cohere Transcribe 2.0 formatting: verbatim keeps fillers/disfluencies, clean omits them"
    )]
    #[serde(default)]
    pub mode: Option<String>,

    #[job(
        label = "Disable Punctuation",
        group = "Input",
        argv = "--no-punctuation",
        flag,
        default_bool = false,
        visible_when = "epichord != true && model.supports_dictation_mode",
        help = "Cohere Transcribe 2.0: emit unpunctuated lowercase text"
    )]
    #[serde(default)]
    pub no_punctuation: bool,

    #[job(
        label = "Format",
        group = "Output",
        argv = "--format",
        kind = "enum",
        enum_options = ["text", "json"],
        default = "text",
        help = "text: the transcript alone; json: the text, the language and, with an aligner or native alignment, each word's start and end in seconds"
    )]
    #[serde(default = "default_format")]
    pub format: String,

    #[job(
        label = "Output File",
        group = "Output",
        argv = "--output",
        kind = "path",
        help = "Where to write the transcript; left out, it is printed"
    )]
    #[serde(default)]
    pub output: Option<String>,
}

fn default_format() -> String {
    "text".to_owned()
}

impl Default for TranscribeSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            epichord: false,
            input: String::new(),
            language: None,
            prompt: None,
            aligner: None,
            mode: None,
            no_punctuation: false,
            format: default_format(),
            output: None,
        }
    }
}

impl TranscribeSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        for field in [
            &mut self.language,
            &mut self.prompt,
            &mut self.aligner,
            &mut self.mode,
            &mut self.output,
        ] {
            if field.as_deref().is_some_and(|v| v.trim().is_empty()) {
                *field = None;
            }
        }
        if self.format.is_empty() {
            self.format = default_format();
        }
        let mut errs = self.validate_descriptors();
        if self.epichord && (self.prompt.is_some() || self.aligner.is_some() || self.no_punctuation)
        {
            errs.push(FieldError::new("epichord", "Epichord uses native alignment and punctuation. Remove prompt, aligner and no-punctuation options."));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epichord_accepts_clean_timed_speech_but_not_an_external_aligner() {
        let mut spec = TranscribeSpec {
            model: "CohereLabs/cohere-transcribe-2.0-nano".into(),
            epichord: true,
            input: "clip.wav".into(),
            mode: Some("clean".into()),
            format: "json".into(),
            ..Default::default()
        };
        spec.normalize().unwrap();
        assert!(spec.to_argv().iter().any(|arg| arg == "--epichord"));
        spec.aligner = Some("aligner".into());
        assert_eq!(spec.normalize().unwrap_err()[0].field, "epichord");
    }

    #[test]
    fn the_required_fields_are_named_and_the_format_checked() {
        let mut spec = TranscribeSpec::default();
        let errors = spec.normalize().expect_err("empty");
        let fields: Vec<_> = errors.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["model", "input"]);

        let mut spec = TranscribeSpec {
            model: "m".into(),
            input: "note.m4a".into(),
            format: "srt".into(),
            ..TranscribeSpec::default()
        };
        let errors = spec.normalize().expect_err("srt is not a format");
        assert_eq!(errors[0].field, "format");
        spec.format = "json".into();
        spec.normalize().expect("valid");
    }
}
