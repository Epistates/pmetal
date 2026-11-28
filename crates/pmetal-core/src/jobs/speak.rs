//! `pmetal speak` — text to speech with a Qwen3-TTS model.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal speak`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Speak", subcommand = "speak")]
#[serde(rename_all = "snake_case")]
pub struct SpeakSpec {
    #[job(
        label = "Speech Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        help = "A Qwen3-TTS model: CustomVoice (named speakers), VoiceDesign (a voice described in words) or Base (a voice cloned from a recording)",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Text",
        group = "Input",
        argv = "--text",
        help = "The words to speak",
        required
    )]
    #[serde(default)]
    pub text: String,

    #[job(
        label = "Voice",
        group = "Voice",
        argv = "--voice",
        help = "A CustomVoice model's speaker (aiden, dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu, vivian); a VoiceDesign or Base model takes none"
    )]
    #[serde(default)]
    pub voice: Option<String>,

    #[job(
        label = "Instructions",
        group = "Voice",
        argv = "--instructions",
        help = "How to say it, in plain words (\"quietly, almost a whisper\"); for a VoiceDesign model, the voice itself. The 0.6B and Base models read none"
    )]
    #[serde(default)]
    pub instructions: Option<String>,

    #[job(
        label = "Recording to Clone",
        group = "Voice",
        argv = "--reference",
        kind = "path",
        help = "For a Base model: a few seconds of the voice to clone (WAV, FLAC, MP3, M4A, ...)"
    )]
    #[serde(default)]
    pub reference: Option<String>,

    #[job(
        label = "Recording's Transcript",
        group = "Voice",
        argv = "--reference-text",
        help = "What the recording says; with it the model reads the recording too, and continues the voice more closely"
    )]
    #[serde(default)]
    pub reference_text: Option<String>,

    #[job(
        label = "Language",
        group = "Voice",
        argv = "--language",
        default = "auto",
        help = "A language name (english, chinese, japanese, ...), or auto to let the model tell"
    )]
    #[serde(default = "default_language")]
    pub language: String,

    #[job(
        label = "Output WAV",
        group = "Output",
        argv = "--output",
        kind = "path",
        help = "The 16-bit mono WAV file to write, at 24 kHz",
        required
    )]
    #[serde(default)]
    pub output: String,

    #[job(
        label = "Seed",
        group = "Sampling",
        argv = "--seed",
        default_int = 1,
        help = "The take: the same seed reads the line the same way, another reads it anew"
    )]
    #[serde(default = "default_seed")]
    pub seed: u64,

    #[job(
        label = "Temperature",
        group = "Sampling",
        argv = "--temperature",
        min = 0.0,
        max = 2.0,
        help = "Default: the model's (0.9); 0 draws greedily"
    )]
    #[serde(default)]
    pub temperature: Option<f32>,

    #[job(
        label = "Top-k",
        group = "Sampling",
        argv = "--top-k",
        min = 0,
        max = 1_000_000,
        help = "Default: the model's (50)"
    )]
    #[serde(default)]
    pub top_k: Option<usize>,

    #[job(
        label = "Top-p",
        group = "Sampling",
        argv = "--top-p",
        min = 0.0,
        max = 1.0,
        help = "Default: the model's (1)"
    )]
    #[serde(default)]
    pub top_p: Option<f32>,

    #[job(
        label = "Repetition Penalty",
        group = "Sampling",
        argv = "--repetition-penalty",
        min = 0.0,
        max = 10.0,
        help = "Default: the model's (1.05)"
    )]
    #[serde(default)]
    pub repetition_penalty: Option<f32>,

    #[job(
        label = "Max Frames",
        group = "Sampling",
        argv = "--max-frames",
        min = 1,
        max = 65536,
        help = "Maximum 12.5 Hz speech frames to synthesize (default: 8192)"
    )]
    #[serde(default)]
    pub max_frames: Option<usize>,

    #[job(
        label = "Text Input Mode",
        group = "Sampling",
        argv = "--text-input",
        kind = "enum",
        enum_options = ["prompt", "interleaved"],
        help = "How text tokens are fed to the talker: whole text in the prompt (prompt) or one token per frame (interleaved); default depends on the model kind"
    )]
    #[serde(default)]
    pub text_input: Option<String>,
}

fn default_language() -> String {
    "auto".to_owned()
}

fn default_seed() -> u64 {
    1
}

impl Default for SpeakSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            text: String::new(),
            voice: None,
            instructions: None,
            reference: None,
            reference_text: None,
            language: default_language(),
            output: String::new(),
            seed: default_seed(),
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_frames: None,
            text_input: None,
        }
    }
}

impl SpeakSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        for field in [
            &mut self.voice,
            &mut self.instructions,
            &mut self.reference,
            &mut self.reference_text,
        ] {
            if field.as_deref().is_some_and(|v| v.trim().is_empty()) {
                *field = None;
            }
        }
        if self.text.trim().is_empty() && !errs.iter().any(|e| e.field == "text") {
            errs.push(FieldError::new("text", "--text is empty"));
        }
        if self.reference_text.is_some() && self.reference.is_none() {
            errs.push(FieldError::new(
                "reference_text",
                "--reference-text is what --reference says; give the recording too",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_required_fields_are_named_and_empty_options_dropped() {
        let errors = SpeakSpec::default().validate_descriptors();
        let fields: Vec<_> = errors.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["model", "text", "output"]);

        let mut spec = SpeakSpec {
            model: "m".into(),
            text: "Hello.".into(),
            output: "out.wav".into(),
            voice: Some(" ".into()),
            ..SpeakSpec::default()
        };
        spec.normalize().expect("valid");
        assert_eq!(spec.voice, None);

        spec.reference_text = Some("Hello.".into());
        let errors = spec
            .normalize()
            .expect_err("a transcript without its recording");
        assert_eq!(errors[0].field, "reference_text");
    }
}
