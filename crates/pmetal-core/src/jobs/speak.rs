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
        accepts = "tts",
        help = "A Qwen3-TTS (CustomVoice / VoiceDesign / Base) or Kokoro-82M model",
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
        help = "Use Epichord for Kokoro-82M synthesis"
    )]
    #[serde(default)]
    pub epichord: bool,

    #[job(
        label = "Text",
        group = "Input",
        argv = "--text",
        widget = "textarea",
        help = "The words to speak",
        required
    )]
    #[serde(default)]
    pub text: String,

    #[job(
        label = "Voice",
        group = "Voice",
        argv = "--voice",
        visible_when = "epichord || model.takes_voice",
        help = "Named speaker (CustomVoice or Kokoro voices/*.safetensors)"
    )]
    #[serde(default)]
    pub voice: Option<String>,

    #[job(
        label = "Speed",
        group = "Voice",
        argv = "--speed",
        min = 0.25,
        max = 4.0,
        visible_when = "epichord || model.takes_speed",
        help = "Playback tempo multiplier for Kokoro TTS (0.25 to 4.0, default 1.0)"
    )]
    #[serde(default)]
    pub speed: Option<f32>,

    #[job(
        label = "Instructions",
        group = "Voice",
        argv = "--instructions",
        widget = "textarea",
        visible_when = "epichord != true && model.takes_instructions",
        help = "How to say it, in plain words (\"quietly, almost a whisper\"); for VoiceDesign, the voice description itself"
    )]
    #[serde(default)]
    pub instructions: Option<String>,

    #[job(
        label = "Recording to Clone",
        group = "Voice",
        argv = "--reference",
        kind = "path",
        widget = "audio_file",
        visible_when = "epichord != true && model.takes_reference",
        help = "For a Base model: a few seconds of the voice to clone (WAV, FLAC, MP3, M4A, ...)"
    )]
    #[serde(default)]
    pub reference: Option<String>,

    #[job(
        label = "Recording's Transcript",
        group = "Voice",
        argv = "--reference-text",
        widget = "textarea",
        visible_when = "epichord != true && model.takes_reference",
        help = "What the recording says; with it the model reads the recording too, and continues the voice more closely"
    )]
    #[serde(default)]
    pub reference_text: Option<String>,

    #[job(
        label = "Language",
        group = "Voice",
        argv = "--language",
        default = "auto",
        visible_when = "epichord != true && model.takes_tts_language",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
        visible_when = "epichord != true && model.takes_tts_sampling",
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
            epichord: false,
            text: String::new(),
            voice: None,
            speed: None,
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
        if self.epichord
            && (self.instructions.is_some()
                || self.reference.is_some()
                || self.language != "auto"
                || self.temperature.is_some()
                || self.top_k.is_some()
                || self.top_p.is_some()
                || self.repetition_penalty.is_some()
                || self.max_frames.is_some()
                || self.text_input.is_some()
                || self.seed != default_seed())
        {
            errs.push(FieldError::new(
                "epichord",
                "Epichord supports Kokoro voice and speed only. Reset Qwen3-TTS options.",
            ));
        }
        if self.epichord && self.speed.is_some_and(|s| !(0.5..=2.0).contains(&s)) {
            errs.push(FieldError::new(
                "speed",
                "Epichord speed must be between 0.5 and 2.0",
            ));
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
    fn epichord_is_opt_in_and_rejects_cloning() {
        let mut spec = SpeakSpec {
            model: "hexgrad/Kokoro-82M".into(),
            text: "Hello.".into(),
            output: "speech.wav".into(),
            voice: Some("af_heart".into()),
            speed: Some(1.1),
            ..Default::default()
        };
        assert!(!spec.to_argv().iter().any(|arg| arg == "--epichord"));
        spec.epichord = true;
        spec.normalize().unwrap();
        spec.speed = Some(3.0);
        assert_eq!(spec.normalize().unwrap_err()[0].field, "speed");
        spec.speed = None;
        spec.reference = Some("sample.wav".into());
        assert_eq!(spec.normalize().unwrap_err()[0].field, "epichord");
    }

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
