//! `pmetal train-tts` — a Qwen3-TTS Base model fine-tuned on one speaker's
//! recordings, saved as a CustomVoice model that speaks as them by name.

use super::default_seed;
use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal train-tts`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "TrainTts", subcommand = "train-tts", events)]
#[serde(rename_all = "snake_case")]
pub struct TrainTtsSpec {
    #[job(
        label = "Base Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        help = "A Qwen3-TTS Base model (Qwen/Qwen3-TTS-12Hz-0.6B-Base, Qwen/Qwen3-TTS-12Hz-1.7B-Base)",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Recordings",
        group = "Data",
        argv = "--dataset",
        kind = "dataset_picker",
        help = "JSONL, a recording a line: audio (a path, relative to the file), text (what it says), and optionally language and ref_audio",
        required
    )]
    #[serde(default)]
    pub dataset: String,

    #[job(
        label = "Speaker Name",
        group = "Output",
        argv = "--speaker",
        help = "One word: the name the fine-tuned model speaks as (pmetal speak --voice NAME)",
        required
    )]
    #[serde(default)]
    pub speaker: String,

    #[job(
        label = "Voice Reference",
        group = "Data",
        argv = "--reference",
        kind = "path",
        help = "A few seconds of the speaker, for their voice; default: the dataset's ref_audio, else its first recording"
    )]
    #[serde(default)]
    pub reference: Option<String>,

    #[job(
        label = "Language",
        group = "Data",
        argv = "--language",
        help = "The language of the recordings that name none, or auto (no language tag, as pmetal speak reads by default)",
        default = "auto"
    )]
    #[serde(default = "default_language")]
    pub language: String,

    #[job(
        label = "Output Dir",
        group = "Output",
        argv = "--output",
        kind = "path",
        help = "Where to write the CustomVoice model",
        default = "./tts-speaker"
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Epochs",
        group = "Training",
        argv = "--epochs",
        min = 1,
        max = 1000,
        default_int = 3
    )]
    #[serde(default = "default_epochs")]
    pub epochs: usize,

    #[job(
        label = "Batch Size",
        group = "Training",
        argv = "--batch-size",
        help = "Recordings a step",
        min = 1,
        max = 256,
        default_int = 2
    )]
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    #[job(
        label = "Learning Rate",
        group = "Optimization",
        argv = "--learning-rate",
        min = 1e-9,
        max = 0.01,
        default_float = 0.000002
    )]
    #[serde(default = "default_lr")]
    pub learning_rate: f32,

    #[job(
        label = "Warmup Steps",
        group = "Optimization",
        argv = "--warmup-steps",
        help = "Steps the learning rate rises over at the start",
        default_int = 0
    )]
    #[serde(default)]
    pub warmup_steps: usize,

    #[job(
        label = "Weight Decay",
        group = "Optimization",
        argv = "--weight-decay",
        min = 0.0,
        max = 1.0,
        default_float = 0.01
    )]
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f32,

    #[job(
        label = "Max Grad Norm",
        group = "Optimization",
        argv = "--max-grad-norm",
        help = "0 disables clipping",
        min = 0.0,
        max = 1000.0,
        default_float = 1.0
    )]
    #[serde(default = "default_grad_norm")]
    pub max_grad_norm: f32,

    #[job(
        label = "LR Schedule",
        group = "Optimization",
        argv = "--lr-schedule",
        kind = "enum",
        enum_options = ["constant", "linear", "cosine", "cosine_with_restarts", "polynomial", "wsd"],
        default = "constant"
    )]
    #[serde(default = "default_lr_schedule")]
    pub lr_schedule: String,

    #[job(
        label = "LoRA Rank",
        group = "Training",
        argv = "--lora-r",
        help = "Train low-rank adapters of this rank in the talker and code predictor (folded in at the end; 0 trains every weight in float32)",
        min = 0,
        max = 1024,
        default_int = 0
    )]
    #[serde(default)]
    pub lora_r: usize,

    #[job(
        label = "Seed",
        group = "Training",
        argv = "--seed",
        help = "The order the recordings come in",
        default_int = 42
    )]
    #[serde(default = "default_seed")]
    pub seed: u64,
}

impl Default for TrainTtsSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            dataset: String::new(),
            speaker: String::new(),
            reference: None,
            language: default_language(),
            output: default_output(),
            epochs: default_epochs(),
            batch_size: default_batch_size(),
            learning_rate: default_lr(),
            warmup_steps: 0,
            weight_decay: default_weight_decay(),
            max_grad_norm: default_grad_norm(),
            lr_schedule: default_lr_schedule(),
            lora_r: 0,
            seed: default_seed(),
        }
    }
}

impl TrainTtsSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        if self
            .reference
            .as_deref()
            .is_some_and(|r| r.trim().is_empty())
        {
            self.reference = None;
        }
        if self.language.trim().is_empty() {
            self.language = default_language();
        }
        self.speaker = self.speaker.trim().to_lowercase();
        let mut errs = self.validate_descriptors();
        if self.speaker.contains(char::is_whitespace) {
            errs.push(FieldError::new(
                "speaker",
                "a speaker's name is one word (it is how `pmetal speak --voice` calls them)",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_language() -> String {
    "auto".to_owned()
}
fn default_output() -> String {
    "./tts-speaker".to_owned()
}
fn default_epochs() -> usize {
    3
}
fn default_batch_size() -> usize {
    2
}
fn default_lr() -> f32 {
    2e-6
}
fn default_weight_decay() -> f32 {
    0.01
}
fn default_grad_norm() -> f32 {
    1.0
}
fn default_lr_schedule() -> String {
    "constant".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_required_fields_are_named_and_the_speaker_is_one_word() {
        let mut spec = TrainTtsSpec::default();
        let errors = spec.normalize().expect_err("empty");
        let fields: Vec<_> = errors.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["model", "dataset", "speaker"]);

        let mut spec = TrainTtsSpec {
            model: "m".into(),
            dataset: "lines.jsonl".into(),
            speaker: "Ada Lovelace".into(),
            ..TrainTtsSpec::default()
        };
        let errors = spec.normalize().expect_err("two words");
        assert_eq!(errors[0].field, "speaker");
        spec.speaker = " Ada ".into();
        spec.normalize().expect("valid");
        assert_eq!(spec.speaker, "ada");
    }

    #[test]
    fn subcommand_and_kind() {
        assert_eq!(TrainTtsSpec::subcommand(), "train-tts");
        assert_eq!(TrainTtsSpec::job_kind(), crate::JobKind::TrainTts);
    }
}
