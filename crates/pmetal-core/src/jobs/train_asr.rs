//! `pmetal train-asr` — a Qwen3-ASR model fine-tuned on recordings and their
//! transcripts.

use super::default_seed;
use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal train-asr`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "TrainAsr", subcommand = "train-asr", events)]
#[serde(rename_all = "snake_case")]
pub struct TrainAsrSpec {
    #[job(
        label = "Transcription Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        help = "A Qwen3-ASR release, not quantized (Qwen/Qwen3-ASR-1.7B, Qwen/Qwen3-ASR-0.6B)",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Recordings",
        group = "Data",
        argv = "--dataset",
        kind = "dataset_picker",
        help = "JSONL, a recording a line: audio (a path, relative to the file), text (what it says, or the model's own output: language English<asr_text>...), and optionally language and prompt",
        required
    )]
    #[serde(default)]
    pub dataset: String,

    #[job(
        label = "Language",
        group = "Data",
        argv = "--language",
        help = "The language of the recordings that name none (English, en); left out, they teach no language, as the reference's language None"
    )]
    #[serde(default)]
    pub language: Option<String>,

    #[job(
        label = "Output Dir",
        group = "Output",
        argv = "--output",
        kind = "path",
        help = "Where to write the fine-tuned model",
        default = "./asr-finetuned"
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Epochs",
        group = "Training",
        argv = "--epochs",
        min = 1,
        max = 1000,
        default_int = 1
    )]
    #[serde(default = "default_epochs")]
    pub epochs: usize,

    #[job(
        label = "Batch Size",
        group = "Training",
        argv = "--batch-size",
        help = "Recordings a step",
        min = 1,
        max = 1024,
        default_int = 32
    )]
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    #[job(
        label = "Learning Rate",
        group = "Optimization",
        argv = "--learning-rate",
        help = "The peak learning rate, falling linearly to 0",
        min = 1e-9,
        max = 0.01,
        default_float = 0.00002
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
        default_float = 0.0
    )]
    #[serde(default)]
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
        label = "Seed",
        group = "Training",
        argv = "--seed",
        help = "The order the recordings come in",
        default_int = 42
    )]
    #[serde(default = "default_seed")]
    pub seed: u64,
}

impl Default for TrainAsrSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            dataset: String::new(),
            language: None,
            output: default_output(),
            epochs: default_epochs(),
            batch_size: default_batch_size(),
            learning_rate: default_lr(),
            warmup_steps: 0,
            weight_decay: 0.0,
            max_grad_norm: default_grad_norm(),
            seed: default_seed(),
        }
    }
}

impl TrainAsrSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        if self
            .language
            .as_deref()
            .is_some_and(|l| l.trim().is_empty())
        {
            self.language = None;
        }
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_output() -> String {
    "./asr-finetuned".to_owned()
}
fn default_epochs() -> usize {
    1
}
fn default_batch_size() -> usize {
    32
}
fn default_lr() -> f32 {
    2e-5
}
fn default_grad_norm() -> f32 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_required_fields_are_named() {
        let mut spec = TrainAsrSpec::default();
        let errors = spec.normalize().expect_err("empty");
        let fields: Vec<_> = errors.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["model", "dataset"]);
        spec.model = "m".into();
        spec.dataset = "lines.jsonl".into();
        spec.language = Some(" ".into());
        spec.normalize().expect("valid");
        assert_eq!(spec.language, None);
    }

    #[test]
    fn subcommand_and_kind() {
        assert_eq!(TrainAsrSpec::subcommand(), "train-asr");
        assert_eq!(TrainAsrSpec::job_kind(), crate::JobKind::TrainAsr);
    }
}
