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
        label = "General Speech",
        group = "Data",
        argv = "--replay-dataset",
        kind = "dataset_picker",
        help = "JSONL of general recordings, as --dataset: a share of every batch is drawn from them so the model keeps transcribing what it did"
    )]
    #[serde(default)]
    pub replay_dataset: Option<String>,

    #[job(
        label = "General Share",
        group = "Data",
        argv = "--replay-share",
        help = "The share of each batch drawn from --replay-dataset",
        min = 0.0,
        max = 0.95,
        default_float = 0.5
    )]
    #[serde(default = "default_replay_share")]
    pub replay_share: f32,

    #[job(
        label = "Held-out Recordings",
        group = "Data",
        argv = "--eval-dataset",
        kind = "dataset_picker",
        help = "JSONL of recordings held out, as --dataset: evaluated as training goes; general speech here measures what is forgotten"
    )]
    #[serde(default)]
    pub eval_dataset: Option<String>,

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
        default_int = 2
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
        default_int = 8
    )]
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    #[job(
        label = "Learning Rate",
        group = "Optimization",
        argv = "--learning-rate",
        help = "The peak learning rate, falling linearly to 0. Default: 1e-4 with LoRA, 5e-6 for every weight",
        min = 1e-9,
        max = 0.01
    )]
    #[serde(default)]
    pub learning_rate: Option<f32>,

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
        label = "Evaluate Every",
        group = "Training",
        argv = "--eval-every",
        help = "Steps between evaluations on --eval-dataset; 0 for once an epoch",
        default_int = 0
    )]
    #[serde(default)]
    pub eval_every: usize,

    #[job(
        label = "Patience",
        group = "Training",
        argv = "--patience",
        help = "Stop once this many evaluations in a row find no lower held-out loss, keeping the best weights; 0 runs every step",
        default_int = 0
    )]
    #[serde(default)]
    pub patience: usize,

    #[job(
        label = "LoRA Rank",
        group = "Training",
        argv = "--lora-r",
        help = "Train low-rank adapters of this rank in the language model, folded into the weights at the end; 0 trains every weight",
        min = 0,
        max = 1024,
        default_int = 16
    )]
    #[serde(default = "default_lora_r")]
    pub lora_r: usize,

    #[job(
        label = "LR Schedule",
        group = "Optimization",
        argv = "--lr-schedule",
        kind = "enum",
        enum_options = ["constant", "linear", "cosine", "cosine_with_restarts", "polynomial", "wsd"],
        default = "linear"
    )]
    #[serde(default = "default_lr_schedule")]
    pub lr_schedule: String,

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
            replay_dataset: None,
            replay_share: default_replay_share(),
            eval_dataset: None,
            language: None,
            output: default_output(),
            epochs: default_epochs(),
            batch_size: default_batch_size(),
            learning_rate: None,
            warmup_steps: 0,
            weight_decay: 0.0,
            max_grad_norm: default_grad_norm(),
            eval_every: 0,
            patience: 0,
            lora_r: default_lora_r(),
            lr_schedule: default_lr_schedule(),
            seed: default_seed(),
        }
    }
}

impl TrainAsrSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        for field in [
            &mut self.language,
            &mut self.replay_dataset,
            &mut self.eval_dataset,
        ] {
            if field.as_deref().is_some_and(|v| v.trim().is_empty()) {
                *field = None;
            }
        }
        let mut errs = self.validate_descriptors();
        if self.patience > 0 && self.eval_dataset.is_none() {
            errs.push(FieldError::new(
                "patience",
                "stopping early needs held-out recordings (--eval-dataset)",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_output() -> String {
    "./asr-finetuned".to_owned()
}
fn default_lr_schedule() -> String {
    "linear".to_owned()
}
fn default_epochs() -> usize {
    2
}
fn default_batch_size() -> usize {
    8
}
fn default_lora_r() -> usize {
    16
}
fn default_grad_norm() -> f32 {
    1.0
}
fn default_replay_share() -> f32 {
    0.5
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
        spec.patience = 2;
        let errors = spec
            .normalize()
            .expect_err("patience without held-out recordings");
        assert_eq!(errors[0].field, "patience");
        spec.eval_dataset = Some("held-out.jsonl".into());
        spec.normalize().expect("valid");
    }

    #[test]
    fn subcommand_and_kind() {
        assert_eq!(TrainAsrSpec::subcommand(), "train-asr");
        assert_eq!(TrainAsrSpec::job_kind(), crate::JobKind::TrainAsr);
    }
}
