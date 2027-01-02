//! `pmetal bench-workload` — inference and short LoRA training workload benchmark.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal bench-workload`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "BenchWorkload", subcommand = "bench-workload")]
#[serde(rename_all = "snake_case")]
pub struct BenchWorkloadSpec {
    #[job(
        label = "Preset",
        group = "Workload",
        help = "A named workload; it overrides the model, dataset and sizes below",
        argv = "--preset",
        kind = "enum",
        enum_options = [
            "dense-qwen3",
            "hybrid-qwen3next",
            "hybrid-qwen35-steady",
            "moe-nemotronh",
        ]
    )]
    #[serde(default)]
    pub preset: Option<String>,

    #[job(
        label = "Model",
        group = "Workload",
        argv = "--model",
        kind = "model_picker",
        accepts = "causal_or_vlm",
        default = "Qwen/Qwen3-0.6B",
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_model")]
    pub model: String,

    #[job(
        label = "Dataset",
        group = "Workload",
        argv = "--dataset",
        kind = "dataset_picker",
        default = "TeichAI/gemini-3-pro-preview-high-reasoning-250x",
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_dataset")]
    pub dataset: String,

    #[job(
        label = "Experts Dir",
        group = "Workload",
        argv = "--experts-dir",
        kind = "path",
        visible_when = "preset == moe-nemotronh || (preset == '' && model.moe)"
    )]
    #[serde(default)]
    pub experts_dir: Option<String>,

    #[job(
        label = "Inference Context",
        group = "Inference",
        argv = "--inference-context",
        kind = "enum",
        enum_options = ["auto", "prompt", "text-prefix"],
        default = "auto",
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_inference_context")]
    pub inference_context: String,

    #[job(
        label = "Prompt Samples",
        group = "Inference",
        help = "Prompts to benchmark",
        argv = "--prompt-samples",
        min = 0,
        max = 1_048_576,
        default_int = 8,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_prompt_samples")]
    pub prompt_samples: usize,

    #[job(
        label = "Max Prompt Tokens",
        group = "Inference",
        help = "0 picks a size from the sampled prompts, capped for a quick run",
        argv = "--max-prompt-tokens",
        min = 0,
        max = 1_048_576,
        default_int = 0,
        visible_when = "preset == ''"
    )]
    #[serde(default)]
    pub max_prompt_tokens: usize,

    #[job(
        label = "Decode Steps",
        group = "Inference",
        help = "Tokens decoded per prompt",
        argv = "--decode-steps",
        min = 0,
        max = 1_048_576,
        default_int = 32,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_decode_steps")]
    pub decode_steps: usize,

    #[job(
        label = "Warmup Passes",
        group = "Inference",
        help = "Untimed passes per prompt before measuring",
        argv = "--inference-warmup-passes",
        min = 0,
        max = 1_048_576,
        default_int = 2,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_inference_warmup_passes")]
    pub inference_warmup_passes: usize,

    #[job(
        label = "Session Repeats",
        group = "Inference",
        help = "Independent warmed sessions to aggregate",
        argv = "--inference-session-repeats",
        min = 0,
        max = 1_048_576,
        default_int = 1,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_one")]
    pub inference_session_repeats: usize,

    #[job(
        label = "Timed Passes",
        group = "Inference",
        help = "Timed passes per prompt",
        argv = "--inference-repeats",
        min = 0,
        max = 1_048_576,
        default_int = 1,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_one")]
    pub inference_repeats: usize,

    #[job(
        label = "Train Samples",
        group = "Training",
        help = "Dataset rows in the training subset",
        argv = "--train-samples",
        min = 0,
        max = 1_048_576,
        default_int = 8,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_train_samples")]
    pub train_samples: usize,

    #[job(
        label = "Train Steps",
        group = "Training",
        help = "LoRA steps to run",
        argv = "--train-steps",
        min = 0,
        max = 1_048_576,
        default_int = 4,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_train_steps")]
    pub train_steps: usize,

    #[job(
        label = "Batch Size",
        group = "Training",
        help = "Training batch size",
        argv = "--batch-size",
        min = 0,
        max = 1_048_576,
        default_int = 1,
        visible_when = "preset == ''"
    )]
    #[serde(default = "default_one")]
    pub batch_size: usize,

    #[job(
        label = "Max Seq Len",
        group = "Training",
        help = "0 picks a length from the sampled data, capped for a quick run",
        argv = "--max-seq-len",
        min = 0,
        max = 1_048_576,
        default_int = 0,
        visible_when = "preset == ''"
    )]
    #[serde(default)]
    pub max_seq_len: usize,

    #[job(
        label = "JSON Report",
        group = "Report",
        argv = "--json",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub json: bool,

    #[job(
        label = "Report File",
        group = "Report",
        help = "Where to save the JSON report",
        argv = "--output",
        kind = "path"
    )]
    #[serde(default)]
    pub output: Option<String>,
}

impl Default for BenchWorkloadSpec {
    fn default() -> Self {
        Self {
            preset: None,
            model: default_model(),
            dataset: default_dataset(),
            experts_dir: None,
            inference_context: default_inference_context(),
            prompt_samples: default_prompt_samples(),
            max_prompt_tokens: 0,
            decode_steps: default_decode_steps(),
            inference_warmup_passes: default_inference_warmup_passes(),
            inference_session_repeats: default_one(),
            inference_repeats: default_one(),
            train_samples: default_train_samples(),
            train_steps: default_train_steps(),
            batch_size: default_one(),
            max_seq_len: 0,
            json: false,
            output: None,
        }
    }
}

impl BenchWorkloadSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_model() -> String {
    "Qwen/Qwen3-0.6B".to_string()
}

fn default_dataset() -> String {
    "TeichAI/gemini-3-pro-preview-high-reasoning-250x".to_string()
}

fn default_inference_context() -> String {
    "auto".to_string()
}

fn default_prompt_samples() -> usize {
    8
}

fn default_decode_steps() -> usize {
    32
}

fn default_inference_warmup_passes() -> usize {
    2
}

fn default_one() -> usize {
    1
}

fn default_train_samples() -> usize {
    8
}

fn default_train_steps() -> usize {
    4
}
