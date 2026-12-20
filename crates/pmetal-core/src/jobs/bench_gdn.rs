//! `pmetal bench-gdn` — Qwen3.5 / Qwen3Next Gated DeltaNet layer benchmark.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal bench-gdn`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "BenchGdn", subcommand = "bench-gdn")]
#[serde(rename_all = "snake_case")]
pub struct BenchGdnSpec {
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "causal_or_vlm",
        default = "Qwen/Qwen3.5-0.8B"
    )]
    #[serde(default = "default_model")]
    pub model: String,

    #[job(
        label = "GDN Stage",
        group = "Benchmark",
        argv = "--stage",
        kind = "enum",
        enum_options = ["input-proj", "out-proj", "prefill"],
        default = "input-proj"
    )]
    #[serde(default = "default_stage")]
    pub stage: String,

    #[job(
        label = "Layer Index",
        group = "Benchmark",
        argv = "--layer",
        min = 0,
        max = 256
    )]
    #[serde(default)]
    pub layer: Option<usize>,

    #[job(
        label = "Batch Size",
        group = "Benchmark",
        argv = "--batch-size",
        min = 1,
        max = 1024,
        default_int = 1
    )]
    #[serde(default = "default_one")]
    pub batch_size: usize,

    #[job(
        label = "Seq Len",
        group = "Benchmark",
        argv = "--seq-len",
        min = 1,
        max = 131_072,
        default_int = 1
    )]
    #[serde(default = "default_one")]
    pub seq_len: usize,

    #[job(
        label = "Warmup Iters",
        group = "Benchmark",
        argv = "--warmup-iterations",
        min = 1,
        max = 1000,
        default_int = 10
    )]
    #[serde(default = "default_warmup_iterations")]
    pub warmup_iterations: usize,

    #[job(
        label = "Benchmark Iters",
        group = "Benchmark",
        argv = "--benchmark-iterations",
        min = 1,
        max = 10_000,
        default_int = 50
    )]
    #[serde(default = "default_benchmark_iterations")]
    pub benchmark_iterations: usize,

    #[job(
        label = "JSON Report",
        group = "Output",
        argv = "--json",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub json: bool,

    #[job(
        label = "Output JSON",
        group = "Output",
        help = "Optional path for the JSON benchmark report",
        argv = "--output",
        kind = "path"
    )]
    #[serde(default)]
    pub output: Option<String>,
}

impl Default for BenchGdnSpec {
    fn default() -> Self {
        Self {
            model: default_model(),
            stage: default_stage(),
            layer: None,
            batch_size: default_one(),
            seq_len: default_one(),
            warmup_iterations: default_warmup_iterations(),
            benchmark_iterations: default_benchmark_iterations(),
            json: false,
            output: None,
        }
    }
}

impl BenchGdnSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_model() -> String {
    "Qwen/Qwen3.5-0.8B".to_string()
}

fn default_stage() -> String {
    "input-proj".to_string()
}

fn default_one() -> usize {
    1
}

fn default_warmup_iterations() -> usize {
    10
}

fn default_benchmark_iterations() -> usize {
    50
}
