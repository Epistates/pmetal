//! `pmetal bench-gen` — detailed generation-loop timing profile.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal bench-gen`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "BenchGen", subcommand = "bench-gen")]
#[serde(rename_all = "snake_case")]
pub struct BenchGenSpec {
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "causal_or_vlm",
        default = "Qwen/Qwen3-0.6B"
    )]
    #[serde(default = "default_model")]
    pub model: String,
}

impl Default for BenchGenSpec {
    fn default() -> Self {
        Self {
            model: default_model(),
        }
    }
}

impl BenchGenSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_model() -> String {
    "Qwen/Qwen3-0.6B".to_string()
}
