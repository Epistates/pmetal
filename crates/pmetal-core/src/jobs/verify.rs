//! `pmetal verify` — verify checkpoint config and safetensors integrity.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal verify`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Verify", subcommand = "verify")]
#[serde(rename_all = "snake_case")]
pub struct VerifySpec {
    #[job(
        label = "Model",
        group = "Model",
        help = "Model directory or cached Hugging Face ID",
        kind = "model_picker",
        positional,
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "JSON Output",
        group = "Output",
        argv = "--json",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub json: bool,
}

impl VerifySpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}
