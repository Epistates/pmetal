//! `pmetal pack-experts` — pack routed MoE expert weights into shard files.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "PackExperts", subcommand = "pack-experts")]
#[serde(rename_all = "snake_case")]
pub struct PackExpertsSpec {
    #[job(
        label = "Model",
        group = "Source",
        argv = "--model",
        kind = "model_picker",
        accepts = "moe",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Output Dir",
        group = "Output",
        argv = "--output",
        kind = "path",
        default = "./packed_experts"
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Bits",
        group = "Quantization",
        help = "Quantization bit width for packed experts: 2, 4, or 8",
        argv = "--bits",
        min = 2,
        max = 8
    )]
    #[serde(default)]
    pub bits: Option<u8>,
}

impl Default for PackExpertsSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            output: default_output(),
            bits: None,
        }
    }
}

impl PackExpertsSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        if let Some(bits) = self.bits
            && !matches!(bits, 2 | 4 | 8)
        {
            errs.push(FieldError::new(
                "bits",
                format!("unsupported bit width {bits}; expected 2, 4, or 8"),
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_output() -> String {
    "./packed_experts".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_only_allows_two_four_or_eight() {
        for bits in [None, Some(2), Some(4), Some(8)] {
            let mut spec = PackExpertsSpec {
                model: "m".into(),
                bits,
                ..Default::default()
            };
            assert!(spec.normalize().is_ok(), "bits={bits:?}");
        }
        for bits in [Some(3), Some(5), Some(6)] {
            let mut spec = PackExpertsSpec {
                model: "m".into(),
                bits,
                ..Default::default()
            };
            let errs = spec.normalize().expect_err("invalid bits must fail");
            assert!(errs.iter().any(|e| e.field == "bits"), "{errs:?}");
        }
    }
}
