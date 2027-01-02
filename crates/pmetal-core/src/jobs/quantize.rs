//! `pmetal quantize` — model quantization (GGUF / MLX).

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Quantize", subcommand = "quantize")]
#[serde(rename_all = "snake_case")]
pub struct QuantizeSpec {
    #[job(
        label = "Model",
        group = "Source",
        argv = "--model",
        kind = "model_picker",
        accepts = "quantizable",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Output Path",
        group = "Output",
        argv = "--output",
        kind = "path",
        required
    )]
    #[serde(default)]
    pub output: String,

    #[job(
        label = "IMatrix",
        group = "Method",
        argv = "--imatrix",
        kind = "path",
        visible_when = "calibration_dataset == ''",
        help = "An importance matrix file (GGUF or legacy .dat), from `pmetal imatrix`"
    )]
    #[serde(default)]
    pub imatrix: Option<String>,

    #[job(
        label = "Calibration Data",
        group = "Method",
        argv = "--calibration-dataset",
        kind = "dataset_picker",
        visible_when = "imatrix == ''",
        help = "Measure the importance matrix on this data first (a text file, or a JSONL / Parquet dataset), instead of reading one with --imatrix"
    )]
    #[serde(default)]
    pub calibration_dataset: Option<String>,

    #[job(
        label = "Calibration Context",
        group = "Method",
        argv = "--calibration-ctx-size",
        help = "Tokens per calibration chunk",
        min = 8,
        max = 131072,
        default_int = 512,
        visible_when = "calibration_dataset != ''"
    )]
    #[serde(default = "default_calibration_ctx_size")]
    pub calibration_ctx_size: usize,

    #[job(
        label = "Calibration Chunks",
        group = "Method",
        argv = "--calibration-chunks",
        help = "Calibration chunks to run (0 = all the data makes)",
        default_int = 0,
        visible_when = "calibration_dataset != ''"
    )]
    #[serde(default)]
    pub calibration_chunks: usize,

    #[job(label = "Method", group = "Method", argv = "--method", kind = "enum",
          enum_options = [
              "dynamic",
              "q1_0",
              "q2_k",
              "q3_k_s",
              "q3_k_m",
              "q3_k_l",
              "q4_0",
              "q4_1",
              "q4_k_s",
              "q4_k_m",
              "q5_0",
              "q5_1",
              "q5_k_s",
              "q5_k_m",
              "q6_k",
              "q8_0",
              "q8_1",
              "iq1_s",
              "iq1_m",
              "iq2_xxs",
              "iq2_xs",
              "iq2_s",
              "iq3_xxs",
              "iq3_s",
              "iq4_nl",
              "iq4_xs",
              "tq1_0",
              "tq2_0",
              "mxfp4",
              "nvfp4",
              "bf16",
              "f16",
              "f32"
          ],
          default = "dynamic",
          visible_when = "format == gguf")]
    #[serde(default = "default_method")]
    pub method: String,

    #[job(
        label = "LoRA Adapter",
        group = "Source",
        argv = "--lora",
        kind = "path",
        visible_when = "format == gguf"
    )]
    #[serde(default)]
    pub lora: Option<String>,

    #[job(
        label = "KL Calibration",
        group = "Method",
        argv = "--kl-calibrate",
        flag,
        default_bool = false,
        visible_when = "format == gguf"
    )]
    #[serde(default)]
    pub kl_calibrate: bool,

    #[job(
        label = "Post-Quant KL Validation",
        group = "Method",
        argv = "--kl-validate",
        flag,
        default_bool = false,
        help = "Evaluate true logit-space KL divergence and top-1 flip rate after quantization"
    )]
    #[serde(default)]
    pub kl_validate: bool,

    #[job(
        label = "Target BPW",
        group = "Method",
        argv = "--target-bpw",
        min = 1.0,
        max = 16.0,
        visible_when = "format == mlx || kl_calibrate == true"
    )]
    #[serde(default)]
    pub target_bpw: Option<f32>,

    #[job(
        label = "KL Threshold",
        group = "Method",
        argv = "--kl-threshold",
        min = 0.0,
        max = 1.0,
        default_float = 0.01,
        visible_when = "format == gguf && kl_calibrate == true"
    )]
    #[serde(default = "default_kl_threshold")]
    pub kl_threshold: f64,

    #[job(
        label = "Importance Percentile",
        group = "Method",
        argv = "--importance-percentile",
        min = 0.0,
        max = 1.0,
        default_float = 0.2,
        visible_when = "format == gguf",
        help = "Fraction of highest-importance tensors promoted to high precision in dynamic quantization"
    )]
    #[serde(default = "default_importance_percentile")]
    pub importance_percentile: f32,

    #[job(
        label = "High-Prec Attention",
        group = "Method",
        argv = "--attention-high-precision",
        flag,
        default_bool = false,
        visible_when = "format == gguf",
        help = "Keep attention projections at high precision in dynamic quantization"
    )]
    #[serde(default)]
    pub attention_high_precision: bool,

    #[job(
        label = "High-Prec Edge Layers",
        group = "Method",
        argv = "--edge-layers-high-precision",
        min = 0,
        max = 64,
        default_int = 0,
        visible_when = "format == gguf",
        help = "Number of first and last transformer layers kept at high precision in dynamic quantization"
    )]
    #[serde(default)]
    pub edge_layers_high_precision: usize,

    #[job(label = "Format", group = "Output", argv = "--format", kind = "enum",
          enum_options = ["gguf", "mlx"], default = "gguf")]
    #[serde(default = "default_format")]
    pub format: String,

    #[job(
        label = "MLX Bits",
        group = "Output",
        argv = "--bits",
        default_int = 4,
        visible_when = "format == mlx"
    )]
    #[serde(default = "default_bits")]
    pub bits: i32,

    #[job(
        label = "MLX Group Size",
        group = "Output",
        argv = "--group-size",
        default_int = 64,
        visible_when = "format == mlx"
    )]
    #[serde(default = "default_group_size")]
    pub group_size: i32,

    #[job(
        label = "PLE Precision",
        group = "Method",
        argv = "--ple-precision",
        kind = "enum",
        enum_options = ["auto", "bf16", "f16", "q8", "q6", "q5", "q4"],
        visible_when = "model.ple",
        help = "Override precision for Per-Layer Embedding (PLE) / n-gram tensors (bf16, f16, q8, q6, q5, q4)"
    )]
    #[serde(default)]
    pub ple_precision: Option<String>,
}

impl Default for QuantizeSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            output: String::new(),
            imatrix: None,
            calibration_dataset: None,
            calibration_ctx_size: default_calibration_ctx_size(),
            calibration_chunks: 0,
            method: default_method(),
            lora: None,
            kl_calibrate: false,
            kl_validate: false,
            target_bpw: None,
            kl_threshold: default_kl_threshold(),
            importance_percentile: default_importance_percentile(),
            attention_high_precision: false,
            edge_layers_high_precision: 0,
            format: default_format(),
            bits: default_bits(),
            group_size: default_group_size(),
            ple_precision: None,
        }
    }
}

impl QuantizeSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        if self.imatrix.is_some() && self.calibration_dataset.is_some() {
            errs.push(FieldError::new(
                "calibration_dataset",
                "give either an importance matrix file (--imatrix) or calibration data to \
                 measure one from (--calibration-dataset), not both",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_calibration_ctx_size() -> usize {
    512
}

fn default_method() -> String {
    "dynamic".to_string()
}
fn default_kl_threshold() -> f64 {
    0.01
}
fn default_importance_percentile() -> f32 {
    0.2
}
fn default_format() -> String {
    "gguf".to_string()
}
fn default_bits() -> i32 {
    4
}
fn default_group_size() -> i32 {
    64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A matrix is read or measured, not both.
    #[test]
    fn an_imatrix_file_and_calibration_data_are_exclusive() {
        let mut spec = QuantizeSpec {
            model: "m".into(),
            output: "o.gguf".into(),
            imatrix: Some("im.gguf".into()),
            ..Default::default()
        };
        assert!(spec.normalize().is_ok());
        spec.imatrix = None;
        spec.calibration_dataset = Some("calib.txt".into());
        assert!(spec.normalize().is_ok());
        spec.imatrix = Some("im.gguf".into());
        let errors = spec.normalize().unwrap_err();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(errors[0].field, "calibration_dataset");
    }

    /// The two 4-bit non-linear formats are methods.
    #[test]
    fn the_iq4_formats_are_quantize_methods() {
        for method in ["iq4_nl", "iq4_xs"] {
            let spec = QuantizeSpec {
                model: "m".into(),
                output: "o.gguf".into(),
                method: method.into(),
                ..Default::default()
            };
            let mut spec = spec;
            assert!(spec.normalize().is_ok(), "{method}");
        }
    }
}
