//! `pmetal merge`: merge two models (SLERP, TIES, DARE, task arithmetic, ...).
//!
//! The `method` field's options are the one list of merge methods every
//! surface offers (the command line's `--method`, the forms, the MCP tool, the
//! Python class). Fisher-weighted and RegMean merging are in the library but
//! need a statistics file per model that nothing in PMetal produces, so they
//! are not offered here.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Merge", subcommand = "merge")]
#[serde(rename_all = "snake_case")]
pub struct MergeSpec {
    #[job(
        label = "Config YAML",
        group = "Models",
        argv = "--config",
        kind = "path",
        help = "Optional YAML MergeConfig file (unlocks 3+ models, frankenmerge slices, and layer-gradient parameters)"
    )]
    #[serde(default)]
    pub config: Option<String>,

    #[job(
        label = "Model A",
        group = "Models",
        argv = "--model-a",
        kind = "model_picker",
        accepts = "causal_or_vlm",
        visible_when = "config == ''",
        help = "First model (required unless --config is given)"
    )]
    #[serde(default)]
    pub model_a: String,

    #[job(
        label = "Model B",
        group = "Models",
        argv = "--model-b",
        kind = "model_picker",
        accepts = "causal_or_vlm",
        visible_when = "config == ''",
        help = "Second model (required unless --config is given)"
    )]
    #[serde(default)]
    pub model_b: String,

    #[job(
        label = "Output Dir",
        group = "Output",
        argv = "--output",
        kind = "path",
        visible_when = "config == ''",
        help = "Output directory for the merged model (required unless --config sets output_path)"
    )]
    #[serde(default)]
    pub output: String,

    #[job(label = "Method", group = "Method", argv = "--method", kind = "enum",
          help = "Every method but linear, slerp, multislerp and passthrough merges what each model changed from a base model, which it then needs",
          enum_options = ["linear", "slerp", "ties", "dare_ties", "dare_linear",
                          "task_arithmetic", "della", "della_linear", "breadcrumbs",
                          "breadcrumbs_ties", "model_stock", "consensus", "multislerp",
                          "nearswap", "ram", "ram_plus", "passthrough"],
          default = "slerp")]
    #[serde(default = "default_method")]
    pub method: String,

    #[job(
        label = "Base Model",
        group = "Models",
        argv = "--base",
        kind = "model_picker",
        accepts = "causal_or_vlm",
        visible_when = "method != linear && method != slerp && method != multislerp && method != passthrough"
    )]
    #[serde(default)]
    pub base: Option<String>,

    #[job(
        label = "SLERP t",
        group = "Method",
        argv = "--t",
        min = 0.0,
        max = 1.0,
        default_float = 0.5,
        visible_when = "method == slerp || method == multislerp"
    )]
    #[serde(default = "default_t")]
    pub t: f32,

    #[job(
        label = "Weight A",
        group = "Method",
        argv = "--weight-a",
        min = 0.0,
        max = 10.0,
        default_float = 0.5,
        visible_when = "config == '' && method != slerp && method != passthrough"
    )]
    #[serde(default = "default_weight")]
    pub weight_a: f32,

    #[job(
        label = "Weight B",
        group = "Method",
        argv = "--weight-b",
        min = 0.0,
        max = 10.0,
        default_float = 0.5,
        visible_when = "config == '' && method != slerp && method != passthrough"
    )]
    #[serde(default = "default_weight")]
    pub weight_b: f32,

    #[job(
        label = "Density",
        group = "Method",
        argv = "--density",
        min = 0.0,
        max = 1.0,
        default_float = 0.5,
        visible_when = "method in ties,dare_ties,dare_linear,della,della_linear,breadcrumbs,breadcrumbs_ties"
    )]
    #[serde(default = "default_density")]
    pub density: f32,

    #[job(
        label = "Task Vector λ",
        group = "Advanced",
        argv = "--lambda",
        min = 0.0,
        max = 10.0,
        visible_when = "method in ties,dare_ties,dare_linear,task_arithmetic,della,della_linear,breadcrumbs,breadcrumbs_ties,ram,ram_plus",
        help = "Global scaling factor for task vectors (TIES, DARE, Task Arithmetic)"
    )]
    #[serde(default)]
    pub lambda_scale: Option<f32>,

    #[job(
        label = "DELLA ε",
        group = "Advanced",
        argv = "--epsilon",
        min = 0.0,
        max = 1.0,
        visible_when = "method in della,della_linear",
        help = "Adaptive density half-width for DELLA merging"
    )]
    #[serde(default)]
    pub epsilon: Option<f32>,

    #[job(
        label = "Breadcrumbs γ",
        group = "Advanced",
        argv = "--gamma",
        min = 0.0,
        max = 1.0,
        visible_when = "method in breadcrumbs,breadcrumbs_ties",
        help = "Outlier removal fraction for Model Breadcrumbs"
    )]
    #[serde(default)]
    pub gamma: Option<f32>,

    #[job(
        label = "Consensus TALL λ",
        group = "Advanced",
        argv = "--tall-lambda",
        min = 0.0,
        max = 10.0,
        visible_when = "method == consensus",
        help = "TALL-mask threshold for consensus merging (default 0.4)"
    )]
    #[serde(default)]
    pub tall_lambda: Option<f32>,

    #[job(
        label = "Consensus Min Tasks",
        group = "Advanced",
        argv = "--min-tasks",
        min = 1,
        max = 64,
        visible_when = "method == consensus",
        help = "Minimum tasks claiming a coordinate for consensus merging (default 2)"
    )]
    #[serde(default)]
    pub min_tasks: Option<u32>,

    #[job(
        label = "Seed",
        group = "Advanced",
        argv = "--seed",
        visible_when = "method in dare_ties,dare_linear,della,della_linear",
        help = "Seed for stochastic DARE / DELLA sparsification masks"
    )]
    #[serde(default)]
    pub seed: Option<u64>,

    #[job(
        label = "Align MoE Experts",
        group = "Advanced",
        argv = "--align-moe-experts",
        flag,
        default_bool = false,
        visible_when = "model.moe",
        help = "Align MoE expert permutations via Hungarian matching before merging"
    )]
    #[serde(default)]
    pub align_moe_experts: bool,

    #[job(
        label = "Vocab Mismatch",
        group = "Advanced",
        argv = "--vocab-mismatch",
        kind = "enum",
        enum_options = ["error", "truncate", "extend"],
        default = "error",
        help = "How to handle mismatched embedding/lm_head vocabulary row counts"
    )]
    #[serde(default = "default_vocab_mismatch")]
    pub vocab_mismatch: String,

    #[job(
        label = "Allow Mixed Dtype",
        group = "Advanced",
        argv = "--allow-mixed-dtype",
        flag,
        default_bool = false,
        help = "Upcast mismatched source dtypes to f32 instead of failing"
    )]
    #[serde(default)]
    pub allow_mixed_dtype: bool,

    #[job(
        label = "Dry Run",
        group = "Output",
        argv = "--dry-run",
        flag,
        default_bool = false,
        help = "Validate shapes, dtypes, and sanity checks without writing output tensors"
    )]
    #[serde(default)]
    pub dry_run: bool,

    #[job(label = "Output Dtype", group = "Output", argv = "--dtype", kind = "enum",
          enum_options = ["float32", "float16", "bfloat16"], default = "bfloat16")]
    #[serde(default = "default_dtype")]
    pub dtype: String,
}

impl Default for MergeSpec {
    fn default() -> Self {
        Self {
            config: None,
            model_a: String::new(),
            model_b: String::new(),
            output: String::new(),
            method: default_method(),
            base: None,
            t: default_t(),
            weight_a: default_weight(),
            weight_b: default_weight(),
            density: default_density(),
            lambda_scale: None,
            epsilon: None,
            gamma: None,
            tall_lambda: None,
            min_tasks: None,
            seed: None,
            align_moe_experts: false,
            vocab_mismatch: default_vocab_mismatch(),
            allow_mixed_dtype: false,
            dry_run: false,
            dtype: default_dtype(),
        }
    }
}

/// The methods that merge the two models as they are; every other method
/// merges what each changed from a common base model.
pub const METHODS_WITHOUT_BASE: &[&str] = &["linear", "slerp", "multislerp", "passthrough"];

impl MergeSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        if self.config.as_deref().is_some_and(|c| c.trim().is_empty()) {
            self.config = None;
        }
        let mut errs = self.validate_descriptors();
        if self.config.is_none() {
            if self.model_a.trim().is_empty() {
                errs.push(FieldError::new(
                    "model_a",
                    "required unless --config is given",
                ));
            }
            if self.model_b.trim().is_empty() {
                errs.push(FieldError::new(
                    "model_b",
                    "required unless --config is given",
                ));
            }
            if self.output.trim().is_empty() {
                errs.push(FieldError::new(
                    "output",
                    "required unless --config sets output_path",
                ));
            }
            let has_base = self.base.as_deref().is_some_and(|b| !b.trim().is_empty());
            if errs.is_empty() && !has_base && !METHODS_WITHOUT_BASE.contains(&self.method.as_str())
            {
                errs.push(FieldError::new(
                    "base",
                    format!(
                        "{} merges what each model changed from a base model: give the model both were trained from",
                        self.method
                    ),
                ));
            }
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_method() -> String {
    "slerp".to_string()
}
fn default_t() -> f32 {
    0.5
}
fn default_weight() -> f32 {
    0.5
}
fn default_density() -> f32 {
    0.5
}
fn default_vocab_mismatch() -> String {
    "error".to_string()
}
fn default_dtype() -> String {
    "bfloat16".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_method_is_offered_and_the_base_rule_covers_them_all() {
        let options = match MergeSpec::field_descriptors()
            .iter()
            .find(|d| d.name == "method")
            .map(|d| d.kind)
        {
            Some(crate::FieldKind::Enum { options }) => options,
            other => panic!("method is not an enum: {other:?}"),
        };
        assert_eq!(options.len(), 17);
        for method in METHODS_WITHOUT_BASE {
            assert!(options.contains(method), "{method}");
        }
        for method in options {
            let mut spec = MergeSpec {
                model_a: "a".into(),
                model_b: "b".into(),
                output: "o".into(),
                method: (*method).into(),
                ..Default::default()
            };
            let needs_base = !METHODS_WITHOUT_BASE.contains(method);
            let errors = spec.normalize().err().unwrap_or_default();
            assert_eq!(
                errors.iter().any(|e| e.field == "base"),
                needs_base,
                "{method}: {errors:?}"
            );
            spec.base = Some("ancestor".into());
            assert!(spec.normalize().is_ok(), "{method}");
        }
    }
}
