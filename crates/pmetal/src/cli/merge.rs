//! Clap argument struct for `pmetal merge`.

use clap::Args;
use clap::builder::{PossibleValue, PossibleValuesParser};
use pmetal_core::jobs::MergeSpec;
use pmetal_core::{FieldKind, JobFields};

/// The merge methods the spec offers (its `method` field's options), each also
/// spelled with hyphens, so what `--method` takes and what its help lists are
/// the spec's.
fn merge_methods() -> Vec<PossibleValue> {
    let options = MergeSpec::field_descriptors()
        .iter()
        .find_map(|d| match d.kind {
            FieldKind::Enum { options } if d.name == "method" => Some(options),
            _ => None,
        })
        .unwrap_or_default();
    options
        .iter()
        .map(|name| {
            let mut value = PossibleValue::new(*name);
            if name.contains('_') {
                // Built once, for the life of the process.
                value = value.alias(&*Box::leak(name.replace('_', "-").into_boxed_str()));
            }
            if *name == "multislerp" {
                value = value.aliases(["multi_slerp", "multi-slerp"]);
            }
            value
        })
        .collect()
}

/// Merge two models into a new one.
///
/// Exactly two models are taken (`--model-a`, `--model-b`). The methods that
/// merge changes from a common ancestor need that ancestor as `--base`.
#[derive(Args, Debug)]
pub struct MergeArgs {
    /// YAML merge config file (for multi-model, slice/frankenmerge, Fisher/RegMean, or conditional params)
    #[arg(long = "config")]
    pub config: Option<String>,

    /// First model path or HuggingFace ID (required without --config)
    #[arg(short = 'a', long = "model-a")]
    pub model_a: Option<String>,

    /// Second model path or HuggingFace ID (required without --config)
    #[arg(short = 'b', long = "model-b")]
    pub model_b: Option<String>,

    /// Output directory for merged model (required without --config; overrides config output_path)
    #[arg(short, long = "output")]
    pub output: Option<String>,

    /// Merge method
    #[arg(long = "method", default_value = "slerp", value_parser = PossibleValuesParser::new(merge_methods()))]
    pub method: String,

    /// Base model the other two descend from, for the task-vector methods (TIES, DARE,
    /// DELLA, task_arithmetic, breadcrumbs, model_stock, consensus, ram)
    #[arg(long = "base")]
    pub base: Option<String>,

    /// Interpolation parameter t for SLERP (0.0=model_a, 1.0=model_b)
    #[arg(long = "t", default_value = "0.5")]
    pub t: f32,

    /// Weight for model_a in linear/ties methods
    #[arg(long = "weight-a", default_value = "0.5")]
    pub weight_a: f32,

    /// Weight for model_b in linear/ties methods
    #[arg(long = "weight-b", default_value = "0.5")]
    pub weight_b: f32,

    /// Density for sparsification (TIES/DARE) — fraction of params to keep
    #[arg(long = "density", default_value = "0.5")]
    pub density: f32,

    /// Global task-vector scaling factor (task_arithmetic / consensus)
    #[arg(long = "lambda")]
    pub lambda: Option<f32>,

    /// Adaptive density half-width for DELLA (default 0.05)
    #[arg(long = "epsilon")]
    pub epsilon: Option<f32>,

    /// Outlier removal fraction for Breadcrumbs (default 0.01)
    #[arg(long = "gamma")]
    pub gamma: Option<f32>,

    /// TALL-mask threshold for Consensus merging (default 0.4)
    #[arg(long = "tall-lambda")]
    pub tall_lambda: Option<f32>,

    /// Minimum task count claiming a parameter for Consensus merging (default 2)
    #[arg(long = "min-tasks")]
    pub min_tasks: Option<u32>,

    /// Seed for stochastic merge methods (DARE, DELLA)
    #[arg(long = "seed")]
    pub seed: Option<u64>,

    /// Output dtype (float32, float16, bfloat16)
    #[arg(long = "dtype", default_value = "bfloat16")]
    pub dtype: String,

    /// Run Hungarian MoE expert permutation alignment against the base model
    #[arg(long = "align-moe-experts")]
    pub align_moe_experts: bool,

    /// Policy when vocabulary tensors differ in row count (error, truncate, extend)
    #[arg(long = "vocab-mismatch", default_value = "error", value_parser = ["error", "truncate", "extend"])]
    pub vocab_mismatch: String,

    /// Allow merging tensors whose source dtypes disagree across models
    #[arg(long = "allow-mixed-dtype")]
    pub allow_mixed_dtype: bool,

    /// Validate shapes, dtypes, and sanity checks without writing output tensors
    #[arg(long = "dry-run")]
    pub dry_run: bool,
}

impl From<MergeArgs> for MergeSpec {
    fn from(a: MergeArgs) -> Self {
        MergeSpec {
            config: a.config,
            model_a: a.model_a.unwrap_or_default(),
            model_b: a.model_b.unwrap_or_default(),
            output: a.output.unwrap_or_default(),
            method: a.method,
            base: a.base,
            t: a.t,
            weight_a: a.weight_a,
            weight_b: a.weight_b,
            density: a.density,
            lambda_scale: a.lambda,
            epsilon: a.epsilon,
            gamma: a.gamma,
            tall_lambda: a.tall_lambda,
            min_tasks: a.min_tasks,
            seed: a.seed,
            dtype: a.dtype,
            align_moe_experts: a.align_moe_experts,
            vocab_mismatch: a.vocab_mismatch,
            allow_mixed_dtype: a.allow_mixed_dtype,
            dry_run: a.dry_run,
        }
    }
}
