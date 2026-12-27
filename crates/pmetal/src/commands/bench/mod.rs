use super::machine_load::{ConditionsWatch, MeasurementConditions};
use crate::cli::bench::{GdnBenchmarkStage, WorkloadBenchmarkPreset, WorkloadInferenceContext};
use anyhow::Context;
use pmetal::inference_runner::{CacheModeRequest, select_cache_mode_for_model};
use pmetal_cache::kv_cache::CacheMode;
use pmetal_core::{LoraConfig, StepMetrics, TrainingCallback, TrainingConfig};
use pmetal_data::{DatasetColumnConfig, DatasetFormat, TextSample, Tokenizer, TrainingDataset};
use pmetal_metal::MetalContext;
use pmetal_metal::context::{DeviceTier, MemoryBandwidthSource};
use pmetal_models::architectures::deepseek::{DeepSeekConfig, DeepSeekMoE};
use pmetal_models::architectures::llama4::{Llama4MoE, Llama4TextConfig};
use pmetal_models::architectures::qwen3_moe::{Qwen3MoEBlock, Qwen3MoEConfig};
use pmetal_models::dispatcher::{DynamicModel, DynamicModelLoadOptions};
use pmetal_runtime::compat::module::ModuleParameters as _;
use pmetal_runtime::compat::{Array, ops};
use pmetal_runtime::nn::gated_delta_update_with_chunk_size_override;
use pmetal_trainer::orchestrator::run_training;
use pmetal_trainer::{DispatchConfig, TrainingJobConfig};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Steps run before the measured ones: the first compiles kernels and sizes
/// buffers, the second settles the allocator.
const TRAIN_BENCH_WARMUP_STEPS: usize = 2;
/// Steps measured.
const TRAIN_BENCH_MEASURED_STEPS: usize = 8;

/// What the measured steps of a training benchmark came to.
#[derive(Debug, Clone, PartialEq)]
struct TrainStepSummary {
    measured: usize,
    tokens_per_step: f64,
    median_step_ms: f64,
    min_step_ms: f64,
    max_step_ms: f64,
    median_tokens_per_sec: f64,
}

/// The steps after the first `warmup`, as one summary; `None` when no step
/// was left to measure.
fn summarize_training_steps(steps: &[StepMetrics], warmup: usize) -> Option<TrainStepSummary> {
    let measured = steps.get(warmup..).filter(|s| !s.is_empty())?;
    let mut step_ms: Vec<f64> = measured.iter().map(|s| s.total_ms).collect();
    let mut tokens_per_sec: Vec<f64> = measured
        .iter()
        .map(|s| s.tokens as f64 / (s.total_ms / 1000.0))
        .collect();
    let tokens: Vec<f64> = measured.iter().map(|s| s.tokens as f64).collect();
    Some(TrainStepSummary {
        measured: measured.len(),
        tokens_per_step: mean(&tokens),
        min_step_ms: step_ms.iter().copied().fold(f64::INFINITY, f64::min),
        max_step_ms: step_ms.iter().copied().fold(0.0, f64::max),
        median_step_ms: median(&mut step_ms),
        median_tokens_per_sec: median(&mut tokens_per_sec),
    })
}

/// `rows` rows of text, each far longer than `seq_len` tokens (the trainer
/// cuts a row to `seq_len`, so every row is a full one). Rows differ, so no
/// batch is `rows` copies of one sample.
fn write_synthetic_training_set(path: &Path, rows: usize, seq_len: usize) -> anyhow::Result<()> {
    const WORDS: [&str; 24] = [
        "the", "model", "reads", "a", "long", "sequence", "of", "ordinary", "words", "and",
        "learns", "to", "predict", "each", "next", "token", "from", "those", "that", "came",
        "before", "it", "in", "context",
    ];
    // Under eight characters to the token for any tokenizer that has seen
    // English, so this is more than `seq_len` tokens.
    let chars = seq_len.saturating_mul(8);
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    for row in 0..rows {
        let mut text = String::with_capacity(chars + 16);
        let mut word = row;
        while text.len() < chars {
            text.push_str(WORDS[word % WORDS.len()]);
            text.push(' ');
            word += 7;
        }
        writeln!(file, "{}", serde_json::json!({ "text": text }))?;
    }
    file.flush()?;
    Ok(())
}

/// `pmetal bench`: the time of a LoRA training step on the model, as
/// `pmetal train` takes it (forward, loss, backward, optimizer) on batches
/// of `batch_size` rows of `seq_len` tokens.
pub(crate) async fn run_benchmark(
    model: &str,
    batch_size: usize,
    seq_len: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(batch_size > 0, "--batch-size must be greater than 0");
    anyhow::ensure!(seq_len > 0, "--seq-len must be greater than 0");
    let watch = ConditionsWatch::start();
    let steps = TRAIN_BENCH_WARMUP_STEPS + TRAIN_BENCH_MEASURED_STEPS;

    let device = workload_benchmark_device()?;
    println!("Training benchmark");
    println!("  Model:        {model}");
    println!("  Device:       {} ({})", device.name, device.tier);
    println!(
        "  Batch:        {batch_size} x {seq_len} tokens, {steps} steps ({TRAIN_BENCH_WARMUP_STEPS} warmup, \
         {TRAIN_BENCH_MEASURED_STEPS} measured), the LoRA defaults of `pmetal train`"
    );

    let dir = std::env::temp_dir().join(format!("pmetal-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dataset = dir.join("synthetic.jsonl");
    write_synthetic_training_set(&dataset, steps * batch_size, seq_len)?;

    let spec = pmetal_core::jobs::TrainSpec {
        model: model.to_string(),
        dataset: dataset.display().to_string(),
        output_dir: dir.join("output").display().to_string(),
        batch_size,
        max_seq_len: seq_len,
        gradient_accumulation_steps: 1,
        epochs: 1,
        max_steps: Some(steps),
        warmup_steps: 0,
        logging_steps: 1,
        // One row to a sequence: the batch is exactly batch_size x seq_len.
        no_sequence_packing: true,
        ..Default::default()
    };
    let config = TrainingJobConfig::from_spec(&spec).map_err(anyhow::Error::msg)?;

    println!("\nTraining...");
    let collector = StepMetricsCollector::new();
    let outcome = run_training(config, None, vec![Box::new(collector.clone())]).await;
    // The synthetic set and the adapter it trained are scratch.
    let _ = std::fs::remove_dir_all(&dir);
    let result = outcome?;

    let summary = summarize_training_steps(&collector.snapshot(), TRAIN_BENCH_WARMUP_STEPS)
        .context("the run finished without a measured step")?;
    let stats = pmetal_runtime::memory::get_memory_stats();
    println!("\nResults ({} measured steps)", summary.measured);
    println!(
        "  Step time:    median {:.1} ms (min {:.1}, max {:.1})",
        summary.median_step_ms, summary.min_step_ms, summary.max_step_ms
    );
    println!(
        "  Throughput:   median {:.0} tokens/s ({:.0} tokens per step)",
        summary.median_tokens_per_sec, summary.tokens_per_step
    );
    if summary.tokens_per_step < (batch_size * seq_len) as f64 * 0.98 {
        println!(
            "  Note:         steps held fewer tokens than batch x seq-len ({}): the model's \
             tokenizer cut the synthetic rows short",
            batch_size * seq_len
        );
    }
    println!("  Peak memory:  {:.2} GB", stats.peak_gb());
    println!("  Final loss:   {:.4}", result.final_loss);
    println!("\nConditions: {}", watch.finish().describe());
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WorkloadBenchmarkReport {
    version: String,
    generated_at_unix_ms: u128,
    device: KernelBenchmarkDevice,
    /// The machine's load around the run: numbers measured on a busy machine
    /// are provisional.
    #[serde(default)]
    conditions: MeasurementConditions,
    workload: WorkloadBenchmarkConfig,
    inference: WorkloadBenchmarkSection<InferenceWorkloadMetrics>,
    training: WorkloadBenchmarkSection<TrainingWorkloadMetrics>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GdnDecodeBenchmarkReport {
    version: String,
    generated_at_unix_ms: u128,
    device: KernelBenchmarkDevice,
    /// The machine's load around the run: numbers measured on a busy machine
    /// are provisional.
    #[serde(default)]
    conditions: MeasurementConditions,
    stage: String,
    model_id: String,
    resolved_model_path: String,
    layer_idx: usize,
    batch_size: usize,
    seq_len: usize,
    input_dim: usize,
    output_dim: usize,
    warmup_iterations: usize,
    benchmark_iterations: usize,
    reference_backend: String,
    backends: Vec<GdnDecodeBackendResult>,
}

#[derive(Debug, Clone, Serialize)]
struct GdnDecodeBackendResult {
    name: String,
    max_abs_diff_vs_reference: Option<f32>,
    outcome: KernelBenchmarkOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkloadBenchmarkConfig {
    preset: Option<String>,
    model_id: String,
    dataset_id: String,
    experts_dir: Option<String>,
    resolved_model_path: String,
    resolved_dataset_path: String,
    prompt_samples: usize,
    max_prompt_tokens: usize,
    inference_prompt_len: WorkloadPromptLenSelection,
    decode_steps: usize,
    inference_warmup_passes: usize,
    inference_session_repeats: usize,
    inference_repeats: usize,
    train_samples: usize,
    train_steps: usize,
    batch_size: usize,
    max_seq_len: usize,
    training_seq_len: WorkloadTrainingSeqLenSelection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum WorkloadBenchmarkSection<T> {
    Completed(T),
    Skipped { reason: String },
    Failed { error: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InferenceWorkloadMetrics {
    session_runs: usize,
    prompt_samples: usize,
    measurement_passes: usize,
    warmup_passes: usize,
    prompt_tokens: usize,
    max_prompt_tokens: usize,
    decode_steps: usize,
    inference_repeats: usize,
    cache_mode: String,
    cache_mode_source: String,
    first_generated_token_id: Option<u32>,
    first_generated_token_text: Option<String>,
    total_prefill_ms: f64,
    prefill_tok_per_sec: f64,
    mean_prefill_tok_per_sec: f64,
    median_prefill_tok_per_sec: f64,
    total_decode_ms: f64,
    decode_tok_per_sec: f64,
    decode_ms_per_token: f64,
    mean_decode_tok_per_sec: f64,
    median_decode_tok_per_sec: f64,
    mean_decode_ms_per_token: f64,
    median_decode_ms_per_token: f64,
    mean_session_prefill_tok_per_sec: f64,
    median_session_prefill_tok_per_sec: f64,
    mean_session_decode_tok_per_sec: f64,
    median_session_decode_tok_per_sec: f64,
    mean_session_decode_ms_per_token: f64,
    median_session_decode_ms_per_token: f64,
    session_prefill_tok_per_sec: Vec<f64>,
    session_decode_tok_per_sec: Vec<f64>,
    session_decode_ms_per_token: Vec<f64>,
    /// Experts read from the packed expert files, when they are offloaded.
    expert_reads: Option<u64>,
    expert_read_bytes: Option<u64>,
    /// Time spent reading them, milliseconds.
    expert_read_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkloadPromptLenSelection {
    context_source: String,
    context_source_reason: String,
    requested_max_prompt_tokens: usize,
    effective_max_prompt_tokens: usize,
    max_prompt_tokens_source: String,
    sample_median_prompt_tokens: usize,
    sample_p95_prompt_tokens: usize,
    sample_max_prompt_tokens: usize,
    sample_truncated_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrainingWorkloadMetrics {
    train_samples: usize,
    train_steps: usize,
    batch_size: usize,
    max_seq_len: usize,
    total_tokens: usize,
    total_steps: usize,
    wall_clock_ms: f64,
    median_tok_sec: f64,
    mean_tok_sec: f64,
    median_step_ms: f64,
    mean_step_ms: f64,
    final_loss: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkloadTrainingSeqLenSelection {
    requested_max_seq_len: usize,
    effective_max_seq_len: usize,
    max_seq_len_source: String,
    sample_median_tokens: usize,
    sample_p95_tokens: usize,
    sample_max_tokens: usize,
    sample_truncated_pct: f64,
}

#[derive(Debug, Clone, Copy)]
struct WorkloadPresetConfig {
    preset: WorkloadBenchmarkPreset,
    model_id: &'static str,
    dataset_id: &'static str,
    prompt_samples: usize,
    max_prompt_tokens: usize,
    inference_context: WorkloadInferenceContext,
    decode_steps: usize,
    inference_repeats: usize,
    train_samples: usize,
    train_steps: usize,
    batch_size: usize,
    max_seq_len: usize,
}

#[derive(Clone, Default)]
struct StepMetricsCollector {
    steps: Arc<Mutex<Vec<StepMetrics>>>,
}

impl StepMetricsCollector {
    fn new() -> Self {
        Self::default()
    }

    fn snapshot(&self) -> Vec<StepMetrics> {
        self.steps.lock().expect("step metrics lock").clone()
    }
}

impl TrainingCallback for StepMetricsCollector {
    fn on_step_end_with_metrics(&mut self, metrics: &StepMetrics) {
        self.steps
            .lock()
            .expect("step metrics lock")
            .push(metrics.clone());
    }
}

fn preset_label(preset: WorkloadBenchmarkPreset) -> &'static str {
    match preset {
        WorkloadBenchmarkPreset::DenseQwen3 => "dense-qwen3",
        WorkloadBenchmarkPreset::HybridQwen3Next => "hybrid-qwen3next",
        WorkloadBenchmarkPreset::HybridQwen35Steady => "hybrid-qwen35-steady",
        WorkloadBenchmarkPreset::MoeNemotronH => "moe-nemotronh",
    }
}

fn workload_preset_config(preset: WorkloadBenchmarkPreset) -> WorkloadPresetConfig {
    match preset {
        WorkloadBenchmarkPreset::DenseQwen3 => WorkloadPresetConfig {
            preset,
            model_id: "Qwen/Qwen3-0.6B",
            dataset_id: "TeichAI/gemini-3-pro-preview-high-reasoning-250x",
            prompt_samples: 4,
            max_prompt_tokens: 0,
            inference_context: WorkloadInferenceContext::Auto,
            decode_steps: 16,
            inference_repeats: 1,
            train_samples: 4,
            train_steps: 2,
            batch_size: 1,
            max_seq_len: 0,
        },
        WorkloadBenchmarkPreset::HybridQwen3Next => WorkloadPresetConfig {
            preset,
            model_id: "Qwen/Qwen3.5-0.8B",
            dataset_id: "TeichAI/gemini-3-pro-preview-high-reasoning-250x",
            prompt_samples: 4,
            max_prompt_tokens: 0,
            inference_context: WorkloadInferenceContext::TextPrefix,
            decode_steps: 8,
            inference_repeats: 1,
            train_samples: 0,
            train_steps: 0,
            batch_size: 1,
            max_seq_len: 0,
        },
        WorkloadBenchmarkPreset::HybridQwen35Steady => WorkloadPresetConfig {
            preset,
            model_id: "Qwen/Qwen3.5-0.8B",
            dataset_id: "TeichAI/gemini-3-pro-preview-high-reasoning-250x",
            prompt_samples: 2,
            max_prompt_tokens: 0,
            inference_context: WorkloadInferenceContext::TextPrefix,
            decode_steps: 64,
            inference_repeats: 3,
            train_samples: 0,
            train_steps: 0,
            batch_size: 1,
            max_seq_len: 0,
        },
        WorkloadBenchmarkPreset::MoeNemotronH => WorkloadPresetConfig {
            preset,
            model_id: "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
            dataset_id: "TeichAI/gemini-3-pro-preview-high-reasoning-250x",
            prompt_samples: 2,
            max_prompt_tokens: 512,
            inference_context: WorkloadInferenceContext::TextPrefix,
            decode_steps: 4,
            inference_repeats: 1,
            train_samples: 0,
            train_steps: 0,
            batch_size: 1,
            max_seq_len: 0,
        },
    }
}

struct GdnInputProjectionBenchmarkSetup {
    model_path: PathBuf,
    layer_idx: usize,
    batch_size: usize,
    seq_len: usize,
    input_dim: usize,
    output_dim: usize,
    conv_dim: usize,
    value_dim: usize,
    num_v_heads: usize,
    head_v_dim: usize,
    input: Array,
    input_data: Vec<f32>,
    qkv_weight: Array,
    qkv_weight_t: Array,
    z_weight: Array,
    z_weight_t: Array,
    b_weight: Array,
    b_weight_t: Array,
    a_weight: Array,
    a_weight_t: Array,
    qkv_z_combined_weight: Array,
    qkv_z_combined_weight_t: Array,
    combined_weight: Array,
    combined_weight_t: Array,
    combined_weight_data: Vec<f32>,
    reference_output_data: Vec<f32>,
}

struct GdnLinearProjectionBenchmarkSetup {
    model_path: PathBuf,
    layer_idx: usize,
    batch_size: usize,
    seq_len: usize,
    input_dim: usize,
    output_dim: usize,
    input: Array,
    input_data: Vec<f32>,
    weight: Array,
    weight_t: Array,
    weight_data: Vec<f32>,
    reference_output_data: Vec<f32>,
}

struct GdnPrefillBenchmarkSetup {
    model_path: PathBuf,
    layer_idx: usize,
    seq_len: usize,
    input_dim: usize,
    output_dim: usize,
    q: Array,
    k: Array,
    v: Array,
    a: Array,
    b: Array,
    a_log: Array,
    dt_bias: Array,
    reference_output_data: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
enum GdnBenchmarkSetup {
    InputProj(GdnInputProjectionBenchmarkSetup),
    OutProj(GdnLinearProjectionBenchmarkSetup),
    Prefill(GdnPrefillBenchmarkSetup),
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct KernelBenchmarkReport {
    version: String,
    generated_at_unix_ms: u128,
    mode: &'static str,
    warmup_iterations: usize,
    benchmark_iterations: usize,
    device: KernelBenchmarkDevice,
    /// The machine's load around the run: numbers measured on a busy machine
    /// are provisional.
    #[serde(default)]
    conditions: MeasurementConditions,
    summary: KernelBenchmarkSummary,
    cases: Vec<KernelBenchmarkCaseResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KernelBenchmarkDevice {
    name: String,
    tier: String,
    architecture_gen: u32,
    gpu_core_count: u32,
    ane_core_count: u32,
    has_nax: bool,
    is_apple10_or_newer: bool,
    is_ultra_fusion: bool,
    memory_bandwidth_gbps: f64,
    memory_bandwidth_source: String,
}

#[derive(Debug, Clone, Serialize)]
struct KernelBenchmarkSummary {
    completed: usize,
    skipped: usize,
    failed: usize,
}

#[derive(Debug, Clone, Serialize)]
struct KernelBenchmarkCaseResult {
    name: String,
    category: &'static str,
    parameters: BTreeMap<String, String>,
    tuning: BTreeMap<String, String>,
    outcome: KernelBenchmarkOutcome,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum KernelBenchmarkOutcome {
    Completed {
        min_ms: f64,
        median_ms: f64,
        mean_ms: f64,
    },
    Skipped {
        reason: String,
    },
    Failed {
        error: String,
    },
}

#[derive(Debug, Clone, Copy)]
enum KernelBenchmarkCase {
    ModelMoe(ModelMoeCase),
}

#[derive(Debug, Clone, Copy)]
enum ModelMoeFamily {
    Llama4,
    Qwen3,
    DeepSeek,
}

#[derive(Debug, Clone, Copy)]
struct ModelMoeCase {
    name: &'static str,
    family: ModelMoeFamily,
    batch_size: usize,
    seq_len: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
}

#[derive(Debug, Clone, Copy)]
struct KernelBenchmarkTierProfile {
    llama4_moe: ModelMoeCase,
    qwen3_moe: ModelMoeCase,
    deepseek_moe: ModelMoeCase,
}

impl KernelBenchmarkDevice {
    fn from_properties(props: &pmetal_metal::context::DeviceProperties) -> Self {
        Self {
            name: props.name.clone(),
            tier: device_tier_label(props.device_tier).to_string(),
            architecture_gen: props.architecture_gen,
            gpu_core_count: props.gpu_core_count,
            ane_core_count: props.ane_core_count,
            has_nax: props.has_nax(),
            is_apple10_or_newer: props.is_apple10_or_newer(),
            is_ultra_fusion: props.is_ultra_fusion,
            memory_bandwidth_gbps: props.memory_bandwidth_gbps,
            memory_bandwidth_source: memory_bandwidth_source_label(props.memory_bandwidth_source)
                .to_string(),
        }
    }
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn eval_each(arrays: &[&Array]) -> anyhow::Result<()> {
    for array in arrays {
        pmetal_runtime::compat::transforms::eval([*array])?;
    }
    Ok(())
}

fn emit_benchmark_report<T: Serialize>(
    report: &T,
    output: Option<&Path>,
    json: bool,
    write_label: &str,
    print_human: impl FnOnce(&T, Option<&Path>),
) -> anyhow::Result<()> {
    let report_json = serde_json::to_string_pretty(report)?;
    if let Some(output_path) = output {
        std::fs::write(output_path, &report_json).with_context(|| {
            format!("failed to write {write_label} to {}", output_path.display())
        })?;
    }
    if json {
        println!("{report_json}");
    } else {
        print_human(report, output);
    }
    Ok(())
}

fn print_report_footer(conditions: &MeasurementConditions, output: Option<&Path>) {
    println!();
    println!("Conditions: {}", conditions.describe());
    if let Some(path) = output {
        println!();
        println!("Report written to {}", path.display());
    }
}

fn gdn_backend(
    name: &str,
    max_abs_diff_vs_reference: Option<f32>,
    outcome: KernelBenchmarkOutcome,
) -> GdnDecodeBackendResult {
    GdnDecodeBackendResult {
        name: name.to_string(),
        max_abs_diff_vs_reference,
        outcome,
    }
}

#[derive(Debug, Clone, Copy)]
struct GdnSplitDims {
    batch_size: usize,
    seq_len: usize,
    conv_dim: usize,
    value_dim: usize,
    num_v_heads: usize,
    head_v_dim: usize,
}

impl GdnInputProjectionBenchmarkSetup {
    fn dims(&self) -> GdnSplitDims {
        GdnSplitDims {
            batch_size: self.batch_size,
            seq_len: self.seq_len,
            conv_dim: self.conv_dim,
            value_dim: self.value_dim,
            num_v_heads: self.num_v_heads,
            head_v_dim: self.head_v_dim,
        }
    }
}

impl ModelMoeCase {
    #[expect(clippy::too_many_arguments, reason = "benchmark case descriptor")]
    const fn new(
        name: &'static str,
        family: ModelMoeFamily,
        batch_size: usize,
        seq_len: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Self {
        Self {
            name,
            family,
            batch_size,
            seq_len,
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        }
    }
}

mod corpus;
mod gdn;
mod workload;
mod workload_analysis;
mod workload_math;

#[allow(unused_imports)]
use corpus::*;
#[allow(unused_imports)]
use gdn::*;
#[allow(unused_imports)]
use workload::*;
#[allow(unused_imports)]
use workload_analysis::*;

pub(crate) use corpus::{run_gen_benchmark, run_kernel_benchmark_corpus};
pub(crate) use gdn::run_gdn_decode_benchmark;
pub(crate) use workload::{run_workload_benchmark, run_workload_benchmark_preset};

#[cfg(test)]
mod tests;
