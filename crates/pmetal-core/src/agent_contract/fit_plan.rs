use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::AgentErrorEnvelope;
use crate::fit::{DeviceSpec, FitLevel, ModelSpec, estimate_fit};

/// Recommended execution path chosen by the pre-download fit & auto-adaptation engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedExecutionPath {
    /// Fits comfortably with resident weights at current precision.
    Resident,
    /// Fits resident via 4-bit QLoRA (NF4 + double quant + Cut Cross-Entropy).
    Qlora,
    /// Streams frozen layers from NVMe/SSD (`PSSS` / safetensors) while keeping adapters resident.
    StreamedSsd,
    /// Refused before download: even streamed execution exceeds the safe budget.
    Refused,
}

/// One automatic adaptation applied before download to fit the host device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitAdaptationHint {
    /// Parameter name being adapted (e.g. `"quantization"`, `"stream_layers"`, `"max_seq_len"`).
    pub field: String,
    /// Previous / default value.
    pub from_value: String,
    /// Adapted value selected for this device.
    pub to_value: String,
    /// Concrete CLI flag expressing the adaptation.
    pub flag: String,
    /// Human-readable reason explaining why this adaptation was chosen.
    pub reason: String,
}

/// Machine-readable pre-download fit and auto-adaptation plan returned by `pmetal fit --json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreDownloadFitPlan {
    /// Whether the model fits resident at its requested settings.
    pub fits_resident: bool,
    /// Whether the model fits via out-of-core SSD layer streaming (`--stream-layers`).
    pub fits_streamed: bool,
    /// Chosen execution path after walking the adaptation ladder.
    pub recommended_path: RecommendedExecutionPath,
    /// Estimated peak memory in GB for the recommended path.
    pub estimated_peak_gb: f64,
    /// Safe GPU/unified memory budget in GB (82% of recommended working set).
    pub safe_budget_gb: f64,
    /// Ordered adaptations applied to make the workload fit without prompting.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adaptations: Vec<FitAdaptationHint>,
    /// Copyable `pmetal` command implementing the adapted plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_command: Option<String>,
    /// Structured `pmetal.error.v1` refusal when `recommended_path == Refused`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<AgentErrorEnvelope>,
}

fn hint(
    field: &str,
    from_value: impl Into<String>,
    to_value: impl Into<String>,
    flag: impl Into<String>,
    reason: impl Into<String>,
) -> FitAdaptationHint {
    FitAdaptationHint {
        field: field.to_owned(),
        from_value: from_value.into(),
        to_value: to_value.into(),
        flag: flag.into(),
        reason: reason.into(),
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_plan(
    fits_resident: bool,
    fits_streamed: bool,
    recommended_path: RecommendedExecutionPath,
    estimated_peak_gb: f64,
    safe_budget_gb: f64,
    adaptations: Vec<FitAdaptationHint>,
    suggested_command: Option<String>,
    refusal: Option<AgentErrorEnvelope>,
) -> PreDownloadFitPlan {
    PreDownloadFitPlan {
        fits_resident,
        fits_streamed,
        recommended_path,
        estimated_peak_gb: round2(estimated_peak_gb),
        safe_budget_gb: round2(safe_budget_gb),
        adaptations,
        suggested_command,
        refusal,
    }
}

/// Evaluate pre-download memory fit and produce zero-prompt auto-adaptation hints
/// following an "adapt, then refuse" contract before downloading weights.
pub fn evaluate_pre_download_fit(
    model_id: &str,
    spec: &ModelSpec,
    device: &DeviceSpec,
    for_training: bool,
) -> PreDownloadFitPlan {
    let safe_budget_gb = (device.memory_gb * 0.82).max(0.5);
    let base_est = estimate_fit(spec, device);
    let base_req = if for_training {
        base_est.training_memory_gb
    } else {
        base_est.total_required_gb
    };
    let fits_resident = base_req <= safe_budget_gb
        && if for_training {
            base_est.training_fit != FitLevel::TooLarge
        } else {
            base_est.fit_level != FitLevel::TooLarge
        };

    if fits_resident {
        let cmd = if for_training {
            format!(
                "pmetal train --model {model_id} --dataset <data.jsonl> --auto --max-seq-len {}",
                spec.context_length
            )
        } else {
            format!("pmetal infer --model {model_id}")
        };
        return fit_plan(
            true,
            true,
            RecommendedExecutionPath::Resident,
            base_req,
            safe_budget_gb,
            Vec::new(),
            Some(cmd),
            None,
        );
    }

    let mut adaptations = Vec::new();
    if for_training {
        // Step 1: Try 4-bit QLoRA (NF4 + double-quant + CCE) before streaming.
        let mut qlora_spec = spec.clone();
        qlora_spec.quantization = "nf4".to_owned();
        qlora_spec.weight_bytes = None;
        qlora_spec.training_cce = true;
        let qlora_est = estimate_fit(&qlora_spec, device);
        if qlora_est.training_memory_gb <= safe_budget_gb {
            adaptations.push(hint(
                "quantization",
                spec.quantization.clone(),
                "nf4",
                "--quantization nf4 --double-quant",
                format!("resident {} training (~{base_req:.1} GB) exceeds safe budget ({safe_budget_gb:.1} GB)", spec.quantization),
            ));
            adaptations.push(hint(
                "cut_cross_entropy",
                spec.training_cce.to_string(),
                "true",
                "--cut-cross-entropy",
                "chunked logits avoid full [seq, vocab] fp32 allocation",
            ));
            let cmd = format!(
                "pmetal train --model {model_id} --dataset <data.jsonl> --quantization nf4 --double-quant --cut-cross-entropy --optimizer adamw_8bit --max-seq-len {}",
                spec.context_length
            );
            return fit_plan(
                false,
                true,
                RecommendedExecutionPath::Qlora,
                qlora_est.training_memory_gb,
                safe_budget_gb,
                adaptations,
                Some(cmd),
                None,
            );
        }

        // Step 2: Out-of-core SSD layer streaming (`--stream-layers`), reducing seq_len if needed.
        let layers = spec.num_layers.unwrap_or(if spec.params_b >= 60.0 {
            80
        } else if spec.params_b >= 25.0 {
            64
        } else {
            32
        }) as f64;
        let hidden = spec.hidden_size.map_or_else(
            || (spec.params_b * 1e9 / (12.0 * layers)).sqrt(),
            |h| h as f64,
        );
        let vocab = spec.vocab_size.unwrap_or(151_936) as f64;
        let bytes_per_layer_gb = (spec.params_b * 0.55) / layers.max(1.0);
        let embed_gb = (vocab * hidden * 2.0) / 1e9;
        // Geometric rank-16 LoRA (~14 projections * hidden * rank/layer) with 8-bit AdamW (~8 B/param).
        let lora_gb = (layers * 14.0 * hidden * 16.0 * 8.0 / 1e9).max(0.08);
        let base_streamed_gb = (2.0 * bytes_per_layer_gb) + embed_gb + lora_gb + 0.75;

        for seq in [spec.context_length.min(1024), 512, 256, 128] {
            if seq == 0 {
                continue;
            }
            let peak_gb =
                base_streamed_gb + (f64::from(seq) * hidden * (2.0 * layers + 16.0) * 2.0) / 1e9;
            if peak_gb <= safe_budget_gb {
                adaptations.push(hint(
                    "stream_layers",
                    "false",
                    "true",
                    "--stream-layers",
                    format!("even 4-bit QLoRA (~{:.1} GB) exceeds safe budget ({safe_budget_gb:.1} GB); streaming 2 layers from NVMe/PSSS", qlora_est.training_memory_gb),
                ));
                if seq < spec.context_length {
                    adaptations.push(hint(
                        "max_seq_len",
                        spec.context_length.to_string(),
                        seq.to_string(),
                        format!("--max-seq-len {seq}"),
                        format!("lowered sequence length to keep boundary checkpoints within {safe_budget_gb:.1} GB"),
                    ));
                }
                let cmd = format!(
                    "pmetal train --model {model_id} --dataset <data.jsonl> --stream-layers --batch-size 1 --gradient-accumulation-steps 1 --max-seq-len {seq}"
                );
                return fit_plan(
                    false,
                    true,
                    RecommendedExecutionPath::StreamedSsd,
                    peak_gb,
                    safe_budget_gb,
                    adaptations,
                    Some(cmd),
                    None,
                );
            }
        }

        let min_streamed_gb =
            base_streamed_gb + (128.0 * hidden * (2.0 * layers + 16.0) * 2.0) / 1e9;
        let rem = BTreeMap::from([
            ("stream_layers".to_owned(), Value::from(true)),
            ("max_seq_len".to_owned(), Value::from(128)),
            (
                "min_required_gb".to_owned(),
                Value::from(round2(min_streamed_gb)),
            ),
            (
                "safe_budget_gb".to_owned(),
                Value::from(round2(safe_budget_gb)),
            ),
        ]);
        let refusal = AgentErrorEnvelope::oom_predicted(
            model_id,
            min_streamed_gb,
            safe_budget_gb,
            rem,
            "Even streamed LoRA at seq_len=128 exceeds this Mac's unified memory; choose a smaller model or a higher-RAM Mac.",
        );
        return fit_plan(
            false,
            false,
            RecommendedExecutionPath::Refused,
            min_streamed_gb,
            safe_budget_gb,
            adaptations,
            None,
            Some(refusal),
        );
    }

    // Inference adaptation ladder: try 4-bit/3-bit quant + q8/q4 KV cache.
    for &(quant, kv_bits) in &[
        ("mlx-4bit", None),
        ("mlx-4bit", Some(8)),
        ("Q4_K_M", Some(4)),
        ("Q3_K_M", Some(4)),
    ] {
        let mut cand = spec.clone();
        cand.quantization = quant.to_owned();
        cand.weight_bytes = None;
        cand.kv_cache_bits = kv_bits;
        let est = estimate_fit(&cand, device);
        if est.total_required_gb <= safe_budget_gb {
            if quant != spec.quantization {
                adaptations.push(hint(
                    "quantization",
                    spec.quantization.clone(),
                    quant,
                    format!("--quant {quant}"),
                    format!(
                        "{} (~{base_req:.1} GB) exceeds safe budget ({safe_budget_gb:.1} GB)",
                        spec.quantization
                    ),
                ));
            }
            if let Some(bits) = kv_bits {
                adaptations.push(hint(
                    "kv_bits",
                    spec.kv_cache_bits
                        .map_or_else(|| "fp16".to_owned(), |b| format!("q{b}")),
                    format!("q{bits}"),
                    format!("--kv-bits {bits}"),
                    "quantized KV cache preserves context headroom",
                ));
            }
            let cmd = kv_bits.map_or_else(
                || format!("pmetal infer --model {model_id}"),
                |b| format!("pmetal infer --model {model_id} --kv-bits {b}"),
            );
            return fit_plan(
                false,
                false,
                RecommendedExecutionPath::Qlora,
                est.total_required_gb,
                safe_budget_gb,
                adaptations,
                Some(cmd),
                None,
            );
        }
    }

    let rem = BTreeMap::from([
        ("required_gb".to_owned(), Value::from(round2(base_req))),
        (
            "safe_budget_gb".to_owned(),
            Value::from(round2(safe_budget_gb)),
        ),
        ("kv_bits".to_owned(), Value::from(4)),
    ]);
    let refusal = AgentErrorEnvelope::oom_predicted(
        model_id,
        base_req,
        safe_budget_gb,
        rem,
        "Try a 4-bit/3-bit checkpoint, lower --context, or enable --kv-bits 4.",
    );
    fit_plan(
        false,
        false,
        RecommendedExecutionPath::Refused,
        base_req,
        safe_budget_gb,
        adaptations,
        None,
        Some(refusal),
    )
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}
