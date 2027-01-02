//! `pmetal fit`: estimate whether a model fits on this device using `pmetal-hub`'s fit engine.

use std::path::Path;

use pmetal_core::{
    AGENT_FIT_SCHEMA, AgentErrorEnvelope, CertifiedRecipeMatch, PreDownloadFitPlan,
    evaluate_pre_download_fit, infer_unified_memory_gib, match_certified_mac_recipes,
};
use pmetal_hub::fit::{
    DeviceSpec, FitEstimate, FitLevel, ModelSpec, detect_quantization_from_id, estimate_fit,
    format_params, model_spec_from_dir,
};
use serde::{Deserialize, Serialize};

/// CLI arguments for `pmetal fit`.
#[derive(clap::Args, Debug, Clone)]
pub struct FitArgs {
    /// Local model directory or Hugging Face model ID (e.g. `Qwen/Qwen3-8B-4bit`).
    pub model: String,

    /// Recommend quantization / context recipes for this device.
    #[arg(long)]
    pub recommend: bool,

    /// Include certified Apple Silicon training recipes matching this model and Mac.
    #[arg(long)]
    pub recipes: bool,

    /// Target workload intent (`chat`, `coding`, `reasoning`, `train`).
    #[arg(long, value_enum)]
    pub intent: Option<FitIntent>,

    /// Context length in tokens (overrides the intent's default).
    #[arg(long)]
    pub context: Option<u32>,

    /// KV cache quantization bits (e.g. `8`, `4`, `2`).
    #[arg(long)]
    pub kv_bits: Option<u8>,

    /// Emit structured JSON receipt (`pmetal.fit.v1` or `pmetal.error.v1` on error).
    #[arg(long)]
    pub json: bool,
}

/// High-level workload intent adjusting default context sizing and recommendations.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FitIntent {
    Chat,
    Coding,
    Reasoning,
    Train,
}

impl FitIntent {
    pub fn default_context(self) -> u32 {
        match self {
            FitIntent::Chat => 8_192,
            FitIntent::Coding => 32_768,
            FitIntent::Reasoning => 16_384,
            FitIntent::Train => 2_048,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FitIntent::Chat => "chat",
            FitIntent::Coding => "coding",
            FitIntent::Reasoning => "reasoning",
            FitIntent::Train => "train",
        }
    }
}

/// One candidate quantization recipe shown by `--recommend`.
#[derive(Debug, Clone, Serialize)]
pub struct FitRecommendation {
    pub quantization: &'static str,
    pub context_length: u32,
    pub kv_bits: Option<u8>,
    pub fit_level: FitLevel,
    pub total_required_gb: f64,
    pub utilization_pct: f64,
    pub estimated_tps: f64,
    pub training_fit: FitLevel,
    pub recommended_batch_size: usize,
}

/// Structured output receipt for `pmetal fit` (`pmetal.fit.v1`).
#[derive(Debug, Clone, Serialize)]
pub struct FitReceipt {
    pub schema: &'static str,
    pub model: String,
    pub source: &'static str,
    pub params_label: String,
    pub quantization: String,
    pub device_name: String,
    pub unified_memory_gib: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intent: Option<FitIntent>,
    pub estimate: FitEstimate,
    pub adaptation_plan: PreDownloadFitPlan,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub certified_recipes: Vec<CertifiedRecipeMatch>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub recommendations: Vec<FitRecommendation>,
}

/// Run `pmetal fit`.
pub(crate) fn run_fit(args: FitArgs) -> anyhow::Result<()> {
    let json_mode =
        args.json || std::env::var("PMETAL_OUTPUT").is_ok_and(|v| v.eq_ignore_ascii_case("json"));
    let (device, device_name, unified_mem_gib) = match detect_device() {
        Ok(d) => d,
        Err(e) => {
            if json_mode {
                let env = AgentErrorEnvelope::new(
                    pmetal_core::AgentErrorCode::StackUnsupported,
                    e.to_string(),
                    Some("Run `pmetal doctor` to verify Metal device availability.".to_owned()),
                    std::collections::BTreeMap::new(),
                    None,
                );
                if let Ok(rendered) = env.to_json_pretty() {
                    println!("{rendered}");
                }
            }
            return Err(e);
        }
    };
    let (mut spec, source) = match resolve_model_spec(&args.model) {
        Ok(resolved) => resolved,
        Err(e) => {
            if json_mode {
                let env = AgentErrorEnvelope::not_found(
                    e.to_string(),
                    Some(
                        "Pass a local model directory, cached Hub ID, or a model name containing a parameter count like `Qwen/Qwen3-8B`."
                            .to_owned(),
                    ),
                );
                if let Ok(rendered) = env.to_json_pretty() {
                    println!("{rendered}");
                }
            }
            return Err(e);
        }
    };
    if let Some(ctx) = args
        .context
        .or_else(|| args.intent.map(FitIntent::default_context))
    {
        spec = spec.with_context(ctx);
    }
    if let Some(bits) = args.kv_bits {
        spec = spec.with_kv_cache_bits(Some(bits));
    }

    let include_recipes = args.recipes || args.intent == Some(FitIntent::Train) || json_mode;
    let receipt = build_receipt_for_host(
        &args.model,
        source,
        &spec,
        &device,
        &device_name,
        unified_mem_gib,
        args.intent,
        args.recommend,
        include_recipes,
    );
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        print!("{}", format_receipt_text(&receipt));
    }
    Ok(())
}

fn detect_device() -> anyhow::Result<(DeviceSpec, String, f64)> {
    let ctx = pmetal_metal::context::MetalContext::global()
        .map_err(|e| anyhow::anyhow!("Metal device unavailable for fit estimate: {e}"))?;
    let props = ctx.properties();
    let spec = DeviceSpec::from_device(
        props.recommended_working_set_size,
        props.memory_bandwidth_gbps,
        props.has_unified_memory,
    );
    let unified_gib = infer_unified_memory_gib(props.recommended_working_set_size);
    Ok((spec, props.name.clone(), unified_gib))
}

fn resolve_model_spec(model: &str) -> anyhow::Result<(ModelSpec, &'static str)> {
    let local = Path::new(model);
    if local.is_dir() {
        if let Some(spec) = model_spec_from_dir(local) {
            return Ok((spec, "local_dir"));
        }
        anyhow::bail!(
            "directory `{model}` does not contain a readable config.json for fit estimation"
        );
    }
    if pmetal_hub::is_hf_id(model) {
        if let Some(snapshot) = pmetal_hub::find_cached_model(model)
            && let Some(spec) = model_spec_from_dir(&snapshot)
        {
            return Ok((spec, "hf_cache"));
        }
    }
    let params_b = parse_params_b_from_name(model).ok_or_else(|| {
        anyhow::anyhow!(
            "could not infer parameter count for `{model}`; pass a local model directory, a cached Hub ID, or a model name containing a size like `8B`"
        )
    })?;
    let quant = detect_quantization_from_id(model);
    Ok((ModelSpec::new(params_b, quant), "heuristic_id"))
}

/// Extract parameter count in billions from common model names (e.g. `Qwen3-8B`, `0.6B`, `35B-A3B`, `500M`).
pub(crate) fn parse_params_b_from_name(name: &str) -> Option<f64> {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            let mut saw_dot = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !saw_dot)) {
                if bytes[i] == b'.' {
                    saw_dot = true;
                }
                i += 1;
            }
            let num_str = &lower[start..i];
            let unit = bytes.get(i).copied();
            let boundary_before = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
            let boundary_after = i + 1 >= bytes.len() || !bytes[i + 1].is_ascii_alphanumeric();
            if boundary_before && boundary_after && matches!(unit, Some(b'b' | b'm')) {
                if let Ok(val) = num_str.parse::<f64>()
                    && val > 0.0
                {
                    return Some(if unit == Some(b'm') {
                        val / 1000.0
                    } else {
                        val
                    });
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn build_receipt(
    model: &str,
    source: &'static str,
    spec: &ModelSpec,
    device: &DeviceSpec,
    intent: Option<FitIntent>,
    recommend: bool,
) -> FitReceipt {
    let inferred_gib = infer_unified_memory_gib((device.memory_gb * 1e9) as u64);
    build_receipt_for_host(
        model,
        source,
        spec,
        device,
        "Apple Silicon",
        inferred_gib,
        intent,
        recommend,
        intent == Some(FitIntent::Train),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_receipt_for_host(
    model: &str,
    source: &'static str,
    spec: &ModelSpec,
    device: &DeviceSpec,
    device_name: &str,
    unified_memory_gib: f64,
    intent: Option<FitIntent>,
    recommend: bool,
    include_recipes: bool,
) -> FitReceipt {
    let estimate = estimate_fit(spec, device);
    let for_training = intent == Some(FitIntent::Train);
    let adaptation_plan = evaluate_pre_download_fit(model, spec, device, for_training);
    let certified_recipes = if include_recipes {
        match_certified_mac_recipes(Some(model), device_name, unified_memory_gib)
    } else {
        Vec::new()
    };
    let recommendations = if recommend {
        build_recommendations(spec, device, intent)
    } else {
        Vec::new()
    };
    FitReceipt {
        schema: AGENT_FIT_SCHEMA,
        model: model.to_string(),
        source,
        params_label: format_params(spec.params_b),
        quantization: spec.quantization.clone(),
        device_name: device_name.to_string(),
        unified_memory_gib,
        intent,
        estimate,
        adaptation_plan,
        certified_recipes,
        recommendations,
    }
}

fn build_recommendations(
    base: &ModelSpec,
    device: &DeviceSpec,
    intent: Option<FitIntent>,
) -> Vec<FitRecommendation> {
    let candidates: &[&str] = match intent {
        Some(FitIntent::Train) => &["fp16", "mlx-8bit", "nf4", "mlx-4bit"],
        _ => &["fp16", "fp8", "mlx-8bit", "mlx-4bit", "Q4_K_M", "Q3_K_M"],
    };
    let kv_bits = match intent {
        Some(FitIntent::Coding | FitIntent::Reasoning) if base.kv_cache_bits.is_none() => Some(8),
        _ => base.kv_cache_bits,
    };
    candidates
        .iter()
        .map(|&quant| {
            let mut candidate = ModelSpec::new(base.params_b, quant)
                .with_context(base.context_length)
                .with_kv_cache_bits(kv_bits);
            candidate.kv = base.kv;
            candidate.num_kv_heads = base.num_kv_heads;
            candidate.head_dim = base.head_dim;
            candidate.num_layers = base.num_layers;
            candidate.hidden_size = base.hidden_size;
            candidate.vocab_size = base.vocab_size;
            candidate.is_moe = base.is_moe;
            candidate.num_experts = base.num_experts;
            candidate.active_experts = base.active_experts;
            candidate.active_params_b = base.active_params_b;
            let est = estimate_fit(&candidate, device);
            FitRecommendation {
                quantization: quant,
                context_length: candidate.context_length,
                kv_bits,
                fit_level: est.fit_level,
                total_required_gb: est.total_required_gb,
                utilization_pct: est.utilization_pct,
                estimated_tps: est.estimated_tps,
                training_fit: est.training_fit,
                recommended_batch_size: est.recommended_batch_size,
            }
        })
        .collect()
}

pub(crate) fn format_receipt_text(receipt: &FitReceipt) -> String {
    let e = &receipt.estimate;
    let mut out = String::from("PMetal Fit Receipt\n==================\n");
    out.push_str(&format!(
        "Model:          {} ({}, {}, source={})\n",
        receipt.model, receipt.params_label, receipt.quantization, receipt.source
    ));
    if let Some(intent) = receipt.intent {
        out.push_str(&format!(
            "Intent:         {} (context {} tokens)\n",
            intent.label(),
            e.context_length
        ));
    } else {
        out.push_str(&format!("Context:        {} tokens\n", e.context_length));
    }
    out.push_str(&format!(
        "Inference Fit:  {} ({:.1} / {:.1} GB, {:.0}% working set)\n",
        e.fit_level.label(),
        e.total_required_gb,
        e.available_gb,
        e.utilization_pct
    ));
    out.push_str(&format!(
        "Breakdown:      weights {:.1} GB{} + KV {:.1} GB + overhead {:.1} GB\n",
        e.weights_gb,
        if e.weights_measured { "" } else { " (est.)" },
        e.kv_cache_gb,
        e.overhead_gb
    ));
    out.push_str(&format!("Est. Decode:    ~{:.0} tok/s\n", e.estimated_tps));
    out.push_str(&format!(
        "Training (LoRA): {} ({:.1} GB, rec. batch={})\n",
        e.training_fit.label(),
        e.training_memory_gb,
        e.recommended_batch_size
    ));
    for note in &e.notes {
        out.push_str(&format!("  Note: {note}\n"));
    }
    let plan = &receipt.adaptation_plan;
    out.push_str(&format!(
        "Auto-Adapt:     {:?} (est. {:.1} / {:.1} GB safe budget)\n",
        plan.recommended_path, plan.estimated_peak_gb, plan.safe_budget_gb
    ));
    for hint in &plan.adaptations {
        out.push_str(&format!(
            "  Adapt {}: {} -> {} ({}) — {}\n",
            hint.field, hint.from_value, hint.to_value, hint.flag, hint.reason
        ));
    }
    if let Some(ref cmd) = plan.suggested_command {
        out.push_str(&format!("  Command:      {cmd}\n"));
    }
    if !receipt.certified_recipes.is_empty() {
        out.push_str("\nCertified Apple Silicon Recipes:\n");
        for r in &receipt.certified_recipes {
            out.push_str(&format!(
                "  {:<34} [{:?}] path={:<12} peak~{:.1} GiB  disk>={} GB\n",
                r.id, r.status, r.path, r.expected_peak_gib, r.min_disk_gb
            ));
        }
    }
    if !receipt.recommendations.is_empty() {
        out.push_str("\nRecommendations:\n");
        for r in &receipt.recommendations {
            let kv = r
                .kv_bits
                .map_or_else(|| "fp16".to_string(), |b| format!("q{b}"));
            out.push_str(&format!(
                "  {:<10} [{:<9}] {:>5.1} GB ({:>3.0}%)  ~{:>4.0} tok/s  KV:{:<4}  train:{} (bs={})\n",
                r.quantization,
                r.fit_level.label(),
                r.total_required_gb,
                r.utilization_pct,
                r.estimated_tps,
                kv,
                r.training_fit.label(),
                r.recommended_batch_size
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_sizes_from_names() {
        assert_eq!(parse_params_b_from_name("Qwen/Qwen3-0.6B"), Some(0.6));
        assert_eq!(parse_params_b_from_name("Qwen/Qwen3-8B-4bit"), Some(8.0));
        assert_eq!(
            parse_params_b_from_name("meta-llama/Llama-3.1-70B-Instruct"),
            Some(70.0)
        );
        assert_eq!(parse_params_b_from_name("acme/tiny-500M"), Some(0.5));
        assert_eq!(parse_params_b_from_name("acme/no-size-here"), None);
    }

    #[test]
    fn receipt_and_recommendations_use_hub_fit_engine() {
        let device = DeviceSpec::from_device(24 * 1_000_000_000, 273.0, true);
        let spec =
            ModelSpec::new(8.0, "mlx-4bit").with_context(FitIntent::Coding.default_context());
        let receipt = build_receipt(
            "Qwen/Qwen3-8B-4bit",
            "heuristic_id",
            &spec,
            &device,
            Some(FitIntent::Coding),
            true,
        );
        assert_eq!(receipt.estimate.fit_level, FitLevel::Fits);
        assert_eq!(receipt.estimate.context_length, 32_768);
        assert!(!receipt.recommendations.is_empty());
        let text = format_receipt_text(&receipt);
        assert!(text.contains("PMetal Fit Receipt"));
        assert!(text.contains("Recommendations:"));
        assert!(text.contains("coding"));
    }

    #[test]
    fn train_intent_highlights_training_candidates() {
        let device = DeviceSpec::from_device(48 * 1_000_000_000, 273.0, true);
        let spec = ModelSpec::new(8.0, "fp16").with_context(FitIntent::Train.default_context());
        let receipt = build_receipt(
            "Qwen/Qwen3-8B",
            "heuristic_id",
            &spec,
            &device,
            Some(FitIntent::Train),
            true,
        );
        assert_eq!(receipt.schema, "pmetal.fit.v1");
        assert_eq!(receipt.estimate.context_length, 2_048);
        assert!(
            receipt
                .recommendations
                .iter()
                .any(|r| r.quantization == "nf4")
        );
        assert!(!receipt.certified_recipes.is_empty());
        let text = format_receipt_text(&receipt);
        assert!(text.contains("Auto-Adapt:"));
        assert!(text.contains("Certified Apple Silicon Recipes:"));
    }

    #[test]
    fn fit_receipt_adapts_72b_to_streamed_ssd_on_16gb_mac() {
        let m4_16g = DeviceSpec::from_device(12 * 1_000_000_000, 120.0, true);
        let mut spec =
            ModelSpec::new(72.0, "fp16").with_context(FitIntent::Train.default_context());
        spec.num_layers = Some(80);
        spec.hidden_size = Some(8192);
        spec.vocab_size = Some(152_064);
        let receipt = build_receipt_for_host(
            "Qwen/Qwen2.5-72B-Instruct",
            "heuristic_id",
            &spec,
            &m4_16g,
            "Apple M4",
            16.0,
            Some(FitIntent::Train),
            false,
            true,
        );
        assert_eq!(receipt.schema, "pmetal.fit.v1");
        assert_eq!(
            receipt.adaptation_plan.recommended_path,
            pmetal_core::RecommendedExecutionPath::StreamedSsd
        );
        assert!(
            receipt
                .certified_recipes
                .iter()
                .any(|r| r.id == "mac-m4-16g-qwen2.5-72b-ssd"
                    && r.status == pmetal_core::MachineMatchStatus::Certified)
        );
    }
}
