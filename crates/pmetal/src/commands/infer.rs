use std::path::Path;

use anyhow::Context;
use pmetal_core::jobs::InferSpec;
use pmetal_models::{
    DynamicModel, StopReason,
    architectures::{Qwen3NextForwardProfile, Qwen3NextLayerProfile},
};
use pmetal_runtime::compat::{Array, Exception};
use std::collections::BTreeMap;

#[derive(Debug, serde::Serialize, PartialEq, Eq)]
struct HybridProfileSectionSummary {
    name: String,
    total_us: u64,
}

#[derive(Debug, serde::Serialize, PartialEq, Eq)]
struct HybridProfileKindSummary {
    layer_kind: String,
    layer_count: usize,
    total_us: u64,
    top_sections: Vec<HybridProfileSectionSummary>,
}

#[derive(Debug, serde::Serialize, PartialEq, Eq)]
struct HybridPhaseProfileSummary {
    layer_total_us: u64,
    non_layer_us: u64,
    layer_kind_totals: Vec<HybridProfileKindSummary>,
    top_sections: Vec<HybridProfileSectionSummary>,
}

#[derive(Debug, serde::Serialize)]
struct HybridLayerProfileReport {
    model: String,
    architecture: String,
    prompt_tokens: usize,
    decode_token_id: u32,
    decode_token_text: String,
    prefill: Qwen3NextForwardProfile,
    prefill_summary: HybridPhaseProfileSummary,
    decode: Qwen3NextForwardProfile,
    decode_summary: HybridPhaseProfileSummary,
}

fn build_qwen3_next_phase_summary(profile: &Qwen3NextForwardProfile) -> HybridPhaseProfileSummary {
    let mut by_kind: BTreeMap<String, (usize, u64, BTreeMap<String, u64>)> = BTreeMap::new();
    let mut overall_sections: BTreeMap<String, u64> = BTreeMap::new();
    let mut layer_total_us = 0u64;

    for layer in &profile.layers {
        layer_total_us += layer.total_us;
        let entry = by_kind
            .entry(layer.layer_kind.clone())
            .or_insert_with(|| (0, 0, BTreeMap::new()));
        entry.0 += 1;
        entry.1 += layer.total_us;
        for section in &layer.sections {
            *entry.2.entry(section.name.clone()).or_default() += section.elapsed_us;
            *overall_sections.entry(section.name.clone()).or_default() += section.elapsed_us;
        }
    }

    let mut layer_kind_totals: Vec<_> = by_kind
        .into_iter()
        .map(|(layer_kind, (layer_count, total_us, sections))| {
            let mut top_sections: Vec<_> = sections
                .into_iter()
                .map(|(name, total_us)| HybridProfileSectionSummary { name, total_us })
                .collect();
            top_sections.sort_by_key(|section| std::cmp::Reverse(section.total_us));
            top_sections.truncate(6);
            HybridProfileKindSummary {
                layer_kind,
                layer_count,
                total_us,
                top_sections,
            }
        })
        .collect();
    layer_kind_totals.sort_by_key(|kind| std::cmp::Reverse(kind.total_us));

    let mut top_sections: Vec<_> = overall_sections
        .into_iter()
        .map(|(name, total_us)| HybridProfileSectionSummary { name, total_us })
        .collect();
    top_sections.sort_by_key(|section| std::cmp::Reverse(section.total_us));
    top_sections.truncate(10);

    HybridPhaseProfileSummary {
        layer_total_us,
        non_layer_us: profile.total_us.saturating_sub(layer_total_us),
        layer_kind_totals,
        top_sections,
    }
}

fn print_qwen3_next_profile_summary(
    label: &str,
    profile: &Qwen3NextForwardProfile,
    summary: &HybridPhaseProfileSummary,
) {
    println!("\n=== {label} Profile ===");
    println!(
        "Total: {:.3} ms | Embed: {:.3} ms | Final norm: {:.3} ms | LM head: {:.3} ms",
        profile.total_us as f64 / 1000.0,
        profile.embedding_us as f64 / 1000.0,
        profile.final_norm_us as f64 / 1000.0,
        profile.lm_head_us as f64 / 1000.0
    );
    println!(
        "Layer total: {:.3} ms | Non-layer / glue: {:.3} ms",
        summary.layer_total_us as f64 / 1000.0,
        summary.non_layer_us as f64 / 1000.0
    );

    if !summary.layer_kind_totals.is_empty() {
        println!("By layer kind:");
        for kind in &summary.layer_kind_totals {
            println!(
                "  {:>16}: {:7.3} ms across {} layer(s)",
                kind.layer_kind,
                kind.total_us as f64 / 1000.0,
                kind.layer_count
            );
            for section in kind.top_sections.iter().take(4) {
                println!(
                    "    {:>22}: {:7.3} ms",
                    section.name,
                    section.total_us as f64 / 1000.0
                );
            }
        }
    }

    if !summary.top_sections.is_empty() {
        println!("Top sections overall:");
        for section in summary.top_sections.iter().take(8) {
            println!(
                "  {:>24}: {:7.3} ms",
                section.name,
                section.total_us as f64 / 1000.0
            );
        }
    }

    let mut layers: Vec<&Qwen3NextLayerProfile> = profile.layers.iter().collect();
    layers.sort_by_key(|layer| std::cmp::Reverse(layer.total_us));
    for layer in layers.into_iter().take(6) {
        println!(
            "Layer {:>2} {:>16}: {:7.3} ms",
            layer.layer_idx,
            layer.layer_kind,
            layer.total_us as f64 / 1000.0
        );
        for section in layer.sections.iter().take(8) {
            println!(
                "  {:>24}: {:7.3} ms",
                section.name,
                section.elapsed_us as f64 / 1000.0
            );
        }
    }
}

#[allow(clippy::needless_option_as_deref)]
fn run_qwen3_next_layer_profile(
    runner: &mut pmetal::inference_runner::InferenceRunner,
    model_id: &str,
    profile_output: Option<&Path>,
) -> anyhow::Result<()> {
    let prompt_token_ids = runner.state.input_ids().to_vec();
    let prompt_ids_i32: Vec<i32> = prompt_token_ids.iter().map(|id| *id as i32).collect();
    let prompt_input = Array::from_slice(&prompt_ids_i32, &[1, prompt_ids_i32.len() as i32]);
    let tokenizer = &runner.tokenizer;

    let (architecture, prefill_profile, decode_profile, decode_token_id) = runner
        .state
        .run_standard_model_with_state(|model, cache, mamba_cache| {
            let mut mamba_cache = mamba_cache;
            let architecture = model.architecture();
            let DynamicModel::Qwen3Next(qwen) = model else {
                return Err(Exception::custom(format!(
                    "--profile-layers currently supports Qwen 3.5 / qwen3_next only, got {architecture}"
                )));
            };

            let prefill_mamba = mamba_cache.as_deref_mut();
            let (prefill_logits, prefill_profile) = qwen.forward_with_cache_profiled(
                &prompt_input,
                None,
                Some(cache),
                prefill_mamba,
                "prefill",
            )?;

            let last_logits = pmetal_runtime::compat::ops::select_axis(&prefill_logits, -1, 1);
            let next_token = pmetal_runtime::compat::ops::argmax(&last_logits, -1);
            let next_token = next_token;
            next_token.eval();
            let decode_token_id = next_token.item::<u32>();
            let decode_input = Array::from_slice(&[decode_token_id as i32], &[1, 1]);

            let decode_mamba = mamba_cache.as_deref_mut();
            let (_decode_logits, decode_profile) = qwen.forward_with_cache_profiled(
                &decode_input,
                None,
                Some(cache),
                decode_mamba,
                "decode",
            )?;

            Ok((architecture.to_string(), prefill_profile, decode_profile, decode_token_id))
        })
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    let decode_token_text = tokenizer
        .decode(&[decode_token_id])
        .unwrap_or_else(|_| "<decode failed>".to_string());
    let prefill_summary = build_qwen3_next_phase_summary(&prefill_profile);
    let decode_summary = build_qwen3_next_phase_summary(&decode_profile);
    let report = HybridLayerProfileReport {
        model: model_id.to_string(),
        architecture,
        prompt_tokens: prompt_token_ids.len(),
        decode_token_id,
        decode_token_text,
        prefill: prefill_profile,
        prefill_summary,
        decode: decode_profile,
        decode_summary,
    };

    println!("\n========================================");
    println!("  PMetal Hybrid Layer Profile");
    println!("========================================");
    println!("Model:         {}", report.model);
    println!("Architecture:  {}", report.architecture);
    println!("Prompt tokens: {}", report.prompt_tokens);
    println!(
        "Decode token:  {} ({:?})",
        report.decode_token_id, report.decode_token_text
    );
    print_qwen3_next_profile_summary("Prefill", &report.prefill, &report.prefill_summary);
    print_qwen3_next_profile_summary("Decode", &report.decode, &report.decode_summary);

    if let Some(output_path) = profile_output {
        let report_json = serde_json::to_string_pretty(&report)?;
        std::fs::write(output_path, report_json).with_context(|| {
            format!(
                "failed to write profile report to {}",
                output_path.display()
            )
        })?;
        println!("\nProfile JSON written to {}", output_path.display());
    }

    Ok(())
}

/// Continue the conversation in `--messages-file` instead of answering a
/// prompt: read and checked (`pmetal_core::jobs::parse_messages`), then handed
/// to the runner as its history, the last user message being the prompt, so a
/// one-message conversation is exactly the prompt it stands for.
fn apply_messages_file(
    config: &mut pmetal::inference_runner::InferenceRunnerConfig,
    path: &str,
) -> anyhow::Result<()> {
    use pmetal_core::jobs::MAX_MESSAGES_BYTES;

    let size = std::fs::metadata(path)
        .map_err(|e| anyhow::anyhow!("--messages-file: could not read '{path}': {e}"))?
        .len();
    if size > MAX_MESSAGES_BYTES as u64 {
        anyhow::bail!(
            "--messages-file: '{path}' is larger than {} MiB",
            MAX_MESSAGES_BYTES >> 20
        );
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("--messages-file: could not read '{path}': {e}"))?;
    let messages = pmetal_core::jobs::parse_messages(&text)
        .map_err(|e| anyhow::anyhow!("--messages-file: '{path}' {e}"))?;
    config.chat = true;
    (config.chat_messages, config.prompt) = conversation(messages, config.system_message.is_some())
        .map_err(|e| anyhow::anyhow!("--messages-file: '{path}': {e}"))?;
    Ok(())
}

/// A checked conversation as the runner takes it: the history, and the prompt
/// (the last message if it is a user's, else empty and the history ends with a
/// tool's result). `has_system` is whether `--system` was also given.
fn conversation(
    messages: Vec<pmetal_core::jobs::ChatMessage>,
    has_system: bool,
) -> Result<(Option<Vec<pmetal_data::chat_templates::Message>>, String), String> {
    use pmetal_data::chat_templates::{Message, ToolCall};

    if has_system && messages.first().is_some_and(|m| m.role == "system") {
        return Err(
            "it has a system message and --system was given too; use one of them".to_string(),
        );
    }
    let mut history = Vec::with_capacity(messages.len());
    for (i, wire) in messages.into_iter().enumerate() {
        let mut message = Message::new(wire.role, wire.content);
        message.reasoning_content = wire.reasoning_content;
        message.tool_call_id = wire.tool_call_id;
        if let Some(calls) = wire.tool_calls {
            let calls: Vec<ToolCall> = serde_json::from_value(serde_json::Value::Array(calls))
                .map_err(|e| format!("message {}: tool_calls are not tool calls: {e}", i + 1))?;
            message.tool_calls = Some(calls);
        }
        history.push(message);
    }
    let prompt = match history.last() {
        Some(last) if last.role == "user" => history.pop().map(|m| m.content).unwrap_or_default(),
        _ => String::new(),
    };
    Ok(((!history.is_empty()).then_some(history), prompt))
}

/// Run inference with a model.
///
/// Uses the shared `InferenceRunner` for model loading, tokenization, chat
/// template, sampling config, and cache creation. CLI-specific features
/// (ANE, benchmark) use the runner's prepared state.
pub(crate) async fn run_inference(spec: InferSpec) -> anyhow::Result<()> {
    use pmetal::inference_runner::{InferenceRunner, InferenceRunnerConfig};
    use pmetal_data::inference_config::InferenceBackend;

    let tool_defs: Option<Vec<pmetal_data::chat_templates::ToolDefinition>> =
        match spec.tools.as_deref() {
            Some(tools_path) => {
                let json = std::fs::read_to_string(tools_path)
                    .map_err(|e| anyhow::anyhow!("--tools: could not read '{tools_path}': {e}"))?;
                let defs: Vec<pmetal_data::chat_templates::ToolDefinition> =
                    serde_json::from_str(&json).map_err(|e| {
                        anyhow::anyhow!("--tools: '{tools_path}' is not a tool list: {e}")
                    })?;
                tracing::info!("Loaded {} tool definitions from {tools_path}", defs.len());
                Some(defs)
            }
            None => None,
        };
    let validated_profile_output = spec
        .profile_output
        .as_deref()
        .map(|path| crate::validate_output_path(path, "infer profile output"))
        .transpose()?;
    // The runner's configuration comes from the spec before anything is
    // fetched, so a bad option fails at once; the model paths are filled in
    // once they are resolved.
    let mut runner_config = InferenceRunnerConfig::from_spec(&spec).map_err(anyhow::Error::msg)?;
    runner_config.tools = tool_defs;
    if let Some(path) = spec.messages_file.as_deref() {
        apply_messages_file(&mut runner_config, path)?;
    }
    let backend: InferenceBackend = spec.backend.parse().map_err(anyhow::Error::msg)?;
    let isq_mode = runner_config.isq;
    let expert_prefetch_mode = runner_config.expert_prefetch.unwrap_or_default();

    let InferSpec {
        model: ref model_id,
        lora: ref lora_path,
        image: ref images,
        video: ref videos,
        audio: ref audios,
        ref ref_audio,
        ref output_audio,
        tts_steps,
        json,
        top_logits,
        max_tokens,
        seed,
        hide_thinking,
        ref draft_model,
        mtp,
        ref mtp_model,
        mtp_draft_tokens,
        fp8,
        isq: _,
        ref experts_dir,
        ref ple_model,
        ref ple_offload,
        ane,
        ane_max_seq_len,
        ref ane_weights,
        benchmark,
        benchmark_iters,
        benchmark_prompt_tokens,
        profile_layers,
        moe_top_k,
        moe_norm_rescale,
        ref loop_layers,
        expert_cache_mb,
        cache_route,
        ple_cache_mb,
        pld,
        pld_draft_tokens,
        adaptive_verify,
        thinking_budget,
        ..
    } = spec;
    let model_id = model_id.as_str();
    let lora_path = lora_path.as_deref();
    let draft_model = draft_model.as_deref();
    let mtp_model = mtp_model.as_deref();
    let experts_dir = experts_dir.as_deref();
    let ple_model = ple_model.as_deref();
    let loop_layers = loop_layers.as_deref();
    let _ = ple_offload;
    if cache_route {
        pmetal_models::cache_route::set_global_cache_route_enabled(true);
    }
    if let Some(mb) = ple_cache_mb {
        pmetal_runtime::disk_embedding::set_default_ple_cache_mb(mb as usize);
    }
    let profile_output = validated_profile_output.as_deref();
    // With --json, stdout is the one JSON object; everything a person reads
    // (the banner, the statistics) goes to stderr.
    macro_rules! say {
        ($($arg:tt)*) => {
            if json { eprintln!($($arg)*) } else { println!($($arg)*) }
        };
    }
    #[cfg(not(feature = "ane"))]
    {
        // Only the ANE engine reads these.
        let _ = (ane_max_seq_len, ane_weights);
        if ane {
            anyhow::bail!("ANE inference requires the 'ane' feature: cargo build --features ane");
        }
    }
    // `--chat-template-kwargs '{"enable_thinking": false}'` is --no-thinking.
    let no_thinking = runner_config.no_thinking;
    let reasoning_effort = runner_config
        .chat_template_kwargs
        .reasoning_effort()
        .map(str::to_string);
    use pmetal_models::GenerationOutput;

    // ── Resolve --backend into the generation path ────────────────────────
    //
    // `auto` streams on the GPU, or runs on the ANE when `--ane` is set;
    // `standard`, `ane`, and `direct-metal` pin their path and override `--ane`.
    let explicit_direct_metal = backend == InferenceBackend::DirectMetal;
    let ane = match backend {
        InferenceBackend::Auto => ane,
        InferenceBackend::Standard | InferenceBackend::DirectMetal => false,
        InferenceBackend::Ane => {
            #[cfg(not(feature = "ane"))]
            {
                anyhow::bail!(
                    "--backend ane requires the 'ane' feature: cargo build --features ane"
                );
            }
            #[cfg(feature = "ane")]
            {
                true
            }
        }
    };

    if (spec.auto_layers || spec.resident_layers.is_some())
        && (ane || isq_mode.is_active() || profile_layers || draft_model.is_some())
    {
        anyhow::bail!(
            "Dense layer streaming is incompatible with ANE, in-situ quantization, layer profiling and draft models"
        );
    }
    if ane && isq_mode.is_active() {
        anyhow::bail!("--isq requires GPU inference and cannot be combined with --ane");
    }
    if !images.is_empty() || !videos.is_empty() || !audios.is_empty() || output_audio.is_some() {
        // Images, videos, audio inputs, and MiniCPM-o TTS output go through the
        // omni/multimodal path; every other generation path would ignore them.
        let media = if output_audio.is_some() {
            "--output-audio"
        } else if !audios.is_empty() {
            "--audio"
        } else if videos.is_empty() {
            "--image"
        } else if images.is_empty() {
            "--video"
        } else {
            "--image / --video"
        };
        let other = [
            (benchmark, "--benchmark"),
            (profile_layers, "--profile-layers"),
            (mtp, "--mtp"),
            (pld, "--pld"),
            (draft_model.is_some(), "--draft-model"),
            (lora_path.is_some(), "--lora"),
            (fp8, "--fp8"),
            (ane, "--ane / --backend ane"),
        ];
        if let Some((_, flag)) = other.iter().find(|(set, _)| *set) {
            anyhow::bail!("{media} cannot be combined with {flag}");
        }
    }
    #[cfg(not(feature = "speech"))]
    {
        let _ = (ref_audio, tts_steps);
        if !audios.is_empty() || output_audio.is_some() {
            anyhow::bail!(
                "--audio and --output-audio require building pmetal with --features speech"
            );
        }
    }
    // A benchmark times plain generation on the GPU, on whichever engine runs
    // the model; what it would ignore, or cannot run without, is refused
    // before anything loads.
    let benchmark_prompt_tokens = if benchmark {
        let other = [
            (ane, "--ane / --backend ane"),
            (mtp, "--mtp"),
            (pld, "--pld"),
            (draft_model.is_some(), "--draft-model"),
            (profile_layers, "--profile-layers"),
        ];
        if let Some((_, flag)) = other.iter().find(|(set, _)| *set) {
            anyhow::bail!("--benchmark cannot be combined with {flag}");
        }
        Some(
            benchmark_prompt_tokens
                .ok_or_else(|| anyhow::anyhow!("--benchmark requires --benchmark-prompt-tokens"))?,
        )
    } else {
        None
    };

    tracing::info!(model = %model_id, "Loading model for inference");
    if mtp && draft_model.is_some() {
        anyhow::bail!(
            "Use either --mtp for bundled Qwen MTP or --draft-model for Gemma 4 MTP, not both"
        );
    }
    if pld && (mtp || draft_model.is_some()) {
        anyhow::bail!("Use one drafter at a time: --pld, --mtp, or --draft-model");
    }
    if mtp_model.is_some() && !mtp {
        anyhow::bail!("--mtp-model requires --mtp");
    }
    // A draft model is a Gemma 4 MTP assistant, or a DFlash draft model for
    // the ANE engine.
    let draft_path = match draft_model {
        Some(draft) => Some(pmetal_hub::resolve_model_path(draft, None, None).await?),
        None => None,
    };
    let dflash_draft = draft_path
        .as_deref()
        .is_some_and(pmetal_models::dflash_drafter::is_dflash_draft);
    if dflash_draft && !ane {
        anyhow::bail!(
            "{} is a DFlash draft model, which drafts for the ANE engine: add --ane, or run \
             `pmetal dflash` for the GPU",
            draft_model.unwrap_or_default()
        );
    }
    if adaptive_verify && !dflash_draft {
        tracing::warn!(
            "--adaptive-verify applies to ANE DFlash speculative verification (`--ane --draft-model <dflash-draft>`) or `pmetal serve --draft-model`"
        );
    }
    let mtp_owns_generation = mtp || pld || (draft_model.is_some() && !dflash_draft);
    // Only the ANE path reads `ane` from here on.
    #[cfg_attr(not(feature = "ane"), allow(unused_variables))]
    let ane = if mtp_owns_generation {
        if ane {
            tracing::info!(
                "Speculative/MTP decoding uses its own GPU verifier/drafter backend; ignoring the requested non-MTP backend selector"
            );
        }
        false
    } else {
        ane
    };

    // Download model if needed (HuggingFace repo ID contains '/')
    let model_path = pmetal_hub::resolve_model_path(model_id, None, None).await?;
    tracing::info!("Model ready at {:?}", model_path);
    let _model_profile =
        crate::commands::preflight_model_dir(&model_path, Some("any_chat"), model_id)?;
    let is_minicpmo_model =
        pmetal_models::architectures::minicpmo_vision::has_minicpmo_vision_tower(&model_path)
            || pmetal_models::architectures::minicpmo_vision::has_minicpmo_audio_tower(&model_path);
    if experts_dir.is_some()
        && !is_minicpmo_model
        && (!images.is_empty()
            || !videos.is_empty()
            || !audios.is_empty()
            || output_audio.is_some())
    {
        anyhow::bail!(
            "multimodal inputs with --experts-dir are currently supported for MiniCPM-o 5.5 checkpoints only"
        );
    }
    let mtp_assistant_path = match &draft_path {
        Some(path) if !dflash_draft => {
            tracing::info!("Gemma 4 MTP assistant ready at {:?}", path);
            Some(path.clone())
        }
        _ => None,
    };
    let qwen_mtp_path = if let Some(mtp_model) = mtp_model {
        let path = pmetal_hub::resolve_model_path(mtp_model, None, None).await?;
        tracing::info!("Qwen MTP checkpoint ready at {:?}", path);
        Some(path)
    } else {
        None
    };
    let ple_model_path = if let Some(ple_model) = ple_model {
        let path = pmetal_hub::resolve_model_path(ple_model, None, None).await?;
        tracing::info!("PLE donor checkpoint ready at {:?}", path);
        Some(path)
    } else {
        None
    };

    // ── Prepare inference via shared runner ──────────────────────────────
    runner_config.model_path = model_path.clone();
    runner_config.mtp_assistant_path = mtp_assistant_path.clone();
    runner_config.qwen_mtp_path = qwen_mtp_path.clone();
    runner_config.ple_model_path = ple_model_path;
    if output_audio.is_some() {
        if !pmetal_models::architectures::minicpmo_vision::has_minicpmo_tts(&model_path) {
            anyhow::bail!(
                "--output-audio requires a MiniCPM-o 5.5 checkpoint with bundled tts.* weights"
            );
        }
        runner_config
            .chat_template_kwargs
            .set("use_tts_template", true);
        if runner_config.chat_template_kwargs.enable_thinking() != Some(true) {
            runner_config.no_thinking = true;
            runner_config.chat_template_kwargs.set(
                pmetal_data::chat_templates::ChatTemplateKwargs::ENABLE_THINKING,
                false,
            );
        }
        runner_config.capture_hidden_states = true;
    }

    let benchmark_workload = benchmark_prompt_tokens.map(|prompt| {
        (
            prompt,
            max_tokens.unwrap_or(pmetal_data::inference_config::FALLBACK_MAX_TOKENS),
        )
    });
    let env_direct_metal = std::env::var("PMETAL_DIRECT_METAL").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    });
    let direct_metal_enabled = explicit_direct_metal || env_direct_metal;
    if explicit_direct_metal {
        if ane
            || lora_path.is_some()
            || draft_path.is_some()
            || mtp
            || pld
            || !images.is_empty()
            || !videos.is_empty()
            || !audios.is_empty()
            || output_audio.is_some()
            || experts_dir.is_some()
            || spec.resident_layers.is_some()
            || spec.auto_layers
            || profile_layers
            || fp8
            || isq_mode.is_active()
            || top_logits.is_some()
        {
            anyhow::bail!(
                "--backend direct-metal cannot be combined with ANE, LoRA, speculative drafting, multimodal I/O, layer/expert streaming, profiling, FP8, ISQ, or --top-logits"
            );
        }
        if benchmark_workload.is_none()
            && runner_config
                .temperature
                .is_some_and(|t| !t.is_finite() || t < 0.0)
        {
            anyhow::bail!("--backend direct-metal requires a finite non-negative --temperature");
        }
    }
    let direct_metal_eligible = direct_metal_enabled
        && !ane
        && lora_path.is_none()
        && draft_path.is_none()
        && !mtp
        && !pld
        && images.is_empty()
        && videos.is_empty()
        && audios.is_empty()
        && output_audio.is_none()
        && experts_dir.is_none()
        && spec.resident_layers.is_none()
        && !spec.auto_layers
        && !profile_layers
        && !fp8
        && !isq_mode.is_active()
        && top_logits.is_none()
        && (benchmark_workload.is_some()
            || runner_config
                .temperature
                .is_none_or(|t| t.is_finite() && t >= 0.0));
    let mut direct_metal_decoder: Option<(
        pmetal_models::direct_metal_engine::DirectMetalDecoder,
        std::time::Duration,
    )> = if direct_metal_eligible {
        let dm_kv_dtype = if runner_config.no_kv_quant {
            pmetal_metal::kernels::direct_llm::KvCacheDtype::F32
        } else if runner_config.kv_quant == Some(8) {
            pmetal_metal::kernels::direct_llm::KvCacheDtype::Q8_0
        } else if runner_config.kv_quant == Some(4) {
            pmetal_metal::kernels::direct_llm::KvCacheDtype::Q4_0
        } else {
            pmetal_metal::kernels::direct_llm::KvCacheDtype::F16
        };
        let dm_max_seq_len = match benchmark_workload {
            Some((p, g)) => p.saturating_add(g).max(64),
            None => max_tokens.unwrap_or(512).saturating_add(2048).max(4096),
        };
        let label = if explicit_direct_metal {
            "--backend direct-metal"
        } else {
            "PMETAL_DIRECT_METAL=1"
        };
        let dm_load_start = std::time::Instant::now();
        let load_res = match pmetal_gguf::resolve_gguf_path(&model_path) {
            Ok(pmetal_gguf::GgufPathResolution::Found(gguf_path)) => {
                pmetal_metal::context::MetalContext::global()
                    .and_then(|ctx| {
                        pmetal_models::direct_metal_engine::DirectMetalDecoder::from_gguf_path(
                            ctx,
                            &gguf_path,
                            dm_max_seq_len,
                            dm_kv_dtype,
                        )
                    })
                    .map(|dec| (dec, gguf_path))
            }
            Ok(_) | Err(_) if model_path.is_dir() => pmetal_metal::context::MetalContext::global()
                .and_then(|ctx| {
                    pmetal_models::direct_metal_engine::DirectMetalDecoder::from_safetensors_dir(
                        ctx,
                        &model_path,
                        dm_max_seq_len,
                        dm_kv_dtype,
                    )
                })
                .map(|dec| (dec, model_path.clone())),
            Ok(_) | Err(_) => Err(pmetal_metal::error::MetalError::InvalidConfig(format!(
                "{} is neither a GGUF file nor a SafeTensors directory",
                model_path.display()
            ))),
        };
        match load_res {
            Ok((decoder, loaded_from)) => {
                let elapsed = dm_load_start.elapsed();
                tracing::info!(
                    "{label}: loaded {} ({:?} KV, max_seq={}) in {:.2}s",
                    loaded_from.display(),
                    dm_kv_dtype,
                    dm_max_seq_len,
                    elapsed.as_secs_f64()
                );
                runner_config.skip_model_load = true;
                Some((decoder, elapsed))
            }
            Err(err) if explicit_direct_metal => {
                anyhow::bail!(
                    "--backend direct-metal failed to load {}: {err}",
                    model_path.display()
                );
            }
            Err(err) => {
                tracing::warn!(
                    "PMETAL_DIRECT_METAL=1 unavailable for {}: {err}; falling back to standard engine",
                    model_path.display()
                );
                None
            }
        }
    } else {
        None
    };

    // When ANE executes generation it loads its own weight bundle and KV cache;
    // skip GPU/native model loading inside InferenceRunner::prepare to avoid
    // doubling peak memory and load time.
    #[cfg(feature = "ane")]
    if ane && benchmark_workload.is_none() && !profile_layers {
        runner_config.skip_model_load = true;
    }
    let mut runner = match benchmark_workload {
        Some((prompt, output)) => {
            InferenceRunner::prepare_benchmark(runner_config, prompt, output)?
        }
        None => InferenceRunner::prepare(runner_config)?,
    };
    let isq_report = runner.isq_report;
    let use_chat = runner.is_chat();
    // Whether the output opens with thinking: asked for, or the chat
    // template's own default (Gemma 4 and Qwen3.5-0.8B don't).
    let thinking_requested_off = no_thinking;
    let no_thinking = thinking_requested_off || !runner.thinks();
    let gen_config = runner.state.gen_config();

    if profile_layers {
        if lora_path.is_some() {
            anyhow::bail!("--profile-layers is only supported for standard models right now");
        }
        return run_qwen3_next_layer_profile(&mut runner, model_id, profile_output);
    }

    if let Some((prompt_tokens, max_tokens)) = benchmark_workload {
        say!("Running warmup..");
        say!(
            "Timing with prompt_tokens={prompt_tokens}, generation_tokens={max_tokens}, batch_size=1."
        );
        let trials = if let Some((ref mut decoder, _)) = direct_metal_decoder {
            let vocab = decoder.config().vocab_size.max(2) as u64;
            let mut s = seed.unwrap_or(0).wrapping_add(0x9e37_79b9_7f4a_7c15);
            let prompt_ids: Vec<u32> = (0..prompt_tokens)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((s >> 33) % vocab) as u32
                })
                .collect();
            let argmax = |xs: &[f32]| -> u32 {
                xs.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                        if val > bv { (i, val) } else { (bi, bv) }
                    })
                    .0 as u32
            };
            // Warmup pass (compile pipelines + touch arena pages)
            decoder.reset();
            let warm_logits = decoder.prefill(&prompt_ids)?;
            let mut warm_tok = argmax(&warm_logits);
            for _ in 0..max_tokens.min(4).saturating_sub(1) {
                warm_tok = decoder.decode_greedy_single_cb(warm_tok)?;
            }
            let _ = warm_tok;

            let mut out = Vec::with_capacity(benchmark_iters);
            for _ in 0..benchmark_iters {
                decoder.reset();
                let t0 = std::time::Instant::now();
                let logits = decoder.prefill(&prompt_ids)?;
                let mut next = argmax(&logits);
                let t1 = std::time::Instant::now();
                let decode_steps = max_tokens.saturating_sub(1);
                for _ in 0..decode_steps {
                    next = decoder.decode_greedy_single_cb(next)?;
                }
                let _ = next;
                let t2 = std::time::Instant::now();
                let prompt_secs = (t1 - t0).as_secs_f64().max(1e-9);
                let gen_secs = (t2 - t1).as_secs_f64().max(1e-9);
                let (_phys, peak) = pmetal_runtime::memory::get_process_footprint();
                out.push(pmetal::native_inference::BenchmarkTrialMetrics::new(
                    prompt_tokens as f64 / prompt_secs,
                    decode_steps as f64 / gen_secs,
                    peak as f64 / (1024.0 * 1024.0 * 1024.0),
                ));
            }
            out
        } else {
            runner.benchmark(
                prompt_tokens,
                max_tokens,
                benchmark_iters,
                seed.unwrap_or(0),
            )?
        };

        pmetal_runtime::check_unobserved_error()?;
        for (i, trial) in trials.iter().enumerate() {
            say!(
                "Trial {}:  prompt_tps={:.3}, generation_tps={:.3}, peak_memory={:.3}",
                i + 1,
                trial.prompt_tps,
                trial.generation_tps,
                trial.peak_memory_gb
            );
        }

        let avg = |f: fn(&pmetal::native_inference::BenchmarkTrialMetrics) -> f64| -> f64 {
            if trials.is_empty() {
                0.0
            } else {
                trials.iter().map(f).sum::<f64>() / trials.len() as f64
            }
        };
        if !trials.is_empty() {
            say!(
                "Averages: prompt_tps={:.3}, generation_tps={:.3}, peak_memory={:.3}",
                avg(|t| t.prompt_tps),
                avg(|t| t.generation_tps),
                avg(|t| t.peak_memory_gb),
            );
        }
        if json {
            let payload = serde_json::json!({
                "model": model_id,
                "prompt_tokens": prompt_tokens,
                "generation_tokens": max_tokens,
                "decode_steps": max_tokens.saturating_sub(1),
                "trials": trials.iter().enumerate().map(|(i, t)| serde_json::json!({
                    "trial": i + 1,
                    "prompt_tps": t.prompt_tps,
                    "generation_tps": t.generation_tps,
                    "peak_memory_gb": t.peak_memory_gb,
                })).collect::<Vec<_>>(),
                "averages": {
                    "prompt_tps": avg(|t| t.prompt_tps),
                    "generation_tps": avg(|t| t.generation_tps),
                    "peak_memory_gb": avg(|t| t.peak_memory_gb),
                }
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        }

        return Ok(());
    }

    // Print configuration
    say!("\n========================================");
    say!("  PMetal Inference");
    say!("========================================");
    say!("Model:       {}", model_id);
    if let Some(path) = lora_path {
        say!("LoRA:        {}", path);
    }
    if let Some(path) = mtp_assistant_path.as_ref() {
        say!("MTP:         {}", path.display());
    }
    if mtp {
        if let Some(path) = qwen_mtp_path.as_ref() {
            say!(
                "MTP:         {} ({})",
                path.display(),
                mtp_draft_tokens.max(1)
            );
        } else {
            say!("MTP:         bundled Qwen ({})", mtp_draft_tokens.max(1));
        }
    }
    if pld {
        say!("PLD:         enabled (draft={})", pld_draft_tokens.max(1));
    }
    if let Some(k) = moe_top_k {
        say!(
            "MoE router:  top_k={}{}",
            k,
            if moe_norm_rescale {
                " + WYN norm rescale"
            } else {
                ""
            }
        );
    }
    if let Some(spec) = loop_layers {
        say!("Looped:      {}", spec);
    }
    if experts_dir.is_some() {
        let cache_desc = match expert_cache_mb {
            Some(mb) => format!("{mb} MiB"),
            None => "auto".to_string(),
        };
        say!(
            "Experts:     cache={}, prefetch={}",
            cache_desc,
            expert_prefetch_mode
        );
    }
    if let Some(report) = isq_report {
        say!(
            "ISQ:         {} -> {} ({} quantized, {} protected, {} skipped; {:.1} MB -> {:.1} MB)",
            report.requested_mode,
            report.resolved_mode,
            report.quantized_layers,
            report.protected_layers,
            report.skipped_layers,
            report.bytes_before as f64 / 1e6,
            report.bytes_after as f64 / 1e6,
        );
    }
    if let Some(budget) = thinking_budget {
        say!("Think cap:   {} tokens", budget);
    }
    say!("Temperature: {}", gen_config.temperature);
    say!("Top-k:       {}", gen_config.top_k);
    say!("Top-p:       {}", gen_config.top_p);
    say!("Min-p:       {}", gen_config.min_p);
    say!("Rep penalty: {}", gen_config.repetition_penalty);
    say!("Freq penalty:{}", gen_config.frequency_penalty);
    say!("Pres penalty:{}", gen_config.presence_penalty);
    if let Some(s) = gen_config.seed {
        say!("Seed:        {}", s);
    }
    say!(
        "Max tokens:  {}{}",
        gen_config.max_new_tokens,
        if max_tokens.is_none() {
            " (model default)"
        } else {
            ""
        }
    );
    if use_chat && thinking_requested_off {
        if runner.thinks() {
            say!("Thinking:    hidden (the template still enables reasoning)");
        } else {
            say!("Thinking:    disabled");
        }
    } else if use_chat && !no_thinking {
        say!(
            "Thinking:    on{}",
            reasoning_effort
                .as_deref()
                .map(|effort| format!(" (reasoning effort {effort})"))
                .unwrap_or_default()
        );
    }
    say!("========================================");
    say!();
    if runner.state.is_native_only() {
        say!("Loading model...");
    } else {
        say!("Generating...");
    }

    // Extract refs for generation dispatch (split borrow)
    let input_ids = runner.state.input_ids().to_vec();
    let gen_config = runner.state.gen_config().clone();

    // ── Generation dispatch ────────────────────────────────────────────────
    let start = std::time::Instant::now();
    // Ctrl-C, or the SIGTERM a supervisor stops a job with (the desktop app's
    // Stop button), ends the generation after the token in flight, so the text
    // so far is complete and the statistics are printed; the exit status is 130.
    let interrupted = super::stop::StopFlag::watch().handle();
    // The text: on stdout as it is generated, or kept for the JSON object.
    let collected = std::cell::RefCell::new(String::new());
    let emit = |delta: &str| {
        if delta.is_empty() {
            return;
        }
        if json {
            collected.borrow_mut().push_str(delta);
        } else {
            use std::io::Write;
            let _ = std::io::stdout().write_all(delta.as_bytes());
            let _ = std::io::stdout().flush();
        }
    };
    // The native engines and the ANE load their weights inside the dispatch
    // below and say how long that took (`GenerationOutput::load_time`), which
    // `RunTimes` takes out of the time to the first token.
    let mut first_token_at: Option<std::time::Instant> = None;
    // The last token the run emitted: with the first, the span the decode
    // rate is measured over.
    let mut last_token_at: Option<std::time::Instant> = None;

    let (output, captured_first_logits) = pmetal_runtime::decode::capture_first_step_logits(
        top_logits.unwrap_or(0),
        || {
            // ANE branch: separate engine with its own weight loading and KV cache
            #[cfg(feature = "ane")]
            let ane_output: Option<GenerationOutput> = if ane {
                // --ane is an instruction: a model the ANE cannot run, or a run
                // that fails, is an error. Falling back to the GPU would answer
                // slower than asked, hide a broken ANE path, and (after a
                // failure part-way) print the reply twice.
                let config_json: serde_json::Value =
                    std::fs::read_to_string(model_path.join("config.json"))
                        .map_err(|e| anyhow::anyhow!("--ane: can't read config.json: {e}"))
                        .and_then(|text| {
                            serde_json::from_str(&text).map_err(|e| {
                                anyhow::anyhow!("--ane: config.json does not parse: {e}")
                            })
                        })?;
                pmetal_models::is_ane_inference_compatible(&config_json).map_err(|reason| {
                    anyhow::anyhow!("--ane: the ANE cannot run this model: {reason}")
                })?;
                let get = |key: &str| config_json.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
                let est_params =
                    12 * get("hidden_size") * get("hidden_size") * get("num_hidden_layers")
                        + get("hidden_size") * get("vocab_size");
                if est_params < 2_000_000_000 {
                    tracing::warn!(
                        "models under ~2B parameters decode faster on the GPU than on the ANE; \
                     running on the ANE as asked"
                    );
                }
                tracing::info!("Generating on the ANE");
                let tokenizer = &runner.tokenizer;
                let show_thinking = use_chat && !hide_thinking && !no_thinking;
                let mut formatter =
                    pmetal_data::stream_format::StreamFormatter::new(tokenizer, show_thinking);
                formatter.prime(&input_ids);
                let ane_weight_format = match ane_weights.as_str() {
                    "fp16" => pmetal_metal::ane::extend::WeightFormat::Fp16,
                    "int8" => pmetal_metal::ane::extend::WeightFormat::Int8,
                    "lut6" => pmetal_metal::ane::extend::WeightFormat::Lut6,
                    "lut4" => pmetal_metal::ane::extend::WeightFormat::Lut4,
                    other => anyhow::bail!(
                        "--ane-weights: unknown format '{other}'; expected fp16, int8, lut6, or lut4"
                    ),
                };
                let output = pmetal_models::generate_cached_ane_streaming_with_weights(
                    &model_path,
                    draft_path.as_deref().filter(|_| dflash_draft),
                    &input_ids,
                    &gen_config,
                    ane_max_seq_len,
                    ane_weight_format,
                    |token_id| {
                        let now = std::time::Instant::now();
                        first_token_at.get_or_insert(now);
                        if gen_config.stop_tokens.contains(&token_id) {
                            return true;
                        }
                        last_token_at = Some(now);
                        let delta = formatter.push_token(tokenizer, token_id);
                        emit(&delta);
                        !interrupted.load(std::sync::atomic::Ordering::Relaxed)
                    },
                )
                .map_err(|e| anyhow::anyhow!("ANE inference failed: {e}"))?;
                Some(output)
            } else {
                None
            };
            #[cfg(not(feature = "ane"))]
            let ane_output: Option<GenerationOutput> = None;

            if let Some(output) = ane_output {
                Ok::<GenerationOutput, anyhow::Error>(output)
            } else if let Some((ref mut decoder, _dm_load_time)) = direct_metal_decoder {
                let tokenizer = &runner.tokenizer;
                let show_thinking = use_chat && !hide_thinking && !no_thinking;
                let mut formatter =
                    pmetal_data::stream_format::StreamFormatter::new(tokenizer, show_thinking);
                formatter.prime(&input_ids);
                let need = input_ids.len().saturating_add(gen_config.max_new_tokens);
                if need > decoder.config().max_seq_len {
                    anyhow::bail!(
                        "direct-metal sequence length ({need}) exceeds allocated max_seq_len ({}); re-run with --backend standard",
                        decoder.config().max_seq_len
                    );
                }
                let sample_cfg = pmetal_models::direct_metal_engine::DirectSampleConfig {
                    temperature: gen_config.temperature,
                    top_k: gen_config.top_k,
                    top_p: gen_config.top_p,
                    min_p: gen_config.min_p,
                    seed: gen_config.seed,
                };
                let argmax = |xs: &[f32]| -> u32 {
                    xs.iter()
                        .enumerate()
                        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                            if val > bv { (i, val) } else { (bi, bv) }
                        })
                        .0 as u32
                };
                decoder.reset();
                let mut token_ids = input_ids.clone();
                let mut generated = 0usize;
                let mut stop_reason = StopReason::Length;
                if gen_config.max_new_tokens > 0 {
                    let logits = decoder.prefill(&input_ids)?;
                    let mut next = if sample_cfg.temperature <= 0.0 {
                        argmax(&logits)
                    } else {
                        decoder.sample_logits_slice(&logits, &sample_cfg)?
                    };
                    loop {
                        let now = std::time::Instant::now();
                        first_token_at.get_or_insert(now);
                        if gen_config.stop_tokens.contains(&next) {
                            stop_reason = StopReason::StopToken;
                            break;
                        }
                        last_token_at = Some(now);
                        token_ids.push(next);
                        generated += 1;
                        let delta = formatter.push_token(tokenizer, next);
                        emit(&delta);
                        if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                            stop_reason = StopReason::Interrupted;
                            break;
                        }
                        if generated >= gen_config.max_new_tokens {
                            stop_reason = StopReason::Length;
                            break;
                        }
                        next = if sample_cfg.temperature <= 0.0 {
                            decoder.decode_greedy_single_cb(next)?
                        } else {
                            decoder.decode_token_sampled(next, &sample_cfg)?
                        };
                    }
                }
                Ok(GenerationOutput::new(token_ids, generated, stop_reason))
            } else {
                let tokenizer = &runner.tokenizer;
                let show_thinking = use_chat && !hide_thinking && !no_thinking;
                let mut formatter =
                    pmetal_data::stream_format::StreamFormatter::new(tokenizer, show_thinking);
                formatter.prime(&input_ids);
                Ok(runner.state.generate_streaming(|token_id| {
                    let now = std::time::Instant::now();
                    first_token_at.get_or_insert(now);
                    last_token_at = Some(now);
                    let delta = formatter.push_token(tokenizer, token_id);
                    emit(&delta);
                    !interrupted.load(std::sync::atomic::Ordering::Relaxed)
                })?)
            }
        },
    );
    let mut output = output?;
    pmetal_runtime::check_unobserved_error()?;
    let first_step_logits: Option<Vec<FirstStepLogit>> = if top_logits.is_some() {
        let pairs = output
            .first_step_logits
            .take()
            .or(captured_first_logits)
            .unwrap_or_default();
        Some(
            pairs
                .into_iter()
                .map(|(token_id, logit)| FirstStepLogit {
                    token_id,
                    token: runner.tokenizer.decode(&[token_id]).unwrap_or_default(),
                    logit,
                })
                .collect(),
        )
    } else {
        None
    };
    let dm_extra_load = direct_metal_decoder
        .as_ref()
        .map_or(std::time::Duration::ZERO, |(_, t)| *t);
    let times = RunTimes::measure(
        runner.load_time() + dm_extra_load,
        output.load_time,
        start,
        first_token_at,
        last_token_at,
        std::time::Instant::now(),
    );
    let decode_rate = times
        .first_to_last_token
        .and_then(|span| pmetal_runtime::decode::decode_rate(output.num_generated, span));

    // The streamed text ends without a newline, and the statistics follow.
    if !json {
        println!();
    }
    say!();
    say!("---");
    say!("Model load: {:.2}s", times.model_load.as_secs_f64());
    match times.first_token {
        Some(first_token) => say!(
            "Generated {} tokens in {:.2}s ({:.2}s to the first token)",
            output.num_generated,
            times.generating.as_secs_f64(),
            first_token.as_secs_f64(),
        ),
        None => say!(
            "Generated {} tokens in {:.2}s",
            output.num_generated,
            times.generating.as_secs_f64(),
        ),
    }
    // What ended the run, in the footer and in `--json` alike: an
    // interruption, whatever the engine saw last, or the engine's reason.
    let stop_reason = if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
        StopReason::Interrupted
    } else {
        output.stop_reason
    };
    say!("Stopped by: {stop_reason}");
    let chip = pmetal_metal::context::MetalContext::global()
        .map(|ctx| {
            let name = &ctx.properties().name;
            name.strip_prefix("Apple ").unwrap_or(name).to_string()
        })
        .unwrap_or_default();
    if let Some(line) = decode_line(
        decode_rate,
        runner.state.last_decode_metrics.as_ref(),
        &chip,
    ) {
        say!("{line}");
    }
    if let Some(m) = output.speculative_metrics.as_ref() {
        say!(
            "Speculative: {:.1}% accepted ({} / {} draft tokens, avg {:.2}/verify, {} bonus, {} correction)",
            m.acceptance_rate() * 100.0,
            m.accepted_draft_tokens,
            m.drafted_tokens,
            m.avg_accepted_per_verify(),
            m.bonus_tokens,
            m.correction_tokens,
        );
    }

    if json {
        let mut report = inference_report(&InferenceFacts {
            model: model_id,
            text: &collected.borrow(),
            prompt_tokens: input_ids.len(),
            generated_tokens: output.num_generated,
            stopped_by: stop_reason,
            times: &times,
            decode_tokens_per_second: decode_rate,
            speculative_acceptance: output
                .speculative_metrics
                .as_ref()
                .map(|m| f64::from(m.acceptance_rate())),
            first_step_logits: first_step_logits.as_deref(),
        });
        // Input IDs are reversible. Only include them for explicit benchmark
        // collection, never in ordinary JSON replies.
        if std::env::var_os("PMETAL_RECEIPT_TRACE").as_deref() == Some(std::ffi::OsStr::new("1")) {
            let cfg = runner.state.gen_config();
            report["prompt_token_ids"] = serde_json::json!(input_ids);
            report["engine_build"] = serde_json::json!(env!("PMETAL_VERSION"));
            report["settings"] = serde_json::json!({
                "max_new_tokens":cfg.max_new_tokens,"temperature":cfg.temperature,
                "top_k":cfg.top_k,"top_p":cfg.top_p,"min_p":cfg.min_p,
                "repetition_penalty":cfg.repetition_penalty,"frequency_penalty":cfg.frequency_penalty,
                "presence_penalty":cfg.presence_penalty,"stop_tokens":cfg.stop_tokens,
            });
        }
        // Token-level parity checks must distinguish IDs that decode to
        // the same text. Never include the prompt in this field.
        if output.token_ids.len() == input_ids.len() + output.num_generated {
            report["generated_token_ids"] = serde_json::json!(&output.token_ids[input_ids.len()..]);
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
    }

    // Print what the expert files were asked for if offloading was active
    if let Some(model) = runner.state.dynamic_model() {
        if let Some(stats) = model.expert_read_stats() {
            let total_lookups = stats.cache_hits + stats.cache_misses;
            let cache_info = if total_lookups > 0 {
                format!(
                    ", cache {:.1}% ({}/{} hits)",
                    stats.cache_hit_rate() * 100.0,
                    stats.cache_hits,
                    total_lookups
                )
            } else {
                String::new()
            };
            let prefetch_info = if stats.prefetch_requested_bytes > 0
                || stats.prefetch_hits + stats.prefetch_misses > 0
            {
                format!(
                    ", prefetch {}/{} hits ({} requested, {} late, {} served bytes)",
                    stats.prefetch_hits,
                    stats.prefetch_hits + stats.prefetch_misses,
                    stats.prefetch_requested_bytes,
                    stats.prefetch_late_bytes,
                    stats.prefetch_served_bytes
                )
            } else {
                String::new()
            };
            eprintln!(
                "Expert reads: {} experts, {:.1} MB in {:.1} ms{}{}{}",
                stats.experts,
                stats.bytes as f64 / 1e6,
                stats.read_us as f64 / 1000.0,
                stats
                    .bytes_per_second()
                    .map_or(String::new(), |rate| format!(" ({:.2} GB/s)", rate / 1e9)),
                cache_info,
                prefetch_info,
            );
        }
    }

    if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("Interrupted.");
        return Err(crate::Interrupted.into());
    }

    #[cfg(feature = "speech")]
    if let Some(output_audio_path) = output_audio.as_deref() {
        let captured_hidden = runner.state.take_captured_hidden_states();
        let spoken_tokens: Vec<u32> = if output.token_ids.len() > input_ids.len() {
            output.token_ids[input_ids.len()..].to_vec()
        } else {
            Vec::new()
        };
        drop(runner);
        pmetal_runtime::inline_array::clear_cache();

        let hidden = captured_hidden.ok_or_else(|| {
            anyhow::anyhow!(
                "--output-audio produced no captured hidden states (check that generation emitted at least one token)"
            )
        })?;
        if spoken_tokens.is_empty() {
            anyhow::bail!("--output-audio: model emitted no spoken tokens to synthesize");
        }
        let vocoder_dir = model_path.join("assets/token2wav_causal_vocoder");
        if !vocoder_dir.join("flow.pt").is_file() {
            anyhow::bail!(
                "--output-audio: Token2Wav vocoder assets not found at {}",
                vocoder_dir.display()
            );
        }
        let ref_path = ref_audio
            .as_deref()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| model_path.join("assets/ref_audio_en.wav"));
        if !ref_path.is_file() {
            anyhow::bail!(
                "--output-audio: reference audio '{}' not found; pass --ref-audio <WAV>",
                ref_path.display()
            );
        }
        let tts_started = std::time::Instant::now();
        let tts = pmetal_speech::omni::minicpmo::MiniCpmOTtsDecoder::load(&model_path)
            .map_err(|e| anyhow::anyhow!("failed to load MiniCPM-o TTS decoder: {e}"))?;
        let sampling = pmetal_speech::omni::minicpmo::MiniCpmOTtsSampling {
            seed,
            ..Default::default()
        };
        let codes = tts
            .generate_codes(&spoken_tokens, &hidden, &sampling)
            .map_err(|e| anyhow::anyhow!("MiniCPM-o TTS code generation failed: {e}"))?;
        drop(tts);
        pmetal_runtime::inline_array::clear_cache();

        let t2w = pmetal_vocoder::token2wav::Token2Wav::load(&vocoder_dir)
            .map_err(|e| anyhow::anyhow!("failed to load Token2Wav vocoder: {e}"))?;
        let prompt_cache_dir = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("pmetal/voice_prompts");
        let prompt_cache = t2w
            .prepare_prompt_file_cached(&ref_path, &prompt_cache_dir)
            .map_err(|e| {
                anyhow::anyhow!(
                    "failed to prepare --ref-audio '{}': {e}",
                    ref_path.display()
                )
            })?;
        let n_steps = tts_steps.unwrap_or(pmetal_vocoder::token2wav::DEFAULT_SIMPLEX_FLOW_STEPS);
        let waveform = t2w
            .synthesize(&codes, &prompt_cache, n_steps)
            .map_err(|e| anyhow::anyhow!("Token2Wav synthesis failed: {e}"))?;
        let pcm16: Vec<i16> = waveform
            .iter()
            .map(|&s| (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16)
            .collect();
        let wav_bytes = pmetal_vocoder::audio::write_wav_pcm16(
            &pcm16,
            pmetal_vocoder::token2wav::TOKEN2WAV_SAMPLE_RATE,
        );
        std::fs::write(output_audio_path, wav_bytes).with_context(|| {
            format!("failed to write synthesized audio to '{output_audio_path}'")
        })?;
        let duration_s =
            waveform.len() as f64 / f64::from(pmetal_vocoder::token2wav::TOKEN2WAV_SAMPLE_RATE);
        let elapsed_s = tts_started.elapsed().as_secs_f64();
        let rtf = if duration_s > 0.0 {
            elapsed_s / duration_s
        } else {
            0.0
        };
        say!(
            "Audio written to {output_audio_path} ({duration_s:.2}s, {} codes, {elapsed_s:.2}s, RTF={rtf:.2})",
            codes.len()
        );
    }
    Ok(())
}

/// How long a run took, part by part.
#[derive(Debug, PartialEq)]
struct RunTimes {
    /// Loading the model: the runner's preparation, the prompt aside, and
    /// the load an engine does as generation starts.
    model_load: std::time::Duration,
    /// From the start of generation to the first token, without the load an
    /// engine does in that time; `None` when no token came.
    first_token: Option<std::time::Duration>,
    /// From the first token to the last (with no token, the generation's
    /// whole time, the load aside).
    generating: std::time::Duration,
    /// From the first token to the last emitted one, the span the decode
    /// rate is measured over; `None` when no token came.
    first_to_last_token: Option<std::time::Duration>,
}

impl RunTimes {
    /// The times of a generation that started at `start`, produced its first
    /// token at `first_token_at` and its last at `last_token_at`, and ended
    /// at `end`, of a model whose preparation spent `prepared_load` loading
    /// it and whose engine then spent `generation_load` of the generation
    /// loading its weights.
    fn measure(
        prepared_load: std::time::Duration,
        generation_load: std::time::Duration,
        start: std::time::Instant,
        first_token_at: Option<std::time::Instant>,
        last_token_at: Option<std::time::Instant>,
        end: std::time::Instant,
    ) -> Self {
        Self {
            model_load: prepared_load + generation_load,
            first_token: first_token_at
                .map(|first| first.duration_since(start).saturating_sub(generation_load)),
            generating: match first_token_at {
                Some(first) => end.duration_since(first),
                None => end.duration_since(start).saturating_sub(generation_load),
            },
            first_to_last_token: first_token_at
                .zip(last_token_at)
                .map(|(first, last)| last.saturating_duration_since(first)),
        }
    }
}

/// The footer's decode line, `Decode: 58 tok/s (avg=17.12ms p50=17.04ms over
/// 94 steps) [M4 Max]`: the decode rate, then the engine's step timings
/// when it measured them, then the chip. The desktop app and the terminal
/// UI read the rate from it (`pmetal_data::infer_stream`). `None` without a
/// rate, which takes two tokens.
fn decode_line(
    rate: Option<f64>,
    steps: Option<&pmetal_runtime::decode::DecodeMetrics>,
    chip: &str,
) -> Option<String> {
    let mut line = format!("Decode: {:.0} tok/s", rate?);
    if let Some(m) = steps {
        line.push_str(&format!(
            " (avg={:.2}ms p50={:.2}ms over {} steps)",
            m.avg_step_ms, m.p50_step_ms, m.measured_steps
        ));
    }
    if !chip.is_empty() {
        line.push_str(&format!(" [{chip}]"));
    }
    Some(line)
}

/// One entry in `--json --top-logits`'s `first_step_logits` array.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct FirstStepLogit {
    token_id: u32,
    token: String,
    logit: f32,
}

/// What a finished generation reports in `--json`.
struct InferenceFacts<'a> {
    model: &'a str,
    text: &'a str,
    prompt_tokens: usize,
    generated_tokens: usize,
    /// What ended the run.
    stopped_by: StopReason,
    times: &'a RunTimes,
    decode_tokens_per_second: Option<f64>,
    speculative_acceptance: Option<f64>,
    first_step_logits: Option<&'a [FirstStepLogit]>,
}

/// The `--json` object: `seconds` is the time from the first token to the
/// last, `time_to_first_token_seconds` the time to the first token and
/// `model_load_seconds` the model's load, which neither includes.
fn inference_report(facts: &InferenceFacts<'_>) -> serde_json::Value {
    let mut report = serde_json::json!({
        "model": facts.model,
        "text": facts.text,
        "prompt_tokens": facts.prompt_tokens,
        "generated_tokens": facts.generated_tokens,
        "stopped_by": facts.stopped_by.as_str(),
        "seconds": facts.times.generating.as_secs_f64(),
        "time_to_first_token_seconds": facts.times.first_token.map(|t| t.as_secs_f64()),
        "model_load_seconds": facts.times.model_load.as_secs_f64(),
        "decode_tokens_per_second": facts.decode_tokens_per_second,
        "speculative_acceptance": facts.speculative_acceptance,
    });
    if let Some(logits) = facts.first_step_logits {
        report["first_step_logits"] = serde_json::json!(logits);
    }
    report
}

// NOTE: run_inference_with_lora has been removed — LoRA loading is now handled
// by InferenceRunner::prepare() via the lora_path config field.

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use pmetal_models::architectures::Qwen3NextProfileSection;

    #[test]
    fn the_json_report_says_why_generation_stopped_and_what_it_cost() {
        let times = RunTimes {
            model_load: Duration::from_millis(20_250),
            first_token: Some(Duration::from_secs(1)),
            generating: Duration::from_millis(1_500),
            first_to_last_token: Some(Duration::from_millis(1_400)),
        };
        let mut facts = InferenceFacts {
            model: "m",
            text: "hello",
            prompt_tokens: 5,
            generated_tokens: 3,
            stopped_by: StopReason::StopToken,
            times: &times,
            decode_tokens_per_second: Some(42.0),
            speculative_acceptance: None,
            first_step_logits: None,
        };
        let report = inference_report(&facts);
        assert_eq!(report["text"], "hello");
        assert_eq!(report["stopped_by"], "eos");
        assert_eq!(report["seconds"], 1.5);
        assert_eq!(report["time_to_first_token_seconds"], 1.0);
        assert_eq!(report["model_load_seconds"], 20.25);
        assert!(report["speculative_acceptance"].is_null());
        assert!(report.get("first_step_logits").is_none());

        let top = [
            FirstStepLogit {
                token_id: 791,
                token: "The".to_string(),
                logit: 14.25,
            },
            FirstStepLogit {
                token_id: 42,
                token: "A".to_string(),
                logit: 12.5,
            },
        ];
        facts.first_step_logits = Some(&top);
        let with_logits = inference_report(&facts);
        assert_eq!(with_logits["first_step_logits"][0]["token_id"], 791);
        assert_eq!(with_logits["first_step_logits"][0]["token"], "The");
        assert_eq!(with_logits["first_step_logits"][0]["logit"], 14.25);
        assert_eq!(with_logits["first_step_logits"][1]["token_id"], 42);
        facts.first_step_logits = None;
        for (reason, name) in [
            (StopReason::Length, "length"),
            (StopReason::Interrupted, "interrupted"),
            (StopReason::Repetition, "repetition"),
        ] {
            facts.stopped_by = reason;
            assert_eq!(inference_report(&facts)["stopped_by"], name);
        }
    }

    /// The native engines and the ANE load their weights after generation
    /// starts, the shared model before it; the time to the first token is
    /// the same thing on both, and the load is counted once wherever it was.
    #[test]
    fn the_first_token_is_timed_without_the_model_load_on_every_engine() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let at = |millis| start + ms(millis);

        // A native engine: 0.3 s of preparation, 20 s of loading its weights
        // inside generation, the first token 0.8 s after that.
        let native = RunTimes::measure(
            ms(300),
            ms(20_000),
            start,
            Some(at(20_800)),
            Some(at(22_900)),
            at(23_000),
        );
        assert_eq!(
            native,
            RunTimes {
                model_load: ms(20_300),
                first_token: Some(ms(800)),
                generating: ms(2_200),
                first_to_last_token: Some(ms(2_100)),
            }
        );

        // The shared model: loaded during the 20.3 s preparation, the first
        // token 0.8 s into generation.
        let shared = RunTimes::measure(
            ms(20_300),
            Duration::ZERO,
            start,
            Some(at(800)),
            Some(at(2_900)),
            at(3_000),
        );
        assert_eq!(shared, native);

        // No token at all: no time to the first, and the load is still apart.
        let none = RunTimes::measure(ms(300), ms(20_000), start, None, None, at(20_500));
        assert_eq!(none.first_token, None);
        assert_eq!(none.first_to_last_token, None);
        assert_eq!(none.generating, ms(500));
        assert_eq!(none.model_load, ms(20_300));
    }

    /// The decode line is the one the footer's readers parse: the desktop app
    /// and the terminal UI take the rate from it.
    #[test]
    fn the_decode_line_is_the_one_the_footer_readers_parse() {
        let steps = pmetal_runtime::decode::DecodeMetrics {
            tok_per_sec: 61.0,
            avg_step_ms: 16.4,
            p50_step_ms: 16.2,
            measured_steps: 94,
        };
        let line = decode_line(Some(57.6), Some(&steps), "M4 Max").unwrap();
        assert_eq!(
            line,
            "Decode: 58 tok/s (avg=16.40ms p50=16.20ms over 94 steps) [M4 Max]"
        );
        let read = |line: &str| {
            let mut stream = pmetal_data::infer_stream::InferStream::new();
            stream.push(&format!(
                "Generating...\nhi\n\n---\nGenerated 96 tokens in 1.65s\n{line}\n"
            ));
            stream.finish().tokens_per_second
        };
        assert_eq!(read(&line), 58.0);
        // Without step timings, the rate alone; without a second token, no line.
        let bare = decode_line(Some(3.0), None, "").unwrap();
        assert_eq!(bare, "Decode: 3 tok/s");
        assert_eq!(read(&bare), 3.0);
        assert_eq!(decode_line(None, Some(&steps), "M4 Max"), None);
    }

    #[test]
    fn qwen3_next_phase_summary_groups_layer_kinds_and_sections() {
        let profile = Qwen3NextForwardProfile {
            phase: "prefill".to_string(),
            input_shape: vec![1, 128],
            embedding_us: 10,
            layers: vec![
                Qwen3NextLayerProfile {
                    layer_idx: 0,
                    layer_kind: "linear_attention".to_string(),
                    sections: vec![
                        Qwen3NextProfileSection {
                            name: "gdn_input_qkv".to_string(),
                            elapsed_us: 100,
                        },
                        Qwen3NextProfileSection {
                            name: "gdn_recurrence".to_string(),
                            elapsed_us: 80,
                        },
                    ],
                    total_us: 220,
                },
                Qwen3NextLayerProfile {
                    layer_idx: 1,
                    layer_kind: "full_attention".to_string(),
                    sections: vec![
                        Qwen3NextProfileSection {
                            name: "attn_sdpa".to_string(),
                            elapsed_us: 140,
                        },
                        Qwen3NextProfileSection {
                            name: "attn_out_proj".to_string(),
                            elapsed_us: 40,
                        },
                    ],
                    total_us: 210,
                },
                Qwen3NextLayerProfile {
                    layer_idx: 2,
                    layer_kind: "linear_attention".to_string(),
                    sections: vec![Qwen3NextProfileSection {
                        name: "gdn_input_qkv".to_string(),
                        elapsed_us: 90,
                    }],
                    total_us: 120,
                },
            ],
            final_norm_us: 20,
            lm_head_us: 30,
            total_us: 650,
        };

        let summary = build_qwen3_next_phase_summary(&profile);
        assert_eq!(summary.layer_total_us, 550);
        assert_eq!(summary.non_layer_us, 100);
        assert_eq!(summary.layer_kind_totals.len(), 2);
        assert_eq!(summary.layer_kind_totals[0].layer_kind, "linear_attention");
        assert_eq!(summary.layer_kind_totals[0].layer_count, 2);
        assert_eq!(summary.layer_kind_totals[0].total_us, 340);
        assert_eq!(
            summary.layer_kind_totals[0].top_sections[0],
            HybridProfileSectionSummary {
                name: "gdn_input_qkv".to_string(),
                total_us: 190,
            }
        );
        assert_eq!(summary.top_sections[0].name, "gdn_input_qkv");
        assert_eq!(summary.top_sections[0].total_us, 190);
    }
}

#[cfg(test)]
mod messages_file_tests {
    use super::*;
    use pmetal_core::jobs::{ChatMessage, parse_messages};

    fn chat(json: &str) -> Vec<ChatMessage> {
        parse_messages(json).unwrap()
    }

    /// A one-message conversation is the prompt it stands for, so the two
    /// produce the same text.
    #[test]
    fn a_single_user_message_is_the_prompt() {
        let (history, prompt) =
            conversation(chat(r#"[{"role":"user","content":"hello"}]"#), false).unwrap();
        assert!(history.is_none());
        assert_eq!(prompt, "hello");
    }

    #[test]
    fn earlier_turns_are_history_and_the_last_user_message_is_the_prompt() {
        let (history, prompt) = conversation(
            chat(
                r#"[{"role":"system","content":"be brief"},{"role":"user","content":"a"},
                    {"role":"assistant","content":"b","reasoning_content":"thought"},
                    {"role":"user","content":"c"}]"#,
            ),
            false,
        )
        .unwrap();
        let history = history.unwrap();
        let roles: Vec<&str> = history.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant"]);
        assert_eq!(history[2].reasoning_content.as_deref(), Some("thought"));
        assert_eq!(prompt, "c");
    }

    #[test]
    fn a_conversation_ending_in_a_tool_result_has_no_prompt() {
        let (history, prompt) = conversation(
            chat(
                r#"[{"role":"user","content":"weather?"},
                    {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"SF\"}"}}]},
                    {"role":"tool","content":"sunny","tool_call_id":"c1"}]"#,
            ),
            false,
        )
        .unwrap();
        assert_eq!(prompt, "");
        let history = history.unwrap();
        assert_eq!(history.len(), 3);
        assert_eq!(
            history[1].tool_calls.as_ref().unwrap()[0].function.name,
            "get_weather"
        );
        assert_eq!(history[2].tool_call_id.as_deref(), Some("c1"));
    }

    #[test]
    fn a_system_message_and_the_system_flag_are_one_too_many() {
        let err = conversation(
            chat(r#"[{"role":"system","content":"s"},{"role":"user","content":"a"}]"#),
            true,
        )
        .unwrap_err();
        assert!(err.contains("--system"), "{err}");
        assert!(
            conversation(chat(r#"[{"role":"user","content":"a"}]"#), true).is_ok(),
            "the flag alone is fine"
        );
    }

    #[test]
    fn a_bad_tool_call_names_its_message() {
        let err = conversation(
            chat(r#"[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"nope":1}]},{"role":"tool","content":"x"}]"#),
            false,
        )
        .unwrap_err();
        assert!(err.contains("message 2"), "{err}");
    }
}
