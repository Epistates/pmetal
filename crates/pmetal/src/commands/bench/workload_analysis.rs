//! Workload sequence-length resolution, statistics, and report printing.

#[allow(unused_imports)]
use super::*;

pub(super) const AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP: usize = 2048;
pub(super) const AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP: usize = 1024;
pub(super) const AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS: usize = 64;

#[derive(Debug, Clone, Copy)]
pub(super) enum ResolvedWorkloadInferenceContext {
    Prompt,
    TextPrefix,
}

impl ResolvedWorkloadInferenceContext {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::TextPrefix => "text-prefix",
        }
    }
}

pub(super) fn empty_prompt_len_selection(
    requested_max_prompt_tokens: usize,
) -> WorkloadPromptLenSelection {
    WorkloadPromptLenSelection {
        context_source: "prompt".to_string(),
        context_source_reason: "unresolved".to_string(),
        requested_max_prompt_tokens,
        effective_max_prompt_tokens: requested_max_prompt_tokens,
        max_prompt_tokens_source: if requested_max_prompt_tokens == 0 {
            "auto-unresolved".to_string()
        } else {
            "user".to_string()
        },
        sample_median_prompt_tokens: 0,
        sample_p95_prompt_tokens: 0,
        sample_max_prompt_tokens: 0,
        sample_truncated_pct: 0.0,
    }
}

pub(super) fn empty_training_seq_len_selection(
    requested_max_seq_len: usize,
) -> WorkloadTrainingSeqLenSelection {
    WorkloadTrainingSeqLenSelection {
        requested_max_seq_len,
        effective_max_seq_len: requested_max_seq_len,
        max_seq_len_source: if requested_max_seq_len == 0 {
            "auto-unresolved".to_string()
        } else {
            "user".to_string()
        },
        sample_median_tokens: 0,
        sample_p95_tokens: 0,
        sample_max_tokens: 0,
        sample_truncated_pct: 0.0,
    }
}

pub(super) fn resolve_workload_inference_prompt_len(
    model_path: &Path,
    samples: &[TextSample],
    requested_max_prompt_tokens: usize,
    requested_inference_context: WorkloadInferenceContext,
    decode_steps: usize,
) -> anyhow::Result<WorkloadPromptLenSelection> {
    let tokenizer = Tokenizer::from_model_dir(model_path)?;
    let prompt_lengths = collect_inference_context_lengths(
        &tokenizer,
        samples,
        ResolvedWorkloadInferenceContext::Prompt,
    )?;
    let text_prefix_lengths = collect_inference_context_lengths(
        &tokenizer,
        samples,
        ResolvedWorkloadInferenceContext::TextPrefix,
    )?;

    if prompt_lengths.is_empty() && text_prefix_lengths.is_empty() {
        return Ok(empty_prompt_len_selection(requested_max_prompt_tokens));
    }

    let auto_cap = workload_auto_inference_prompt_len_cap(model_path, decode_steps);
    let prompt_summary = summarize_prompt_lengths(&prompt_lengths, auto_cap);
    let (resolved_context, context_source_reason) = resolve_requested_workload_inference_context(
        requested_inference_context,
        prompt_summary.sample_p95_prompt_tokens,
    );
    let raw_lengths = match resolved_context {
        ResolvedWorkloadInferenceContext::Prompt => &prompt_lengths,
        ResolvedWorkloadInferenceContext::TextPrefix => &text_prefix_lengths,
    };
    let effective_max_prompt_tokens = if requested_max_prompt_tokens > 0 {
        requested_max_prompt_tokens
    } else {
        summarize_prompt_lengths(raw_lengths, auto_cap)
            .sample_p95_prompt_tokens
            .min(auto_cap)
            .max(32)
    };
    let summary = summarize_prompt_lengths(raw_lengths, effective_max_prompt_tokens);

    Ok(WorkloadPromptLenSelection {
        context_source: resolved_context.as_str().to_string(),
        context_source_reason,
        requested_max_prompt_tokens,
        effective_max_prompt_tokens,
        max_prompt_tokens_source: if requested_max_prompt_tokens > 0 {
            "user".to_string()
        } else {
            format!("auto-sampled-p95-capped-{auto_cap}")
        },
        ..summary
    })
}

pub(super) fn collect_inference_context_lengths(
    tokenizer: &Tokenizer,
    samples: &[TextSample],
    inference_context: ResolvedWorkloadInferenceContext,
) -> anyhow::Result<Vec<usize>> {
    Ok(samples
        .iter()
        .map(|sample| {
            tokenizer
                .encode_with_special_tokens(benchmark_inference_text(sample, inference_context))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|ids| ids.len())
        .filter(|&len| len > 0)
        .collect())
}

pub(super) fn resolve_requested_workload_inference_context(
    requested_inference_context: WorkloadInferenceContext,
    prompt_p95_tokens: usize,
) -> (ResolvedWorkloadInferenceContext, String) {
    match requested_inference_context {
        WorkloadInferenceContext::Prompt => (
            ResolvedWorkloadInferenceContext::Prompt,
            "user-prompt".to_string(),
        ),
        WorkloadInferenceContext::TextPrefix => (
            ResolvedWorkloadInferenceContext::TextPrefix,
            "user-text-prefix".to_string(),
        ),
        WorkloadInferenceContext::Auto => {
            if prompt_p95_tokens >= AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS {
                (
                    ResolvedWorkloadInferenceContext::Prompt,
                    format!(
                        "auto-prompt-p95-ge-{}",
                        AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS
                    ),
                )
            } else {
                (
                    ResolvedWorkloadInferenceContext::TextPrefix,
                    format!(
                        "auto-short-prompt-p95-{}-lt-{}",
                        prompt_p95_tokens, AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS
                    ),
                )
            }
        }
    }
}

pub(super) fn resolved_workload_inference_context_from_str(
    value: &str,
) -> Option<ResolvedWorkloadInferenceContext> {
    match value {
        "prompt" => Some(ResolvedWorkloadInferenceContext::Prompt),
        "text-prefix" => Some(ResolvedWorkloadInferenceContext::TextPrefix),
        _ => None,
    }
}

pub(super) fn resolve_workload_training_seq_len(
    model_path: &Path,
    model_id: &str,
    sampled_dataset_path: &Path,
    requested_max_seq_len: usize,
) -> anyhow::Result<WorkloadTrainingSeqLenSelection> {
    let tokenizer = Tokenizer::from_model_dir(model_path)?;
    let chat_template = pmetal_data::chat_templates::detect_chat_template(model_path, model_id);

    let auto_cap = workload_auto_training_seq_len_cap(model_path);
    let effective_max_seq_len = if requested_max_seq_len > 0 {
        requested_max_seq_len
    } else {
        let probe_stats = analyze_workload_training_dataset(
            sampled_dataset_path,
            &tokenizer,
            &chat_template,
            auto_cap,
        )?;
        probe_stats.suggested_max_seq_len.max(64)
    };

    let stats = analyze_workload_training_dataset(
        sampled_dataset_path,
        &tokenizer,
        &chat_template,
        effective_max_seq_len,
    )?;

    Ok(WorkloadTrainingSeqLenSelection {
        requested_max_seq_len,
        effective_max_seq_len,
        max_seq_len_source: if requested_max_seq_len > 0 {
            "user".to_string()
        } else {
            format!("auto-sampled-p95-capped-{auto_cap}")
        },
        sample_median_tokens: stats.median_length,
        sample_p95_tokens: stats.p95_length,
        sample_max_tokens: stats.max_length,
        sample_truncated_pct: stats.truncated_pct,
    })
}

pub(super) fn summarize_prompt_lengths(
    lengths: &[usize],
    max_prompt_tokens: usize,
) -> WorkloadPromptLenSelection {
    if lengths.is_empty() {
        return empty_prompt_len_selection(max_prompt_tokens);
    }

    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();

    let median_idx = sorted.len() / 2;
    let p95_idx = ((sorted.len() * 95).div_ceil(100)).saturating_sub(1);
    let truncated = if max_prompt_tokens == 0 {
        0
    } else {
        lengths
            .iter()
            .filter(|&&len| len > max_prompt_tokens)
            .count()
    };

    WorkloadPromptLenSelection {
        context_source: "prompt".to_string(),
        context_source_reason: "derived".to_string(),
        requested_max_prompt_tokens: max_prompt_tokens,
        effective_max_prompt_tokens: max_prompt_tokens,
        max_prompt_tokens_source: "derived".to_string(),
        sample_median_prompt_tokens: sorted[median_idx],
        sample_p95_prompt_tokens: sorted[p95_idx],
        sample_max_prompt_tokens: *sorted.last().unwrap_or(&0),
        sample_truncated_pct: (truncated as f64 * 100.0) / lengths.len() as f64,
    }
}

pub(super) fn analyze_workload_training_dataset(
    sampled_dataset_path: &Path,
    tokenizer: &Tokenizer,
    chat_template: &pmetal_data::chat_templates::ChatTemplate,
    max_seq_len: usize,
) -> anyhow::Result<pmetal_data::DatasetStatistics> {
    let dataset = TrainingDataset::from_jsonl_tokenized(
        sampled_dataset_path,
        tokenizer,
        DatasetFormat::Auto,
        max_seq_len,
        Some(chat_template),
        Some(&DatasetColumnConfig {
            text_column: Some("text".to_string()),
            prompt_column: Some("prompt".to_string()),
            ..Default::default()
        }),
    )?;
    Ok(dataset.compute_statistics(max_seq_len))
}

pub(super) fn workload_auto_training_seq_len_cap(model_path: &Path) -> usize {
    workload_model_max_seq_len(model_path)
        .unwrap_or(AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP)
        .clamp(64, AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP)
}

pub(super) fn workload_auto_inference_prompt_len_cap(
    model_path: &Path,
    decode_steps: usize,
) -> usize {
    let requested_window = workload_model_max_seq_len(model_path)
        .map(|max_seq_len| max_seq_len.saturating_sub(decode_steps.saturating_add(8)))
        .unwrap_or(AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP);
    requested_window.clamp(32, AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP)
}

pub(super) fn workload_model_max_seq_len(model_path: &Path) -> Option<usize> {
    let config_path = model_path.join("config.json");
    let config = std::fs::read(&config_path).ok()?;
    let json: serde_json::Value = serde_json::from_slice(&config).ok()?;
    [
        "/max_position_embeddings",
        "/text_config/max_position_embeddings",
        "/seq_length",
        "/text_config/seq_length",
        "/max_sequence_length",
        "/text_config/max_sequence_length",
        "/n_positions",
        "/text_config/n_positions",
    ]
    .into_iter()
    .find_map(|pointer| json.pointer(pointer).and_then(|v| v.as_u64()))
    .map(|value| value as usize)
}

pub(super) fn write_sampled_workload_dataset(
    samples: &[TextSample],
    path: &Path,
) -> anyhow::Result<()> {
    let mut writer = std::io::BufWriter::new(std::fs::File::create(path)?);
    for sample in samples {
        let row = if let Some(prompt) = sample.prompt.as_ref() {
            serde_json::json!({
                "text": sample.text,
                "prompt": prompt,
            })
        } else {
            serde_json::json!({
                "text": sample.text,
            })
        };
        writeln!(writer, "{}", serde_json::to_string(&row)?)?;
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn tok_per_sec(tokens: usize, elapsed_ms: f64) -> f64 {
    if tokens > 0 && elapsed_ms > 0.0 {
        tokens as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    }
}

pub(super) fn ms_per_token(elapsed_ms: f64, tokens: usize) -> f64 {
    if tokens > 0 {
        elapsed_ms / tokens as f64
    } else {
        0.0
    }
}

pub(super) fn mean_and_median(values: &mut [f64]) -> (f64, f64) {
    (mean(values), median(values))
}

pub(super) fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

pub(super) fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

pub(super) fn max_abs_diff(reference: &[f32], candidate: &[f32]) -> f32 {
    reference
        .iter()
        .zip(candidate.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0f32, f32::max)
}

pub(super) fn print_workload_section<T>(
    title: &str,
    section: &WorkloadBenchmarkSection<T>,
    print_completed: impl FnOnce(&T),
) {
    println!("{title}");
    match section {
        WorkloadBenchmarkSection::Completed(metrics) => print_completed(metrics),
        WorkloadBenchmarkSection::Skipped { reason } => println!("  Skipped: {reason}"),
        WorkloadBenchmarkSection::Failed { error } => println!("  Failed: {error}"),
    }
}

pub(super) fn print_workload_benchmark_report(
    report: &WorkloadBenchmarkReport,
    output: Option<&Path>,
) {
    println!("Workload Benchmark");
    println!("  Device:  {}", report.device.name);
    if let Some(preset) = report.workload.preset.as_deref() {
        println!("  Preset:  {}", preset);
    }
    println!("  Model:   {}", report.workload.model_id);
    println!("  Dataset: {}", report.workload.dataset_id);
    println!();

    print_workload_section("Inference", &report.inference, |metrics| {
        println!("  Sessions: {}", metrics.session_runs);
        println!(
            "  Context: {} ({})",
            report.workload.inference_prompt_len.context_source,
            report.workload.inference_prompt_len.context_source_reason
        );
        println!(
            "  Prompt len: {} ({}, sample p95 {}, {:.1}% truncated)",
            report
                .workload
                .inference_prompt_len
                .effective_max_prompt_tokens,
            report
                .workload
                .inference_prompt_len
                .max_prompt_tokens_source,
            report
                .workload
                .inference_prompt_len
                .sample_p95_prompt_tokens,
            report.workload.inference_prompt_len.sample_truncated_pct
        );
        println!(
            "  KV cache: {} ({})",
            metrics.cache_mode, metrics.cache_mode_source
        );
        if let Some(first_token_id) = metrics.first_generated_token_id {
            println!(
                "  First token: {} ({:?})",
                first_token_id,
                metrics
                    .first_generated_token_text
                    .as_deref()
                    .unwrap_or("<decode failed>")
            );
        }
        println!(
            "  Prefill: {:.0} tok/s aggregate, {:.0} tok/s median over {} prompt tokens ({} samples, {} passes, {:.2} ms total)",
            metrics.prefill_tok_per_sec,
            metrics.median_prefill_tok_per_sec,
            metrics.prompt_tokens,
            metrics.prompt_samples,
            metrics.measurement_passes,
            metrics.total_prefill_ms
        );
        println!(
            "  Warmup: {} untimed pass(es) per sample ({} total)",
            report.workload.inference_warmup_passes, metrics.warmup_passes
        );
        println!(
            "  Decode:  {:.0} tok/s aggregate, {:.0} tok/s median ({:.2} ms/token aggregate, {:.2} ms/token median over {} steps/sample x {} repeats)",
            metrics.decode_tok_per_sec,
            metrics.median_decode_tok_per_sec,
            metrics.decode_ms_per_token,
            metrics.median_decode_ms_per_token,
            metrics.decode_steps,
            metrics.inference_repeats
        );
        if metrics.session_runs > 1 {
            println!(
                "  Session medians: prefill {:.0} tok/s, decode {:.0} tok/s ({:.2} ms/token)",
                metrics.median_session_prefill_tok_per_sec,
                metrics.median_session_decode_tok_per_sec,
                metrics.median_session_decode_ms_per_token
            );
        }
    });

    print_workload_section("Training", &report.training, |metrics| {
        println!(
            "  Seq len: {} ({}, sample p95 {}, {:.1}% truncated)",
            report.workload.training_seq_len.effective_max_seq_len,
            report.workload.training_seq_len.max_seq_len_source,
            report.workload.training_seq_len.sample_p95_tokens,
            report.workload.training_seq_len.sample_truncated_pct
        );
        println!(
            "  Median step: {:.2} ms, median throughput: {:.0} tok/s",
            metrics.median_step_ms, metrics.median_tok_sec
        );
        println!(
            "  Final loss: {:.4} across {} steps / {} tokens",
            metrics.final_loss, metrics.total_steps, metrics.total_tokens
        );
    });

    print_report_footer(&report.conditions, output);
}

pub(super) fn print_gdn_decode_benchmark_report(
    report: &GdnDecodeBenchmarkReport,
    output: Option<&Path>,
) {
    println!("GDN Benchmark");
    println!("  Device:  {}", report.device.name);
    println!("  Stage:   {}", report.stage);
    println!("  Model:   {}", report.model_id);
    println!("  Layer:   {}", report.layer_idx);
    println!(
        "  Shape:   batch={} seq={} input={} output={}",
        report.batch_size, report.seq_len, report.input_dim, report.output_dim
    );
    println!("  Reference: {}", report.reference_backend);
    println!();

    for backend in &report.backends {
        print!("{}: ", backend.name);
        match &backend.outcome {
            KernelBenchmarkOutcome::Completed {
                min_ms,
                median_ms,
                mean_ms,
            } => {
                println!(
                    "min {:.3} ms, median {:.3} ms, mean {:.3} ms",
                    min_ms, median_ms, mean_ms
                );
                if let Some(max_abs_diff) = backend.max_abs_diff_vs_reference {
                    println!("  max abs diff vs reference: {:.6}", max_abs_diff);
                }
            }
            KernelBenchmarkOutcome::Skipped { reason } => {
                println!("skipped ({reason})");
            }
            KernelBenchmarkOutcome::Failed { error } => {
                println!("failed ({error})");
            }
        }
    }

    print_report_footer(&report.conditions, output);
}
