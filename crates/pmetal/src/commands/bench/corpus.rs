//! Kernel benchmark corpus execution, tier profiles, and gen benchmark.

#[allow(unused_imports)]
use super::*;

pub(crate) fn run_kernel_benchmark_corpus(
    quick: bool,
    output: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    let watch = ConditionsWatch::start();
    let ctx = Arc::new(MetalContext::new().context("failed to initialize Metal context")?);
    let props = ctx.properties();
    let warmup_iterations = if quick { 2 } else { 3 };
    let benchmark_iterations = if quick { 5 } else { 10 };

    let cases = build_benchmark_corpus_for_profile(props.device_tier, props.has_nax(), quick);
    let results: Vec<_> = cases
        .iter()
        .map(|case| run_kernel_benchmark_case(case, warmup_iterations, benchmark_iterations))
        .collect();

    let summary = summarize_kernel_benchmark_results(&results);
    let report = KernelBenchmarkReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        generated_at_unix_ms: now_unix_ms(),
        mode: if quick { "quick" } else { "standard" },
        warmup_iterations,
        benchmark_iterations,
        device: KernelBenchmarkDevice::from_properties(props),
        conditions: watch.finish(),
        summary,
        cases: results,
    };

    emit_benchmark_report(
        &report,
        output,
        json,
        "benchmark corpus",
        print_kernel_benchmark_report,
    )
}

pub(super) fn bench_eval_array(
    warmup_iterations: usize,
    benchmark_iterations: usize,
    mut op: impl FnMut() -> anyhow::Result<Array>,
) -> anyhow::Result<KernelBenchmarkOutcome> {
    benchmark_operation(warmup_iterations, benchmark_iterations, || {
        let output = op()?;
        eval_each(&[&output])?;
        std::hint::black_box(output);
        Ok(())
    })
}

pub(super) fn run_kernel_benchmark_case(
    case: &KernelBenchmarkCase,
    warmup_iterations: usize,
    benchmark_iterations: usize,
) -> KernelBenchmarkCaseResult {
    match case {
        KernelBenchmarkCase::ModelMoe(case) => {
            let parameters = model_moe_parameters(*case);
            let tuning = btree_map([
                (
                    "dispatch",
                    match case.family {
                        ModelMoeFamily::Llama4 => "per_expert_gather_scatter",
                        ModelMoeFamily::Qwen3 | ModelMoeFamily::DeepSeek => "stacked_gather_mm",
                    }
                    .to_string(),
                ),
                (
                    "router_topk",
                    match case.family {
                        ModelMoeFamily::Llama4 => "argpartition+shared_expert",
                        ModelMoeFamily::Qwen3 => "softmax+argpartition",
                        ModelMoeFamily::DeepSeek => "sigmoid+bias+argpartition",
                    }
                    .to_string(),
                ),
            ]);

            let outcome = (|| -> anyhow::Result<KernelBenchmarkOutcome> {
                let input = pmetal_runtime::compat::random::normal(
                    &[
                        case.batch_size as i32,
                        case.seq_len as i32,
                        case.hidden_size as i32,
                    ],
                    pmetal_runtime::compat::Dtype::Float32,
                );

                match case.family {
                    ModelMoeFamily::Llama4 => {
                        let config = Llama4TextConfig {
                            hidden_size: case.hidden_size as i32,
                            intermediate_size: case.intermediate_size as i32,
                            intermediate_size_mlp: case.intermediate_size as i32,
                            num_local_experts: case.num_experts as i32,
                            num_experts_per_tok: case.top_k as i32,
                            ..Default::default()
                        };
                        let mut moe = Llama4MoE::new(&config)?;
                        bench_eval_array(warmup_iterations, benchmark_iterations, || {
                            Ok(moe.forward(&input)?)
                        })
                    }
                    ModelMoeFamily::Qwen3 => {
                        let num_attention_heads = (case.hidden_size / 128).max(1) as i32;
                        let config = Qwen3MoEConfig {
                            hidden_size: case.hidden_size as i32,
                            intermediate_size: case.intermediate_size as i32,
                            moe_intermediate_size: Some(case.intermediate_size as i32),
                            num_experts: case.num_experts as i32,
                            num_experts_per_tok: case.top_k as i32,
                            num_attention_heads,
                            num_key_value_heads: Some(num_attention_heads),
                            head_dim: (case.hidden_size / num_attention_heads as usize) as i32,
                            ..Default::default()
                        };
                        let mut moe = Qwen3MoEBlock::new(&config)?;
                        bench_eval_array(warmup_iterations, benchmark_iterations, || {
                            Ok(moe.forward(&input)?)
                        })
                    }
                    ModelMoeFamily::DeepSeek => {
                        let config = DeepSeekConfig {
                            hidden_size: case.hidden_size as i32,
                            moe_intermediate_size: case.intermediate_size as i32,
                            n_shared_experts: Some(1),
                            n_routed_experts: Some(case.num_experts as i32),
                            num_experts_per_tok: case.top_k as i32,
                            ..Default::default()
                        };
                        let mut moe = DeepSeekMoE::new(&config)?;
                        bench_eval_array(warmup_iterations, benchmark_iterations, || {
                            Ok(moe.forward(&input)?)
                        })
                    }
                }
            })();

            build_case_result(
                case.name,
                match case.family {
                    ModelMoeFamily::Llama4 => "llama4_moe",
                    ModelMoeFamily::Qwen3 => "qwen3_moe",
                    ModelMoeFamily::DeepSeek => "deepseek_moe",
                },
                parameters,
                tuning,
                outcome,
            )
        }
    }
}

pub(super) fn build_case_result(
    name: &str,
    category: &'static str,
    parameters: BTreeMap<String, String>,
    tuning: BTreeMap<String, String>,
    outcome: anyhow::Result<KernelBenchmarkOutcome>,
) -> KernelBenchmarkCaseResult {
    KernelBenchmarkCaseResult {
        name: name.to_string(),
        category,
        parameters,
        tuning,
        outcome: match outcome {
            Ok(outcome) => outcome,
            Err(error) => KernelBenchmarkOutcome::Failed {
                error: error.to_string(),
            },
        },
    }
}

pub(super) fn summarize_kernel_benchmark_results(
    results: &[KernelBenchmarkCaseResult],
) -> KernelBenchmarkSummary {
    let mut summary = KernelBenchmarkSummary {
        completed: 0,
        skipped: 0,
        failed: 0,
    };
    for result in results {
        match result.outcome {
            KernelBenchmarkOutcome::Completed { .. } => summary.completed += 1,
            KernelBenchmarkOutcome::Skipped { .. } => summary.skipped += 1,
            KernelBenchmarkOutcome::Failed { .. } => summary.failed += 1,
        }
    }
    summary
}

pub(super) fn build_benchmark_corpus_for_profile(
    tier: DeviceTier,
    _has_nax: bool,
    quick: bool,
) -> Vec<KernelBenchmarkCase> {
    let profile = benchmark_tier_profile(tier, quick);
    vec![
        KernelBenchmarkCase::ModelMoe(profile.llama4_moe),
        KernelBenchmarkCase::ModelMoe(profile.qwen3_moe),
        KernelBenchmarkCase::ModelMoe(profile.deepseek_moe),
    ]
}

pub(super) fn benchmark_tier_profile(tier: DeviceTier, quick: bool) -> KernelBenchmarkTierProfile {
    let scale = if quick { 1 } else { 2 };
    let (seq, hidden, l4_inter, qd_inter, l4_exp, qd_exp, qd_topk) = match tier {
        DeviceTier::Base => (32 * scale, 512, 1536, 768, 8, 8, 2),
        DeviceTier::Pro => (48 * scale, 768, 2048, 1024, 8, 16, 4),
        DeviceTier::Max | DeviceTier::Ultra => (64 * scale, 1024, 2816, 1408, 16, 32, 4),
    };
    KernelBenchmarkTierProfile {
        llama4_moe: ModelMoeCase::new(
            "llama4_moe_dispatch",
            ModelMoeFamily::Llama4,
            1,
            seq,
            hidden,
            l4_inter,
            l4_exp,
            1,
        ),
        qwen3_moe: ModelMoeCase::new(
            "qwen3_moe_dispatch",
            ModelMoeFamily::Qwen3,
            1,
            seq,
            hidden,
            qd_inter,
            qd_exp,
            qd_topk,
        ),
        deepseek_moe: ModelMoeCase::new(
            "deepseek_moe_dispatch",
            ModelMoeFamily::DeepSeek,
            1,
            seq,
            hidden,
            qd_inter,
            qd_exp,
            qd_topk,
        ),
    }
}

pub(super) fn benchmark_operation<F>(
    warmup_iterations: usize,
    benchmark_iterations: usize,
    mut op: F,
) -> anyhow::Result<KernelBenchmarkOutcome>
where
    F: FnMut() -> anyhow::Result<()>,
{
    for _ in 0..warmup_iterations {
        op()?;
    }

    let mut times = Vec::with_capacity(benchmark_iterations);
    for _ in 0..benchmark_iterations {
        let start = Instant::now();
        op()?;
        times.push(start.elapsed());
    }

    times.sort();
    let min_time = times[0];
    let median_time = times[times.len() / 2];
    let mean_time = Duration::from_secs_f64(
        times.iter().map(|time| time.as_secs_f64()).sum::<f64>() / times.len() as f64,
    );

    Ok(KernelBenchmarkOutcome::Completed {
        min_ms: duration_to_ms(min_time),
        median_ms: duration_to_ms(median_time),
        mean_ms: duration_to_ms(mean_time),
    })
}

pub(super) fn deterministic_value(index: usize) -> f32 {
    (((index.wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 1023) as f32 / 512.0) - 1.0
}

pub(super) fn btree_map<const N: usize>(pairs: [(&str, String); N]) -> BTreeMap<String, String> {
    pairs
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

pub(super) fn model_moe_parameters(case: ModelMoeCase) -> BTreeMap<String, String> {
    btree_map([
        (
            "family",
            match case.family {
                ModelMoeFamily::Llama4 => "llama4",
                ModelMoeFamily::Qwen3 => "qwen3",
                ModelMoeFamily::DeepSeek => "deepseek",
            }
            .to_string(),
        ),
        ("batch_size", case.batch_size.to_string()),
        ("seq_len", case.seq_len.to_string()),
        ("hidden_size", case.hidden_size.to_string()),
        ("intermediate_size", case.intermediate_size.to_string()),
        ("num_experts", case.num_experts.to_string()),
        ("top_k", case.top_k.to_string()),
    ])
}

pub(super) fn duration_to_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub(super) fn device_tier_label(tier: DeviceTier) -> &'static str {
    match tier {
        DeviceTier::Base => "base",
        DeviceTier::Pro => "pro",
        DeviceTier::Max => "max",
        DeviceTier::Ultra => "ultra",
    }
}

pub(super) fn memory_bandwidth_source_label(source: MemoryBandwidthSource) -> &'static str {
    match source {
        MemoryBandwidthSource::MeasuredGpuCopy => "measured_gpu_copy",
        MemoryBandwidthSource::SpecTableFallback => "spec_table_fallback",
    }
}

pub(super) fn print_kernel_benchmark_report(report: &KernelBenchmarkReport, output: Option<&Path>) {
    println!("Kernel Benchmark Corpus");
    println!("  Device: {}", report.device.name);
    println!("  Tier:   {}", report.device.tier);
    println!("  Mode:   {}", report.mode);
    println!(
        "  Warmup / Iterations: {} / {}",
        report.warmup_iterations, report.benchmark_iterations
    );
    println!(
        "  Cases: completed={} skipped={} failed={}",
        report.summary.completed, report.summary.skipped, report.summary.failed
    );
    println!();

    for case in &report.cases {
        match &case.outcome {
            KernelBenchmarkOutcome::Completed {
                median_ms, mean_ms, ..
            } => {
                println!(
                    "{:<30} {:<24} median={:>8.2} ms mean={:>8.2} ms",
                    case.name, case.category, median_ms, mean_ms
                );
            }
            KernelBenchmarkOutcome::Skipped { reason } => {
                println!(
                    "{:<30} {:<24} skipped ({})",
                    case.name, case.category, reason
                );
            }
            KernelBenchmarkOutcome::Failed { error } => {
                println!("{:<30} {:<24} failed ({})", case.name, case.category, error);
            }
        }
    }

    print_report_footer(&report.conditions, output);
}

/// Benchmark generation loop timing with a real model.
///
/// This profiles each step of the generation loop.
pub(crate) async fn run_gen_benchmark(model_id: &str) -> anyhow::Result<()> {
    use pmetal_models::DynamicModel;
    use pmetal_runtime::compat::{Array, indexing::argmax, ops::async_eval, transforms::eval};
    use std::time::Instant;

    const STAGES: [&str; 7] = [
        "reshape",
        "forward",
        "extract_logits",
        "argmax",
        "async_eval",
        "item",
        "total",
    ];

    let watch = ConditionsWatch::start();
    println!("=== Generation Loop Benchmark ===");
    println!("Model: {}\n", model_id);

    let model_path = pmetal_hub::resolve_model_path(model_id, None, None).await?;
    println!("Loading model...");
    let mut model = DynamicModel::load(&model_path)?;
    println!("Model loaded.\n");

    let mut cache = model.create_cache(256);

    println!("Warming up...");
    let token = Array::from_slice(&[42i32], &[1, 1]);
    let _ = model.forward_with_cache(&token, None, Some(&mut cache))?;
    eval([&token])?;
    cache = model.create_cache(256);
    println!("Warmup complete.\n");

    let n_tokens = 50;
    println!("Profiling {} token generation...\n", n_tokens);

    let logits = model.forward_with_cache(&token, None, Some(&mut cache))?;
    let mut current_token = argmax(&logits.index((.., -1, ..)));
    async_eval([&current_token]);

    let mut stage_totals = [Duration::ZERO; STAGES.len()];
    for _ in 0..n_tokens {
        let total_start = Instant::now();

        let t0 = Instant::now();
        let next_input = current_token.reshape(&[1, 1]);
        stage_totals[0] += t0.elapsed();

        let t0 = Instant::now();
        let next_logits = model.forward_with_cache(&next_input, None, Some(&mut cache))?;
        stage_totals[1] += t0.elapsed();

        let t0 = Instant::now();
        let last_logits = next_logits.index((.., -1, ..));
        stage_totals[2] += t0.elapsed();

        let t0 = Instant::now();
        let next_token = argmax(&last_logits);
        stage_totals[3] += t0.elapsed();

        let t0 = Instant::now();
        async_eval([&next_token]);
        stage_totals[4] += t0.elapsed();

        let t0 = Instant::now();
        let _ = current_token.item::<u32>();
        stage_totals[5] += t0.elapsed();

        stage_totals[6] += total_start.elapsed();
        current_token = next_token;
    }

    println!("=== Generation Loop Timing ({n_tokens} tokens, mean per token) ===");
    for (name, total) in STAGES.iter().zip(stage_totals.iter()) {
        println!(
            "{:15}: {:7.3}ms",
            name,
            duration_to_ms(*total) / n_tokens as f64
        );
    }

    let total_avg_us = stage_totals[6].as_secs_f64() * 1_000_000.0 / n_tokens as f64;
    println!("\nEffective tok/s: {:.0}", 1_000_000.0 / total_avg_us);
    println!("\nConditions: {}", watch.finish().describe());

    Ok(())
}
