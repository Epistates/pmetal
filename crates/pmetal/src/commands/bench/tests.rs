use super::*;
use tempfile::NamedTempFile;

fn step(ms: f64, tokens: usize) -> StepMetrics {
    let mut metrics = StepMetrics::default();
    metrics.total_ms = ms;
    metrics.tokens = tokens;
    metrics
}

#[test]
fn a_training_benchmark_leaves_out_its_warmup_steps() {
    // The first two steps are slow (kernels compile); they are not the
    // time of a step.
    let steps = [
        step(900.0, 1000),
        step(400.0, 1000),
        step(100.0, 1000),
        step(120.0, 1000),
        step(110.0, 1000),
    ];
    let summary = summarize_training_steps(&steps, 2).unwrap();
    assert_eq!(summary.measured, 3);
    assert_eq!(summary.median_step_ms, 110.0);
    assert_eq!((summary.min_step_ms, summary.max_step_ms), (100.0, 120.0));
    assert_eq!(summary.tokens_per_step, 1000.0);
    // 1000 tokens in 110 ms.
    assert!((summary.median_tokens_per_sec - 1000.0 / 0.110).abs() < 1e-6);
    // Nothing left to measure is not a result.
    assert!(summarize_training_steps(&steps[..2], 2).is_none());
    assert!(summarize_training_steps(&[], 0).is_none());
}

#[test]
fn the_synthetic_training_set_has_a_long_distinct_row_for_every_sample() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("set.jsonl");
    write_synthetic_training_set(&path, 6, 64).unwrap();
    let rows: Vec<String> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["text"].as_str().unwrap().to_string()
        })
        .collect();
    assert_eq!(rows.len(), 6);
    // Eight characters to the token, so a row is more than seq_len tokens.
    assert!(rows.iter().all(|r| r.len() >= 64 * 8));
    let distinct: std::collections::HashSet<&String> = rows.iter().collect();
    assert_eq!(distinct.len(), 6);
}

#[test]
fn benchmark_tier_profile_scales_by_tier() {
    let base = benchmark_tier_profile(DeviceTier::Base, true);
    let pro = benchmark_tier_profile(DeviceTier::Pro, true);
    let max = benchmark_tier_profile(DeviceTier::Max, true);

    assert!(base.llama4_moe.hidden_size < pro.llama4_moe.hidden_size);
    assert!(pro.llama4_moe.hidden_size < max.llama4_moe.hidden_size);
    assert!(base.qwen3_moe.num_experts <= pro.qwen3_moe.num_experts);
    assert!(pro.qwen3_moe.num_experts <= max.qwen3_moe.num_experts);
    assert!(base.deepseek_moe.hidden_size < pro.deepseek_moe.hidden_size);
    assert!(pro.deepseek_moe.hidden_size < max.deepseek_moe.hidden_size);
}

#[test]
fn benchmark_corpus_has_expected_categories() {
    for tier in [DeviceTier::Base, DeviceTier::Pro, DeviceTier::Max] {
        for has_nax in [false, true] {
            for quick in [false, true] {
                let cases = build_benchmark_corpus_for_profile(tier, has_nax, quick);
                assert_eq!(cases.len(), 3, "{tier:?} nax={has_nax} quick={quick}");
                assert!(matches!(cases[0], KernelBenchmarkCase::ModelMoe(_)));
                assert!(matches!(cases[1], KernelBenchmarkCase::ModelMoe(_)));
                assert!(matches!(cases[2], KernelBenchmarkCase::ModelMoe(_)));
            }
        }
    }
}

#[test]
fn benchmark_report_serializes_to_json() {
    let report = KernelBenchmarkReport {
        version: "test".to_string(),
        generated_at_unix_ms: 1,
        mode: "quick",
        warmup_iterations: 2,
        benchmark_iterations: 5,
        device: KernelBenchmarkDevice {
            name: "Test".to_string(),
            tier: "base".to_string(),
            architecture_gen: 7,
            gpu_core_count: 8,
            ane_core_count: 16,
            has_nax: false,
            is_apple10_or_newer: false,
            is_ultra_fusion: false,
            memory_bandwidth_gbps: 100.0,
            memory_bandwidth_source: "spec_table_fallback".to_string(),
        },
        conditions: MeasurementConditions::default(),
        summary: KernelBenchmarkSummary {
            completed: 1,
            skipped: 1,
            failed: 0,
        },
        cases: vec![KernelBenchmarkCaseResult {
            name: "fused_linear_cross_entropy".to_string(),
            category: "fused_linear_cross_entropy",
            parameters: btree_map([("num_tokens", "128".to_string())]),
            tuning: btree_map([("chunk_size", "4096".to_string())]),
            outcome: KernelBenchmarkOutcome::Completed {
                min_ms: 1.0,
                median_ms: 1.2,
                mean_ms: 1.3,
            },
        }],
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize");
    assert!(json.contains("\"fused_linear_cross_entropy\""));
    assert!(json.contains("\"status\": \"completed\""));
}

#[test]
fn workload_report_serializes_to_json() {
    let report = WorkloadBenchmarkReport {
        version: "test".to_string(),
        generated_at_unix_ms: 1,
        device: KernelBenchmarkDevice {
            name: "Apple M4 Max".to_string(),
            tier: "max".to_string(),
            architecture_gen: 9,
            gpu_core_count: 40,
            ane_core_count: 16,
            has_nax: false,
            is_apple10_or_newer: false,
            is_ultra_fusion: false,
            memory_bandwidth_gbps: 546.0,
            memory_bandwidth_source: "measured_gpu_copy".to_string(),
        },
        conditions: MeasurementConditions::default(),
        workload: WorkloadBenchmarkConfig {
            preset: Some("dense-qwen3".to_string()),
            model_id: "Qwen/Qwen3-0.6B".to_string(),
            dataset_id: "TeichAI/gemini-3-pro-preview-high-reasoning-250x".to_string(),
            experts_dir: None,
            resolved_model_path: "/tmp/model".to_string(),
            resolved_dataset_path: "/tmp/dataset".to_string(),
            prompt_samples: 8,
            max_prompt_tokens: 768,
            inference_prompt_len: WorkloadPromptLenSelection {
                context_source: "prompt".to_string(),
                context_source_reason: "auto-prompt-p95-ge-64".to_string(),
                requested_max_prompt_tokens: 0,
                effective_max_prompt_tokens: 768,
                max_prompt_tokens_source: "auto-sampled-p95-capped-1024".to_string(),
                sample_median_prompt_tokens: 602,
                sample_p95_prompt_tokens: 741,
                sample_max_prompt_tokens: 780,
                sample_truncated_pct: 12.5,
            },
            decode_steps: 32,
            inference_warmup_passes: 2,
            inference_session_repeats: 3,
            inference_repeats: 3,
            train_samples: 8,
            train_steps: 4,
            batch_size: 1,
            max_seq_len: 1792,
            training_seq_len: WorkloadTrainingSeqLenSelection {
                requested_max_seq_len: 0,
                effective_max_seq_len: 1792,
                max_seq_len_source: "auto-sampled-p95-capped-2048".to_string(),
                sample_median_tokens: 1721,
                sample_p95_tokens: 1770,
                sample_max_tokens: 1770,
                sample_truncated_pct: 0.0,
            },
        },
        inference: WorkloadBenchmarkSection::Completed(InferenceWorkloadMetrics {
            session_runs: 3,
            prompt_samples: 8,
            measurement_passes: 24,
            warmup_passes: 16,
            prompt_tokens: 12288,
            max_prompt_tokens: 768,
            decode_steps: 32,
            inference_repeats: 3,
            cache_mode: "fp16".to_string(),
            cache_mode_source: "auto-fp16".to_string(),
            first_generated_token_id: Some(8160),
            first_generated_token_text: Some("Here".to_string()),
            total_prefill_ms: 300.0,
            prefill_tok_per_sec: 40960.0,
            mean_prefill_tok_per_sec: 40480.0,
            median_prefill_tok_per_sec: 41000.0,
            total_decode_ms: 240.0,
            decode_tok_per_sec: 3200.0,
            decode_ms_per_token: 2.5,
            mean_decode_tok_per_sec: 3190.0,
            median_decode_tok_per_sec: 3210.0,
            mean_decode_ms_per_token: 2.52,
            median_decode_ms_per_token: 2.49,
            mean_session_prefill_tok_per_sec: 40800.0,
            median_session_prefill_tok_per_sec: 40900.0,
            mean_session_decode_tok_per_sec: 3185.0,
            median_session_decode_tok_per_sec: 3205.0,
            mean_session_decode_ms_per_token: 2.53,
            median_session_decode_ms_per_token: 2.50,
            session_prefill_tok_per_sec: vec![40600.0, 40900.0, 40940.0],
            session_decode_tok_per_sec: vec![3170.0, 3205.0, 3180.0],
            session_decode_ms_per_token: vec![2.52, 2.50, 2.57],
            expert_reads: None,
            expert_read_bytes: None,
            expert_read_ms: None,
        }),
        training: WorkloadBenchmarkSection::Completed(TrainingWorkloadMetrics {
            train_samples: 8,
            train_steps: 4,
            batch_size: 1,
            max_seq_len: 1792,
            total_tokens: 2048,
            total_steps: 4,
            wall_clock_ms: 1200.0,
            median_tok_sec: 1800.0,
            mean_tok_sec: 1750.0,
            median_step_ms: 45.0,
            mean_step_ms: 47.0,
            final_loss: 1.23,
        }),
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize");
    assert!(json.contains("\"Qwen/Qwen3-0.6B\""));
    assert!(json.contains("\"preset\": \"dense-qwen3\""));
    assert!(json.contains("\"prefill_tok_per_sec\""));
    assert!(json.contains("\"median_step_ms\""));
    assert!(json.contains("\"inference_prompt_len\""));
    assert!(json.contains("\"training_seq_len\""));
    assert!(json.contains("\"first_generated_token_id\": 8160"));
    assert!(json.contains("\"session_runs\": 3"));
    assert!(json.contains("\"inference_session_repeats\": 3"));
    assert!(json.contains("\"effective_max_seq_len\": 1792"));
    assert!(json.contains("\"effective_max_prompt_tokens\": 768"));
}

#[test]
fn gdn_decode_report_serializes_to_json() {
    let report = GdnDecodeBenchmarkReport {
        version: "test".to_string(),
        generated_at_unix_ms: 1,
        device: KernelBenchmarkDevice {
            name: "Apple M4 Max".to_string(),
            tier: "max".to_string(),
            architecture_gen: 9,
            gpu_core_count: 40,
            ane_core_count: 16,
            has_nax: false,
            is_apple10_or_newer: false,
            is_ultra_fusion: false,
            memory_bandwidth_gbps: 546.0,
            memory_bandwidth_source: "measured_gpu_copy".to_string(),
        },
        conditions: MeasurementConditions::default(),
        stage: "input-proj".to_string(),
        model_id: "Qwen/Qwen3.5-0.8B".to_string(),
        resolved_model_path: "/tmp/model".to_string(),
        layer_idx: 0,
        batch_size: 1,
        seq_len: 1,
        input_dim: 2048,
        output_dim: 2320,
        warmup_iterations: 10,
        benchmark_iterations: 50,
        reference_backend: "mlx_split".to_string(),
        backends: vec![GdnDecodeBackendResult {
            name: "accelerate_combined".to_string(),
            max_abs_diff_vs_reference: Some(1e-6),
            outcome: KernelBenchmarkOutcome::Completed {
                min_ms: 0.10,
                median_ms: 0.12,
                mean_ms: 0.13,
            },
        }],
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize");
    assert!(json.contains("\"stage\": \"input-proj\""));
    assert!(json.contains("\"reference_backend\": \"mlx_split\""));
    assert!(json.contains("\"accelerate_combined\""));
    assert!(json.contains("\"max_abs_diff_vs_reference\""));
}

#[test]
fn accelerate_combined_projection_matches_mlx_reference() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let total_output_dim = 13usize;
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let weight_data: Vec<f32> = (0..total_output_dim * hidden_size)
        .map(|index| deterministic_value(index + 97))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let weight = Array::from_slice(&weight_data, &[total_output_dim as i32, hidden_size as i32]);

    let reference = mlx_linear_projection(&input, &weight, false).expect("mlx projection");
    reference.eval().expect("eval");
    let reference_data = reference.as_slice::<f32>().to_vec();
    let accelerate = accelerate_combined_projection(
        &input_data,
        &weight_data,
        batch_size * seq_len,
        hidden_size,
        total_output_dim,
    );

    assert!(max_abs_diff(&reference_data, &accelerate) < 1e-4);
}

#[test]
fn mlx_combined_split_projection_matches_reference_layout() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let conv_dim = 8usize;
    let value_dim = 3usize;
    let num_v_heads = 1usize;
    let head_v_dim = 3usize;
    let total_output_dim = conv_dim + value_dim + (num_v_heads * 2);
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let weight_data: Vec<f32> = (0..total_output_dim * hidden_size)
        .map(|index| deterministic_value(index + 211))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let combined_weight =
        Array::from_slice(&weight_data, &[total_output_dim as i32, hidden_size as i32]);

    let reference = mlx_linear_projection(&input, &combined_weight, false).expect("mlx projection");
    reference.eval().expect("eval");
    let dims = GdnSplitDims {
        batch_size,
        seq_len,
        conv_dim,
        value_dim,
        num_v_heads,
        head_v_dim,
    };
    let (qkv, z, b_val, a) = mlx_combined_split_projection(&input, &combined_weight, dims, false)
        .expect("split projection");
    let z_flat = z
        .reshape(&[batch_size as i32, seq_len as i32, value_dim as i32])
        .expect("reshape");
    let stitched = ops::concatenate_axis(&[&qkv, &z_flat, &b_val, &a], -1).expect("concat");
    stitched.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), stitched.as_slice::<f32>()) < 1e-4);
}

#[test]
fn mlx_qkv_z_combined_split_projection_matches_reference_layout() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let conv_dim = 8usize;
    let value_dim = 3usize;
    let num_v_heads = 1usize;
    let head_v_dim = 3usize;
    let total_output_dim = conv_dim + value_dim + (num_v_heads * 2);
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let qkv_z_weight_data: Vec<f32> = (0..(conv_dim + value_dim) * hidden_size)
        .map(|index| deterministic_value(index + 263))
        .collect();
    let b_weight_data: Vec<f32> = (0..num_v_heads * hidden_size)
        .map(|index| deterministic_value(index + 911))
        .collect();
    let a_weight_data: Vec<f32> = (0..num_v_heads * hidden_size)
        .map(|index| deterministic_value(index + 1223))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let qkv_z_weight = Array::from_slice(
        &qkv_z_weight_data,
        &[(conv_dim + value_dim) as i32, hidden_size as i32],
    );
    let b_weight = Array::from_slice(&b_weight_data, &[num_v_heads as i32, hidden_size as i32]);
    let a_weight = Array::from_slice(&a_weight_data, &[num_v_heads as i32, hidden_size as i32]);

    let reference = mlx_split_projection(
        &input,
        &qkv_z_weight.index((..conv_dim as i32, ..)),
        &qkv_z_weight.index((conv_dim as i32.., ..)),
        &b_weight,
        &a_weight,
        false,
    )
    .expect("mlx split");
    reference.eval().expect("eval");
    let dims = GdnSplitDims {
        batch_size,
        seq_len,
        conv_dim,
        value_dim,
        num_v_heads,
        head_v_dim,
    };
    let (qkv, z, b_val, a) = mlx_qkv_z_combined_split_projection(
        &input,
        &qkv_z_weight,
        &b_weight,
        &a_weight,
        dims,
        false,
    )
    .expect("split projection");
    let z_flat = z
        .reshape(&[batch_size as i32, seq_len as i32, value_dim as i32])
        .expect("reshape");
    let stitched = ops::concatenate_axis(&[&qkv, &z_flat, &b_val, &a], -1).expect("concat");
    stitched.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), stitched.as_slice::<f32>()) < 1e-4);
    assert_eq!(
        stitched.shape(),
        &[batch_size as i32, seq_len as i32, total_output_dim as i32]
    );
}

#[test]
fn mlx_split_projection_rhs_transposed_matches_reference_layout() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let conv_dim = 8usize;
    let value_dim = 3usize;
    let num_v_heads = 1usize;
    let total_output_dim = conv_dim + value_dim + (num_v_heads * 2);
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let qkv_weight_data: Vec<f32> = (0..conv_dim * hidden_size)
        .map(|index| deterministic_value(index + 521))
        .collect();
    let z_weight_data: Vec<f32> = (0..value_dim * hidden_size)
        .map(|index| deterministic_value(index + 683))
        .collect();
    let b_weight_data: Vec<f32> = (0..num_v_heads * hidden_size)
        .map(|index| deterministic_value(index + 811))
        .collect();
    let a_weight_data: Vec<f32> = (0..num_v_heads * hidden_size)
        .map(|index| deterministic_value(index + 947))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let qkv_weight = Array::from_slice(&qkv_weight_data, &[conv_dim as i32, hidden_size as i32]);
    let z_weight = Array::from_slice(&z_weight_data, &[value_dim as i32, hidden_size as i32]);
    let b_weight = Array::from_slice(&b_weight_data, &[num_v_heads as i32, hidden_size as i32]);
    let a_weight = Array::from_slice(&a_weight_data, &[num_v_heads as i32, hidden_size as i32]);

    let reference =
        mlx_split_projection(&input, &qkv_weight, &z_weight, &b_weight, &a_weight, false)
            .expect("mlx split");
    reference.eval().expect("eval");
    let projected = mlx_split_projection(
        &input,
        &qkv_weight.t(),
        &z_weight.t(),
        &b_weight.t(),
        &a_weight.t(),
        true,
    )
    .expect("transposed split");
    projected.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), projected.as_slice::<f32>()) < 1e-4);
    assert_eq!(
        projected.shape(),
        &[batch_size as i32, seq_len as i32, total_output_dim as i32]
    );
}

#[test]
fn mlx_combined_split_projection_rhs_transposed_matches_reference_layout() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let conv_dim = 8usize;
    let value_dim = 3usize;
    let num_v_heads = 1usize;
    let head_v_dim = 3usize;
    let total_output_dim = conv_dim + value_dim + (num_v_heads * 2);
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let weight_data: Vec<f32> = (0..total_output_dim * hidden_size)
        .map(|index| deterministic_value(index + 1051))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let combined_weight =
        Array::from_slice(&weight_data, &[total_output_dim as i32, hidden_size as i32]);

    let reference = mlx_linear_projection(&input, &combined_weight, false).expect("mlx projection");
    reference.eval().expect("eval");
    let dims = GdnSplitDims {
        batch_size,
        seq_len,
        conv_dim,
        value_dim,
        num_v_heads,
        head_v_dim,
    };
    let (qkv, z, b_val, a) =
        mlx_combined_split_projection(&input, &combined_weight.t(), dims, true)
            .expect("split projection");
    let z_flat = z
        .reshape(&[batch_size as i32, seq_len as i32, value_dim as i32])
        .expect("reshape");
    let stitched = ops::concatenate_axis(&[&qkv, &z_flat, &b_val, &a], -1).expect("concat");
    stitched.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), stitched.as_slice::<f32>()) < 1e-4);
}

#[test]
fn mlx_qkv_z_combined_split_projection_rhs_transposed_matches_reference_layout() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let conv_dim = 8usize;
    let value_dim = 3usize;
    let num_v_heads = 1usize;
    let head_v_dim = 3usize;
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let qkv_z_weight_data: Vec<f32> = (0..(conv_dim + value_dim) * hidden_size)
        .map(|index| deterministic_value(index + 1171))
        .collect();
    let b_weight_data: Vec<f32> = (0..num_v_heads * hidden_size)
        .map(|index| deterministic_value(index + 1301))
        .collect();
    let a_weight_data: Vec<f32> = (0..num_v_heads * hidden_size)
        .map(|index| deterministic_value(index + 1459))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let qkv_z_weight = Array::from_slice(
        &qkv_z_weight_data,
        &[(conv_dim + value_dim) as i32, hidden_size as i32],
    );
    let b_weight = Array::from_slice(&b_weight_data, &[num_v_heads as i32, hidden_size as i32]);
    let a_weight = Array::from_slice(&a_weight_data, &[num_v_heads as i32, hidden_size as i32]);

    let reference = mlx_split_projection(
        &input,
        &qkv_z_weight.index((..conv_dim as i32, ..)),
        &qkv_z_weight.index((conv_dim as i32.., ..)),
        &b_weight,
        &a_weight,
        false,
    )
    .expect("mlx split");
    reference.eval().expect("eval");
    let dims = GdnSplitDims {
        batch_size,
        seq_len,
        conv_dim,
        value_dim,
        num_v_heads,
        head_v_dim,
    };
    let (qkv, z, b_val, a) = mlx_qkv_z_combined_split_projection(
        &input,
        &qkv_z_weight.t(),
        &b_weight.t(),
        &a_weight.t(),
        dims,
        true,
    )
    .expect("split projection");
    let z_flat = z
        .reshape(&[batch_size as i32, seq_len as i32, value_dim as i32])
        .expect("reshape");
    let stitched = ops::concatenate_axis(&[&qkv, &z_flat, &b_val, &a], -1).expect("concat");
    stitched.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), stitched.as_slice::<f32>()) < 1e-4);
}

#[test]
fn mlx_linear_projection_rhs_transposed_matches_reference() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let input_dim = 6usize;
    let output_dim = 10usize;
    let input_data: Vec<f32> = (0..batch_size * seq_len * input_dim)
        .map(deterministic_value)
        .collect();
    let weight_data: Vec<f32> = (0..output_dim * input_dim)
        .map(|index| deterministic_value(index + 1601))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, input_dim as i32],
    );
    let weight = Array::from_slice(&weight_data, &[output_dim as i32, input_dim as i32]);

    let reference = mlx_linear_projection(&input, &weight, false).expect("mlx projection");
    reference.eval().expect("eval");
    let projected = mlx_linear_projection(&input, &weight.t(), true).expect("transposed linear");
    projected.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), projected.as_slice::<f32>()) < 1e-4);
}

#[test]
fn accelerate_roundtrip_split_projection_matches_reference_layout() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let hidden_size = 8usize;
    let conv_dim = 8usize;
    let value_dim = 3usize;
    let num_v_heads = 1usize;
    let head_v_dim = 3usize;
    let total_output_dim = conv_dim + value_dim + (num_v_heads * 2);
    let input_data: Vec<f32> = (0..batch_size * seq_len * hidden_size)
        .map(deterministic_value)
        .collect();
    let weight_data: Vec<f32> = (0..total_output_dim * hidden_size)
        .map(|index| deterministic_value(index + 307))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, hidden_size as i32],
    );
    let weight = Array::from_slice(&weight_data, &[total_output_dim as i32, hidden_size as i32]);

    let reference = mlx_linear_projection(&input, &weight, false).expect("mlx projection");
    reference.eval().expect("eval");
    let dims = GdnSplitDims {
        batch_size,
        seq_len,
        conv_dim,
        value_dim,
        num_v_heads,
        head_v_dim,
    };
    let (qkv, z, b_val, a) = accelerate_roundtrip_split_projection(
        &input,
        &weight_data,
        hidden_size,
        total_output_dim,
        dims,
    )
    .expect("accelerate roundtrip");
    let z_flat = z
        .reshape(&[batch_size as i32, seq_len as i32, value_dim as i32])
        .expect("reshape");
    let stitched = ops::concatenate_axis(&[&qkv, &z_flat, &b_val, &a], -1).expect("concat");
    stitched.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), stitched.as_slice::<f32>()) < 1e-4);
}

#[test]
fn accelerate_roundtrip_linear_projection_matches_reference() {
    let batch_size = 1usize;
    let seq_len = 1usize;
    let input_dim = 6usize;
    let output_dim = 10usize;
    let input_data: Vec<f32> = (0..batch_size * seq_len * input_dim)
        .map(deterministic_value)
        .collect();
    let weight_data: Vec<f32> = (0..output_dim * input_dim)
        .map(|index| deterministic_value(index + 401))
        .collect();
    let input = Array::from_slice(
        &input_data,
        &[batch_size as i32, seq_len as i32, input_dim as i32],
    );
    let weight = Array::from_slice(&weight_data, &[output_dim as i32, input_dim as i32]);

    let reference = mlx_linear_projection(&input, &weight, false).expect("mlx projection");
    reference.eval().expect("eval");
    let projected = accelerate_roundtrip_linear_projection(
        &input,
        &weight_data,
        batch_size,
        seq_len,
        input_dim,
        output_dim,
    )
    .expect("roundtrip");
    projected.eval().expect("eval");

    assert!(max_abs_diff(reference.as_slice::<f32>(), projected.as_slice::<f32>()) < 1e-4);
}

#[test]
fn hybrid_qwen3next_preset_uses_conservative_training_shape() {
    let preset = workload_preset_config(WorkloadBenchmarkPreset::HybridQwen3Next);

    assert_eq!(preset.model_id, "Qwen/Qwen3.5-0.8B");
    assert!(matches!(
        preset.inference_context,
        WorkloadInferenceContext::TextPrefix
    ));
    assert_eq!(preset.inference_repeats, 1);
    assert_eq!(preset.max_seq_len, 0);
    assert_eq!(preset.train_steps, 0);
    assert_eq!(preset.train_samples, 0);
}

#[test]
fn hybrid_qwen35_steady_preset_prefers_longer_decode_measurement() {
    let preset = workload_preset_config(WorkloadBenchmarkPreset::HybridQwen35Steady);

    assert_eq!(preset.model_id, "Qwen/Qwen3.5-0.8B");
    assert!(matches!(
        preset.inference_context,
        WorkloadInferenceContext::TextPrefix
    ));
    assert_eq!(preset.prompt_samples, 2);
    assert_eq!(preset.decode_steps, 64);
    assert_eq!(preset.inference_repeats, 3);
    assert_eq!(preset.train_steps, 0);
    assert_eq!(preset.train_samples, 0);
}

#[test]
fn moe_nemotronh_preset_is_inference_only() {
    let preset = workload_preset_config(WorkloadBenchmarkPreset::MoeNemotronH);

    assert_eq!(preset.model_id, "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16");
    assert!(matches!(
        preset.inference_context,
        WorkloadInferenceContext::TextPrefix
    ));
    assert_eq!(preset.max_prompt_tokens, 512);
    assert_eq!(preset.decode_steps, 4);
    assert_eq!(preset.inference_repeats, 1);
    assert_eq!(preset.train_steps, 0);
    assert_eq!(preset.train_samples, 0);
}

#[test]
fn workload_model_max_seq_len_reads_config_fields() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"text_config":{"max_position_embeddings":4096}}"#,
    )
    .expect("write config");

    assert_eq!(workload_model_max_seq_len(dir.path()), Some(4096));
    assert_eq!(workload_auto_training_seq_len_cap(dir.path()), 2048);
    assert_eq!(workload_auto_inference_prompt_len_cap(dir.path(), 32), 1024);
}

#[test]
fn summarize_prompt_lengths_tracks_percentiles_and_truncation() {
    let summary = summarize_prompt_lengths(&[128, 256, 384, 640, 1024], 512);

    assert_eq!(summary.sample_median_prompt_tokens, 384);
    assert_eq!(summary.sample_p95_prompt_tokens, 1024);
    assert_eq!(summary.sample_max_prompt_tokens, 1024);
    assert_eq!(summary.sample_truncated_pct, 40.0);
    assert_eq!(summary.effective_max_prompt_tokens, 512);
}

#[test]
fn auto_inference_context_promotes_short_prompts_to_text_prefix() {
    let (context, reason) =
        resolve_requested_workload_inference_context(WorkloadInferenceContext::Auto, 28);

    assert!(matches!(
        context,
        ResolvedWorkloadInferenceContext::TextPrefix
    ));
    assert!(reason.contains("auto-short-prompt-p95-28-lt-64"));
}

#[test]
fn explicit_inference_context_is_respected() {
    let (prompt_context, prompt_reason) =
        resolve_requested_workload_inference_context(WorkloadInferenceContext::Prompt, 1);
    let (text_prefix_context, text_prefix_reason) =
        resolve_requested_workload_inference_context(WorkloadInferenceContext::TextPrefix, 999);

    assert!(matches!(
        prompt_context,
        ResolvedWorkloadInferenceContext::Prompt
    ));
    assert_eq!(prompt_reason, "user-prompt");
    assert!(matches!(
        text_prefix_context,
        ResolvedWorkloadInferenceContext::TextPrefix
    ));
    assert_eq!(text_prefix_reason, "user-text-prefix");
}

#[test]
fn sampled_workload_dataset_writes_prompt_column() {
    let output = NamedTempFile::new().expect("temp output");
    let samples = vec![
        TextSample::completion("prompt", "\n\nresponse"),
        TextSample::document("plain text"),
    ];

    write_sampled_workload_dataset(&samples, output.path()).expect("write dataset");
    let content = std::fs::read_to_string(output.path()).expect("read dataset");

    assert!(content.contains("\"prompt\":\"prompt\""));
    assert!(content.contains("\"text\":\"plain text\""));
}

#[test]
#[ignore = "requires local Metal hardware and unsandboxed cargo test"]
fn benchmark_corpus_smoke_writes_json_report() {
    let output = NamedTempFile::new().expect("temp output");
    run_kernel_benchmark_corpus(true, Some(output.path()), false).expect("benchmark corpus");

    let report_json = std::fs::read_to_string(output.path()).expect("read report");
    let report: serde_json::Value = serde_json::from_str(&report_json).expect("parse report");

    assert_eq!(report["mode"], "quick");
    assert!(report["summary"]["completed"].as_u64().unwrap_or(0) > 0);
    assert!(
        report["cases"]
            .as_array()
            .is_some_and(|cases| !cases.is_empty())
    );
}
