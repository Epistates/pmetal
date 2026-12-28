use super::{
    Engine, EngineRequest, NativeArch, detect_arch, load_native_runtime_info, select_engine,
};
use std::fs;
use tempfile::TempDir;

fn write_temp_config(json: &str) -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("config.json"), json).unwrap();
    dir
}

#[test]
fn a_checkpoint_with_a_native_engine_runs_on_it_and_says_why() {
    let dir = write_temp_config(r#"{"model_type":"gemma4_text"}"#);
    let choice = select_engine(dir.path(), &EngineRequest::default());
    assert_eq!(choice.engine, Engine::Native);
    assert!(choice.reason.contains("Gemma4"), "{}", choice.reason);
}

#[test]
fn a_checkpoint_without_one_runs_on_the_shared_model() {
    let dir = write_temp_config(r#"{"model_type":"llama"}"#);
    let choice = select_engine(dir.path(), &EngineRequest::default());
    assert_eq!(choice.engine, Engine::Shared);
    assert!(
        choice.reason.contains("no native engine"),
        "{}",
        choice.reason
    );
}

/// Each of these is something only the shared model does: the native
/// engines have no adapter to merge, no FP8 to quantize to, no experts
/// to stream and no draft to verify.
#[test]
fn a_request_the_native_engine_cannot_run_goes_to_the_shared_model() {
    let dir = write_temp_config(r#"{"model_type":"qwen3"}"#);
    let wants = [
        (
            EngineRequest {
                lora: true,
                ..EngineRequest::default()
            },
            "LoRA",
        ),
        (
            EngineRequest {
                fp8: true,
                ..EngineRequest::default()
            },
            "FP8",
        ),
        (
            EngineRequest {
                expert_offload: true,
                ..EngineRequest::default()
            },
            "expert offload",
        ),
        (
            EngineRequest {
                gemma_draft_model: true,
                ..EngineRequest::default()
            },
            "draft-model",
        ),
    ];
    for (request, why) in wants {
        let choice = select_engine(dir.path(), &request);
        assert_eq!(choice.engine, Engine::Shared, "{why}");
        assert!(choice.reason.contains(why), "{}", choice.reason);
    }
}

#[test]
fn detects_qwen3_moe_as_the_qwen3_engine() {
    let dir = write_temp_config(r#"{"model_type":"qwen3_moe"}"#);
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Qwen3));
}

#[test]
fn detects_qwen35_moe_from_top_level_model_type() {
    let dir = write_temp_config(r#"{"model_type":"qwen3_5_moe"}"#);
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Qwen3_5));
}

#[test]
fn detects_qwen35_moe_from_nested_text_model_type() {
    let dir = write_temp_config(
        r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text"}}"#,
    );
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Qwen3_5));
}

#[test]
fn detects_qwen36_moe_from_nested_text_model_type() {
    let dir = write_temp_config(
        r#"{"model_type":"qwen3_6_moe","text_config":{"model_type":"qwen3_6_moe_text"}}"#,
    );
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Qwen3_5));
}

/// `mlx-community/gemma-4-12B-it-bf16` states `gemma4_unified_text`, which
/// used to match nothing here, so it fell through to the generic path and
/// decoded garbage while the 31B (`gemma4_text`) took the native engine.
#[test]
fn detects_gemma4_unified_from_nested_text_model_type() {
    let dir = write_temp_config(
        r#"{"model_type":"gemma4_unified","text_config":{"model_type":"gemma4_unified_text"}}"#,
    );
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Gemma4));
}

/// `mlx-community/gemma-4-12B-it-qat-4bit` stores every projection and the
/// embedding as packed `uint32` beside `.scales`/`.biases`, and puts the
/// MLP at 8 bits through per-module overrides. The native engine reads all
/// of that now, so handing it to the generic loader would dequantize a
/// 10 GB checkpoint back up to ~27 GB for nothing.
#[test]
fn claims_a_quantized_gemma4_checkpoint() {
    let dir = write_temp_config(
        r#"{
            "model_type":"gemma4_unified",
            "text_config":{"model_type":"gemma4_unified_text"},
            "quantization":{
                "group_size":64,
                "bits":4,
                "language_model.model.layers.0.mlp.up_proj":{"group_size":64,"bits":8}
            }
        }"#,
    );
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Gemma4));
}

/// Every native architecture reads `.scales`/`.biases` itself, so
/// quantization is not a reason to hand one to the generic loader.
#[test]
fn a_quantized_checkpoint_still_reaches_the_other_native_engines() {
    let dir =
        write_temp_config(r#"{"model_type":"qwen3","quantization":{"group_size":64,"bits":4}}"#);
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Qwen3));
}

/// `mlx-community/Qwen3.8-27B-MTP-4bit` states `qwen3_5_mtp` and carries no
/// `architectures` array, so the bundled-MTP checkpoints matched nothing
/// and fell off the native engine entirely. The MTP layers are a draft that
/// `--mtp` loads separately; the target is still a Qwen3.5.
#[test]
fn a_bundled_mtp_checkpoint_runs_as_its_target_architecture() {
    let dir = write_temp_config(r#"{"model_type":"qwen3_5_mtp"}"#);
    assert_eq!(detect_arch(dir.path()), Some(NativeArch::Qwen3_5));

    let moe = write_temp_config(r#"{"model_type":"qwen3_6_moe_mtp"}"#);
    assert_eq!(detect_arch(moe.path()), Some(NativeArch::Qwen3_5));
}

#[test]
fn load_native_bridge_info_tracks_qwen_turboquant_support() {
    let dir = write_temp_config(
        r#"{
            "model_type":"qwen3_5",
            "text_config":{
                "model_type":"qwen3_5_text",
                "hidden_size":1536,
                "num_hidden_layers":28,
                "num_attention_heads":12,
                "num_key_value_heads":2,
                "head_dim":128
            }
        }"#,
    );
    let info = load_native_runtime_info(dir.path(), &EngineRequest::default())
        .unwrap()
        .unwrap();
    assert_eq!(info.arch, NativeArch::Qwen3_5);
    assert_eq!(info.num_layers, 28);
    assert_eq!(info.num_kv_heads, 2);
    assert_eq!(info.head_dim, 128);
    assert_eq!(info.value_head_dim, 128);
    assert!(info.supports_turboquant);
}

#[test]
fn load_native_bridge_info_uses_attention_dims_not_linear_dims_for_qwen35_moe() {
    let dir = write_temp_config(
        r#"{
            "model_type":"qwen3_5_moe",
            "text_config":{
                "model_type":"qwen3_5_moe_text",
                "hidden_size":2048,
                "num_hidden_layers":40,
                "num_attention_heads":16,
                "num_key_value_heads":2,
                "head_dim":256,
                "linear_key_head_dim":128,
                "linear_value_head_dim":128
            }
        }"#,
    );
    let info = load_native_runtime_info(dir.path(), &EngineRequest::default())
        .unwrap()
        .unwrap();
    assert_eq!(info.arch, NativeArch::Qwen3_5);
    assert_eq!(info.num_layers, 40);
    assert_eq!(info.num_kv_heads, 2);
    assert_eq!(info.head_dim, 256);
    assert_eq!(info.value_head_dim, 256);
    assert!(info.supports_turboquant);
}

#[test]
fn load_native_bridge_info_tracks_gpt_oss_turboquant_support() {
    let dir = write_temp_config(
        r#"{
            "model_type":"gpt_oss",
            "hidden_size":2880,
            "num_hidden_layers":24,
            "num_attention_heads":64,
            "num_key_value_heads":8,
            "head_dim":64,
            "num_local_experts":32,
            "num_experts_per_tok":4,
            "sliding_window":128,
            "layer_types":["full_attention"],
            "intermediate_size":2880
        }"#,
    );
    let info = load_native_runtime_info(dir.path(), &EngineRequest::default())
        .unwrap()
        .unwrap();
    assert_eq!(info.arch, NativeArch::GptOss);
    // TurboQuant's kernels support GPT-OSS per-head attention sinks.
    assert!(info.supports_turboquant);
    assert!(NativeArch::GptOss.supports_turboquant());
}

#[test]
fn load_native_bridge_info_tracks_llama4_turboquant_support() {
    let dir = write_temp_config(
        r#"{
            "model_type":"llama4_text",
            "hidden_size":5120,
            "intermediate_size":8192,
            "intermediate_size_mlp":16384,
            "num_hidden_layers":48,
            "num_attention_heads":40,
            "num_key_value_heads":8,
            "head_dim":128,
            "num_local_experts":16,
            "num_experts_per_tok":1,
            "vocab_size":128256,
            "attention_chunk_size":8192,
            "max_position_embeddings":131072,
            "use_qk_norm":true
        }"#,
    );
    let info = load_native_runtime_info(dir.path(), &EngineRequest::default())
        .unwrap()
        .unwrap();
    assert_eq!(info.arch, NativeArch::Llama4);
    assert!(info.supports_turboquant);
}

#[test]
fn load_native_bridge_info_tracks_deepseek_asymmetric_dims() {
    let dir = write_temp_config(
        r#"{
            "model_type":"deepseek_v3",
            "hidden_size":7168,
            "intermediate_size":18432,
            "num_experts_per_tok":8,
            "num_hidden_layers":61,
            "num_attention_heads":128,
            "kv_lora_rank":512,
            "qk_rope_head_dim":64,
            "v_head_dim":128,
            "qk_nope_head_dim":128
        }"#,
    );
    let info = load_native_runtime_info(dir.path(), &EngineRequest::default())
        .unwrap()
        .unwrap();
    assert_eq!(info.arch, NativeArch::DeepSeek);
    assert_eq!(info.num_layers, 61);
    assert_eq!(info.num_kv_heads, 1);
    assert_eq!(info.head_dim, 512);
    assert_eq!(info.value_head_dim, 64);
    assert!(!info.supports_turboquant);
}

#[test]
fn benchmark_decode_rate_excludes_the_prefill_token() {
    let trial = |seconds| pmetal_runtime::decode::BenchmarkTrial {
        prompt_secs: 2.0,
        generation_secs: seconds,
        peak_memory_bytes: 0,
    };
    let rates = super::trial_metrics(trial(3.0), 100, 64);
    assert_eq!(rates.prompt_tps, 50.0);
    assert_eq!(rates.generation_tps, 21.0);
    assert_eq!(super::trial_metrics(trial(0.0), 100, 1).generation_tps, 0.0);
}

#[test]
fn select_engine_routes_isq_and_layer_offload_to_shared_model() {
    let dir = write_temp_config(r#"{"model_type":"qwen3"}"#);
    for (request, why) in [
        (
            EngineRequest {
                isq_active: true,
                ..EngineRequest::default()
            },
            "ISQ",
        ),
        (
            EngineRequest {
                layer_offload: true,
                ..EngineRequest::default()
            },
            "layer offloading",
        ),
    ] {
        let choice = select_engine(dir.path(), &request);
        assert_eq!(choice.engine, Engine::Shared, "{why}");
        assert!(choice.reason.contains(why), "{}", choice.reason);
    }
}

#[test]
fn gemma4_rejects_quantized_kv_cache_in_run_native_inference_with_ple() {
    let dir = write_temp_config(r#"{"model_type":"gemma4_text"}"#);
    let qcfg = pmetal_native_models::qwen3_native::QuantCacheConfig {
        bits: 8,
        group_size: 64,
        mixed_bit: None,
        qjl: false,
    };
    let err = super::run_native_inference_with_ple(
        dir.path(),
        &[1, 2],
        4,
        pmetal_runtime::decode::SamplingParams::new(0.0),
        None,
        Some(qcfg),
        pmetal_native_models::gemma4_native::Gemma4NativeLoadOptions::default(),
        |_| true,
    )
    .err()
    .expect("Gemma4 must reject quantized KV cache");
    assert!(
        err.contains("Quantized KV cache") && err.contains("Gemma4"),
        "{err}"
    );
}

#[test]
fn finish_with_bridge_generate_returns_zero_tokens_when_max_tokens_is_zero() {
    let mut called = false;
    let out = super::finish_with_bridge_generate(
        &[10, 20],
        99,
        0,
        std::time::Duration::from_millis(5),
        &mut |_| {
            called = true;
            true
        },
        |_| panic!("generate_tail must not run when max_tokens == 0"),
    )
    .unwrap();
    assert!(!called, "on_token must not be called when max_tokens == 0");
    assert_eq!(out.num_generated, 0);
    assert_eq!(out.token_ids, vec![10, 20]);
    assert!(!out.stopped_by_token);
    assert!(out.stopped_by_length);
}

#[test]
fn detect_arch_skips_deepseek_v32_sparse_and_vl_wrappers() {
    let v32 = write_temp_config(r#"{"model_type":"deepseek_v3","index_topk":2048}"#);
    assert_eq!(detect_arch(v32.path()), None);
    let vl = write_temp_config(r#"{"model_type":"qwen3_vl"}"#);
    assert_eq!(detect_arch(vl.path()), None);
    let qwen3dense = write_temp_config(r#"{"model_type":"qwen3dense"}"#);
    assert_eq!(detect_arch(qwen3dense.path()), Some(NativeArch::Qwen3));
}

#[test]
fn decode_failure_reaches_the_caller_without_a_placeholder_token() {
    let mut emitted = Vec::new();
    let result = super::finish_with_bridge_generate(
        &[10, 20],
        99,
        3,
        std::time::Duration::ZERO,
        &mut |id| {
            emitted.push(id);
            true
        },
        |_| Err("readback failed".into()),
    );
    assert_eq!(result.err().as_deref(), Some("readback failed"));
    assert_eq!(emitted, [99]);
}

#[test]
fn finish_with_bridge_generate_marks_stop_token_when_callback_stops_on_last_token() {
    let mut emitted = Vec::new();
    let out = super::finish_with_bridge_generate(
        &[10, 20],
        101,
        3,
        std::time::Duration::ZERO,
        &mut |tok| {
            emitted.push(tok);
            // Stop on the 3rd (exact max_tokens) token.
            tok != 103
        },
        |on_token| {
            assert!(on_token(102));
            assert!(!on_token(103));
            Ok((vec![102, 103], None))
        },
    )
    .unwrap();
    assert_eq!(emitted, [101, 102, 103]);
    assert_eq!(out.num_generated, 3);
    assert!(out.stopped_by_token);
    assert!(!out.stopped_by_length);
}
