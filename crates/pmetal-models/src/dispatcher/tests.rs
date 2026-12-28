use super::*;
use serial_test::serial;

/// The 4B model's config as the authors released it (converted checkpoints
/// carry it unchanged) lists five text keys and leaves the heads,
/// vocabulary and rope bases to `Gemma3TextConfig`'s defaults.
#[test]
fn a_gemma_3_multimodal_config_that_states_only_what_differs_parses() {
    let released = r#"{
        "architectures": ["Gemma3ForConditionalGeneration"],
        "model_type": "gemma3",
        "text_config": {
            "hidden_size": 2560, "intermediate_size": 10240,
            "model_type": "gemma3_text", "num_hidden_layers": 34,
            "rope_scaling": {"factor": 8.0, "rope_type": "linear"},
            "sliding_window": 1024
        },
        "vision_config": {"model_type": "siglip_vision_model"}
    }"#;
    let config = parse_gemma_config(released).expect("the released config parses");
    assert!(config.is_gemma3);
    assert_eq!(
        (
            config.hidden_size,
            config.num_hidden_layers,
            config.sliding_window
        ),
        (2560, 34, Some(1024))
    );
    assert_eq!(
        (
            config.num_attention_heads,
            config.num_kv_heads(),
            config.head_dim
        ),
        (8, 4, Some(256))
    );
    assert_eq!(config.vocab_size, 262_208);
    assert_eq!(config.query_pre_attn_scalar, Some(256));
    assert_eq!(config.rope_theta, 1_000_000.0);
    assert_eq!(config.rope_local_base_freq, Some(10_000.0));
    assert_eq!(config.max_position_embeddings, 131_072);
    // A key the config states wins, and another model type is untouched.
    let stated = r#"{"model_type": "gemma3_text", "hidden_size": 8, "intermediate_size": 8,
        "num_hidden_layers": 2, "num_attention_heads": 2, "vocab_size": 32}"#;
    assert_eq!(parse_gemma_config(stated).unwrap().vocab_size, 32);
    let mut gemma2 = serde_json::json!({"model_type": "gemma2"});
    with_gemma3_text_defaults(&mut gemma2);
    assert_eq!(gemma2, serde_json::json!({"model_type": "gemma2"}));
}

#[test]
fn gemma_class_fallback_preserves_generation_and_activation_through_inspection() {
    let config = r#"{"architectures":["Gemma3ForConditionalGeneration"],
        "text_config":{"hidden_act":"silu","hidden_size":2560}}"#;
    let arch = resolve_architecture(config).unwrap();
    let inspected = arch.parse_config_json(config).unwrap();
    let parsed = parse_gemma_config(config).unwrap();
    assert_eq!(inspected, serde_json::to_value(&parsed).unwrap());
    assert!(parsed.is_gemma3);
    assert_eq!(parsed.hidden_act, "silu");
    assert_eq!(parsed.rope_theta, 1_000_000.0);
    let round_trip = parse_gemma_config(&inspected.to_string()).unwrap();
    assert_eq!(round_trip.hidden_act, "silu");
    assert!(
        parse_gemma_config(r#"{"model_type":"gemma3_text","sliding_window_pattern":0}"#).is_err()
    );
}

#[test]
fn gemma2_class_fallback_applies_softcaps_and_respects_explicit_nulls() {
    let config = r#"{"architectures":["Gemma2ForCausalLM"],"hidden_size":2304,
        "num_attention_heads":8,"num_hidden_layers":26,"intermediate_size":9216,
        "final_logit_softcapping":null,"hidden_act":"relu","hidden_activation":"gelu_pytorch_tanh"}"#;
    let parsed = parse_gemma_config(config).unwrap();
    assert!(parsed.is_gemma2);
    assert_eq!(parsed.attn_logit_softcapping, Some(50.0));
    assert_eq!(parsed.final_logit_softcapping, None);
    assert_eq!(parsed.sliding_window, Some(4096));
    assert_eq!(parsed.hidden_act, "gelu_pytorch_tanh");
    assert_eq!(parsed.num_kv_heads(), 4);
}

/// A bundled-MTP checkpoint is its base architecture plus draft layers.
/// `mlx-community/Qwen3.8-27B-MTP-4bit` states `qwen3_5_mtp` with no
/// `architectures` array to fall back on, so before the suffix was
/// stripped the whole family resolved to `None` and never loaded.
#[test]
fn bundled_mtp_checkpoints_resolve_to_their_target_architecture() {
    for mt in ["qwen3_5_mtp", "qwen3_6_mtp", "qwen3_5_moe_mtp"] {
        assert_eq!(
            ModelArchitecture::from_model_type(mt),
            Some(ModelArchitecture::Qwen3Next),
            "{mt} should run as its target architecture"
        );
    }
    // The plain names keep resolving the same way.
    assert_eq!(
        ModelArchitecture::from_model_type("qwen3_5"),
        Some(ModelArchitecture::Qwen3Next)
    );
    // A suffix on something we do not implement still resolves to nothing,
    // rather than to a neighbouring architecture.
    assert_eq!(ModelArchitecture::from_model_type("mamba_mtp"), None);
}

/// The literal `nvidia/Nemotron-H-8B-Base-8K` ships, reduced.
///
/// `serde_json` rejects the bare `Infinity`, which made every Nemotron-H
/// checkpoint undetectable — `detect` failed on the JSON parse long before
/// the architecture's own `json5` deserialization, which accepts it.
const NEMOTRON_STYLE_CONFIG: &str = r#"{
    "model_type": "nemotron_h",
    "time_step_limit": [0.0, Infinity],
    "hidden_size": 4096
}"#;

#[test]
fn non_finite_literals_do_not_defeat_config_parsing() {
    assert!(
        serde_json::from_str::<serde_json::Value>(NEMOTRON_STYLE_CONFIG).is_err(),
        "premise: strict JSON must reject this, or the fix is testing nothing"
    );

    let value = config_value(NEMOTRON_STYLE_CONFIG).expect("tolerant parse");
    assert_eq!(value["model_type"], "nemotron_h");
    assert_eq!(value["hidden_size"], 4096);
    // `serde_json::Number` cannot hold a non-finite float at all, so the
    // element is flattened rather than preserved. Nothing reads it from
    // this view — the config struct is deserialized from the original text.
    assert_eq!(value["time_step_limit"][1], serde_json::Value::Null);
}

#[test]
fn sanitizing_leaves_strings_and_well_formed_configs_alone() {
    // `Infinity` inside a string value is data, not a literal.
    let quoted = r#"{"model_type": "llama", "note": "Infinity and NaN"}"#;
    assert_eq!(sanitize_non_finite(quoted), quoted);

    // Non-ASCII must survive the byte-level scan intact.
    let unicode = r#"{"eos_token": "<|end▁of▁sentence|>", "x": NaN}"#;
    let cleaned = sanitize_non_finite(unicode);
    assert!(cleaned.contains("<|end▁of▁sentence|>"));
    assert!(cleaned.contains("\"x\": null"));

    // Negation is consumed with the literal, not left dangling as `-null`.
    let negative = r#"{"lo": -Infinity}"#;
    assert_eq!(sanitize_non_finite(negative), r#"{"lo": null}"#);
}

#[test]
fn the_encoder_families_bert_computes_are_detected_and_lookalikes_are_not() {
    for model_type in [
        "bert",
        "roberta",
        "xlm-roberta",
        "camembert",
        "distilbert",
        "modernbert",
    ] {
        assert_eq!(
            ModelArchitecture::from_model_type(model_type),
            Some(ModelArchitecture::Bert),
            "{model_type}"
        );
    }
    for class in [
        "BertModel",
        "BertForMaskedLM",
        "RobertaForMaskedLM",
        "XLMRobertaModel",
        "CamembertModel",
        "DistilBertForMaskedLM",
        "ModernBertModel",
        "ModernBertForMaskedLM",
    ] {
        assert_eq!(
            ModelArchitecture::from_architectures(&[class.to_string()]),
            Some(ModelArchitecture::Bert),
            "{class}"
        );
    }
    // Different architectures whose names contain "bert".
    for model_type in ["albert", "deberta", "deberta-v2", "megatron-bert"] {
        assert_eq!(
            ModelArchitecture::from_model_type(model_type),
            None,
            "{model_type}"
        );
    }
    for class in ["AlbertModel", "DebertaV2Model", "MegatronBertModel"] {
        assert_eq!(
            ModelArchitecture::from_architectures(&[class.to_string()]),
            None,
            "{class}: the name contains \"bert\" but the architecture differs"
        );
    }
}

fn tiny_qwen35_moe_text_config() -> Qwen3NextConfig {
    Qwen3NextConfig {
        model_type: "qwen3_5_moe_text".to_string(),
        vocab_size: 100,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: Some(1),
        head_dim: Some(16),
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        tie_word_embeddings: true,
        linear_num_value_heads: 2,
        linear_num_key_heads: 1,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        num_experts: 4,
        num_experts_per_tok: 2,
        decoder_sparse_step: 1,
        moe_intermediate_size: 48,
        shared_expert_intermediate_size: 32,
        mlp_only_layers: Vec::new(),
        norm_topk_prob: true,
        partial_rotary_factor: 0.25,
        attention_bias: false,
        rope_scaling: None,
        rope_parameters: None,
        layer_types: Some(vec![
            "linear_attention".to_string(),
            "linear_attention".to_string(),
        ]),
        mtp_num_hidden_layers: None,
        num_nextn_predict_layers: None,
        ..Default::default()
    }
}

#[test]
fn qwen35_moe_model_type_detects_as_qwen3_next() {
    assert_eq!(
        ModelArchitecture::from_model_type("qwen3_5_moe"),
        Some(ModelArchitecture::Qwen3Next)
    );
    assert_eq!(
        ModelArchitecture::from_model_type("qwen3_5_moe_text"),
        Some(ModelArchitecture::Qwen3Next)
    );
}

#[test]
fn qwen36_moe_model_type_detects_as_qwen3_next() {
    assert_eq!(
        ModelArchitecture::from_model_type("qwen3_6_moe"),
        Some(ModelArchitecture::Qwen3Next)
    );
    assert_eq!(
        ModelArchitecture::from_model_type("qwen3_6_moe_text"),
        Some(ModelArchitecture::Qwen3Next)
    );
}

#[test]
fn llama4_text_model_type_detects_as_llama4() {
    assert_eq!(
        ModelArchitecture::from_model_type("llama4_text"),
        Some(ModelArchitecture::Llama4)
    );
}

#[test]
fn qwen35_moe_architecture_string_detects_as_qwen3_next() {
    let architectures = vec!["Qwen3_5MoeForConditionalGeneration".to_string()];
    assert_eq!(
        ModelArchitecture::from_architectures(&architectures),
        Some(ModelArchitecture::Qwen3Next)
    );
}

#[test]
fn qwen36_moe_architecture_string_detects_as_qwen3_next() {
    let architectures = vec!["Qwen3_6MoeForConditionalGeneration".to_string()];
    assert_eq!(
        ModelArchitecture::from_architectures(&architectures),
        Some(ModelArchitecture::Qwen3Next)
    );
}

/// Qwen3.8-Flash-Next ships `qwen4_exp`. Its class name contains "qwen",
/// which the generic fallback reads as Qwen 2.
#[test]
fn qwen4_exp_detects_from_model_type_and_architecture_string() {
    for mt in ["qwen4_exp", "qwen4_exp_text"] {
        assert_eq!(
            ModelArchitecture::from_model_type(mt),
            Some(ModelArchitecture::Qwen4Exp)
        );
    }
    let architectures = vec!["Qwen4ExpForConditionalGeneration".to_string()];
    assert_eq!(
        ModelArchitecture::from_architectures(&architectures),
        Some(ModelArchitecture::Qwen4Exp)
    );
}

#[test]
fn gemma4_architecture_string_detects_as_gemma4_not_gemma3() {
    let architectures = vec!["Gemma4ForConditionalGeneration".to_string()];
    assert_eq!(
        ModelArchitecture::from_architectures(&architectures),
        Some(ModelArchitecture::Gemma4)
    );
}

#[test]
fn diffusion_gemma_model_type_detects() {
    assert_eq!(
        ModelArchitecture::from_model_type("diffusion_gemma"),
        Some(ModelArchitecture::DiffusionGemma)
    );
    assert_eq!(
        ModelArchitecture::from_model_type("diffusion_gemma_text"),
        Some(ModelArchitecture::DiffusionGemma)
    );
}

#[test]
fn diffusion_gemma_architecture_string_does_not_fall_through_to_gemma() {
    // `DiffusionGemmaForBlockDiffusion` contains "gemma"; the dedicated
    // check must win over the generic Gemma fallback.
    let architectures = vec!["DiffusionGemmaForBlockDiffusion".to_string()];
    assert_eq!(
        ModelArchitecture::from_architectures(&architectures),
        Some(ModelArchitecture::DiffusionGemma)
    );
}

#[test]
#[serial]
fn qwen35_placeholder_model_requires_expert_offloading() {
    let model = DynamicModel::Qwen3Next(
        Qwen3NextForCausalLM::new_with_routed_expert_mode(
            tiny_qwen35_moe_text_config(),
            Qwen3NextRoutedExpertMode::Placeholder,
        )
        .unwrap(),
    );
    assert!(model.requires_expert_offloading());
}

fn tp_test_gemma4_config(moe: bool) -> Gemma4Config {
    Gemma4Config {
        model_type: "gemma4_text".to_string(),
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 32,
        global_head_dim: Some(32),
        num_global_key_value_heads: Some(2),
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        attention_k_eq_v: true,
        tie_word_embeddings: true,
        sliding_window: 8,
        final_logit_softcapping: Some(30.0),
        layer_types: vec![
            "sliding_attention".to_string(),
            "full_attention".to_string(),
        ],
        rope_parameters: None,
        _raw_rope_parameters: None,
        hidden_size_per_layer_input: None,
        vocab_size_per_layer_input: None,
        hidden_activation: Some("gelu_pytorch_tanh".to_string()),
        num_kv_shared_layers: None,
        use_double_wide_mlp: Some(false),
        enable_moe_block: Some(moe),
        num_experts: moe.then_some(4),
        top_k_experts: moe.then_some(2),
        moe_intermediate_size: moe.then_some(64),
        use_bidirectional_attention: None,
    }
}

fn quantize_linears_4bit(model: &mut DynamicModel) {
    use pmetal_runtime::native_weight::QuantParams;
    let output_path = model.output_projection_path();
    let params = QuantParams {
        group_size: 32,
        bits: 4,
        mode: pmetal_runtime::QuantizedMode::Affine,
    };
    model.visit_linears_mut("", &mut |proj_path, linear| {
        if output_path.as_deref() != Some(proj_path) {
            linear.quantize(params).expect("4-bit quantize");
        }
    });
}

fn assert_tp_single_rank_parity(
    mut model: DynamicModel,
    expected_kv_heads: usize,
    quantized: bool,
) {
    use pmetal_runtime::compat::{ModuleParametersExt, random};

    random::seed(42);
    for (_, p) in model.flatten_params_mut() {
        *p = random::uniform_range(-0.2, 0.2, p.shape(), Dtype::Float32);
    }
    if quantized {
        quantize_linears_4bit(&mut model);
    }

    let input_ids = Array::from_slice(&[1_i32, 5, 9, 13], &[1, 4]);
    let mut logits_before = model.forward(&input_ids, None).unwrap();
    logits_before.eval();
    let len = logits_before.size();
    let before = logits_before.to_f32_vec(len).unwrap();

    let group = Arc::new(Group::init(false).unwrap());
    assert!(model.shard_for_tensor_parallel(group).unwrap());
    assert_eq!(
        model.create_cache(32).config().num_kv_heads,
        expected_kv_heads
    );

    let mut logits_after = model.forward(&input_ids, None).unwrap();
    logits_after.eval();
    let after = logits_after.to_f32_vec(len).unwrap();

    let max_diff = before
        .iter()
        .zip(&after)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "quantized={quantized}: TP single-rank max_diff {max_diff} >= 1e-5"
    );
}

#[test]
#[serial]
fn shard_for_tensor_parallel_preserves_dense_and_quantized_logits_and_cache_heads() {
    for quantized in [false, true] {
        let llama = DynamicModel::Llama(
            LlamaForCausalLM::new(LlamaConfig {
                vocab_size: 128,
                hidden_size: 64,
                intermediate_size: 128,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                head_dim: Some(32),
                max_position_embeddings: 256,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                ..Default::default()
            })
            .unwrap(),
        );
        assert_tp_single_rank_parity(llama, 2, quantized);

        let qwen3 = DynamicModel::Qwen3(
            Qwen3ForCausalLM::new(Qwen3Config {
                vocab_size: 128,
                hidden_size: 64,
                intermediate_size: 128,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                head_dim: 32,
                ..Default::default()
            })
            .unwrap(),
        );
        assert_tp_single_rank_parity(qwen3, 2, quantized);

        let gemma4 =
            DynamicModel::Gemma4(Gemma4ForCausalLM::new(tp_test_gemma4_config(false)).unwrap());
        assert_tp_single_rank_parity(gemma4, 2, quantized);
    }

    let group = Arc::new(Group::init(false).unwrap());
    let mut gemma4_moe =
        DynamicModel::Gemma4(Gemma4ForCausalLM::new(tp_test_gemma4_config(true)).unwrap());
    assert!(gemma4_moe.shard_for_tensor_parallel(group.clone()).is_err());

    let mut unsupported = DynamicModel::Qwen3Next(
        Qwen3NextForCausalLM::new_with_routed_expert_mode(
            tiny_qwen35_moe_text_config(),
            Qwen3NextRoutedExpertMode::Placeholder,
        )
        .unwrap(),
    );
    assert!(!unsupported.shard_for_tensor_parallel(group).unwrap());
}

#[test]
fn qwen4_moe_resolves_to_qwen4_exp_and_keeps_quantized_packed() {
    assert_eq!(
        ModelArchitecture::from_model_type("qwen4_moe"),
        Some(ModelArchitecture::Qwen4Exp)
    );
    assert_eq!(
        ModelArchitecture::from_model_type("qwen4_moe_text"),
        Some(ModelArchitecture::Qwen4Exp)
    );
    assert!(ModelArchitecture::Qwen4Exp.keeps_quantized_packed());

    for class in ["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({"architectures": [class]}).to_string(),
        )
        .unwrap();
        assert_eq!(
            ModelArchitecture::detect(dir.path()).unwrap(),
            ModelArchitecture::Qwen4Exp,
            "class {class} should resolve to Qwen4Exp"
        );
    }
}

#[test]
fn nanbeige_lfm3_and_minicpm5_moe_resolve_and_construct_from_config() {
    let cases = [
        (
            ModelArchitecture::Nanbeige,
            r#"{
                "architectures": ["NanbeigeForCausalLM"],
                "model_type": "nanbeige",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_loops": 2
            }"#,
        ),
        (
            ModelArchitecture::Lfm3,
            r#"{
                "architectures": ["Lfm3ForCausalLM"],
                "model_type": "lfm3",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "layer_types": ["conv", "sliding_attention", "full_attention"]
            }"#,
        ),
        (
            ModelArchitecture::MiniCpm5MoE,
            r#"{
                "architectures": ["MiniCPM5MoEForCausalLM"],
                "model_type": "minicpm5_moe",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "moe_intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "use_gated_attention": true
            }"#,
        ),
        (
            ModelArchitecture::Mixtral,
            r#"{
                "architectures": ["MixtralForCausalLM"],
                "model_type": "mixtral",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_local_experts": 4,
                "num_experts_per_tok": 2
            }"#,
        ),
        (
            ModelArchitecture::Olmoe,
            r#"{
                "architectures": ["OlmoeForCausalLM"],
                "model_type": "olmoe",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 24,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2
            }"#,
        ),
        (
            ModelArchitecture::Glm4Moe,
            r#"{
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "moe_intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "first_k_dense_replace": 1
            }"#,
        ),
    ];

    for (expected_arch, cfg_json) in cases {
        assert!(expected_arch.keeps_quantized_packed());
        let parsed = expected_arch.parse_config_json(cfg_json).unwrap();
        assert!(parsed.is_object());
        let model = DynamicModel::from_config(cfg_json).unwrap();
        assert_eq!(model.architecture(), expected_arch);
        assert_eq!(model.vocab_size(), 32);
        assert_eq!(model.hidden_size(), 16);
    }
}

#[test]
fn dense_lfm2_is_not_a_routed_model_and_normalizes_once() {
    let arch = ModelArchitecture::resolve("lfm2", &[]).unwrap();
    assert_eq!(arch, ModelArchitecture::Lfm2);
    assert!(!arch.supports_moe_offload());
    assert!(!arch.capabilities().moe);
    assert_eq!(
        ModelArchitecture::resolve("", &["Lfm2ForCausalLM".into()]).unwrap(),
        arch
    );
    let raw = r#"{"model_type":"lfm2","intermediate_size":12288,"block_auto_adjust_ff_dim":true}"#;
    let parsed = arch.parse_config_json(raw).unwrap();
    assert_eq!(parsed["intermediate_size"], 8192);
    assert_eq!(arch.parse_config_json(&parsed.to_string()).unwrap(), parsed);
}

#[test]
fn glm5_rotary_parameters_survive_dispatch() {
    let mut cfg = serde_json::to_value(DeepSeekConfig::default()).unwrap();
    cfg["model_type"] = "glm_moe_dsa".into();
    cfg.as_object_mut().unwrap().remove("rope_theta");
    cfg["rope_parameters"] = serde_json::json!({"rope_type":"default","rope_theta":1000000});
    let parsed = DeepSeekConfig::from_config_json(&cfg.to_string()).unwrap();
    assert_eq!(parsed.rope_theta, 1_000_000.0);
    parsed.rotary(true).unwrap();
    cfg["rope_theta"] = 10000.into();
    assert!(DeepSeekConfig::from_config_json(&cfg.to_string()).is_err());
}

#[test]
fn scout_temperature_switch_accepts_bool_and_integer() {
    for (raw, expected) in [("false", false), ("true", true), ("0", false), ("4", true)] {
        let mut cfg = serde_json::to_value(Llama4TextConfig::default()).unwrap();
        cfg["attn_temperature_tuning"] = serde_json::from_str(raw).unwrap();
        let parsed: Llama4TextConfig = serde_json::from_value(cfg).unwrap();
        assert_eq!(parsed.attn_temperature_tuning, expected);
    }
}

#[test]
fn incompatible_extracted_towers_are_identified_before_allocation() {
    for (cfg, family) in [
        (
            serde_json::json!({"model_type":"step5","rope_theta":[10000,1000000]}),
            "Step-5 Preview text",
        ),
        (
            serde_json::json!({"architectures":["MiniMaxM3SparseForCausalLM"]}),
            "MiniMax M3 sparse text",
        ),
    ] {
        assert_eq!(
            ModelArchitecture::resolve_config(&cfg).unwrap_err().family,
            Some(family)
        );
    }
}

#[test]
fn sharded_streaming_isq_matches_post_load_apply_isq() {
    use pmetal_runtime::compat::ModuleParametersExt;
    use tempfile::tempdir;

    let cfg = LlamaConfig {
        model_type: "llama".to_string(),
        vocab_size: 128,
        hidden_size: 128,
        intermediate_size: 256,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(32),
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: None,
        rope_parameters: None,
        hidden_act: "silu".to_string(),
        tie_word_embeddings: false,
    };
    let dir = tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string(&cfg).unwrap(),
    )
    .unwrap();

    // Split model tensors across two safetensors shards.
    let src = DynamicModel::Llama(LlamaForCausalLM::new(cfg).unwrap());
    let flat = src.flatten_params();
    let mut shard1: Vec<(String, Array)> = Vec::new();
    let mut shard2: Vec<(String, Array)> = Vec::new();
    let mut weight_map = serde_json::Map::new();
    let mut total_size = 0usize;
    for (k, v) in flat {
        let name = k.to_string();
        total_size += v.nbytes();
        if name.contains("layers.0.") || name.contains("embed_tokens") {
            weight_map.insert(name.clone(), "model-00001-of-00002.safetensors".into());
            shard1.push((name, v));
        } else {
            weight_map.insert(name.clone(), "model-00002-of-00002.safetensors".into());
            shard2.push((name, v));
        }
    }
    let s1_refs: Vec<(&str, &Array)> = shard1.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let s2_refs: Vec<(&str, &Array)> = shard2.iter().map(|(k, v)| (k.as_str(), v)).collect();
    Array::save_safetensors(
        dir.path()
            .join("model-00001-of-00002.safetensors")
            .to_str()
            .unwrap(),
        &s1_refs,
    )
    .unwrap();
    Array::save_safetensors(
        dir.path()
            .join("model-00002-of-00002.safetensors")
            .to_str()
            .unwrap(),
        &s2_refs,
    )
    .unwrap();
    let index = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map,
    });
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_string(&index).unwrap(),
    )
    .unwrap();

    // Streaming ISQ load across shards.
    let (mut streamed, report) = DynamicModel::load_with_options_and_report(
        dir.path(),
        DynamicModelLoadOptions {
            isq: crate::isq::IsqMode::DynamicQ4,
            ..Default::default()
        },
    )
    .unwrap();
    let streamed_report = report.expect("streaming ISQ should return an IsqReport");
    assert_eq!(streamed_report.resolved_mode, crate::isq::IsqMode::DynamicQ4);
    assert!(streamed_report.quantized_layers > 0);
    assert!(streamed_report.bytes_after < streamed_report.bytes_before);

    // Dense load + post-load apply_isq.
    let mut dense = DynamicModel::load_with_options(
        dir.path(),
        DynamicModelLoadOptions::default(),
    )
    .unwrap();
    let post_report =
        crate::isq::apply_isq(&mut dense, crate::isq::IsqMode::DynamicQ4, None).unwrap();
    assert_eq!(streamed_report.quantized_layers, post_report.quantized_layers);

    let input = Array::from_i32_slice_shaped(&[1, 5, 9, 13], &[1, 4]);
    let y_streamed = streamed.forward(&input, None).unwrap();
    let y_post = dense.forward(&input, None).unwrap();
    y_streamed.eval();
    y_post.eval();
    let max_diff = y_streamed
        .subtract(&y_post)
        .abs()
        .max(None)
        .item_f32();
    assert!(
        max_diff <= 1e-5,
        "streaming ISQ logits diverged from post-load apply_isq: max_diff={max_diff}"
    );
}

#[test]
fn layer_range_pipeline_matches_full_forward_for_tied_and_untied_models() {
    use pmetal_runtime::compat::ModuleParametersExt;
    use tempfile::tempdir;

    for tie_word_embeddings in [false, true] {
        let cfg = LlamaConfig {
            model_type: "llama".to_string(),
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings,
        };
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();
        let mut full = DynamicModel::Llama(LlamaForCausalLM::new(cfg).unwrap());
        let flat = full.flatten_params();
        let entries: Vec<(&str, &Array)> = flat.iter().map(|(k, v)| (k.as_ref(), v)).collect();
        Array::save_safetensors(
            dir.path().join("model.safetensors").to_str().unwrap(),
            &entries,
        )
        .unwrap();

        let mut stage0 = DynamicModel::load_layer_range(
            dir.path(),
            0..1,
            true,
            false,
            DynamicModelLoadOptions::default(),
        )
        .unwrap();
        let mut stage1 = DynamicModel::load_layer_range(
            dir.path(),
            1..3,
            false, // tied models must still load embed_tokens automatically when load_head=true
            true,
            DynamicModelLoadOptions::default(),
        )
        .unwrap();

        let input = Array::from_i32_slice_shaped(&[2, 7, 11], &[1, 3]);
        let want = full.forward(&input, None).unwrap();
        let h0 = stage0.embed_tokens(&input).unwrap();
        let h0 = stage0
            .forward_layer_range(&h0, 0..1, None, None, None)
            .unwrap();
        let h1 = stage1
            .forward_layer_range(&h0, 1..3, None, None, None)
            .unwrap();
        let got = stage1.apply_final_norm_and_head(&h1).unwrap();
        want.eval();
        got.eval();
        let max_diff = want.subtract(&got).abs().max(None).item_f32();
        assert!(
            max_diff <= 1e-5,
            "pipeline stage mismatch (tied={tie_word_embeddings}): max_diff={max_diff}"
        );
    }
}

#[test]
fn apply_sharding_plan_is_transactional_and_gates_varlen_sdpa() {
    use pmetal_core::tensor_parallel::{ShardingDirective, ShardingPlan};

    let cfg = LlamaConfig {
        model_type: "llama".to_string(),
        vocab_size: 64,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(16),
        max_position_embeddings: 32,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: None,
        rope_parameters: None,
        hidden_act: "silu".to_string(),
        tie_word_embeddings: false,
    };
    let mut model = DynamicModel::Llama(LlamaForCausalLM::new(cfg).unwrap());
    assert!(model.supports_varlen_packed_sdpa());

    let gpt_oss = DynamicModel::from_config(
        r#"{
            "model_type": "gpt_oss",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_local_experts": 4,
            "num_experts_per_tok": 2
        }"#,
    )
    .unwrap();
    assert!(!gpt_oss.supports_varlen_packed_sdpa());

    let group = Arc::new(Group::init(false).unwrap_or_else(|_| panic!("Group::init failed")));
    // Invalid axis directive must fail closed without mutating earlier valid projections.
    let mut bad_plan = ShardingPlan::new();
    bad_plan.add(
        "model.layers.0.self_attn.q_proj.weight",
        ShardingDirective::AllToSharded { axis: 0 },
    );
    bad_plan.add(
        "model.layers.0.self_attn.o_proj.weight",
        ShardingDirective::ShardedToAll { axis: 0 }, // invalid: must be axis 1
    );
    assert!(model.apply_sharding_plan(&bad_plan, group.clone()).is_err());

    let mut good_plan = ShardingPlan::new();
    good_plan.add(
        "model.layers.0.self_attn.q_proj.weight",
        ShardingDirective::AllToSharded { axis: 0 },
    );
    good_plan.add(
        "model.layers.0.self_attn.o_proj.weight",
        ShardingDirective::ShardedToAll { axis: 1 },
    );
    let applied = model.apply_sharding_plan(&good_plan, group).unwrap();
    assert_eq!(applied, 2);
}
