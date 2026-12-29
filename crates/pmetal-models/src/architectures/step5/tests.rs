use super::*;
use pmetal_runtime::compat::ModuleParametersExt;

fn tiny_step5_config() -> Step5Config {
    Step5Config {
        model_type: "step5".to_string(),
        vocab_size: 48,
        hidden_size: 16,
        intermediate_size: 32,
        moe_intermediate_size: Some(16),
        shared_expert_intermediate_size: Some(16),
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 1_000_000.0,
        rope_thetas: None,
        partial_rotary_factor: 1.0,
        partial_rotary_factors: None,
        attention_bias: false,
        use_qk_norm: true,
        use_head_wise_attn_gate: false,
        swiglu_limit: None,
        swiglu_alpha: None,
        use_expert_bias: false,
        router_activation: "softmax".to_string(),
        sliding_window: Some(3),
        sliding_window_pattern: Some(2),
        layer_types: None,
        num_experts: 4,
        num_experts_per_tok: 2,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        moe_layers_enum: None,
        mlp_only_layers: Vec::new(),
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        tie_word_embeddings: true,
        rope_scaling: None,
        rope_parameters: None,
    }
}

#[test]
fn parses_step5_preview_config_with_sliding_window_and_moe_layers_enum() {
    let json = r#"{
        "architectures": ["Step5ForCausalLM"],
        "model_type": "step5",
        "vocab_size": 128896,
        "hidden_size": 4096,
        "intermediate_size": 11264,
        "moe_intermediate_size": 1408,
        "num_hidden_layers": 6,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window": 4096,
        "sliding_window_pattern": 3,
        "moe_num_experts": 64,
        "moe_top_k": 6,
        "moe_layers_enum": "2,3,4,5"
    }"#;
    let cfg: Step5Config = json5::from_str(json).unwrap();
    cfg.validate().unwrap();
    assert_eq!(cfg.num_experts, 64);
    assert_eq!(cfg.num_experts_per_tok, 6);
    assert!(!cfg.try_use_moe_at(0).unwrap());
    assert!(!cfg.try_use_moe_at(1).unwrap());
    assert!(cfg.try_use_moe_at(2).unwrap());
    assert_eq!(cfg.sliding_window_for(0), Some(4096));
    assert_eq!(cfg.sliding_window_for(1), Some(4096));
    assert_eq!(cfg.sliding_window_for(2), None); // (2 + 1) % 3 == 0 -> full attention
}

#[test]
fn invalid_moe_layers_enum_surfaces_error() {
    let mut cfg = tiny_step5_config();
    cfg.moe_layers_enum = Some("0,bad".to_string());
    assert!(cfg.try_use_moe_at(0).is_err());
    assert!(cfg.validate().is_err());
}

#[test]
#[serial_test::serial]
fn step5_sliding_window_cached_decode_matches_uncached() {
    let cfg = tiny_step5_config();
    let mut model = Step5ForCausalLM::new(cfg.clone()).unwrap();
    model.eval().unwrap();

    // Sequence length 6 > sliding_window (3) exercises sliding + full attention + MoE.
    let ids = Array::from_i32_slice(&[1, 3, 5, 7, 9, 11]).reshape(&[1, 6]);
    let full = model.forward(&ids, None).unwrap();
    full.eval();

    let mut cache = model.create_cache(16);
    let prefill = Array::from_i32_slice(&[1, 3, 5, 7]).reshape(&[1, 4]);
    let _ = model
        .forward_with_cache(&prefill, None, Some(&mut cache))
        .unwrap();
    let step5 = model
        .forward_with_cache_last(
            &Array::from_i32_slice(&[9]).reshape(&[1, 1]),
            None,
            Some(&mut cache),
        )
        .unwrap();
    let step6 = model
        .forward_with_cache_last(
            &Array::from_i32_slice(&[11]).reshape(&[1, 1]),
            None,
            Some(&mut cache),
        )
        .unwrap();
    step5.eval();
    step6.eval();

    assert_eq!(cache.seq_len(), 6);
    let vocab = cfg.vocab_size as usize;
    let want = &full.as_slice::<f32>()[5 * vocab..6 * vocab];
    let got = step6.as_slice::<f32>();
    let max_diff = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "Step-5 cached vs uncached diff {max_diff}");
}

#[test]
#[serial_test::serial]
fn step5_sanitize_and_placeholder_offload() {
    let mut raw = HashMap::new();
    raw.insert(
        "model.layers.1.moe.share_expert.gate_proj.weight".to_string(),
        Array::ones_f32(&[16, 16]),
    );
    for e in 0..2 {
        raw.insert(
            format!("model.layers.1.moe.experts.{e}.gate_proj.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.moe.experts.{e}.up_proj.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.moe.experts.{e}.down_proj.weight"),
            Array::ones_f32(&[16, 16]),
        );
    }
    let clean = sanitize_step5_weights(raw).unwrap();
    assert!(clean.contains_key("model.layers.1.mlp.shared_experts.gate_proj.weight"));
    assert_eq!(
        clean["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape(),
        &[2, 16, 16]
    );

    let mut model = Step5ForCausalLM::new(tiny_step5_config()).unwrap();
    assert!(!model.requires_expert_offloading());
    model.use_placeholder_experts();
    assert!(model.requires_expert_offloading());
}

#[test]
#[serial_test::serial]
fn step5_preview_invariants_per_layer_rope_gate_bias_and_clipped_swiglu() {
    let mut cfg = tiny_step5_config();
    cfg.rope_thetas = Some(vec![10_000.0, 500_000.0, 1_000_000.0]);
    cfg.partial_rotary_factors = Some(vec![0.5, 1.0, 0.5]);
    cfg.use_head_wise_attn_gate = true;
    cfg.use_expert_bias = true;
    cfg.router_activation = "sigmoid".to_string();
    cfg.swiglu_limit = Some(7.0);
    cfg.swiglu_alpha = Some(1.702);

    assert_eq!(cfg.rope_theta_for(0), 10_000.0);
    assert_eq!(cfg.rope_theta_for(1), 500_000.0);
    assert_eq!(cfg.rotary_dim_for(0), 4);
    assert_eq!(cfg.rotary_dim_for(1), 8);

    let mut model = Step5ForCausalLM::new(cfg.clone()).unwrap();
    assert!(model.model.layers[0].self_attn.gate_proj.is_some());
    if let Step5FeedForward::MoE(ref mut moe) = model.model.layers[1].mlp {
        assert!(moe.gate.use_sigmoid);
        assert!(moe.gate.e_score_correction_bias.value.is_some());
        moe.gate.e_score_correction_bias.value =
            Some(Array::from_f32_slice(&[0.0, 0.0, 10.0, 10.0], &[4]));
    }
    let ids = Array::from_i32_slice(&[1, 2, 3, 4]).reshape(&[1, 4]);
    let out = model.forward(&ids, None).unwrap();
    out.eval();
    assert_eq!(out.shape(), &[1, 4, cfg.vocab_size]);
    assert!(out.as_slice::<f32>().iter().all(|v| v.is_finite()));
}
