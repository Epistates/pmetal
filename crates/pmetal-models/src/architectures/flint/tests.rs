use super::*;
use pmetal_runtime::compat::ModuleParametersExt;

fn tiny_flint_config() -> FlintConfig {
    FlintConfig {
        model_type: "flint".to_string(),
        vocab_size: 48,
        hidden_size: 16,
        intermediate_size: 32,
        moe_intermediate_size: Some(16),
        shared_expert_intermediate_size: Some(16),
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        max_position_embeddings: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 1.0,
        attention_bias: false,
        qk_norm: true,
        num_experts: 4,
        num_experts_per_tok: 2,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        decoder_sparse_step: 1,
        mlp_only_layers: Vec::new(),
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        router_activation: "softmax".to_string(),
        use_expert_bias: false,
        tie_word_embeddings: true,
        rope_scaling: None,
        rope_parameters: None,
    }
}

#[test]
fn parses_flint_40b_a2_5b_config() {
    let json = r#"{
        "architectures": ["FlintForCausalLM"],
        "model_type": "flint",
        "vocab_size": 131072,
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "moe_intermediate_size": 1024,
        "num_hidden_layers": 40,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 64,
        "num_experts_per_tok": 4,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "qk_norm": true
    }"#;
    let cfg: FlintConfig = json5::from_str(json).unwrap();
    cfg.validate().unwrap();
    assert!(!cfg.use_moe_at(0));
    assert!(cfg.use_moe_at(1));
    assert_eq!(cfg.num_experts, 64);
    assert_eq!(cfg.num_experts_per_tok, 4);
    assert_eq!(cfg.get_shared_expert_intermediate_size(), Some(1024));
}

#[test]
#[serial_test::serial]
fn flint_kv_cached_decode_matches_uncached_and_supports_routing_override() {
    let cfg = tiny_flint_config();
    let mut model = FlintForCausalLM::new(cfg.clone()).unwrap();
    model.eval().unwrap();

    let ids = Array::from_i32_slice(&[2, 6, 10, 14, 18]).reshape(&[1, 5]);
    let full = model.forward(&ids, None).unwrap();
    full.eval();

    let mut cache = model.create_cache(16);
    let prefill = Array::from_i32_slice(&[2, 6, 10]).reshape(&[1, 3]);
    let _ = model
        .forward_with_cache(&prefill, None, Some(&mut cache))
        .unwrap();
    let step4 = model
        .forward_with_cache_last(
            &Array::from_i32_slice(&[14]).reshape(&[1, 1]),
            None,
            Some(&mut cache),
        )
        .unwrap();
    let step5 = model
        .forward_with_cache_last(
            &Array::from_i32_slice(&[18]).reshape(&[1, 1]),
            None,
            Some(&mut cache),
        )
        .unwrap();
    step4.eval();
    step5.eval();

    assert_eq!(cache.seq_len(), 5);
    let vocab = cfg.vocab_size as usize;
    let want = &full.as_slice::<f32>()[4 * vocab..5 * vocab];
    let got = step5.as_slice::<f32>();
    let max_diff = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "Flint cached vs uncached diff {max_diff}");

    model
        .set_moe_routing_override(MoeRoutingOverride {
            top_k: Some(1),
            norm_rescale: true,
            residency_bias: 0.25,
        })
        .unwrap();
    let out_override = model.forward(&ids, None).unwrap();
    out_override.eval();
    assert_eq!(out_override.shape(), &[1, 5, cfg.vocab_size]);
}

#[test]
#[serial_test::serial]
fn flint_sanitize_and_placeholder_offload() {
    let mut raw = HashMap::new();
    raw.insert(
        "model.layers.1.mlp.router.weight".to_string(),
        Array::ones_f32(&[2, 16]),
    );
    for e in 0..2 {
        raw.insert(
            format!("model.layers.1.mlp.experts.{e}.gate_proj.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.mlp.experts.{e}.up_proj.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.mlp.experts.{e}.down_proj.weight"),
            Array::ones_f32(&[16, 16]),
        );
    }
    let clean = sanitize_flint_weights(raw).unwrap();
    assert!(clean.contains_key("model.layers.1.mlp.gate.weight"));
    assert_eq!(
        clean["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape(),
        &[2, 16, 16]
    );

    let mut model = FlintForCausalLM::new(tiny_flint_config()).unwrap();
    assert!(!model.requires_expert_offloading());
    model.use_placeholder_experts();
    assert!(model.requires_expert_offloading());
}
