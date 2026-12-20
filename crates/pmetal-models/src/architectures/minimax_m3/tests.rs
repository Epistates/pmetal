use super::*;
use pmetal_runtime::compat::ModuleParametersExt;

fn tiny_minimax_m3_config() -> MiniMaxM3Config {
    MiniMaxM3Config {
        model_type: "minimax_m3".to_string(),
        vocab_size: 48,
        hidden_size: 16,
        intermediate_size: 32,
        moe_intermediate_size: Some(16),
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        max_position_embeddings: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.5,
        attention_bias: false,
        use_qk_norm: true,
        layer_types: Some(vec![
            "lightning_attention".to_string(),
            "full_attention".to_string(),
            "lightning_attention".to_string(),
        ]),
        attn_type_list: None,
        lightning_interval: 8,
        num_local_experts: 4,
        num_experts_per_tok: 2,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        mlp_only_layers: Vec::new(),
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        router_activation: "sigmoid".to_string(),
        use_expert_bias: true,
        tie_word_embeddings: true,
        rope_scaling: None,
        rope_parameters: None,
    }
}

#[test]
fn parses_minimax_m3_flash_config_with_attn_type_list() {
    let json = r#"{
        "architectures": ["MiniMaxM3ForCausalLM"],
        "model_type": "minimax_m3",
        "vocab_size": 200064,
        "hidden_size": 4096,
        "intermediate_size": 9216,
        "moe_intermediate_size": 1536,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "attn_type_list": [0, 0, 0, 1],
        "num_local_experts": 64,
        "num_experts_per_tok": 4,
        "use_qk_norm": true,
        "rotary_pct": 0.5
    }"#;
    let cfg: MiniMaxM3Config = json5::from_str(json).unwrap();
    cfg.validate().unwrap();
    assert!(cfg.has_lightning_layers());
    assert_eq!(
        cfg.effective_layer_types(),
        vec![
            "lightning_attention",
            "lightning_attention",
            "lightning_attention",
            "full_attention"
        ]
    );
    assert_eq!(cfg.rotary_dim(), 64);
}

#[test]
#[serial_test::serial]
fn minimax_m3_hybrid_lightning_and_full_cached_decode_matches_uncached() {
    let cfg = tiny_minimax_m3_config();
    let mut model = MiniMaxM3ForCausalLM::new(cfg.clone()).unwrap();
    model.eval().unwrap();

    let ids = Array::from_i32_slice(&[1, 4, 8, 12, 16]).reshape(&[1, 5]);
    let full = model.forward(&ids, None).unwrap();
    full.eval();

    let mut kv = model.create_cache(16);
    let mut mamba = model
        .create_mamba_cache()
        .expect("hybrid needs mamba cache");
    let prefill = Array::from_i32_slice(&[1, 4, 8]).reshape(&[1, 3]);
    let _ = model
        .forward_with_hybrid_cache(&prefill, None, Some(&mut kv), Some(&mut mamba))
        .unwrap();
    let step4 = model
        .forward_with_hybrid_cache_last(
            &Array::from_i32_slice(&[12]).reshape(&[1, 1]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    let step5 = model
        .forward_with_hybrid_cache_last(
            &Array::from_i32_slice(&[16]).reshape(&[1, 1]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    step4.eval();
    step5.eval();

    let vocab = cfg.vocab_size as usize;
    let want = &full.as_slice::<f32>()[4 * vocab..5 * vocab];
    let got = step5.as_slice::<f32>();
    let max_diff = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "MiniMax-M3 cached vs uncached diff {max_diff}"
    );
}

#[test]
#[serial_test::serial]
fn minimax_m3_sanitize_and_placeholder_offload() {
    let mut raw = HashMap::new();
    raw.insert(
        "model.layers.1.self_attn.out_proj.weight".to_string(),
        Array::ones_f32(&[16, 32]),
    );
    for e in 0..2 {
        raw.insert(
            format!("model.layers.1.block_sparse_moe.experts.{e}.w1.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.block_sparse_moe.experts.{e}.w3.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.block_sparse_moe.experts.{e}.w2.weight"),
            Array::ones_f32(&[16, 16]),
        );
    }
    let clean = sanitize_minimax_m3_weights(raw).unwrap();
    assert!(clean.contains_key("model.layers.1.self_attn.o_proj.weight"));
    assert_eq!(
        clean["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape(),
        &[2, 16, 16]
    );

    let mut model = MiniMaxM3ForCausalLM::new(tiny_minimax_m3_config()).unwrap();
    assert!(!model.requires_expert_offloading());
    model.use_placeholder_experts();
    assert!(model.requires_expert_offloading());
}
