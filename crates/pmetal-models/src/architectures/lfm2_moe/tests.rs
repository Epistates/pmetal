use super::*;
use pmetal_runtime::compat::ModuleParametersExt;

fn tiny_lfm2_moe_config() -> Lfm2MoeConfig {
    Lfm2MoeConfig {
        model_type: "lfm2_moe".to_string(),
        vocab_size: 48,
        hidden_size: 16,
        intermediate_size: 32,
        moe_intermediate_size: 16,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        max_position_embeddings: 64,
        norm_eps: 1e-5,
        rope_theta: 1_000_000.0,
        rope_scaling: None,
        rope_parameters: None,
        conv_bias: false,
        conv_l_cache: 3,
        layer_types: Some(vec![
            "conv".to_string(),
            "full_attention".to_string(),
            "conv".to_string(),
        ]),
        full_attn_idxs: None,
        sliding_window: None,
        num_experts: 4,
        num_experts_per_tok: 2,
        num_dense_layers: 1,
        use_expert_bias: true,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        use_qk_norm: true,
        tie_word_embeddings: true,
    }
}

#[test]
fn parses_real_lfm25_24b_a2b_config_and_full_attn_idxs() {
    let json = r#"{
        "architectures": ["Lfm2MoeForCausalLM"],
        "model_type": "lfm2_moe",
        "vocab_size": 65536,
        "hidden_size": 2048,
        "intermediate_size": 7168,
        "moe_intermediate_size": 1792,
        "num_hidden_layers": 6,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "conv_L_cache": 3,
        "full_attn_idxs": [2, 5],
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "num_dense_layers": 2,
        "use_expert_bias": true,
        "norm_topk_prob": true,
        "tie_word_embeddings": true
    }"#;
    let cfg: Lfm2MoeConfig = json5::from_str(json).unwrap();
    cfg.validate().unwrap();
    assert_eq!(
        cfg.effective_layer_types(),
        vec![
            "conv",
            "conv",
            "full_attention",
            "conv",
            "conv",
            "full_attention"
        ]
    );
    assert!(!cfg.is_moe_layer(0));
    assert!(!cfg.is_moe_layer(1));
    assert!(cfg.is_moe_layer(2));
    assert_eq!(cfg.conv_l_cache, 3);
}

#[test]
#[serial_test::serial]
fn lfm2_moe_hybrid_kv_and_conv_cached_decode_matches_uncached() {
    let cfg = tiny_lfm2_moe_config();
    let mut model = Lfm2MoeForCausalLM::new(cfg.clone()).unwrap();
    model.eval().unwrap();

    let ids = Array::from_i32_slice(&[1, 5, 9, 13, 17]).reshape(&[1, 5]);
    let full = model.forward(&ids, None).unwrap();
    full.eval();

    let mut kv = model.create_cache(16);
    let mut mamba = model.create_mamba_cache();
    let prefill = Array::from_i32_slice(&[1, 5, 9]).reshape(&[1, 3]);
    let _ = model
        .forward_with_cache(&prefill, None, Some(&mut kv), Some(&mut mamba))
        .unwrap();
    let step4 = model
        .forward_with_cache_last(
            &Array::from_i32_slice(&[13]).reshape(&[1, 1]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    let step5 = model
        .forward_with_cache_last(
            &Array::from_i32_slice(&[17]).reshape(&[1, 1]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    step4.eval();
    step5.eval();

    assert_eq!(kv.seq_len(), 5);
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
        "LFM2-MoE cached vs uncached diff {max_diff}"
    );
}

#[test]
#[serial_test::serial]
fn sanitize_lfm2_moe_weights_stacks_hf_w123_and_transposes_conv() {
    let mut raw = HashMap::new();
    raw.insert(
        "model.layers.0.conv.conv.weight".to_string(),
        Array::ones_f32(&[16, 1, 3]),
    );
    raw.insert(
        "model.layers.0.feed_forward.w1.weight".to_string(),
        Array::ones_f32(&[32, 16]),
    );
    raw.insert(
        "model.layers.1.feed_forward.expert_bias".to_string(),
        Array::zeros_f32(&[2]),
    );
    for e in 0..2 {
        raw.insert(
            format!("model.layers.1.feed_forward.experts.{e}.w1.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.feed_forward.experts.{e}.w3.weight"),
            Array::ones_f32(&[16, 16]),
        );
        raw.insert(
            format!("model.layers.1.feed_forward.experts.{e}.w2.weight"),
            Array::ones_f32(&[16, 16]),
        );
    }
    let clean = sanitize_lfm2_moe_weights(raw, 3).unwrap();
    assert_eq!(
        clean["model.layers.0.conv.conv.weight"].shape(),
        &[16, 3, 1]
    );
    assert!(clean.contains_key("model.layers.0.feed_forward.gate_proj.weight"));
    assert!(clean.contains_key("model.layers.1.feed_forward.gate.e_score_correction_bias"));
    assert_eq!(
        clean["model.layers.1.feed_forward.switch_mlp.gate_proj.weight"].shape(),
        &[2, 16, 16]
    );
}

#[test]
#[serial_test::serial]
fn lfm2_moe_placeholder_offload_contract() {
    let mut model = Lfm2MoeForCausalLM::new(tiny_lfm2_moe_config()).unwrap();
    assert!(!model.requires_expert_offloading());
    model.use_placeholder_experts();
    assert!(model.requires_expert_offloading());
    assert!(model.offloaded_experts().is_none());
}

#[test]
fn dense_lfm25_normalizes_aliases_and_never_allocates_routers() {
    let raw = r#"{"model_type":"lfm2","hidden_size":2048,"block_dim":2048,
        "intermediate_size":12288,"block_ff_dim":12288,"num_attention_heads":32,
        "num_key_value_heads":8,"num_hidden_layers":3,"full_attn_idxs":[2],
        "tie_embedding":true,"block_auto_adjust_ff_dim":true,"block_multiple_of":256}"#;
    let cfg = Lfm2MoeConfig::from_dense_json(raw).unwrap();
    assert_eq!(cfg.intermediate_size, 8192);
    assert_eq!(
        cfg.effective_layer_types(),
        ["conv", "conv", "full_attention"]
    );
    assert!((0..3).all(|layer| !cfg.is_moe_layer(layer)));
    for invalid in [
        raw.replacen("12288,", "8192,", 1),
        raw.replace("[2]", "[3]"),
        raw.replace(":256", ":0"),
        raw.replace(":8,", ":3,"),
        raw.replace("\"lfm2\"", "\"lfm2\",\"num_experts\":8"),
    ] {
        assert!(
            Lfm2MoeConfig::from_dense_json(&invalid).is_err(),
            "{invalid}"
        );
    }
}

#[test]
#[serial_test::serial]
fn dense_lfm2_cached_decode_matches_full_sequence() {
    let cfg = Lfm2MoeConfig::from_dense_json(
        r#"{
        "vocab_size":32,"hidden_size":16,"intermediate_size":32,
        "block_auto_adjust_ff_dim":false,"num_hidden_layers":3,
        "num_attention_heads":2,"num_key_value_heads":1,
        "layer_types":["conv","full_attention","conv"]}"#,
    )
    .unwrap();
    assert_eq!(cfg.intermediate_size, 32);
    let mut model = Lfm2MoeForCausalLM::new(cfg).unwrap();
    model.eval().unwrap();
    let ids = Array::from_i32_slice(&[3, 8, 2, 9, 4]).reshape(&[1, 5]);
    let logits = model.forward(&ids, None).unwrap();
    let mut expected = logits.slice(&[0, 4, 0], &[1, 5, 32]);
    let mut kv = model.create_cache(16);
    let mut conv = model.create_mamba_cache();
    for (start, end) in [(0, 1), (1, 4), (4, 5)] {
        let part = ids.slice(&[0, start], &[1, end]);
        let mut result = model
            .forward_with_cache_last(&part, None, Some(&mut kv), Some(&mut conv))
            .unwrap();
        result.eval();
        if end == 5 {
            let a = expected.to_f32_vec(32).unwrap();
            let b = result.to_f32_vec(32).unwrap();
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4));
        }
    }
}

#[test]
fn dense_implicit_schedule_is_lazy_and_all_attention() {
    let mut cfg = Lfm2MoeConfig::from_dense_json(
        r#"{"intermediate_size":1024,"num_hidden_layers":2147483647}"#,
    )
    .unwrap();
    assert!(cfg.layer_types.is_none());
    cfg.num_hidden_layers = 3;
    assert_eq!(cfg.effective_layer_types(), ["full_attention"; 3]);
}
