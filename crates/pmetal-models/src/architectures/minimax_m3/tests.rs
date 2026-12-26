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
        ..Default::default()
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

#[test]
#[ignore = "Generate the reference checkpoint with scripts/minimax_sparse_reference.py"]
fn sparse_minimax_mlx_reference() {
    let path = std::path::PathBuf::from(std::env::var_os("PMETAL_MINIMAX_REFERENCE").unwrap());
    let data: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("reference.json")).unwrap()).unwrap();
    let ids: Vec<Vec<i32>> = serde_json::from_value(data["ids"].clone()).unwrap();
    let expected: Vec<f32> = serde_json::from_value(data["logits"].clone()).unwrap();
    let b = ids.len() as i32;
    let l = ids[0].len() as i32;
    let mut model = crate::DynamicModel::load_with_options(
        &path,
        crate::dispatcher::DynamicModelLoadOptions {
            keep_quantized: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mixed = mixed::is_release(&path).unwrap();
    if mixed || crate::loader::is_mlx_quantized(&path) {
        let crate::DynamicModel::MiniMaxM3(m) = &model else {
            panic!("wrong model")
        };
        let layer = &m.model.layers[1];
        assert!(layer.indexer.as_ref().unwrap().index_q_proj.quant.is_some());
        let MiniMaxM3FeedForward::MoE(block) = &layer.mlp else {
            panic!("expected routed experts")
        };
        assert!(block.switch_mlp.gate_proj.quant.is_some());
        if mixed {
            let q = block.switch_mlp.gate_proj.quant.as_ref().unwrap();
            assert_eq!(q.params.mode, pmetal_runtime::QuantizedMode::Nvfp4);
            assert_eq!(
                q.tensor_scale.as_ref().unwrap().shape(),
                &[m.model.config.num_local_experts]
            );
            assert_eq!(
                layer
                    .indexer
                    .as_ref()
                    .unwrap()
                    .index_q_proj
                    .quant
                    .as_ref()
                    .unwrap()
                    .params
                    .mode,
                pmetal_runtime::QuantizedMode::Mxfp8
            );
        }
    }
    let input =
        Array::from_i32_slice(&ids.into_iter().flatten().collect::<Vec<_>>()).reshape(&[b, l]);
    let vocab = expected.len() as i32 / (b * l);
    let want = Array::from_f32_slice(&expected, &[b, l, vocab]);
    let check = |actual: Array, start: i32, end: i32| {
        let slice = want.slice(&[0, start, 0], &[b, end, vocab]);
        let err = actual.subtract(&slice).abs().max(None).item_f32();
        eprintln!("MiniMax {start}..{end} max absolute error {err}");
        assert!(err < 2e-4);
    };
    let exercise = |model: &mut crate::DynamicModel| {
        check(model.forward(&input, None).unwrap(), 0, l);
        let mut cache = model.create_cache(64);
        for (start, end, reject) in [
            (0, 4, 0),
            (4, 6, 0),
            (6, 7, 0),
            (7, 12, 3),
            (9, 10, 0),
            (10, 13, 0),
        ] {
            let chunk = input.slice(&[0, start], &[b, end]);
            check(
                model
                    .forward_with_cache(&chunk, None, Some(&mut cache))
                    .unwrap(),
                start,
                end,
            );
            assert_eq!(cache.rollback(reject), reject);
            for layer in 0..4 {
                assert_eq!(cache.rope_offset_for(layer), end - reject as i32);
            }
        }
    };
    exercise(&mut model);
    if mixed {
        let mut streamed = crate::DynamicModel::load_with_options(
            &path,
            crate::dispatcher::DynamicModelLoadOptions {
                prefer_expert_offload: true,
                keep_quantized: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(streamed.requires_expert_offloading());
        let crate::DynamicModel::MiniMaxM3(m) = &streamed else {
            unreachable!()
        };
        let cfg = &m.model.config;
        let expert_count = cfg.num_local_experts as usize;
        let record_bytes =
            3 * (cfg.hidden_size as usize * cfg.get_moe_intermediate_size() as usize / 16 * 9 + 4);
        for cache_bytes in [0, record_bytes * expert_count] {
            streamed
                .enable_expert_offloading_with_options(
                    &path,
                    crate::expert_offload::ExpertOffloadOptions {
                        slab_bytes: if l <= 13 { 1 } else { 65536 },
                        cache_bytes,
                        pin_memory: false,
                        adaptive_cache: false,
                        prefetch: crate::expert_prefetch::ExpertPrefetchMode::Off,
                        ..Default::default()
                    },
                )
                .unwrap();
            exercise(&mut streamed);
            let stats = streamed.expert_read_stats().unwrap();
            eprintln!(
                "streamed {} expert reads, {} hits",
                stats.experts, stats.cache_hits
            );
            assert!(stats.experts > 0);
            assert_eq!(stats.bytes, stats.experts * (record_bytes - 12) as u64);
            if cache_bytes > 0 {
                assert!(stats.cache_hits > 0);
                assert!(stats.experts <= expert_count as u64);
            }
        }
    }
}

#[test]
#[serial_test::serial]
fn sparse_minimax_crosses_budget_and_replaces_rejected_tokens() {
    let raw: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/minimax_sparse.json")).unwrap();
    let config = serde_json::from_value(raw["text_config"].clone()).unwrap();
    let mut model = MiniMaxM3ForCausalLM::new(config).unwrap();
    let mut cache = model.create_cache(32);
    let input = Array::from_i32_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]).reshape(&[1, 11]);
    let want = model.forward(&input, None).unwrap();
    let mut wrong_layout = KVCache::new(KVCacheConfig::new(4, 32, 2, 16));
    assert!(
        model
            .forward_with_cache(&input, None, Some(&mut wrong_layout))
            .is_err()
    );
    assert_eq!(wrong_layout.seq_len(), 0);
    assert!(
        model
            .forward_with_cache(&input, Some(&input), Some(&mut cache))
            .is_err()
    );
    let mut run = |ids: &Array, cache: &mut KVCache| {
        model.forward_with_cache(ids, None, Some(cache)).unwrap()
    };
    let _ = run(&input.slice(&[0, 0], &[1, 6]), &mut cache);
    let wrong = Array::from_i32_slice(&[32, 33, 34]).reshape(&[1, 3]);
    run(&wrong, &mut cache).eval();
    assert_eq!(cache.rollback(3), 3);
    for (start, end) in [(6, 7), (7, 10), (10, 11)] {
        let actual = run(&input.slice(&[0, start], &[1, end]), &mut cache);
        let err = actual
            .subtract(&want.slice(&[0, start, 0], &[1, end, 48]))
            .abs()
            .max(None)
            .item_f32();
        assert!(err < 2e-4, "maximum absolute error {err}");
        for slot in 0..4 {
            assert_eq!(cache.rope_offset_for(slot), end);
        }
    }
}

#[test]
fn sparse_minimax_rejects_incomplete_quantization_before_loading_shards() {
    let mut raw: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/minimax_sparse.json")).unwrap();
    raw["quantization_config"] =
        serde_json::json!({"quant_method":"mxfp8", "moe_quant_format":"nvfp4-pack-quantized"});
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), raw.to_string()).unwrap();
    let err = crate::DynamicModel::load(dir.path()).err().unwrap();
    assert!(err.to_string().contains("MXFP8/NVFP4"), "{err}");
}
