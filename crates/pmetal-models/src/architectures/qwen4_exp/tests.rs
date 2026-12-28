use super::*;

/// The released text tower's geometry. Written out here rather than
/// committed as the released `config.json`, which carries the model's own
/// (non-permissive) license.
fn released_text_config() -> String {
    serde_json::json!({
        "model_type": "qwen4_exp_text",
        "vocab_size": 248_320,
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262_144,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10]
        },
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20_000_000,
        "make_ngram_vocab_size_divisible_by": 128,
        "split_ngram_parts": 128,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "eos_token_id": 248_044,
        "tie_word_embeddings": false
    })
    .to_string()
}

fn released_config() -> Qwen4ExpConfig {
    Qwen4ExpConfig::from_json(&released_text_config()).expect("released config parses")
}

#[test]
fn released_config_resolves_like_the_reference() {
    let config = released_config();
    let types = config.layer_types();
    assert_eq!(types.len(), 48);
    assert_eq!(
        types.iter().filter(|t| *t == "indexed_attention").count(),
        12
    );
    assert!(config.is_linear_layer(0) && !config.is_linear_layer(3));
    let rope = config.rope().unwrap();
    assert_eq!(rope.theta, 1e7);
    assert_eq!(rope.partial_rotary_factor, 0.25);
    assert_eq!(config.gate_activation().unwrap(), GateActivation::Sigmoid);
    assert_eq!(config.indexer().unwrap().block_topk(), 512);
    assert_eq!(config.ple_index(1), Some(0));
    assert_eq!(config.ple_index(2), None);
    assert_eq!(config.ngram_heads(), 16);
    assert_eq!(config.eos_id(), Some(248_044));
    assert_eq!(
        config.cache_layout(),
        Qwen4ExpCacheLayout {
            num_layers: 48,
            ple_layers: 1
        }
    );
    let view = config.qwen3_next_view();
    assert_eq!(view.rope_dims(), 64);
    assert_eq!(view.get_num_kv_heads(), 2);
    assert!(view.norm_topk_prob);
}

/// The hash buffers shipped in `Qwen/Qwen3.8-Flash-Next` (read from the
/// checkpoint with HTTP range requests), reproduced from the config alone.
#[test]
fn ngram_hash_reproduces_the_released_buffers() {
    let hash = NgramHash::new(&released_config(), 0);
    assert_eq!(
        hash.multipliers,
        vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    );
    assert_eq!(
        hash.head_vocab_sizes,
        vec![
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ]
    );
    assert_eq!(
        hash.head_offsets,
        vec![
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        ]
    );
    // 128 shards of 2,500,012 rows each in the checkpoint.
    assert_eq!(hash.rows, 128 * 2_500_012);
}

#[test]
fn ngram_rows_reset_at_eos_and_pad_with_it() {
    let mut config = released_config();
    config.vocab_size = 64;
    config.ngram_vocab_size_base = 37;
    config.heads_per_ngram = 1;
    config.make_ngram_vocab_size_divisible_by = 8;
    config.eos_token_id = Some(TokenIds::One(1));
    let hash = NgramHash::new(&config, 0);
    let row = |a: i64, b: i64, c: i64| -> Vec<i32> {
        let m = &hash.multipliers;
        let bigram = (a * m[0]) ^ (b * m[1]);
        let trigram = bigram ^ (c * m[2]);
        vec![
            (bigram.rem_euclid(hash.head_vocab_sizes[0]) + hash.head_offsets[0]) as i32,
            (trigram.rem_euclid(hash.head_vocab_sizes[1]) + hash.head_offsets[1]) as i32,
        ]
    };
    // Tokens 5 6 1(EOS) 7 8 from an empty context: an n-gram reaching back
    // past the start or across the EOS reads EOS instead.
    let rows = hash.rows_for(&[1, 1], &[5, 6, 1, 7, 8]);
    let expected: Vec<i32> = [
        row(5, 1, 1),
        row(6, 5, 1),
        row(1, 6, 5),
        row(7, 1, 1),
        row(8, 7, 1),
    ]
    .concat();
    assert_eq!(rows, expected);
    // A chunk continuing from cached context hashes as the whole would.
    assert_eq!(hash.rows_for(&[1, 7], &[8]), row(8, 7, 1));
}

/// `"swish"` is SiLU, as Qwen3.6 and 3.8 spell it, for the gate and for
/// `hidden_act` alike.
#[test]
fn gate_accepts_the_family_spellings() {
    let base: serde_json::Value = serde_json::from_str(&released_text_config()).unwrap();
    let gate = |patch: serde_json::Value| {
        let mut config = base.clone();
        for (k, v) in patch.as_object().unwrap() {
            config[k] = v.clone();
        }
        Qwen4ExpConfig::from_json(&config.to_string())
            .expect("config parses")
            .gate_activation()
            .unwrap()
    };
    assert_eq!(
        gate(serde_json::json!({"output_gate_type": "swish"})),
        GateActivation::Silu
    );
    assert_eq!(
        gate(serde_json::json!({"output_gate_type": null, "hidden_act": "swish"})),
        GateActivation::Silu
    );
    assert_eq!(
        gate(serde_json::json!({"output_gate_type": null, "hidden_act": "silu"})),
        GateActivation::Silu
    );
}

#[test]
fn config_refuses_math_it_does_not_implement() {
    let base: serde_json::Value = serde_json::from_str(&released_text_config()).unwrap();
    let refuses = |patch: serde_json::Value, needle: &str| {
        let mut config = base.clone();
        for (k, v) in patch.as_object().unwrap() {
            config[k] = v.clone();
        }
        let err = Qwen4ExpConfig::from_json(&config.to_string())
            .expect_err("config should be refused")
            .to_string();
        assert!(err.contains(needle), "{needle:?} not in {err:?}");
    };
    refuses(serde_json::json!({"hidden_act": "gelu"}), "hidden_act");
    refuses(
        serde_json::json!({"output_gate_type": "tanh"}),
        "gate activation",
    );
    // YaRN scaling is now supported; unknown rope_type values remain refused.
    let mut yarn_json = base.clone();
    yarn_json["rope_parameters"] =
        serde_json::json!({"rope_type": "yarn", "rope_theta": 1e7, "factor": 4.0});
    let yarn_cfg = Qwen4ExpConfig::from_json(&yarn_json.to_string()).expect("yarn should load");
    assert!(yarn_cfg.rope().unwrap().theta > 1e7);
    refuses(
        serde_json::json!({"rope_parameters": {"rope_type": "bogus_rope", "rope_theta": 1e7}}),
        "rope_type",
    );
    refuses(
        serde_json::json!({"indexer_budget": null}),
        "indexer_budget",
    );
    refuses(serde_json::json!({"indexer_kv_heads": 2}), "one key head");
    refuses(serde_json::json!({"indexer_budget": 2047}), "multiple");
    refuses(
        serde_json::json!({"ple_layer_ids": [4]}),
        "not a linear-attention",
    );
    refuses(serde_json::json!({"hc_count": 1}), "hc_count");
    refuses(serde_json::json!({"eos_token_id": null}), "eos_token_id");
}

/// E4M3 (bias 7, no infinities) to f32, written out independently of MLX.
fn e4m3(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((byte >> 3) & 0xf);
    let mantissa = f32::from(byte & 0x7);
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    sign * magnitude
}

/// The FP8 release stores the n-gram table as E4M3 shards plus one
/// per-tensor `weight_scale`; served rows must be the bytes times it, in
/// table order across the shards.
#[test]
fn fp8_ngram_rows_decode_with_their_scale() {
    let mut config = released_config();
    config.ple_embed_dim = Some(16);
    config.heads_per_ngram = 2;
    config.split_ngram_parts = 2;
    let (rows_per_shard, dim) = (6usize, 4usize);
    let bytes: Vec<u8> = (0..2 * rows_per_shard * dim)
        .map(|i| ((i * 5) % 0x70) as u8 | if i % 3 == 0 { 0x80 } else { 0 })
        .collect();
    let scale_bits = 0x3e80u16.to_le_bytes(); // bf16 0.25
    let base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    let half = rows_per_shard * dim;
    let views = vec![
        (
            format!("{base}.shard_0.weight"),
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F8_E4M3,
                vec![rows_per_shard, dim],
                &bytes[..half],
            )
            .unwrap(),
        ),
        (
            format!("{base}.shard_1.weight"),
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F8_E4M3,
                vec![rows_per_shard, dim],
                &bytes[half..],
            )
            .unwrap(),
        ),
        (
            format!("{base}.weight_scale"),
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &scale_bits)
                .unwrap(),
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors")).unwrap();

    let mut files = CheckpointFiles::open(dir.path()).unwrap();
    let rows = ngram_row_source(&mut files, &config, 1, Dtype::Float32).unwrap();
    assert_eq!(rows.encoding, NgramRowEncoding::Fp8E4m3 { scale: 0.25 });
    let ids: Vec<i32> = vec![11, 0, 6, 5, 7];
    let got = rows.gather(&ids).unwrap();
    got.eval();
    let got: Vec<f32> = got.as_slice::<f32>().to_vec();
    let expected: Vec<f32> = ids
        .iter()
        .flat_map(|&r| {
            let r = r as usize;
            bytes[r * dim..(r + 1) * dim]
                .iter()
                .map(|&b| e4m3(b) * 0.25)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn checkpoint_keys_classify_by_role() {
    use CheckpointKeyRole::*;
    let p = "model.language_model.layers.1.ple.ple_embedding.";
    assert_eq!(
        checkpoint_key_role(&format!("{p}ngram_embedding.shard_7.weight")),
        NgramTable { layer: 1 }
    );
    assert_eq!(
        checkpoint_key_role(&format!("{p}ngram_embedding.weight_scale")),
        NgramScale { layer: 1 }
    );
    assert_eq!(
        checkpoint_key_role(&format!("{p}layer_multipliers")),
        HashBuffer { layer: 1 }
    );
    assert_eq!(
        checkpoint_key_role("model.language_model.layers.1.ple.key_proj.weight"),
        Weight
    );
    assert_eq!(
        checkpoint_key_role("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"),
        Weight
    );
    assert!(matches!(
        checkpoint_key_role("mtp.layers.0.mlp.gate.weight"),
        Skipped(_)
    ));
    assert!(matches!(
        checkpoint_key_role("model.visual.blocks.0.attn.qkv.weight"),
        Skipped(_)
    ));
    assert!(matches!(
        checkpoint_key_role("vision_tower.blocks.0.attn.qkv.weight"),
        Skipped(_)
    ));
    assert!(matches!(
        checkpoint_key_role("model.vision_tower.blocks.0.attn.qkv.weight"),
        Skipped(_)
    ));
}

#[test]
fn qsa_sparse_dispatch_matches_dense_when_visible_lt_keep_blocks() {
    use pmetal_runtime::compat::{Array, Dtype, fast};

    // Exercises early queries where `visible < keep_blocks` alongside later
    // queries where `visible >= keep_blocks` (`nb = 8 > keep_blocks = 3`).
    let mut config = released_config();
    config.hidden_size = 64;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = 64;
    config.indexer_n_heads = Some(2);
    config.indexer_kv_heads = Some(1);
    config.indexer_head_dim = Some(32);
    config.indexer_compress_ratio = Some(8);
    config.indexer_budget = Some(24); // keep_blocks = 24 / 8 = 3

    let indexer = Qwen4ExpIndexer::new(&config).unwrap();
    let (b, l, d, hq, hkv) = (1i32, 64i32, 64i32, 2i32, 1i32);
    let x_data: Vec<f32> = (0..(b * l * 64) as usize)
        .map(|i| ((i as f32 * 0.17).sin()) * 0.4)
        .collect();
    let x = Array::from_slice(&x_data, &[b, l, 64]);

    let q_data: Vec<f32> = (0..(b * hq * l * d) as usize)
        .map(|i| ((i as f32 * 0.13).cos()) * 0.35)
        .collect();
    let k_data: Vec<f32> = (0..(b * hkv * l * d) as usize)
        .map(|i| ((i as f32 * 0.11).sin()) * 0.35)
        .collect();
    let v_data: Vec<f32> = (0..(b * hkv * l * d) as usize)
        .map(|i| ((i as f32 * 0.19).cos()) * 0.35)
        .collect();
    let q = Array::from_slice(&q_data, &[b, hq, l, d]);
    let k = Array::from_slice(&k_data, &[b, hkv, l, d]);
    let v = Array::from_slice(&v_data, &[b, hkv, l, d]);
    let scale = (d as f32).powf(-0.5);

    let dense_mask = indexer
        .select(&x, 0, None)
        .unwrap()
        .expect("nb = 8 > keep_blocks = 3 must emit dense mask");
    let dense_out = fast::scaled_dot_product_attention_masked(&q, &k, &v, scale, Some(&dense_mask));

    let selection = indexer.select_dispatch(&x, 0, None, None, true).unwrap();
    let IndexerSelection::SparseBlocks {
        block_indices,
        block_size,
    } = selection
    else {
        panic!("expected SparseBlocks selection");
    };
    let sparse_out = pmetal_runtime::qsa_kernel::qsa_sparse_sdpa(
        &q,
        &k,
        &v,
        &block_indices,
        scale,
        block_size,
        0,
        true,
    )
    .unwrap();

    let max_err = sparse_out
        .subtract(&dense_out)
        .abs()
        .max_axis(0, false)
        .max_axis(0, false)
        .max_axis(0, false)
        .max_axis(0, false);
    max_err.eval();
    assert!(
        max_err.item::<f32>() < 1e-4,
        "QSA sparse vs dense parity failed (visible < keep_blocks tail double-counting check): max_err={} (dtype {:?})",
        max_err.item::<f32>(),
        Dtype::Float32
    );

    // Explicitly check early query (position 0, visible = 0): tail block = 0 and all
    // selected slots in `top` must be -1 (never 0 twice!).
    let row0 = block_indices
        .slice(&[0, 0, 0, 0], &[1, 1, 1, 4])
        .reshape(&[4]);
    row0.eval();
    assert_eq!(row0.as_slice::<i32>(), &[-1, -1, -1, 0]);
}

#[test]
fn qwen4_exp_sparse_ssd_offload_matches_full_ram_kv_cache() {
    let mut config = released_config();
    config.vocab_size = 128;
    config.hidden_size = 64;
    config.num_hidden_layers = 4;
    config.full_attention_interval = 2; // layers 1 and 3 are indexed attention
    config.layer_types = Some(vec![
        "linear_attention".to_string(),
        "indexed_attention".to_string(),
        "linear_attention".to_string(),
        "indexed_attention".to_string(),
    ]);
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = 64;
    config.linear_conv_kernel_dim = 2;
    config.linear_key_head_dim = 16;
    config.linear_value_head_dim = 16;
    config.linear_num_key_heads = 2;
    config.linear_num_value_heads = 2;
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    config.moe_intermediate_size = 32;
    config.shared_expert_intermediate_size = 32;
    config.hc_count = 2;
    config.hc_lowrank = 16;
    config.ple_layer_ids = Vec::new();
    config.ple_embed_dim = None;
    config.indexer_n_heads = Some(2);
    config.indexer_kv_heads = Some(1);
    config.indexer_head_dim = Some(32);
    config.indexer_compress_ratio = Some(8);
    config.indexer_budget = Some(24); // keep_blocks = 3
    config.tie_word_embeddings = true;

    let mut model = Qwen4ExpForCausalLM::new(config).unwrap();

    // Baseline: full-RAM standard KVCache.
    let mut ram_kv = model.create_cache(128);
    let mut ram_mamba = model.create_mamba_cache();

    // Offloaded: 16 KiB paged SSD store with tiny 4-slot global pool across both attention layers.
    let dir = tempfile::tempdir().unwrap();
    let mut ssd_store = model
        .create_sparse_kv_store(dir.path().to_path_buf(), 4, Dtype::Float32)
        .unwrap();
    let mut ssd_mamba = model.create_mamba_cache();
    let history_id = 42u64;

    // Prefill 40 tokens in two chunks (24 + 16), crossing the sparse QSA threshold (nb=5 > 3),
    // then run 4 autoregressive decode steps.
    let chunks: &[&[i32]] = &[
        &(1..=24).collect::<Vec<_>>(),
        &(25..=40).collect::<Vec<_>>(),
        &[41],
        &[42],
        &[43],
        &[44],
    ];

    for (step, &chunk) in chunks.iter().enumerate() {
        let ids = Array::from_slice(chunk, &[1, chunk.len() as i32]);
        let ram_logits = model
            .forward_with_cache(&ids, None, Some(&mut ram_kv), Some(&mut ram_mamba))
            .unwrap();
        let ssd_logits = model
            .forward_with_sparse_offload(&ids, &mut ssd_mamba, &mut ssd_store, history_id)
            .unwrap();

        let max_err = ssd_logits
            .subtract(&ram_logits)
            .abs()
            .max_axis(0, false)
            .max_axis(0, false)
            .max_axis(0, false);
        max_err.eval();
        let err = max_err.item::<f32>();
        assert!(
            err < 1e-4,
            "step {step} SSD offload logits diverged from full RAM KVCache: max_err={err}"
        );
    }

    let stats = ssd_store.stats();
    assert!(stats.ssd_writes > 0, "expected blocks spilled to SSD");
    assert!(stats.pool.evictions > 0, "expected global LRU evictions");
    assert!(
        stats.ssd_reads > 0,
        "expected cold blocks reloaded from SSD"
    );
}

#[test]
fn qwen4_moe_text_config_parses_real_schema() {
    let layer_types: Vec<&str> = (0..40)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let json = serde_json::json!({
        "model_type": "qwen4_moe_text",
        "vocab_size": 248_320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1_048_576,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default"
        },
        "layer_types": layer_types,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "hc_count": 4,
        "hc_lowrank": 256,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 10_000_000,
        "make_ngram_vocab_size_divisible_by": 512,
        "split_ngram_parts": 128,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "eos_token_id": 248_044,
        "tie_word_embeddings": false
    });
    let cfg = Qwen4ExpConfig::from_json(&json.to_string()).expect("qwen4_moe_text parses");
    assert_eq!(cfg.hc_lowrank, 256);
    assert_eq!(cfg.split_ngram_parts, 128);
    assert_eq!(cfg.qwen3_next_view().mrope_section(), [11, 11, 10]);
    let resolved_types = cfg.layer_types();
    assert_eq!(resolved_types.len(), 40);
    assert_eq!(
        &resolved_types[..4],
        &[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ]
    );
}

#[test]
fn mlx_quantized_ngram_shards_decode_and_ignore_extraneous_weight_scale() {
    use pmetal_runtime::QuantizedMode;

    let mut config = released_config();
    let dim = 32i32;
    config.ple_embed_dim = Some(dim * 2); // 2 heads (bigram+trigram, heads_per_ngram=1) => row width 32
    config.ngram_size = 3;
    config.heads_per_ngram = 1;
    config.split_ngram_parts = 2;

    let rows_per_shard = 6i32;
    let total_rows = rows_per_shard * 2;
    let vals: Vec<f32> = (0..(total_rows * dim) as usize)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let dense = Array::from_slice(&vals, &[total_rows, dim]);
    let shard0_ref = pmetal_runtime::compat::ops::slice_axis(&dense, 0, 0, rows_per_shard);
    let shard1_ref = pmetal_runtime::compat::ops::slice_axis(&dense, 0, rows_per_shard, total_rows);

    let (w0, s0, b0) = shard0_ref.quantize_weights(32, 4);
    let (w1, s1, b1) = shard1_ref.quantize_weights(32, 4);
    let deq0 = w0
        .dequantize_mode(&s0, Some(&b0), 32, 4, QuantizedMode::Affine)
        .as_dtype(Dtype::Float32.as_i32());
    let deq1 = w1
        .dequantize_mode(&s1, Some(&b1), 32, 4, QuantizedMode::Affine)
        .as_dtype(Dtype::Float32.as_i32());
    let full_deq = pmetal_runtime::compat::ops::concatenate_axis(&[&deq0, &deq1], 0);
    full_deq.eval();
    let expected_all: Vec<f32> = full_deq.as_slice::<f32>().to_vec();

    let dir = tempfile::tempdir().unwrap();
    let base = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding";
    let scalar_scale = Array::from_slice(&[1.0f32], &[1]);
    let entries = [
        (format!("{base}.shards.0.weight"), &w0),
        (format!("{base}.shards.0.scales"), &s0),
        (format!("{base}.shards.0.biases"), &b0),
        (format!("{base}.shards.1.weight"), &w1),
        (format!("{base}.shards.1.scales"), &s1),
        (format!("{base}.shards.1.biases"), &b1),
        (format!("{base}.weight_scale"), &scalar_scale),
    ];
    let refs: Vec<(&str, &Array)> = entries.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    Array::save_safetensors(
        dir.path()
            .join("model.safetensors")
            .to_string_lossy()
            .as_ref(),
        &refs,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "qwen4_moe",
            "quantization": { "bits": 4, "group_size": 32, "mode": "affine" }
        })
        .to_string(),
    )
    .unwrap();

    let mut files = CheckpointFiles::open(dir.path()).unwrap();
    let rows = ngram_row_source(&mut files, &config, 1, Dtype::Float32).unwrap();
    assert_eq!(
        rows.encoding,
        NgramRowEncoding::MlxQuantized {
            bits: 4,
            group_size: 32,
            mode: QuantizedMode::Affine
        }
    );

    let ids = [11i32, 0, 6, 5, 7];
    let got = rows.gather(&ids).unwrap();
    got.eval();
    let got_vals: Vec<f32> = got.as_slice::<f32>().to_vec();
    let expected: Vec<f32> = ids
        .iter()
        .flat_map(|&r| {
            let r = r as usize;
            expected_all[r * dim as usize..(r + 1) * dim as usize].to_vec()
        })
        .collect();
    assert_eq!(got_vals.len(), expected.len());
    for (i, (a, b)) in got_vals.iter().zip(&expected).enumerate() {
        assert!((a - b).abs() < 1e-5, "idx {i}: got {a} vs want {b}");
    }
}

#[test]
fn forward_embeddings_and_cache_at_last_run_multimodal_prefill_and_decode() {
    pmetal_runtime::compat::random::seed(7);
    let mut config = released_config();
    config.vocab_size = 64;
    config.hidden_size = 32;
    config.num_hidden_layers = 2;
    config.full_attention_interval = 2;
    config.layer_types = Some(vec![
        "linear_attention".to_string(),
        "indexed_attention".to_string(),
    ]);
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = 64;
    config.linear_conv_kernel_dim = 2;
    config.linear_key_head_dim = 16;
    config.linear_value_head_dim = 16;
    config.linear_num_key_heads = 2;
    config.linear_num_value_heads = 2;
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    config.moe_intermediate_size = 32;
    config.shared_expert_intermediate_size = 32;
    config.hc_count = 2;
    config.hc_lowrank = 16;
    config.ple_layer_ids = vec![1];
    config.ple_embed_dim = Some(16);
    config.ple_conv_kernel_size = 2;
    config.ngram_size = 3;
    config.heads_per_ngram = 1;
    config.ngram_vocab_size_base = 17;
    config.make_ngram_vocab_size_divisible_by = 8;
    config.indexer_n_heads = Some(2);
    config.indexer_kv_heads = Some(1);
    config.indexer_head_dim = Some(32);
    config.indexer_compress_ratio = Some(4);
    config.indexer_budget = Some(8);
    config.tie_word_embeddings = true;

    let mut model = Qwen4ExpForCausalLM::new(config.clone()).unwrap();
    let prompt = [3i32, 10, 10, 10, 10, 7];
    let seq = prompt.len() as i32;
    let ids = Array::from_slice(&prompt, &[1, seq]);
    let embeds =
        pmetal_runtime::compat::Module::forward(&mut model.model.embed_tokens, &ids).unwrap();
    // 3-D mRoPE positions `[3, seq]`: text at 0, 2x2 image at (0, {1..2}, {1..2}), text at 3
    let pos_vals = [
        0i32, 1, 1, 1, 1, 3, // T
        0i32, 1, 1, 2, 2, 3, // H
        0i32, 1, 2, 1, 2, 3, // W
    ];
    let positions = Array::from_slice(&pos_vals, &[3, seq]);

    let mut kv = model.create_cache(32);
    let mut mamba = model.create_mamba_cache();
    let (_hidden, prefill_logits) = model
        .forward_embeddings(&ids, &embeds, &positions, Some(&mut kv), Some(&mut mamba))
        .unwrap();
    assert_eq!(prefill_logits.shape(), &[1, seq, config.vocab_size]);

    let next_id = Array::from_slice(&[9i32], &[1, 1]);
    let next_pos = Array::from_slice(&[4i32], &[1]);
    let mut decode_logits = model
        .forward_with_cache_at_last(&next_id, &next_pos, Some(&mut kv), Some(&mut mamba))
        .unwrap();
    assert_eq!(decode_logits.shape(), &[1, 1, config.vocab_size]);
    decode_logits.eval();
    let vals = decode_logits
        .to_f32_vec(config.vocab_size as usize)
        .unwrap();
    assert!(vals.iter().all(|x| x.is_finite()));
}

#[test]
fn mlx_shards_bf16_and_single_quantized_ngram_sources_load() {
    let mut config = released_config();
    let dim = 32i32;
    config.ple_embed_dim = Some(dim * 2);
    config.ngram_size = 3;
    config.heads_per_ngram = 1;
    config.split_ngram_parts = 2;

    let rows_per_shard = 6i32;
    let total_rows = rows_per_shard * 2;
    let vals: Vec<f32> = (0..(total_rows * dim) as usize)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let dense = Array::from_slice(&vals, &[total_rows, dim]).as_dtype(Dtype::Bfloat16.as_i32());
    let s0 = pmetal_runtime::compat::ops::slice_axis(&dense, 0, 0, rows_per_shard);
    let s1 = pmetal_runtime::compat::ops::slice_axis(&dense, 0, rows_per_shard, total_rows);

    // 1. `.shards.k.weight` stored in BF16 (no `.scales`) inside an MLX quantized checkpoint.
    let dir_bf16 = tempfile::tempdir().unwrap();
    let base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    let entries = [
        (format!("{base}.shards.0.weight"), &s0),
        (format!("{base}.shards.1.weight"), &s1),
    ];
    let refs: Vec<(&str, &Array)> = entries.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    Array::save_safetensors(
        dir_bf16
            .path()
            .join("model.safetensors")
            .to_string_lossy()
            .as_ref(),
        &refs,
    )
    .unwrap();
    std::fs::write(
        dir_bf16.path().join("config.json"),
        serde_json::json!({
            "model_type": "qwen4_exp",
            "quantization": { "bits": 4, "group_size": 32, "mode": "affine" }
        })
        .to_string(),
    )
    .unwrap();

    let mut files = CheckpointFiles::open(dir_bf16.path()).unwrap();
    let rows = ngram_row_source(&mut files, &config, 1, Dtype::Bfloat16).unwrap();
    assert_eq!(rows.encoding, NgramRowEncoding::Bf16);
    let got = rows.gather(&[0, 7, 11]).unwrap();
    let want = dense.take_axis(&Array::from_slice(&[0i32, 7, 11], &[3]), 0);
    let diff = got
        .subtract(&want)
        .abs()
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[-1])
        .max_axis(0, false);
    diff.eval();
    assert!(diff.item::<f32>() < 1e-4);

    // 2. Single unsharded `.weight` + `.scales` + `.biases` in 8-bit MLX format.
    let dir_single_q8 = tempfile::tempdir().unwrap();
    let (wq, sq, bq) = dense.quantize_weights(32, 8);
    let q_entries = [
        (format!("{base}.weight"), &wq),
        (format!("{base}.scales"), &sq),
        (format!("{base}.biases"), &bq),
    ];
    let q_refs: Vec<(&str, &Array)> = q_entries.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    Array::save_safetensors(
        dir_single_q8
            .path()
            .join("model.safetensors")
            .to_string_lossy()
            .as_ref(),
        &q_refs,
    )
    .unwrap();
    std::fs::write(
        dir_single_q8.path().join("config.json"),
        serde_json::json!({
            "model_type": "qwen4_exp",
            "quantization": { "bits": 8, "group_size": 32, "mode": "affine" }
        })
        .to_string(),
    )
    .unwrap();

    let mut q_files = CheckpointFiles::open(dir_single_q8.path()).unwrap();
    let q_rows = ngram_row_source(&mut q_files, &config, 1, Dtype::Bfloat16).unwrap();
    assert_eq!(
        q_rows.encoding,
        NgramRowEncoding::MlxQuantized {
            bits: 8,
            group_size: 32,
            mode: pmetal_runtime::QuantizedMode::Affine,
        }
    );
    let got_q = q_rows.gather(&[1, 8]).unwrap();
    let want_q = wq
        .dequantize_mode(&sq, Some(&bq), 32, 8, pmetal_runtime::QuantizedMode::Affine)
        .take_axis(&Array::from_slice(&[1i32, 8], &[2]), 0);
    let diff_q = got_q
        .subtract(&want_q)
        .abs()
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[-1])
        .max_axis(0, false);
    diff_q.eval();
    assert!(diff_q.item::<f32>() < 1e-4);
}

#[test]
fn ple_dir_donor_overrides_ngram_and_ple_projections() {
    use pmetal_runtime::compat::ModuleParametersExt;

    pmetal_runtime::compat::random::seed(11);
    let mut config = released_config();
    config.vocab_size = 64;
    config.hidden_size = 32;
    config.num_hidden_layers = 2;
    config.full_attention_interval = 2;
    config.layer_types = Some(vec![
        "linear_attention".to_string(),
        "indexed_attention".to_string(),
    ]);
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = 64;
    config.linear_conv_kernel_dim = 2;
    config.linear_key_head_dim = 16;
    config.linear_value_head_dim = 16;
    config.linear_num_key_heads = 2;
    config.linear_num_value_heads = 2;
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    config.moe_intermediate_size = 32;
    config.shared_expert_intermediate_size = 32;
    config.hc_count = 2;
    config.hc_lowrank = 16;
    config.ple_layer_ids = vec![1];
    config.ple_embed_dim = Some(32);
    config.ple_conv_kernel_size = 2;
    config.ngram_size = 3;
    config.heads_per_ngram = 1;
    config.ngram_vocab_size_base = 17;
    config.make_ngram_vocab_size_divisible_by = 8;
    config.split_ngram_parts = 1;
    config.indexer_n_heads = Some(2);
    config.indexer_kv_heads = Some(1);
    config.indexer_head_dim = Some(32);
    config.indexer_compress_ratio = Some(4);
    config.indexer_budget = Some(8);
    config.tie_word_embeddings = true;

    let src_model = Qwen4ExpForCausalLM::new(config.clone()).unwrap();
    let params = src_model.flatten_params();
    let mut base_entries: Vec<(String, Array)> = Vec::new();
    let mut donor_entries: Vec<(String, Array)> = Vec::new();
    for (k, v) in &params {
        let arr = v.as_dtype(Dtype::Bfloat16.as_i32());
        arr.eval();
        if k.ends_with(".ngram_embedding.weight") {
            let donor_k = k
                .replace("model.layers.", "model.language_model.layers.")
                .replace(
                    ".ngram_embedding.weight",
                    ".ngram_embedding.shards.0.weight",
                );
            donor_entries.push((donor_k.clone(), arr.clone()));
            let z = pmetal_runtime::compat::ops::zeros_dtype(arr.shape(), Dtype::Bfloat16);
            base_entries.push((donor_k, z));
        } else if k.contains(".ple.") {
            let donor_k = k.replace("model.layers.", "model.language_model.layers.");
            donor_entries.push((donor_k.clone(), arr.clone()));
            let z = pmetal_runtime::compat::ops::zeros_dtype(arr.shape(), Dtype::Bfloat16);
            base_entries.push((donor_k, z));
        } else {
            let saved_k = k.replace("model.layers.", "model.language_model.layers.");
            base_entries.push((saved_k.clone(), arr.clone()));
            donor_entries.push((saved_k, arr));
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let base_dir = dir.path().join("base");
    let donor_dir = dir.path().join("donor");
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::create_dir_all(&donor_dir).unwrap();
    std::fs::write(
        base_dir.join("config.json"),
        serde_json::to_string(&config).unwrap(),
    )
    .unwrap();
    std::fs::write(
        donor_dir.join("config.json"),
        serde_json::to_string(&config).unwrap(),
    )
    .unwrap();

    let save = |p: &Path, items: &[(String, Array)]| {
        let refs: Vec<(&str, &Array)> = items.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(p.join("model.safetensors").to_str().unwrap(), &refs).unwrap();
    };
    save(&base_dir, &base_entries);
    save(&donor_dir, &donor_entries);

    let mut ref_model = Qwen4ExpForCausalLM::new(config.clone()).unwrap();
    load_qwen4_exp_weights(&mut ref_model, &donor_dir, Qwen4ExpLoadOptions::default()).unwrap();

    let mut swapped_model = Qwen4ExpForCausalLM::new(config).unwrap();
    load_qwen4_exp_weights(
        &mut swapped_model,
        &base_dir,
        Qwen4ExpLoadOptions {
            ngram_rows_on_disk: true,
            ple_dir: Some(donor_dir),
            ple_offload: Some(pmetal_runtime::disk_embedding::PleOffloadMode::On),
            ..Default::default()
        },
    )
    .unwrap();

    let ids = Array::from_slice(&[3i32, 10, 7, 15], &[1, 4]);
    let ref_logits = ref_model.forward(&ids, None).unwrap();
    let got_logits = swapped_model.forward(&ids, None).unwrap();
    let diff = ref_logits
        .subtract(&got_logits)
        .abs()
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[-1])
        .max_axis(0, false);
    diff.eval();
    assert!(
        diff.item::<f32>() < 1e-4,
        "donor PLE logits diff: {}",
        diff.item::<f32>()
    );
}

fn tiny_loop_test_config() -> Qwen4ExpConfig {
    Qwen4ExpConfig {
        vocab_size: 64,
        hidden_size: 32,
        num_hidden_layers: 4,
        full_attention_interval: 2,
        layer_types: Some(vec![
            "linear_attention".to_string(),
            "indexed_attention".to_string(),
            "linear_attention".to_string(),
            "indexed_attention".to_string(),
        ]),
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        linear_conv_kernel_dim: 2,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        linear_num_key_heads: 2,
        linear_num_value_heads: 2,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 32,
        shared_expert_intermediate_size: 32,
        hc_count: 4,
        hc_lowrank: 16,
        ple_layer_ids: vec![1],
        ple_embed_dim: Some(32),
        ple_conv_kernel_size: 2,
        ngram_size: 3,
        heads_per_ngram: 1,
        ngram_vocab_size_base: 17,
        make_ngram_vocab_size_divisible_by: 8,
        split_ngram_parts: 1,
        indexer_n_heads: Some(2),
        indexer_kv_heads: Some(1),
        indexer_head_dim: Some(32),
        indexer_compress_ratio: Some(2),
        indexer_budget: Some(4),
        partial_rotary_factor: Some(0.25),
        eos_token_id: Some(TokenIds::One(1)),
        tie_word_embeddings: true,
        ..Default::default()
    }
}

#[test]
fn looped_depth_single_pass_matches_unlooped_and_two_pass_cached_matches_uncached() {
    let config = tiny_loop_test_config();
    let mut model = Qwen4ExpForCausalLM::new(config).unwrap();
    let ids = Array::from_slice(&[2i32, 7, 11, 19, 5, 13], &[1, 6]);

    // 1. max_passes = 1 must be identical to looped_depth = None.
    let base_logits = model.forward(&ids, None).unwrap();
    model
        .set_looped_depth(crate::looped_depth::LoopedDepthConfig {
            start_layer: 1,
            end_layer: 2,
            max_passes: 1,
            ..Default::default()
        })
        .unwrap();
    let one_pass_logits = model.forward(&ids, None).unwrap();
    let diff1 = base_logits
        .subtract(&one_pass_logits)
        .abs()
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[-1])
        .max_axis(0, false);
    diff1.eval();
    assert!(
        diff1.item::<f32>() < 1e-6,
        "1-pass diff={}",
        diff1.item::<f32>()
    );

    // 2. max_passes = 2: uncached vs prefill + 1-token decode must match within fp32 tol.
    model
        .set_looped_depth(crate::looped_depth::LoopedDepthConfig {
            start_layer: 1,
            end_layer: 2,
            max_passes: 2,
            residual_blend: 0.75,
            ..Default::default()
        })
        .unwrap();
    let uncached = model.forward(&ids, None).unwrap();
    let mut kv = model.create_cache(16);
    let mut mamba = model.create_mamba_cache();
    let prefill = model
        .forward_with_cache(
            &ids.slice(&[0, 0], &[1, 4]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    let step1 = model
        .forward_with_cache(
            &ids.slice(&[0, 4], &[1, 5]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    let step2 = model
        .forward_with_cache(
            &ids.slice(&[0, 5], &[1, 6]),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .unwrap();
    let cached = ops::concatenate_axis(&[&prefill, &step1, &step2], 1);
    let diff2 = uncached
        .subtract(&cached)
        .abs()
        .as_dtype(Dtype::Float32.as_i32())
        .reshape(&[-1])
        .max_axis(0, false);
    diff2.eval();
    assert!(
        diff2.item::<f32>() < 1e-4,
        "2-pass cached vs uncached diff={}",
        diff2.item::<f32>()
    );

    // 3. Adaptive fast gear early exit preserves indexer/KV offsets across decode steps.
    model
        .set_looped_depth(crate::looped_depth::LoopedDepthConfig {
            start_layer: 1,
            end_layer: 2,
            max_passes: 3,
            adaptive_threshold: Some(100.0), // forces early exit on L==1 decode
            ..Default::default()
        })
        .unwrap();
    let mut kv_ad = model.create_cache(16);
    let mut mamba_ad = model.create_mamba_cache();
    model
        .forward_with_cache(
            &ids.slice(&[0, 0], &[1, 4]),
            None,
            Some(&mut kv_ad),
            Some(&mut mamba_ad),
        )
        .unwrap();
    for pos in 4..6 {
        model
            .forward_with_cache(
                &ids.slice(&[0, pos], &[1, pos + 1]),
                None,
                Some(&mut kv_ad),
                Some(&mut mamba_ad),
            )
            .unwrap();
    }
}

#[test]
fn ple_offload_disable_loads_without_ple_layers_and_forwards() {
    let config = tiny_loop_test_config();
    let src_model = Qwen4ExpForCausalLM::new(config.clone()).unwrap();
    let params = src_model.flatten_params();
    let mut entries: Vec<(String, Array)> = Vec::new();
    for (k, v) in &params {
        let arr = v.as_dtype(Dtype::Bfloat16.as_i32());
        arr.eval();
        let saved_k = if k.ends_with(".ngram_embedding.weight") {
            k.replace("model.layers.", "model.language_model.layers.")
                .replace(
                    ".ngram_embedding.weight",
                    ".ngram_embedding.shards.0.weight",
                )
        } else {
            k.replace("model.layers.", "model.language_model.layers.")
        };
        entries.push((saved_k, arr));
    }

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string(&config).unwrap(),
    )
    .unwrap();
    let refs: Vec<(&str, &Array)> = entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
    Array::save_safetensors(
        dir.path().join("model.safetensors").to_str().unwrap(),
        &refs,
    )
    .unwrap();

    let model = crate::dispatcher::DynamicModel::load_with_options(
        dir.path(),
        crate::dispatcher::DynamicModelLoadOptions {
            ple_offload: pmetal_runtime::disk_embedding::PleOffloadMode::Disable,
            ..Default::default()
        },
    )
    .unwrap();
    let crate::dispatcher::DynamicModel::Qwen4Exp(mut q4) = model else {
        panic!("expected Qwen4Exp");
    };
    assert!(q4.model.layers.iter().all(|l| l.ple.is_none()));
    assert_eq!(q4.model.layout.ple_layers, 0);
    let ids = Array::from_slice(&[2i32, 7, 11, 19], &[1, 4]);
    let logits = q4.forward(&ids, None).unwrap();
    assert_eq!(logits.shape(), &[1, 4, config.vocab_size]);
}

#[test]
fn qwen4_exp_mtp_and_dflash_match_plain_greedy_output() {
    let mut config = tiny_loop_test_config();
    config.mtp_num_hidden_layers = Some(1);
    let target_model = Qwen4ExpForCausalLM::new(config.clone()).unwrap();
    let mut target_dyn = crate::dispatcher::DynamicModel::Qwen4Exp(target_model);

    let prompt = [2u32, 7, 11, 19];
    let gen_cfg = crate::generation::GenerationConfig::greedy(8);

    let mut plain_kv = target_dyn.create_cache(32);
    let mut plain_mamba = target_dyn.create_mamba_cache();
    let mut plain_tokens = Vec::new();
    let plain_out = crate::generation::generate_cached_async_streaming(
        |input, kv| {
            target_dyn.forward_with_hybrid_cache_last(input, None, Some(kv), plain_mamba.as_mut())
        },
        &prompt,
        gen_cfg.clone(),
        &mut plain_kv,
        |tok| {
            plain_tokens.push(tok);
            true
        },
    )
    .unwrap();

    // Split the speculative prefill across a token boundary and compare
    // against the unchunked greedy target above.
    let gen_cfg = gen_cfg.with_prefill_step_size(2);
    // 1. Qwen4Exp MTP parity (with random MTP head -> frequent rejections, testing rollback).
    let mtp_head =
        crate::architectures::Qwen3NextMtpForCausalLM::new(config.qwen3_next_view()).unwrap();
    let mut mtp_spec =
        crate::speculator::Speculator::from_qwen_mtp(&target_dyn, mtp_head, 3, 32).unwrap();
    let mut mtp_tokens = Vec::new();
    mtp_spec
        .generate(
            &mut target_dyn,
            &prompt,
            &gen_cfg,
            gen_cfg.sampler(&prompt),
            |tok| {
                mtp_tokens.push(tok);
                true
            },
        )
        .unwrap();
    assert_eq!(mtp_tokens, plain_tokens, "Qwen4Exp MTP greedy mismatch");
    assert_eq!(mtp_tokens.len(), plain_out.num_generated);

    // 2. Qwen4Exp DFlash parity + adaptive draft width.
    let draft_cfg = crate::architectures::dflash_draft::DFlashDraftConfig {
        architectures: vec!["DFlashDraftModel".to_string()],
        model_type: "dflash".to_string(),
        hidden_size: config.hidden_size,
        num_hidden_layers: 1,
        intermediate_size: 64,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        rms_norm_eps: 1e-6,
        vocab_size: config.vocab_size,
        max_position_embeddings: 64,
        rope_theta: Some(10_000.0),
        head_dim: 16,
        tie_word_embeddings: true,
        attention_bias: false,
        rope_scaling: None,
        rope_parameters: None,
        block_size: 4,
        layer_types: None,
        sliding_window: None,
        is_causal: None,
        dflash_config: crate::architectures::dflash_draft::DFlashExtras {
            target_layer_ids: vec![0, 2],
            mask_token_id: 1,
            block_size: Some(4),
            ..Default::default()
        },
    };
    use crate::architectures::{dflash_draft::DFlashDraftModel, dflash2_draft::DFlash2DraftModel};
    use crate::dflash_drafts::DFlashDraft;
    let v1 = DFlashDraftModel::new(draft_cfg.clone()).unwrap();
    let mut v2_cfg = draft_cfg;
    v2_cfg.architectures = vec!["DFlash2DraftModel".into()];
    v2_cfg.layer_types = Some(vec!["sliding_attention".into()]);
    v2_cfg.sliding_window = Some(6);
    v2_cfg.is_causal = Some(true);
    v2_cfg.dflash_config.conv_kernel_size = Some(2);
    v2_cfg.dflash_config.conv_group_size = Some(16);
    v2_cfg.dflash_config.selector_rank = Some(8);
    v2_cfg.dflash_config.selector_top_k = Some(4);
    let v2 = DFlash2DraftModel::new(v2_cfg).unwrap();
    for draft in [DFlashDraft::from(v1), DFlashDraft::from(v2)] {
        let is_v2 = draft.is_dflash2();
        let mut decoder = crate::dflash_decoder::DFlashDecoder::new(&mut target_dyn, draft);
        assert!(decoder.verifies_tokenwise());
        let dflash_cfg = crate::dflash_decoder::DFlashConfig::new(gen_cfg.clone())
            .with_adaptive_draft_width(true);
        let mut dflash_tokens = Vec::new();
        decoder
            .generate_with(&prompt, &dflash_cfg, gen_cfg.sampler(&prompt), &mut |tok| {
                dflash_tokens.push(tok);
                true
            })
            .unwrap();
        assert_eq!(
            dflash_tokens, plain_tokens,
            "Qwen4Exp DFlash adaptive greedy mismatch (v2={is_v2})"
        );

        // Reuse both models across requests, including the final partial
        // block and a seeded sampler whose history must advance only once.
        use crate::dflash_decoder::DFlashConfig;
        use crate::generation::GenerationConfig;
        for generation in [
            GenerationConfig::greedy(2),
            GenerationConfig::greedy(16),
            GenerationConfig::sampling(16, 0.8)
                .with_seed(42)
                .with_repetition_penalty(1.2),
        ] {
            let cfg = DFlashConfig::new(generation);
            let expected = decoder.generate_plain(&prompt, &cfg).unwrap();
            let verified = decoder.generate(&prompt, &cfg).unwrap();
            assert_eq!(verified.tokens, expected.tokens);
            assert!(verified.metrics.total_drafted > 0);
            assert_eq!(
                verified.metrics.acceptance_lengths.iter().sum::<usize>() + 1,
                verified.metrics.num_generated
            );
            assert!(verified.metrics.total_accepted < verified.metrics.num_generated);
        }

        let mut decoder = decoder.with_block_verification(true);
        assert!(!decoder.verifies_tokenwise());
        let block = decoder.generate(&prompt, &dflash_cfg).unwrap();
        assert_eq!(&block.tokens[prompt.len()..], plain_tokens);
    }
}

#[test]
fn qwen4_exp_two_segment_qsa_matches_contiguous_prefix_and_avoids_cow() {
    let mut config = tiny_loop_test_config();
    config.max_position_embeddings = 128;
    let mut model = Qwen4ExpForCausalLM::new(config.clone()).unwrap();
    let attn_layer = model
        .model
        .layers
        .iter()
        .position(|l| l.self_attn.is_some())
        .expect("has attention layer");

    let prefix_ids = [
        2i32, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 2, 3, 5, 7, 11, 13, 17, 19,
    ];
    let suffix_a = [4i32, 6, 8, 10];
    let suffix_b = [9i32, 12, 14, 15];

    // 1. Cold contiguous baseline for request A.
    let mut full_a = prefix_ids.to_vec();
    full_a.extend_from_slice(&suffix_a);
    let mut cold_kv = model.create_cache(128);
    let mut cold_mamba = model.create_mamba_cache();
    let cold_pre_logits = model
        .forward_with_cache(
            &Array::from_i32_slice_shaped(&full_a, &[1, full_a.len() as i32]),
            None,
            Some(&mut cold_kv),
            Some(&mut cold_mamba),
        )
        .unwrap();
    let next_tok = cold_pre_logits
        .slice(
            &[0, (full_a.len() - 1) as i32, 0],
            &[1, full_a.len() as i32, config.vocab_size],
        )
        .argmax(-1)
        .as_dtype(Dtype::Int32.as_i32());
    next_tok.eval();
    let cold_step0 = model
        .forward_with_cache_last(
            &next_tok.reshape(&[1, 1]),
            None,
            Some(&mut cold_kv),
            Some(&mut cold_mamba),
        )
        .unwrap();

    // 2. Shared prefix prefill -> freeze immutable prefix -> fork two independent requests.
    let mut pref_kv = model.create_cache(128);
    let mut pref_mamba = model.create_mamba_cache();
    let _ = model
        .forward_with_cache(
            &Array::from_i32_slice_shaped(&prefix_ids, &[1, prefix_ids.len() as i32]),
            None,
            Some(&mut pref_kv),
            Some(&mut pref_mamba),
        )
        .unwrap();
    pref_kv.eval();
    pref_mamba.eval();
    pref_kv.freeze_shared_prefix(77);
    assert_eq!(pref_kv.shared_prefix_len(), prefix_ids.len());
    let shared_ptr = pref_kv
        .layer_prefix_and_tail(attn_layer)
        .unwrap()
        .0
        .data_ptr();

    let mut kv_a = pref_kv.fork();
    let mut mamba_a = pref_mamba.clone();
    let mut kv_b = pref_kv.fork();
    let mut mamba_b = pref_mamba.clone();

    let two_seg_pre_logits = model
        .forward_with_cache(
            &Array::from_i32_slice_shaped(&suffix_a, &[1, suffix_a.len() as i32]),
            None,
            Some(&mut kv_a),
            Some(&mut mamba_a),
        )
        .unwrap();
    let _ = model
        .forward_with_cache(
            &Array::from_i32_slice_shaped(&suffix_b, &[1, suffix_b.len() as i32]),
            None,
            Some(&mut kv_b),
            Some(&mut mamba_b),
        )
        .unwrap();

    // Decode step 0 on request A.
    let two_seg_step0 = model
        .forward_with_cache_last(
            &next_tok.reshape(&[1, 1]),
            None,
            Some(&mut kv_a),
            Some(&mut mamba_a),
        )
        .unwrap();

    // Verify prefix buffer pointer never moved (zero COW) and private allocation stays smaller.
    assert_eq!(
        kv_a.layer_prefix_and_tail(attn_layer).unwrap().0.data_ptr(),
        shared_ptr
    );
    assert_eq!(
        kv_b.layer_prefix_and_tail(attn_layer).unwrap().0.data_ptr(),
        shared_ptr
    );
    assert!(kv_a.private_memory_usage() < kv_a.memory_usage());
    assert!(kv_b.private_memory_usage() < kv_b.memory_usage());

    // Compare suffix prefill + decode logits against cold contiguous run.
    let cold_tail = cold_pre_logits.slice(
        &[0, prefix_ids.len() as i32, 0],
        &[1, full_a.len() as i32, config.vocab_size],
    );
    let diff_pre = two_seg_pre_logits
        .as_dtype(Dtype::Float32.as_i32())
        .subtract(&cold_tail.as_dtype(Dtype::Float32.as_i32()))
        .abs()
        .reshape(&[-1])
        .max_axis(0, false);
    diff_pre.eval();
    assert!(
        diff_pre.item::<f32>() < 1e-3,
        "suffix prefill mismatch: {}",
        diff_pre.item::<f32>()
    );

    let diff_dec = two_seg_step0
        .as_dtype(Dtype::Float32.as_i32())
        .subtract(&cold_step0.as_dtype(Dtype::Float32.as_i32()))
        .abs()
        .reshape(&[-1])
        .max_axis(0, false);
    diff_dec.eval();
    assert!(
        diff_dec.item::<f32>() < 1e-3,
        "decode mismatch: {}",
        diff_dec.item::<f32>()
    );
}

#[test]
fn qsa_decode_rows_match_masked_attention_across_block_boundaries() {
    let mut config = tiny_loop_test_config();
    config.head_dim = 256;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 2;
    let mut attn = Qwen3NextAttention::new(&config.qwen3_next_view()).unwrap();
    let x = Array::from_slice(&[0.25f32; 32], &[1, 1, 32]);
    // Two selected complete blocks (out of order), followed by the tail.
    let indices = Array::from_i32_slice_shaped(&[2, 0, 4], &[1, 1, 1, 3]);
    for length in 16..20 {
        let rows = decode_rows(&indices, 4, length);
        rows.eval();
        let expected: Vec<i32> = (8..12).chain(0..4).chain(16..length).collect();
        assert_eq!(rows.as_slice::<i32>(), expected);
        let prefix = length - 1;
        let data: Vec<f32> = (0..2 * prefix * 256)
            .map(|i| (i as f32 * 0.013).sin())
            .collect();
        let keys = Array::from_slice(&data, &[1, 2, prefix, 256]);
        let values = keys.multiply(&keys);
        let new_cache = || {
            let mut kv = KVCache::new(KVCacheConfig::new(1, 64, 2, 256));
            kv.update_and_fetch(0, &keys, &values).unwrap();
            kv
        };
        let mut cache = new_cache();
        let selected = attn
            .forward_selected_rows(&x, &rows, (&mut cache, 0), None)
            .unwrap();
        assert_eq!(cache.rope_offset_for(0), length);
        let mask: Vec<f32> = (0..length)
            .map(|t| {
                if expected.contains(&t) {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let mask = Array::from_slice(&mask, &[1, 1, 1, length]);
        let reference = attn
            .forward(&x, Some(&mask), Some((&mut new_cache(), 0)), None)
            .unwrap();
        let error = selected
            .subtract(&reference)
            .abs()
            .reshape(&[-1])
            .max_axis(0, false);
        error.eval();
        assert!(
            error.item::<f32>() < 1e-4,
            "length {length}: {}",
            error.item::<f32>()
        );
    }
}
