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
    refuses(
        serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e7}}),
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

    let selection = indexer.select_dispatch(&x, 0, None, true).unwrap();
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
