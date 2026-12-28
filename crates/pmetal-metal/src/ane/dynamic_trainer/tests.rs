use super::*;

#[test]
fn test_dynamic_trainer_creation() {
    let config = DynamicAneTrainerConfig {
        dim: 64,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 4,
        n_layers: 2,
        vocab_size: 100,
        seq_len: 16,
        ..Default::default()
    };
    let trainer = DynamicAneTrainer::new(config);
    assert_eq!(trainer.adam_t(), 0);
    assert_eq!(trainer.compile_count(), 0);
    assert_eq!(trainer.config().n_layers, 2);
}

/// Warmup to the base rate, cosine down to the floor by the last step,
/// and the floor after it: a run that overshoots `max_steps` (a resumed
/// run, a caller counting differently) must not see the rate climb back
/// up the cosine's next arch.
#[test]
fn the_schedule_warms_up_decays_and_holds_its_floor() {
    let trainer = DynamicAneTrainer::new(DynamicAneTrainerConfig {
        dim: 64,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 4,
        n_layers: 1,
        vocab_size: 100,
        seq_len: 16,
        learning_rate: 1e-3,
        warmup_steps: 4,
        min_lr_ratio: 0.1,
        ..Default::default()
    });
    let lr = |step| trainer.get_lr(step, 20);
    assert!(lr(1) < lr(2) && lr(2) < lr(3), "warmup rises");
    assert!((lr(4) - 1e-3).abs() < 1e-9, "base rate when warmup ends");
    assert!(lr(12) < lr(4) && lr(12) > lr(20), "cosine decays");
    assert!((lr(20) - 1e-4).abs() < 1e-9, "floor at the last step");
    for step in [21, 35, 60, 1000] {
        assert!(
            (lr(step) - 1e-4).abs() < 1e-9,
            "step {step}: {} should still be the floor",
            lr(step)
        );
    }
}

#[test]
fn test_dynamic_trainer_gqa_creation() {
    let config = DynamicAneTrainerConfig {
        dim: 64,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 2,
        n_layers: 2,
        vocab_size: 100,
        seq_len: 16,
        ..Default::default()
    };
    let trainer = DynamicAneTrainer::new(config);
    assert_eq!(trainer.kernel_config.n_heads, 4);
    assert_eq!(trainer.kernel_config.n_kv_heads, 2);
    assert_eq!(trainer.kernel_config.n_groups(), 2);
}

/// On the Neural Engine: a batch's loss is the mean over its *tokens*, so
/// a sequence padded with ignored targets weighs in proportion to the
/// positions that count, and the learning rate a step reports is the
/// schedule's, not the peak.
#[test]
#[ignore = "needs the Neural Engine"]
fn a_batch_loss_is_the_token_weighted_mean_and_the_reported_rate_follows_the_schedule() {
    let config = DynamicAneTrainerConfig {
        dim: 64,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 4,
        n_layers: 2,
        vocab_size: 100,
        seq_len: 16,
        accum_steps: 2,
        // No update moves a weight, so every batch below is scored by the
        // same model.
        learning_rate: 0.0,
        ..Default::default()
    };
    let mut trainer = DynamicAneTrainer::new(config.clone());
    let n = trainer.export_weights_flat().len();
    let weights: Vec<f32> = (0..n).map(|i| (i % 89) as f32 * 0.002 - 0.08).collect();
    trainer.load_weights_flat(&weights);
    trainer.compile_kernels().expect("the ANE compiles");

    let seq = |offset: u16, ignored: usize| {
        let input: Vec<u16> = (0..16).map(|i| (i * 3 + offset) % 100).collect();
        let mut target: Vec<u16> = (0..16).map(|i| (i * 3 + offset + 1) % 100).collect();
        for t in target.iter_mut().take(ignored) {
            *t = IGNORE_TARGET;
        }
        (input, target)
    };
    // All 16 positions count, against 4.
    let (a, b) = (seq(1, 0), seq(7, 12));
    let loss_a = trainer.train_batch(std::slice::from_ref(&a), 10).unwrap();
    assert_eq!(trainer.last_batch_tokens(), 16);
    let loss_b = trainer.train_batch(std::slice::from_ref(&b), 10).unwrap();
    assert_eq!(trainer.last_batch_tokens(), 4);
    let loss_ab = trainer.train_batch(&[a, b], 10).unwrap();
    assert_eq!(trainer.last_batch_tokens(), 20);
    let want = (16.0 * loss_a + 4.0 * loss_b) / 20.0;
    assert!(
        (loss_ab - want).abs() < 1e-3 * want.abs().max(1.0),
        "batch loss {loss_ab}, token-weighted {want}, plain mean {}",
        (loss_a + loss_b) / 2.0
    );
}

// ======== GPU dW Tests ========

/// A step's dW GEMMs share one command buffer that runs after every
/// operand has been copied in, so each GEMM must read the operands that
/// were copied for it, not the last ones copied. The trainer once
/// reused one pair of scratch buffers for all of them, which handed
/// every GEMM in the step the final pair.
#[test]
fn gpu_dw_gemms_in_one_step_each_read_their_own_operands() {
    let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
    let gemm = DwGemm::new(ctx.clone()).unwrap();
    let pool = ScratchPool::new(ctx.clone());

    // Shapes like a layer's backward: a few GEMMs of different sizes,
    // two of them with operands of equal length.
    let shapes = [
        (64usize, 96usize, 48usize),
        (96, 64, 48),
        (64, 64, 48),
        (32, 80, 48),
    ];
    let data = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 48.0)
            .collect()
    };
    let mut batch = BatchedCommandBuffer::new(ctx.clone()).unwrap();
    let mut outputs = Vec::new();
    let mut expected = Vec::new();
    for (i, &(m, n, k)) in shapes.iter().enumerate() {
        let a = data(m * k, 2 * i + 1);
        let b = data(n * k, 2 * i + 2);
        let c = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        encode_dw_gemm(
            Some(&gemm),
            Some(&pool),
            Some(&mut batch),
            &a,
            &b,
            &c,
            m,
            n,
            k,
        )
        .unwrap();
        let mut want = vec![0.0f32; m * n];
        accelerate::gemm(&a, &b, &mut want, m, n, k, 1.0, 0.0, false, true);
        outputs.push(c);
        expected.push(want);
    }
    batch.execute().unwrap();

    for (i, (c, want)) in outputs.iter().zip(&expected).enumerate() {
        let (m, n, k) = shapes[i];
        let worst = c
            .as_slice()
            .iter()
            .zip(want)
            .fold(0.0f32, |w, (got, want)| w.max((got - want).abs()));
        assert!(
            worst < 1e-3,
            "GEMM {i} ({m} x {n} x {k}) read someone else's operands: worst error {worst}"
        );
    }
}

// ======== Vocab Compaction Tests ========

#[test]
fn test_vocab_map_from_batches() {
    let batches = vec![vec![
        (vec![0u16, 5, 10, 50], vec![5u16, 10, 50, 99]),
        (vec![1u16, 3, 5, 10], vec![3u16, 5, 10, 50]),
    ]];
    let vm = VocabMap::from_batches(&batches, 100);

    // Used tokens: 0, 1, 3, 5, 10, 50, 99 = 7 unique
    assert_eq!(vm.compact_vocab, 7);
    assert_eq!(vm.compact_to_full.len(), 7);

    // Verify roundtrip: full→compact→full
    for &full_id in &vm.compact_to_full {
        let compact_id = vm.full_to_compact[full_id];
        assert!(compact_id >= 0);
        assert_eq!(vm.compact_to_full[compact_id as usize], full_id);
    }

    // Verify unused tokens map to -1
    assert_eq!(vm.full_to_compact[2], -1);
    assert_eq!(vm.full_to_compact[4], -1);
    assert_eq!(vm.full_to_compact[98], -1);
}

#[test]
fn test_vocab_map_remap_tokens() {
    let batches = vec![vec![(vec![0u16, 5, 10], vec![5u16, 10, 0])]];
    let vm = VocabMap::from_batches(&batches, 100);
    assert_eq!(vm.compact_vocab, 3);

    let remapped = vm.remap_tokens(&[0, 5, 10]);
    // All remapped ids should be in [0, 3)
    for &r in &remapped {
        assert!((r as usize) < vm.compact_vocab);
    }

    // Same full token → same compact token
    let r2 = vm.remap_tokens(&[5, 5, 0]);
    assert_eq!(r2[0], r2[1]); // both are token 5
}

#[test]
fn saved_weights_load_back_unchanged() {
    let config = DynamicAneTrainerConfig {
        dim: 16,
        hidden_dim: 32,
        n_heads: 4,
        n_kv_heads: 2,
        n_layers: 2,
        vocab_size: 50,
        seq_len: 4,
        ..Default::default()
    };
    let mut trainer = DynamicAneTrainer::new(config.clone());
    let n = trainer.export_weights_flat().len();
    let weights: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.001 - 0.04).collect();
    trainer.load_weights_flat(&weights);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    trainer.save_safetensors(&path).unwrap();

    // The strict loader refuses a missing or misshapen tensor.
    let mut reloaded = DynamicAneTrainer::new(config);
    reloaded.load_weights_safetensors(&path).unwrap();
    assert_eq!(reloaded.export_weights_flat(), weights);
}

/// A resumed run continues its optimizer: the moments and the step count
/// come back as they were saved, so the first update after a resume is
/// the one the uninterrupted run would have taken. (A resume from weights
/// alone restarts Adam cold, with its bias correction at step 1.)
#[test]
fn the_optimizer_state_resumes_exactly() {
    let (config, mut trainer, _) = small_trainer_with_weights();
    // A trained-looking state: distinct moments in every tensor.
    let mut fill = 0.0f32;
    for (_, m, v, _) in trainer.adam_tensors_mut() {
        for (i, (m, v)) in m.iter_mut().zip(v.iter_mut()).enumerate() {
            fill += 1.0;
            *m = (fill + i as f32) * 1e-4;
            *v = (fill + i as f32) * 1e-6;
        }
    }
    trainer.adam_t = 37;

    let dir = tempfile::tempdir().unwrap();
    trainer.save_optimizer_state(dir.path()).unwrap();

    let mut resumed = DynamicAneTrainer::new(config);
    assert_eq!(resumed.adam_t(), 0);
    resumed.load_optimizer_state(dir.path()).unwrap();
    assert_eq!(resumed.adam_t(), 37);
    let saved: Vec<(String, Vec<f32>, Vec<f32>)> = trainer
        .adam_tensors_mut()
        .into_iter()
        .map(|(n, m, v, _)| (n, m.clone(), v.clone()))
        .collect();
    let loaded: Vec<(String, Vec<f32>, Vec<f32>)> = resumed
        .adam_tensors_mut()
        .into_iter()
        .map(|(n, m, v, _)| (n, m.clone(), v.clone()))
        .collect();
    assert_eq!(saved, loaded);
    assert!(saved.len() > 10 && saved.iter().all(|(_, m, _)| m.iter().any(|&x| x != 0.0)));

    // A missing or misshapen state is refused, not zero-filled.
    let empty = tempfile::tempdir().unwrap();
    assert!(resumed.load_optimizer_state(empty.path()).is_err());
}

fn small_trainer_with_weights() -> (DynamicAneTrainerConfig, DynamicAneTrainer, Vec<f32>) {
    let config = DynamicAneTrainerConfig {
        dim: 16,
        hidden_dim: 32,
        n_heads: 4,
        n_kv_heads: 2,
        n_layers: 2,
        vocab_size: 50,
        seq_len: 4,
        ..Default::default()
    };
    let mut trainer = DynamicAneTrainer::new(config.clone());
    let n = trainer.export_weights_flat().len();
    let weights: Vec<f32> = (0..n).map(|i| (i % 89) as f32 * 0.002 - 0.08).collect();
    trainer.load_weights_flat(&weights);
    (config, trainer, weights)
}

/// A model split over shards named in an index loads the same as one
/// file, and one tensor short of a full set is refused by name instead of
/// training with a layer of zeros.
#[test]
fn a_sharded_checkpoint_loads_and_a_missing_tensor_is_refused() {
    use safetensors::{Dtype, tensor::TensorView};
    let (config, trainer, weights) = small_trainer_with_weights();
    let dir = tempfile::tempdir().unwrap();
    let whole = dir.path().join("whole.safetensors");
    trainer.save_safetensors(&whole).unwrap();

    // Re-split by layer: shard 0 holds layer 0 and the embeddings,
    // shard 1 the rest.
    let bytes = std::fs::read(&whole).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut shards: [Vec<(String, TensorView<'_>)>; 2] = [Vec::new(), Vec::new()];
    let mut weight_map = std::collections::BTreeMap::new();
    for (name, view) in tensors.tensors() {
        let shard = usize::from(name.starts_with("model.layers.1.") || name == "model.norm.weight");
        let file = format!("shard-{shard}.safetensors");
        weight_map.insert(name.clone(), file.clone());
        shards[shard].push((
            name,
            TensorView::new(Dtype::F32, view.shape().to_vec(), view.data()).unwrap(),
        ));
    }
    let split = dir.path().join("split");
    std::fs::create_dir(&split).unwrap();
    for (i, shard) in shards.into_iter().enumerate() {
        safetensors::serialize_to_file(shard, None, &split.join(format!("shard-{i}.safetensors")))
            .unwrap();
    }
    pmetal_core::safetensors_index::ShardIndex::new(weight_map, 0)
        .write(&split.join(pmetal_core::safetensors_index::INDEX_FILE))
        .unwrap();

    let mut reloaded = DynamicAneTrainer::new(config.clone());
    reloaded.load_weights_safetensors(&split).unwrap();
    assert_eq!(reloaded.export_weights_flat(), weights);

    // Layer 1 without its down projection.
    let short = dir.path().join("short");
    std::fs::create_dir(&short).unwrap();
    let kept: Vec<_> = tensors
        .tensors()
        .into_iter()
        .filter(|(name, _)| name != "model.layers.1.mlp.down_proj.weight")
        .map(|(name, view)| {
            let view = TensorView::new(Dtype::F32, view.shape().to_vec(), view.data()).unwrap();
            (name, view)
        })
        .collect();
    safetensors::serialize_to_file(kept, None, &short.join("model.safetensors")).unwrap();
    let err = DynamicAneTrainer::new(config)
        .load_weights_safetensors(&short)
        .unwrap_err()
        .to_string();
    assert!(err.contains("model.layers.1.mlp.down_proj.weight"), "{err}");
}

/// A save replaces the file whole or not at all: a run killed while
/// writing a periodic checkpoint must leave the previous one readable.
#[test]
fn a_save_leaves_no_partial_file_and_replaces_the_old_one() {
    let (config, mut trainer, weights) = small_trainer_with_weights();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    trainer.save_safetensors(&path).unwrap();

    let changed: Vec<f32> = weights.iter().map(|w| w + 0.5).collect();
    trainer.load_weights_flat(&changed);
    trainer.save_safetensors(&path).unwrap();
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        entries,
        ["model.safetensors"],
        "no temporary file left behind"
    );
    let mut reloaded = DynamicAneTrainer::new(config);
    reloaded.load_weights_safetensors(&path).unwrap();
    assert_eq!(reloaded.export_weights_flat(), changed);

    // A destination that can't be written fails and leaves nothing.
    let missing = dir.path().join("no-such-dir").join("model.safetensors");
    assert!(trainer.save_safetensors(&missing).is_err());
    assert!(!dir.path().join("no-such-dir").exists());
}

#[test]
fn test_vocab_compaction_install() {
    let config = DynamicAneTrainerConfig {
        dim: 8,
        hidden_dim: 16,
        n_heads: 2,
        n_kv_heads: 2,
        n_layers: 1,
        vocab_size: 100,
        seq_len: 4,
        ..Default::default()
    };
    let mut trainer = DynamicAneTrainer::new(config);

    // Set some embedding weights
    for i in 0..trainer.embed_weights.len() {
        trainer.embed_weights[i] = i as f32 * 0.01;
    }

    let batches = vec![vec![(vec![0u16, 5, 10, 50], vec![5u16, 10, 50, 0])]];
    let vm = VocabMap::from_batches(&batches, 100);
    assert_eq!(vm.compact_vocab, 4);

    let compact = vm.remap_tokens(&[50, 0, 10]);
    trainer.install_vocab_map(vm);
    assert!(trainer.has_vocab_compaction());

    // Compact ids map back to the model's, and an ignored target to the
    // loss's ignore index.
    let mut tokens = compact;
    tokens.push(IGNORE_TARGET);
    assert_eq!(trainer.model_ids(&tokens), vec![50, 0, 10, IGNORE_INDEX]);
}

// ======== Architecture Validation Tests ========

#[test]
fn a_plain_llama_is_trainable() {
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "rope_scaling": null,
        "tie_word_embeddings": true,
    });
    assert!(DynamicAneTrainerConfig::is_ane_trainable(&config).is_ok());
}

/// ⚠️ Qwen3 was admitted before (#34). Its per-head q/k norm is not in the
/// training kernels, and the loader never read q_norm/k_norm.
#[test]
fn qwen3_is_not_trainable() {
    let config = serde_json::json!({"model_type": "qwen3", "hidden_size": 768});
    let err = DynamicAneTrainerConfig::is_ane_trainable(&config).unwrap_err();
    assert!(err.contains("qwen3"), "{err}");
}

#[test]
fn hybrid_and_other_architectures_are_not_trainable() {
    for model_type in ["qwen3_next", "nemotron_h", "gemma4_text", "gemma3", ""] {
        let config = serde_json::json!({"model_type": model_type});
        assert!(
            DynamicAneTrainerConfig::is_ane_trainable(&config).is_err(),
            "{model_type:?} should be rejected"
        );
    }
}

#[test]
fn the_model_shape_comes_from_config_json_in_either_rope_layout() {
    let mut config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": 576,
        "intermediate_size": 1536,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "num_hidden_layers": 30,
        "vocab_size": 49152,
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000.0,
    });
    let c = DynamicAneTrainerConfig::from_model_config(&config).unwrap();
    assert_eq!(
        (
            c.dim,
            c.hidden_dim,
            c.n_heads,
            c.n_kv_heads,
            c.n_layers,
            c.vocab_size
        ),
        (576, 1536, 9, 3, 30, 49152)
    );
    assert_eq!(
        (c.head_dim, c.rms_norm_eps, c.rope_theta),
        (None, 1e-5, 100000.0)
    );

    // The layout newer Transformers write, and a config naming neither.
    config.as_object_mut().unwrap().remove("rope_theta");
    config["rope_parameters"] = serde_json::json!({"rope_type": "default", "rope_theta": 500000.0});
    config["head_dim"] = serde_json::json!(64);
    let c = DynamicAneTrainerConfig::from_model_config(&config).unwrap();
    assert_eq!((c.rope_theta, c.head_dim), (500000.0, Some(64)));
    config.as_object_mut().unwrap().remove("rope_parameters");
    let c = DynamicAneTrainerConfig::from_model_config(&config).unwrap();
    assert_eq!(c.rope_theta, 10_000.0, "Llama's default");

    // Missing keys name themselves, and a model that isn't trainable is
    // refused before any of that.
    config.as_object_mut().unwrap().remove("num_hidden_layers");
    let err = DynamicAneTrainerConfig::from_model_config(&config).unwrap_err();
    assert!(err.contains("num_hidden_layers"), "{err}");
    config["model_type"] = serde_json::json!("qwen3");
    let err = DynamicAneTrainerConfig::from_model_config(&config).unwrap_err();
    assert!(err.contains("qwen3"), "{err}");
}

#[test]
fn llama_variants_the_kernels_dont_implement_are_not_trainable() {
    for (key, value) in [
        ("num_experts", serde_json::json!(8)),
        ("num_local_experts", serde_json::json!(8)),
        (
            "rope_scaling",
            serde_json::json!({"rope_type": "llama3", "factor": 32.0}),
        ),
        ("tie_word_embeddings", serde_json::json!(false)),
    ] {
        let mut config = serde_json::json!({"model_type": "llama"});
        config[key] = value;
        assert!(
            DynamicAneTrainerConfig::is_ane_trainable(&config).is_err(),
            "{key} should be rejected"
        );
    }
}

#[test]
fn record_hw_sample_increments_evals_on_zero_and_enforces_compile_budget() {
    let config = DynamicAneTrainerConfig {
        dim: 8,
        hidden_dim: 16,
        n_heads: 2,
        n_kv_heads: 2,
        n_layers: 1,
        vocab_size: 32,
        seq_len: 4,
        ..Default::default()
    };
    let mut trainer = DynamicAneTrainer::new(config);
    assert_eq!(trainer.total_ane_evals, 0);
    trainer.record_hw_sample(0);
    trainer.record_hw_sample(0);
    assert_eq!(trainer.total_ane_evals, 2);
    assert_eq!(trainer.baseline_hw_ns, None);

    for ns in [1_000u64, 1_100, 900, 1_050, 1_000] {
        trainer.record_hw_sample(ns);
    }
    assert_eq!(trainer.total_ane_evals, 7);
    assert_eq!(trainer.baseline_hw_ns, Some(1_000));

    // Compile budget rejects plans exceeding MAX_COMPILES_PER_PROCESS.
    assert!(
        trainer
            .check_compile_budget(MAX_COMPILES_PER_PROCESS)
            .is_ok()
    );
    let err = trainer
        .check_compile_budget(MAX_COMPILES_PER_PROCESS + 1)
        .unwrap_err();
    assert!(matches!(err, MetalError::AneCompileFailed(_)));
}
