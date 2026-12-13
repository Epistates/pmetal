//! End-to-end training integration tests.
//!
//! These tests verify the complete training pipeline works correctly:
//! - DataLoader → Model → Optimizer flow
//! - Gradient accumulation
//! - Checkpoint saving/loading

use pmetal_core::{LoraConfig, TrainingConfig};
use pmetal_data::{DataLoaderConfig, Sample, TrainingDataset};
use pmetal_lora::AdaptedModel;
use pmetal_models::architectures::llama::LlamaConfig;
use pmetal_models::dispatcher::DynamicModel;
use pmetal_runtime::compat::optimizers::Sgd;
use pmetal_trainer::{TrainingLoop, TrainingLoopConfig};

fn small_llama_config() -> LlamaConfig {
    LlamaConfig {
        vocab_size: 256,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: None,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        ..Default::default()
    }
}

fn small_lora_config() -> LoraConfig {
    LoraConfig::builder()
        .r(4)
        .alpha(8.0)
        .dropout(0.0)
        .use_rslora(false)
        .target_modules(vec![
            "q_proj".to_string(),
            "k_proj".to_string(),
            "v_proj".to_string(),
            "o_proj".to_string(),
        ])
        .bias(pmetal_core::LoraBias::None)
        .init_lora_weights(pmetal_core::LoraInit::Standard)
        .loraplus_lr_ratio_opt(None)
        .use_dora(false)
        .build()
}

/// The trainable model these tests run against: the dispatcher's own Llama
/// with adapters attached, which is what `pmetal train` builds.
fn small_model() -> AdaptedModel {
    let base = DynamicModel::from_config(&serde_json::to_string(&small_llama_config()).unwrap())
        .expect("llama builds");
    AdaptedModel::attach(base, small_lora_config()).expect("attach adapters")
}

fn create_dummy_dataset(num_samples: usize, seq_len: usize) -> TrainingDataset {
    let samples: Vec<Sample> = (0..num_samples)
        .map(|i| {
            let input_ids: Vec<u32> = (0..seq_len).map(|j| ((i + j) % 256) as u32).collect();
            Sample::new(input_ids)
        })
        .collect();
    TrainingDataset::from_samples(samples)
}

#[test]
fn test_training_loop_single_step() {
    // Create model
    let mut model = small_model();

    // Create training loop config
    let config = TrainingLoopConfig::builder()
        .training(
            TrainingConfig::builder()
                .learning_rate(1e-4)
                .batch_size(2)
                .gradient_accumulation_steps(1)
                .build(),
        )
        .dataloader(
            DataLoaderConfig::builder()
                .batch_size(2)
                .max_seq_len(16)
                .shuffle(false)
                .pad_token_id(0)
                .build(),
        )
        .log_every(1)
        .checkpoint_every(0)
        .eval_every(0)
        .build();

    let mut training_loop = TrainingLoop::new(config).unwrap();

    // Create a minimal dataset
    let dataset = create_dummy_dataset(4, 16);
    let mut dataloader = pmetal_data::DataLoader::new(
        dataset,
        DataLoaderConfig::builder()
            .batch_size(2)
            .max_seq_len(16)
            .shuffle(false)
            .pad_token_id(0)
            .build(),
        None,
    );

    // Create optimizer
    let mut optimizer = Sgd::new(1e-4);

    // Get a batch
    let batch = dataloader.next_batch().expect("Should have a batch");

    // Perform training step
    let stats = training_loop
        .train_step(&mut model, &batch, &mut optimizer)
        .expect("Training step should succeed");

    // Verify stats
    assert!(stats.loss > 0.0, "Loss should be positive");
    assert_eq!(stats.step, 1, "Step should be 1");
    assert!(stats.tokens > 0, "Tokens processed should be positive");
    assert_eq!(training_loop.current_step(), 1);
}

#[test]
fn test_training_loop_gradient_accumulation() {
    let mut model = small_model();

    let config = TrainingLoopConfig::builder()
        .training(
            TrainingConfig::builder()
                .learning_rate(1e-4)
                .batch_size(1)
                .gradient_accumulation_steps(2) // Accumulate over 2 steps
                .build(),
        )
        .dataloader(
            DataLoaderConfig::builder()
                .batch_size(1)
                .max_seq_len(8)
                .shuffle(false)
                .pad_token_id(0)
                .build(),
        )
        .log_every(100)
        .checkpoint_every(0)
        .eval_every(0)
        .build();

    let mut training_loop = TrainingLoop::new(config).unwrap();
    let dataset = create_dummy_dataset(4, 8);
    let mut dataloader = pmetal_data::DataLoader::new(
        dataset,
        DataLoaderConfig::builder()
            .batch_size(1)
            .max_seq_len(8)
            .shuffle(false)
            .pad_token_id(0)
            .build(),
        None,
    );

    let mut optimizer = Sgd::new(1e-4);

    // First step - should accumulate, not apply gradients
    let batch1 = dataloader.next_batch().unwrap();
    let stats1 = training_loop
        .train_step(&mut model, &batch1, &mut optimizer)
        .unwrap();
    assert!(
        stats1.grad_norm.is_none(),
        "First step should not apply gradients"
    );

    // Second step - should apply accumulated gradients
    let batch2 = dataloader.next_batch().unwrap();
    let stats2 = training_loop
        .train_step(&mut model, &batch2, &mut optimizer)
        .unwrap();
    // The accumulated gradients are applied here, and the default
    // max_grad_norm > 0 makes the step compute their norm.
    assert!(
        stats2.grad_norm.is_some(),
        "Second step should apply the accumulated gradients"
    );

    assert_eq!(training_loop.current_step(), 2);
}

#[test]
fn test_training_loop_multiple_steps() {
    let mut model = small_model();

    let config = TrainingLoopConfig::builder()
        .training(
            TrainingConfig::builder()
                .learning_rate(1e-3)
                .batch_size(2)
                .gradient_accumulation_steps(1)
                .max_grad_norm(1.0) // Enable gradient clipping
                .build(),
        )
        .dataloader(
            DataLoaderConfig::builder()
                .batch_size(2)
                .max_seq_len(16)
                .shuffle(false)
                .pad_token_id(0)
                .build(),
        )
        .log_every(100)
        .checkpoint_every(0)
        .eval_every(0)
        .build();

    let mut training_loop = TrainingLoop::new(config).unwrap();
    let dataset = create_dummy_dataset(8, 16);
    let mut dataloader = pmetal_data::DataLoader::new(
        dataset,
        DataLoaderConfig::builder()
            .batch_size(2)
            .max_seq_len(16)
            .shuffle(false)
            .pad_token_id(0)
            .build(),
        None,
    );

    let mut optimizer = Sgd::new(1e-3);

    let before: Vec<f32> = model
        .lora_parameters()
        .values()
        .flat_map(|a| {
            let mut a = a.clone();
            let n = a.size();
            a.to_f32_vec(n).unwrap()
        })
        .collect();

    let mut losses = Vec::new();

    // Train for 4 steps
    for _ in 0..4 {
        if let Some(batch) = dataloader.next_batch() {
            let stats = training_loop
                .train_step(&mut model, &batch, &mut optimizer)
                .unwrap();
            losses.push(stats.loss);

            // Gradient norm should be computed (since max_grad_norm > 0)
            assert!(
                stats.grad_norm.is_some(),
                "Gradient norm should be computed"
            );
        }
    }
    pmetal_runtime::check_unobserved_error().expect("no runtime error");

    let after: Vec<f32> = model
        .lora_parameters()
        .values()
        .flat_map(|a| {
            let mut a = a.clone();
            let n = a.size();
            a.to_f32_vec(n).unwrap()
        })
        .collect();
    assert_ne!(
        before, after,
        "multi-step training must update adapter parameters"
    );

    assert_eq!(training_loop.current_step(), 4);
    assert_eq!(losses.len(), 4);

    // All losses should be positive and finite
    for loss in &losses {
        assert!(*loss > 0.0 && loss.is_finite());
    }
}

#[test]
fn test_checkpoint_save_and_resume_roundtrip() {
    pmetal_runtime::compat::random::seed(17);
    let mut model = small_model();
    let dir = tempfile::tempdir().unwrap();
    let manager = pmetal_trainer::CheckpointManager::new(dir.path()).unwrap();

    let mut training_loop = TrainingLoop::new(
        TrainingLoopConfig::builder()
            .training(
                TrainingConfig::builder()
                    .learning_rate(1e-2)
                    .batch_size(2)
                    .gradient_accumulation_steps(1)
                    .build(),
            )
            .dataloader(
                DataLoaderConfig::builder()
                    .batch_size(2)
                    .max_seq_len(16)
                    .shuffle(false)
                    .pad_token_id(0)
                    .build(),
            )
            .log_every(100)
            .checkpoint_every(0)
            .eval_every(0)
            .build(),
    )
    .unwrap();

    let dataset = create_dummy_dataset(2, 16);
    let mut dataloader = pmetal_data::DataLoader::new(
        dataset,
        DataLoaderConfig::builder()
            .batch_size(2)
            .max_seq_len(16)
            .shuffle(false)
            .pad_token_id(0)
            .build(),
        None,
    );
    let batch = dataloader.next_batch().unwrap();
    let mut opt = pmetal_runtime::compat::optimizers::AdamW::new(1e-2, 0.0);

    let mut losses = Vec::new();
    for _ in 0..6 {
        losses.push(
            training_loop
                .train_step(&mut model, &batch, &mut opt)
                .unwrap()
                .loss,
        );
    }
    assert!(losses[5] < losses[0] - 0.1, "loss did not drop: {losses:?}");

    let ckpt_dir = training_loop
        .save_checkpoint(&model, &manager, true, Some(losses[5] as f64))
        .unwrap();
    drop(training_loop); // Wait for async checkpoint writer to flush cleanly.

    let (loaded_params, loaded_meta) =
        pmetal_trainer::CheckpointManager::load_checkpoint(&ckpt_dir).unwrap();
    assert_eq!(loaded_meta.step, 6);

    pmetal_runtime::compat::random::seed(17);
    let mut restored = small_model();
    restored.set_lora_parameters(&loaded_params);

    let eval_ids = pmetal_runtime::compat::Array::from_i32_slice_shaped(&[1, 2, 3, 4], &[1, 4]);
    let orig_logits = model.forward(&eval_ids, None).unwrap();
    let rest_logits = restored.forward(&eval_ids, None).unwrap();
    let max_diff = orig_logits
        .subtract(&rest_logits)
        .abs_val()
        .max(None)
        .item_f32();
    pmetal_runtime::check_unobserved_error().unwrap();
    assert!(
        max_diff < 1e-5,
        "restored checkpoint logits diverged from saved model: {max_diff}"
    );
}

#[test]
fn test_learning_rate_schedules() {
    // Test different LR schedules
    for scheduler in [
        pmetal_core::LrSchedulerType::Constant,
        pmetal_core::LrSchedulerType::Linear,
        pmetal_core::LrSchedulerType::Cosine,
    ] {
        let config = TrainingLoopConfig::builder()
            .training(
                TrainingConfig::builder()
                    .learning_rate(1e-4)
                    .warmup_steps(10)
                    .max_steps(100)
                    .lr_scheduler(scheduler)
                    .build(),
            )
            .build();

        let mut training_loop = TrainingLoop::new(config).unwrap();

        // Test warmup phase
        training_loop.set_step(0);
        let lr_start = training_loop.get_learning_rate();

        training_loop.set_step(5);
        let lr_mid_warmup = training_loop.get_learning_rate();

        training_loop.set_step(10);
        let lr_end_warmup = training_loop.get_learning_rate();

        // Warmup should increase LR
        assert!(
            lr_mid_warmup > lr_start,
            "LR should increase during warmup for {:?}",
            scheduler
        );
        assert!(
            lr_end_warmup >= lr_mid_warmup,
            "LR should continue increasing during warmup for {:?}",
            scheduler
        );

        // After warmup, behavior depends on scheduler
        training_loop.set_step(50);
        let lr_mid = training_loop.get_learning_rate();

        match scheduler {
            pmetal_core::LrSchedulerType::Constant => {
                assert!(
                    (lr_mid - 1e-4).abs() < 1e-8,
                    "Constant LR should stay at base"
                );
            }
            pmetal_core::LrSchedulerType::Linear | pmetal_core::LrSchedulerType::Cosine => {
                assert!(lr_mid < 1e-4, "LR should decay for {:?}", scheduler);
            }
            _ => {}
        }
    }
}

/// [`small_model`] with its base packed for QLoRA before the adapters go on,
/// which is what `pmetal train --quantization` builds.
fn small_qlora_model(scheme: pmetal_lora::QLoraScheme) -> (AdaptedModel, pmetal_lora::PackedBase) {
    let mut base =
        DynamicModel::from_config(&serde_json::to_string(&small_llama_config()).unwrap())
            .expect("llama builds");
    let config = pmetal_lora::QLoraConfig {
        scheme,
        ..Default::default()
    };
    let packed = pmetal_lora::quantize_base(&mut base, &config).expect("pack base");
    let model = AdaptedModel::attach(base, small_lora_config()).expect("attach adapters");
    (model, packed)
}

fn qlora_loop(learning_rate: f64) -> TrainingLoop {
    TrainingLoop::new(
        TrainingLoopConfig::builder()
            .training(
                TrainingConfig::builder()
                    .learning_rate(learning_rate)
                    .batch_size(2)
                    .gradient_accumulation_steps(1)
                    .max_grad_norm(1.0)
                    .build(),
            )
            .dataloader(
                DataLoaderConfig::builder()
                    .batch_size(2)
                    .max_seq_len(16)
                    .shuffle(false)
                    .pad_token_id(0)
                    .build(),
            )
            .log_every(100)
            .checkpoint_every(0)
            .eval_every(0)
            .build(),
    )
    .expect("a valid loop configuration")
}

#[test]
fn test_qlora_training_step() {
    let (mut model, packed) = small_qlora_model(pmetal_lora::QLoraScheme::Nf4);

    // Every projection but the (absent, tied) LM head packs, to under a
    // third of its f32 size.
    assert_eq!(packed.packed, 2 * 7, "two layers of seven projections");
    assert!(
        packed.packed_bytes * 3 < packed.dense_bytes,
        "{} packed bytes for {} dense",
        packed.packed_bytes,
        packed.dense_bytes
    );

    let mut training_loop = qlora_loop(1e-4);
    let mut dataloader = pmetal_data::DataLoader::new(
        create_dummy_dataset(4, 16),
        DataLoaderConfig::builder()
            .batch_size(2)
            .max_seq_len(16)
            .shuffle(false)
            .pad_token_id(0)
            .build(),
        None,
    );
    let mut optimizer = Sgd::new(1e-4);
    let batch = dataloader.next_batch().expect("Should have a batch");

    let stats = training_loop
        .train_step(&mut model, &batch, &mut optimizer)
        .expect("QLoRA training step should succeed");
    pmetal_runtime::check_unobserved_error().expect("no runtime error");

    assert!(stats.loss > 0.0, "QLoRA loss should be positive");
    assert_eq!(stats.step, 1, "Step should be 1");
    assert!(stats.tokens > 0, "Tokens processed should be positive");
}

/// Each scheme fits one batch: the adapters train through the packed base.
#[test]
fn test_qlora_loss_decreases_for_every_scheme() {
    for scheme in [
        pmetal_lora::QLoraScheme::Nf4,
        pmetal_lora::QLoraScheme::Fp4,
        pmetal_lora::QLoraScheme::Mxfp4,
        pmetal_lora::QLoraScheme::Int8,
    ] {
        let (mut model, _) = small_qlora_model(scheme);
        let mut training_loop = qlora_loop(1e-2);
        let mut dataloader = pmetal_data::DataLoader::new(
            create_dummy_dataset(2, 16),
            DataLoaderConfig::builder()
                .batch_size(2)
                .max_seq_len(16)
                .shuffle(false)
                .pad_token_id(0)
                .build(),
            None,
        );
        let batch = dataloader.next_batch().expect("a batch");
        let mut optimizer = pmetal_runtime::compat::optimizers::AdamW::new(1e-2, 0.0);

        let mut losses = Vec::new();
        for _ in 0..10 {
            let stats = training_loop
                .train_step(&mut model, &batch, &mut optimizer)
                .expect("step");
            losses.push(stats.loss);
        }
        pmetal_runtime::check_unobserved_error().expect("no runtime error");
        assert!(losses.iter().all(|l| l.is_finite()), "{scheme}: {losses:?}");
        assert!(
            losses[9] < losses[0] - 0.1,
            "{scheme}: loss did not fall: {losses:?}"
        );
    }
}

#[test]
fn test_evaluation_metrics() {
    // Test that evaluation returns comprehensive metrics (loss, perplexity, accuracy)
    let mut model = small_model();

    let config = TrainingLoopConfig::builder()
        .training(
            TrainingConfig::builder()
                .learning_rate(1e-4)
                .batch_size(2)
                .gradient_accumulation_steps(1)
                .build(),
        )
        .dataloader(
            DataLoaderConfig::builder()
                .batch_size(2)
                .max_seq_len(16)
                .shuffle(false)
                .pad_token_id(0)
                .build(),
        )
        .log_every(1)
        .checkpoint_every(0)
        .eval_every(0)
        .build();

    let training_loop = TrainingLoop::new(config).unwrap();
    let eval_dataset = create_dummy_dataset(4, 16);

    // Run evaluation
    let metrics = training_loop
        .evaluate(&mut model, &eval_dataset)
        .expect("Evaluation should succeed");

    // Verify loss is positive
    assert!(
        metrics.loss > 0.0,
        "Loss should be positive, got {}",
        metrics.loss
    );

    // Verify perplexity = exp(loss)
    let expected_ppl = metrics.loss.exp();
    assert!(
        (metrics.perplexity - expected_ppl).abs() < 0.01,
        "Perplexity should be exp(loss), got {} vs expected {}",
        metrics.perplexity,
        expected_ppl
    );

    // Verify accuracy is present and reasonable (0-100%)
    assert!(metrics.accuracy.is_some(), "Accuracy should be computed");
    let acc = metrics.accuracy.unwrap();
    assert!(
        (0.0..=100.0).contains(&acc),
        "Accuracy should be 0-100%, got {}",
        acc
    );

    // With random weights, accuracy should be roughly 1/vocab_size * 100 = 0.39%
    // But could be higher due to model structure, so just check it's not 100%
    assert!(
        acc < 50.0,
        "Accuracy with random weights should be low, got {}",
        acc
    );
}
