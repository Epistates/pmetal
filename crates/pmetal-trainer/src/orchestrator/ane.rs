//! ANE training path.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// ANE training path
// ---------------------------------------------------------------------------

#[cfg(feature = "ane")]
pub(super) async fn attempt_ane_training(
    config: &TrainingJobConfig,
    full_config: &FullTrainingConfig,
    model_path: &Path,
    output_dir: &str,
    phase_cb: Option<&dyn PhaseCallback>,
    extra_callbacks: &mut Option<Vec<Box<dyn TrainingCallback>>>,
    train_dataset: &TrainingDataset,
) -> anyhow::Result<TrainingResult> {
    use crate::{AneTrainingLoop, AneTrainingLoopConfig, DynamicAneTrainerConfig, VocabMap};

    tracing::info!("Attempting ANE dynamic weight pipeline");

    // -----------------------------------------------------------------------
    // Validate ANE compatibility from config.json
    // -----------------------------------------------------------------------
    let config_text = std::fs::read_to_string(model_path.join("config.json"))?;
    let config_json: serde_json::Value = serde_json::from_str(&config_text)?;

    // The model's shape, RMSNorm epsilon and RoPE base come from the engine's
    // own reading of config.json, which also refuses what it can't train.
    let model_config =
        DynamicAneTrainerConfig::from_model_config(&config_json).map_err(|e| anyhow::anyhow!(e))?;
    let vocab_size = model_config.vocab_size;

    // ANE projection kernels scale linearly with seq_len (IOSurface dimensions).
    // The O(seq²) attention is decomposed to CPU BLAS, so there's no hard cap,
    // but attention backward cost is quadratic — use a tight seq_len that fits
    // the actual data rather than the model's max_position_embeddings.
    //
    // Strategy: use dataset p95 length (rounded up to next power of 2, capped
    // at model max and 4096) to minimize padding waste while covering most samples.
    let model_max_seq = config_json
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(2048);

    let max_seq_len = {
        // Compute p95 from dataset sample lengths
        let mut lengths: Vec<usize> = train_dataset
            .samples()
            .iter()
            .map(|s| s.input_ids.len())
            .collect();
        lengths.sort_unstable();
        let p95_idx = (lengths.len() as f64 * 0.95) as usize;
        let p95 = lengths.get(p95_idx).copied().unwrap_or(512);

        // Round up to next power of 2 for IOSurface alignment
        let rounded = p95.next_power_of_two().max(64);

        // Apply caps: user-specified max_seq_len, model max, and 4096 upper bound
        let user_max = if full_config.training.max_seq_len > 0 {
            full_config.training.max_seq_len
        } else {
            4096
        };
        let capped = rounded.min(user_max).min(model_max_seq).min(4096);

        tracing::info!(
            dataset_p95 = p95,
            rounded = rounded,
            model_max = model_max_seq,
            selected = capped,
            "ANE seq_len: auto-selected from dataset p95"
        );
        capped
    };

    // -----------------------------------------------------------------------
    // Convert the already-tokenized dataset to ANE batch format.
    // The dataset was loaded and tokenized once in the main pipeline —
    // no duplicate resolution, download, or tokenization.
    // Step 1: collect all u32 token IDs for VocabMap construction.
    // Step 2: build VocabMap (maps full vocab → compact u16 range).
    // Step 3: remap tokens and build u16 batches.
    // This correctly handles vocab > 65536 (e.g. Qwen3 @ 151936).
    let gradient_accumulation_steps = full_config.training.gradient_accumulation_steps;
    let num_epochs = full_config.training.num_epochs;

    // Collect all u32 token IDs for VocabMap
    let mut all_token_ids: Vec<u32> = Vec::new();
    // Also collect the (input, target) pairs as u32 for later remapping, with
    // which targets count toward the loss.
    let mut pairs_u32: Vec<(Vec<u32>, Vec<u32>, Vec<bool>)> = Vec::new();
    // ANE kernels require all sequences to be EXACTLY max_seq_len tokens
    // (baked into IOSurface dimensions). Pad short sequences, truncate long ones.
    let pad_token = 0u32; // Pad token ID (will be compacted by VocabMap)
    for sample in train_dataset.samples() {
        let ids = &sample.input_ids;
        if ids.len() < 2 {
            continue;
        }
        // Build input/target of exactly max_seq_len
        let mut input = Vec::with_capacity(max_seq_len);
        let mut target = Vec::with_capacity(max_seq_len);
        let usable = ids.len().min(max_seq_len + 1);
        input.extend_from_slice(&ids[..usable - 1]);
        target.extend_from_slice(&ids[1..usable]);
        // Target t predicts ids[t + 1]. It counts unless the dataset masks
        // that token (label -100, a prompt token) or it's padding. Padding
        // used to count, so most of a short example's loss was predicting
        // the pad token after the pad token.
        let mut counted: Vec<bool> = (1..usable)
            .map(|i| {
                sample
                    .labels
                    .as_ref()
                    .is_none_or(|labels| labels.get(i).is_none_or(|&l| l != -100))
            })
            .collect();
        if !counted.contains(&true) {
            continue;
        }
        // Pad to exact seq_len
        while input.len() < max_seq_len {
            input.push(pad_token);
            target.push(pad_token);
            counted.push(false);
        }
        all_token_ids.extend_from_slice(&input);
        all_token_ids.extend_from_slice(&target);
        pairs_u32.push((input, target, counted));
    }

    if pairs_u32.is_empty() {
        anyhow::bail!("No training examples after tokenization");
    }

    // Build VocabMap from u32 IDs (correct for large vocabs)
    let vocab_map = VocabMap::from_token_ids(&all_token_ids, vocab_size);
    drop(all_token_ids); // free memory
    tracing::info!(
        compact_vocab = vocab_map.compact_vocab,
        full_vocab = vocab_size,
        "Vocab compaction ready"
    );

    // Remap to compact u16 and build batches
    let mut batches: Vec<Vec<(Vec<u16>, Vec<u16>)>> = Vec::new();
    let mut current_batch: Vec<(Vec<u16>, Vec<u16>)> = Vec::new();
    for (input_u32, target_u32, counted) in &pairs_u32 {
        let input = vocab_map.remap_u32(input_u32);
        let mut target = vocab_map.remap_u32(target_u32);
        for (t, &counts) in target.iter_mut().zip(counted) {
            if !counts {
                *t = crate::IGNORE_TARGET;
            }
        }
        current_batch.push((input, target));

        if current_batch.len() >= gradient_accumulation_steps.max(1) {
            batches.push(std::mem::take(&mut current_batch));
        }
    }
    if !current_batch.is_empty() {
        batches.push(current_batch);
    }
    drop(pairs_u32);

    let total_batches = batches.len() * num_epochs;
    tracing::info!(
        examples = train_dataset.len(),
        batches = batches.len(),
        epochs = num_epochs,
        total_steps = total_batches,
        "Prepared ANE training data"
    );

    // -----------------------------------------------------------------------
    // Build ANE trainer config — wire all applicable training hyperparams
    // -----------------------------------------------------------------------
    let trainer_config = DynamicAneTrainerConfig {
        seq_len: max_seq_len,
        // Full-parameter training wants about a tenth of LoRA's learning
        // rate: the usual recipe is 2e-5 for full fine-tuning against 2e-4
        // for LoRA, and published full SFT of models this size runs at 1e-5
        // to 2e-5. A LoRA rate here would diverge, so the rate is capped at
        // 2e-5 (the GUI's ANE default); a lower one is kept as given.
        learning_rate: {
            let user_lr = full_config.training.learning_rate as f32;
            let max_full_param_lr = 2e-5;
            if user_lr > max_full_param_lr {
                tracing::info!(
                    user_lr = format!("{:.1e}", user_lr),
                    capped = format!("{:.1e}", max_full_param_lr),
                    "LR capped for full-parameter ANE training (LoRA defaults are too high)"
                );
                max_full_param_lr
            } else {
                user_lr
            }
        },
        accum_steps: gradient_accumulation_steps.max(1),
        warmup_steps: pmetal_core::warmup_steps_for(
            &full_config.training,
            full_config
                .training
                .max_steps
                .map(|m| m.min(total_batches))
                .unwrap_or(total_batches),
        ),
        gradient_clip_norm: full_config.training.max_grad_norm as f32,
        loss_scale: config.dispatch.loss_scale,
        embedding_lr: full_config
            .training
            .embedding_learning_rate
            .map(|v| v as f32),
        weight_decay: full_config.training.weight_decay as f32,
        ..model_config
    };

    // Ensure output directory exists
    std::fs::create_dir_all(output_dir)?;

    // Log every step for ANE training — each step is expensive (seconds, not ms)
    // so per-step visibility is critical for monitoring.
    let log_every = 1;
    let save_every = full_config.training.save_steps;

    let effective_max_steps = full_config
        .training
        .max_steps
        .map(|m| m.min(total_batches))
        .unwrap_or(total_batches);
    let loop_config = AneTrainingLoopConfig {
        trainer: trainer_config,
        num_batches: total_batches,
        max_steps: effective_max_steps,
        log_every,
        save_every,
        output_dir: PathBuf::from(output_dir),
    };

    let mut training_loop = AneTrainingLoop::new(loop_config);

    // -----------------------------------------------------------------------
    // Load model weights
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::LoadingModel);
    tokio::task::yield_now().await;
    tracing::info!("Loading model weights for ANE training...");
    training_loop.load_weights_safetensors(model_path)?;

    // Install the VocabMap built during batch construction (already logged above)
    training_loop.install_vocab_map(vocab_map);

    // -----------------------------------------------------------------------
    // Compile ANE kernels
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::CompilingAneKernels);
    tokio::task::yield_now().await;
    tracing::info!("Compiling dynamic ANE kernels (one-time)...");
    training_loop.compile_kernels()?;

    // -----------------------------------------------------------------------
    // Wire callbacks: metrics JSONL + user-provided callbacks
    // NOTE: Don't call on_train_start() — AneTrainingLoop::train() calls it
    // on all callbacks internally.
    // -----------------------------------------------------------------------
    if let Some(ref metrics_str) = config.log_metrics {
        // Relative to the output directory, as everywhere else.
        let metrics_path = pmetal_core::paths::resolve_in(Path::new(output_dir), metrics_str);
        if let Ok(cb) = crate::MetricsJsonCallback::new(&metrics_path) {
            let cb = cb
                .with_run_name(format!("ane-{}", config.model_id.replace('/', "-")))
                .with_config(serde_json::json!({
                    "model": config.model_id,
                    "backend": "ane",
                    "learning_rate": full_config.training.learning_rate,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "epochs": num_epochs,
                    "max_seq_len": max_seq_len,
                }));
            training_loop.add_callback(Box::new(cb));
        }
    }

    // Wire user-provided callbacks (cancel, GUI metrics) into the ANE loop.
    // Remember how many metrics callbacks precede them so we can hand the user
    // callbacks back intact if ANE training fails and falls back to GPU.
    let metrics_cb_count = training_loop.callback_count();
    if let Some(cbs) = extra_callbacks.take() {
        for cb in cbs {
            training_loop.add_callback(cb);
        }
    }

    // -----------------------------------------------------------------------
    // Train
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::Training);
    tokio::task::yield_now().await;

    let state = match training_loop.train_epochs(&batches, num_epochs) {
        Ok(state) => state,
        Err(err) => {
            let mut drained = training_loop.take_callbacks();
            if drained.len() > metrics_cb_count {
                *extra_callbacks = Some(drained.split_off(metrics_cb_count));
            }
            return Err(err.into());
        }
    };
    let final_loss = state.loss;
    let total_tokens_processed = state.tokens_processed;
    tracing::info!(
        loss = format!("{:.4}", state.loss),
        tokens = state.tokens_processed,
        tok_per_sec = format!("{:.1}", state.tokens_per_sec()),
        "ANE epochs complete"
    );

    tracing::info!("ANE training complete");

    // The ANE trains every weight, so the result is a whole model: the
    // trained weights next to the base model's config and tokenizer. It used
    // to be thrown away.
    emit_phase(phase_cb, TrainingPhase::SavingWeights);
    let output = PathBuf::from(output_dir);
    let source_dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(Path::new("."))
    };
    pmetal_merge::copy_side_files(source_dir, &output)?;
    pmetal_merge::patch_config_dtype(&output, pmetal_merge::Dtype::Float32)?;
    let weights_path = output.join("model.safetensors");
    training_loop.save_model(&weights_path)?;
    tracing::info!(path = %weights_path.display(), "Saved ANE-trained model");

    tracing::info!(
        final_loss,
        steps = state.step,
        tokens = total_tokens_processed,
        output = output_dir,
        "Training complete"
    );

    Ok(TrainingResult {
        final_loss,
        total_steps: state.step,
        total_tokens: total_tokens_processed,
        output_dir: output,
        lora_weights_path: weights_path,
        next_steps: vec![format!(
            "Inference:  pmetal infer -m {output_dir} -p \"Your prompt\""
        )],
    })
}
