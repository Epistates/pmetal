//! LoRA, QLoRA, and streamed LoRA execution paths.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// LoRA training path, with the base packed for QLoRA when asked
// ---------------------------------------------------------------------------

/// The base-packing config `--quantization` asks for, if any.
pub(super) fn qlora_config(config: &TrainingJobConfig) -> Option<QLoraConfig> {
    let qlora = config.qlora.as_ref()?;
    let scheme = match qlora.scheme {
        QuantizationScheme::None => return None,
        QuantizationScheme::Nf4 => QLoraScheme::Nf4,
        QuantizationScheme::Fp4 => QLoraScheme::Fp4,
        QuantizationScheme::Mxfp4 => QLoraScheme::Mxfp4,
        QuantizationScheme::Int8 => QLoraScheme::Int8,
    };
    Some(QLoraConfig {
        scheme,
        group_size: qlora.block_size as i32,
        double_quant: qlora.double_quant,
    })
}

pub(super) struct RunManifestInput<'a> {
    pub(super) output_dir: &'a Path,
    pub(super) model_id: &'a str,
    pub(super) model_path: &'a Path,
    pub(super) method: &'a str,
    pub(super) quantization: Option<String>,
    pub(super) qat_scheme: Option<String>,
    pub(super) train_path: &'a Path,
    pub(super) train_samples: usize,
    pub(super) eval_path: Option<&'a Path>,
    pub(super) eval_samples: Option<usize>,
    pub(super) full_config: &'a FullTrainingConfig,
    pub(super) lora_r: Option<usize>,
    pub(super) lora_alpha: Option<f32>,
    pub(super) gradient_checkpointing: bool,
    pub(super) cut_cross_entropy: bool,
    pub(super) auto_fit: bool,
    pub(super) seed: u64,
    pub(super) total_steps: usize,
    pub(super) total_tokens: usize,
    pub(super) final_loss: f64,
    pub(super) elapsed_secs: f64,
    pub(super) peak_memory_bytes: Option<usize>,
    pub(super) weights_path: &'a Path,
}

pub(super) fn write_run_manifest(input: RunManifestInput<'_>) {
    let manifest = crate::run_manifest::RunManifest {
        schema_version: crate::run_manifest::MANIFEST_SCHEMA_VERSION,
        pmetal_version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        hardware: crate::run_manifest::HardwareManifest::detect(),
        model: crate::run_manifest::build_model_manifest(
            input.model_id,
            input.model_path,
            input.method,
            input.quantization,
            input.qat_scheme,
        ),
        dataset: crate::run_manifest::build_dataset_manifest(
            input.train_path,
            input.train_samples,
            input.eval_path,
            input.eval_samples,
        ),
        hyperparameters: crate::run_manifest::HyperparametersManifest {
            batch_size: input.full_config.training.batch_size,
            gradient_accumulation_steps: input.full_config.training.gradient_accumulation_steps,
            max_seq_len: input.full_config.training.max_seq_len,
            learning_rate: input.full_config.training.learning_rate,
            num_epochs: input.full_config.training.num_epochs,
            optimizer: format!("{:?}", input.full_config.training.optimizer).to_lowercase(),
            lora_r: input.lora_r,
            lora_alpha: input.lora_alpha,
            gradient_checkpointing: input.gradient_checkpointing,
            cut_cross_entropy: input.cut_cross_entropy,
            auto_fit: input.auto_fit,
            seed: input.seed,
        },
        results: crate::run_manifest::ResultsManifest {
            total_steps: input.total_steps,
            total_tokens: input.total_tokens,
            final_loss: input.final_loss,
            elapsed_secs: input.elapsed_secs,
            tokens_per_sec: input.total_tokens as f64 / input.elapsed_secs,
            peak_memory_bytes: input.peak_memory_bytes,
            weights_path: input.weights_path.display().to_string(),
        },
    };
    manifest.write_or_warn(input.output_dir);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_lora_path(
    config: &TrainingJobConfig,
    full_config: &FullTrainingConfig,
    model_path: &Path,
    mut training_loop_config: TrainingLoopConfig,
    train_dataset: TrainingDataset,
    eval_dataset: Option<TrainingDataset>,
    checkpoint_manager: &CheckpointManager,
    metrics_callback: &mut Option<Box<dyn TrainingCallback>>,
    extra_callbacks: &mut Option<Vec<Box<dyn TrainingCallback>>>,
    output_dir: &str,
    phase_cb: Option<&dyn PhaseCallback>,
    has_metrics_cb: bool,
    distributed_sync: DistributedSyncOption,
) -> anyhow::Result<(f64, usize, usize, bool, f64)> {
    let full = config.full.as_ref();
    tracing::info!(
        "Initializing {} model with auto-detected architecture...",
        if full.is_some() {
            "full fine-tune"
        } else {
            "LoRA"
        }
    );

    let qlora = qlora_config(config);
    let mut model = match (WeightFormat::detect(model_path), qlora) {
        _ if full.is_some() => DynamicLoraModel::from_pretrained_full(
            model_path,
            pmetal_lora::FullFineTune {
                freeze_embeddings: full.is_some_and(|f| f.freeze_embeddings),
            },
        )?,
        (Some(WeightFormat::Gguf), Some(_)) => anyhow::bail!(
            "--quantization packs a safetensors checkpoint for QLoRA; a GGUF file is \
             already quantized in its own format. Train LoRA on it without --quantization, \
             or point at the safetensors checkpoint."
        ),
        (Some(WeightFormat::Gguf), None) => {
            tracing::info!("Detected GGUF format, loading with dequantization...");
            DynamicLoraModel::from_gguf(model_path, config.lora.clone())?
        }
        (_, Some(qlora)) => {
            if qlora.scheme == QLoraScheme::Fp4 && qlora.group_size != 64 {
                tracing::warn!(
                    "--quant-block-size {} is ignored for fp4: NVFP4's block is 16",
                    qlora.group_size
                );
            } else if qlora.scheme == QLoraScheme::Mxfp4
                && qlora.group_size != 64
                && qlora.group_size != 32
            {
                tracing::warn!(
                    "--quant-block-size {} is ignored for mxfp4: MXFP4's block is 32",
                    qlora.group_size
                );
            }
            let (model, packed) = DynamicLoraModel::from_pretrained_quantized(
                model_path,
                config.lora.clone(),
                &qlora,
            )?;
            let mb = |bytes: usize| bytes as f64 / 1_000_000.0;
            tracing::info!(
                "QLoRA: {} projections packed as {}{}, {:.1} MB -> {:.1} MB",
                packed.packed,
                qlora.scheme,
                if qlora.double_quant {
                    " with double quantization"
                } else {
                    ""
                },
                mb(packed.dense_bytes),
                mb(packed.packed_bytes),
            );
            for (path, reason) in &packed.kept {
                tracing::debug!("QLoRA kept {path} as loaded: {reason}");
            }
            model
        }
        (_, None) => DynamicLoraModel::from_pretrained(model_path, config.lora.clone())?,
    };
    tracing::info!(
        "Loaded {} model {}",
        model.architecture_name(),
        if full.is_some() {
            "for a full fine-tune"
        } else {
            "with LoRA adapters"
        }
    );

    // A full fine-tune's result is a whole model written in the checkpoint's own
    // layout. Whether it can be is known now, not after the run.
    let save_plan = match full {
        Some(_) => Some(full_finetune::plan_for_model(
            model_path,
            &model.flatten_params(),
        )?),
        None => None,
    };

    // GDN resource guard
    if model.architecture_name() == "Qwen3Next" && full_config.training.max_seq_len > 512 {
        tracing::warn!(
            "Qwen3.5 (GDN) training with max_seq_len={} may exceed Metal resource limits (499K buffers). \
             Recommended: --max-seq-len 512 or lower.",
            full_config.training.max_seq_len
        );
    }

    tracing::info!(
        "Trainable parameters: {}",
        format_param_count(model.num_trainable_params())
    );
    pmetal_runtime::memory::log_memory_stats();

    let effective_grad_ckpt = if config.dispatch.gradient_checkpointing {
        let enabled = if model.supports_gradient_checkpointing() {
            model.enable_gradient_checkpointing(config.dispatch.gradient_checkpointing_layers);
            tracing::info!(
                "Gradient checkpointing enabled ({} layers per block)",
                config.dispatch.gradient_checkpointing_layers
            );
            true
        } else {
            tracing::warn!(
                "Gradient checkpointing requested but not supported by {} architecture.",
                model.architecture_name()
            );
            false
        };
        // The model has already handled the capability check above. Do not let
        // the TrainingLoop re-apply or re-log this setting.
        training_loop_config.gradient_checkpointing = false;
        enabled
    } else {
        false
    };

    if let Some(ref qat) = config.qat {
        let qat_cfg =
            pmetal_lora::QatConfig::from_name(&qat.scheme, qat.group_size, qat.delay_fraction)?;
        let start_enabled = qat.delay_fraction <= 0.0;
        let report = model.attach_qat(&qat_cfg, start_enabled);
        tracing::info!(
            "QAT: attached {} ({:.2} bpw) to {} projections ({} skipped, {})",
            report.scheme_name,
            report.bits_per_weight,
            report.attached_layers,
            report.skipped_layers,
            if start_enabled {
                "active from step 0".to_string()
            } else {
                format!("delayed until {:.0}% of steps", qat.delay_fraction * 100.0)
            }
        );
        if !start_enabled {
            training_loop_config.qat_delay_fraction = Some(qat.delay_fraction);
        }
    }

    let mut training_loop = TrainingLoop::new(training_loop_config)?;
    attach_distributed_sync(&mut training_loop, distributed_sync);

    if let Some(cb) = metrics_callback.take() {
        training_loop.add_callback(cb);
    }
    if let Some(callbacks) = extra_callbacks.take() {
        for callback in callbacks {
            training_loop.add_callback(callback);
        }
    }

    {
        let mut adaptive_config = AdaptiveLrConfig::for_lora();
        // Rolling back from a divergence means holding a copy of the best
        // weights, which for a full fine-tune is a second copy of the model.
        if config.dispatch.no_adaptive_lr || full.is_some() {
            adaptive_config.enabled = false;
        }
        let control_file = pmetal_core::lr_control_path(std::path::Path::new(output_dir));
        training_loop.enable_adaptive_lr_with_control(adaptive_config, control_file);
        if full.is_none() {
            training_loop
                .set_snapshot_persist_dir(checkpoint_manager.checkpoint_dir().to_path_buf());
        }
    }

    if config.resume && !training_loop.resume_from(&mut model, checkpoint_manager)? {
        tracing::info!("No checkpoint found, starting fresh");
    }

    tracing::info!(
        "Starting {} training...",
        if full.is_some() {
            "full fine-tune"
        } else {
            "LoRA"
        }
    );
    emit_phase(phase_cb, TrainingPhase::Training);

    // Notify all callbacks that training is starting (TrainingLoop doesn't do this)
    for cb in &mut training_loop.callbacks {
        cb.on_train_start();
    }

    let train_start = std::time::Instant::now();
    training_loop.run(
        &mut model,
        train_dataset,
        eval_dataset,
        Some(checkpoint_manager),
    )?;
    let train_elapsed_secs = train_start.elapsed().as_secs_f64();

    match &save_plan {
        Some(plan) => {
            let weights = full_finetune::save_full_model(
                &model.flatten_params(),
                plan,
                model_path,
                Path::new(output_dir),
            )?;
            tracing::info!("Saved the fine-tuned model to {}", weights.display());
        }
        None => {
            save_adapter(
                &model,
                Path::new(output_dir),
                &config.lora,
                Some(&full_config.model.model_id),
            )?;
        }
    }

    // Recover the metrics callback (always inserted first) for finalization.
    // Only recover if we actually created one — don't grab a user callback by mistake.
    if has_metrics_cb && metrics_callback.is_none() {
        let mut cbs = training_loop.take_callbacks();
        if !cbs.is_empty() {
            *metrics_callback = Some(cbs.remove(0));
        }
    }

    Ok((
        training_loop.current_loss(),
        training_loop.current_step(),
        training_loop.total_tokens(),
        effective_grad_ckpt,
        train_elapsed_secs,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_streamed_lora_path(
    config: &TrainingJobConfig,
    full_config: &FullTrainingConfig,
    model_path: &Path,
    training_loop_config: TrainingLoopConfig,
    train_dataset: TrainingDataset,
    metrics_callback: &mut Option<Box<dyn TrainingCallback>>,
    extra_callbacks: &mut Option<Vec<Box<dyn TrainingCallback>>>,
    output_dir: &str,
    phase_cb: Option<&dyn PhaseCallback>,
    has_metrics_cb: bool,
) -> anyhow::Result<(f64, usize, usize, bool, f64)> {
    use pmetal_runtime::compat::optimizers::{AdamWBuilder, Optimizer};

    let source =
        crate::streamed_lora::SafetensorsDecoderSource::open(model_path, config.lora.scaling())
            .map_err(|e| anyhow::anyhow!("Failed to open streamed safetensors source: {e}"))?;

    let non_layer = source
        .streamer()
        .load_non_layer_tensors(&[
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "embed_tokens.weight",
            "norm.weight",
        ])
        .map_err(|e| anyhow::anyhow!("Failed to load streamed embedding/norm weights: {e}"))?;

    let embed_w = non_layer
        .get("model.embed_tokens.weight")
        .or_else(|| non_layer.get("embed_tokens.weight"))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("streamed checkpoint missing embed_tokens.weight"))?;
    let norm_w = non_layer
        .get("model.norm.weight")
        .or_else(|| non_layer.get("norm.weight"))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("streamed checkpoint missing norm.weight"))?;
    let lm_head_w = non_layer
        .get("lm_head.weight")
        .cloned()
        .unwrap_or_else(|| embed_w.clone());

    let rms_norm_eps = source.geometry().rms_norm_eps;
    let num_layers = source.streamer().num_layers();
    let rank = (config.lora.r as i32).max(1);
    let adapters = source
        .init_layer_adapters(rank, &config.lora.target_modules)
        .map_err(|e| anyhow::anyhow!("Failed to initialize streamed LoRA adapters: {e}"))?;
    let mut trainer = crate::streamed_lora::StreamedLoraTrainer::new(source, adapters)
        .map_err(|e| anyhow::anyhow!("Failed to construct StreamedLoraTrainer: {e}"))?;

    let lr = full_config.training.learning_rate as f32;
    let wd = full_config.training.weight_decay as f32;
    let mut optimizers = (0..num_layers)
        .map(|_| {
            AdamWBuilder::new(lr)
                .weight_decay(wd)
                .build()
                .map_err(|e| anyhow::anyhow!("AdamW build failed: {e}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut dataloader =
        pmetal_data::DataLoader::new(train_dataset, training_loop_config.dataloader.clone(), None);
    let max_steps = full_config.training.max_steps;
    let num_epochs = full_config.training.num_epochs.max(1);
    let logging_steps = full_config.training.logging_steps.max(1);

    let mut all_callbacks: Vec<Box<dyn TrainingCallback>> = Vec::new();
    if let Some(cb) = metrics_callback.take() {
        all_callbacks.push(cb);
    }
    if let Some(extras) = extra_callbacks.take() {
        all_callbacks.extend(extras);
    }

    emit_phase(phase_cb, TrainingPhase::Training);
    for cb in &mut all_callbacks {
        cb.on_train_start();
    }

    let train_start = std::time::Instant::now();
    let mut step = 0usize;
    let mut total_tokens = 0usize;
    let mut last_loss = 0.0f64;

    'epochs: for epoch in 0..num_epochs {
        dataloader.reset(Some(config.seed + epoch as u64));
        while let Some(batch) = dataloader
            .try_next_batch()
            .map_err(|e| anyhow::anyhow!("DataLoader failed: {e}"))?
        {
            if max_steps.is_some_and(|m| step >= m) {
                break 'epochs;
            }
            if all_callbacks.iter().any(|cb| cb.should_stop()) {
                break 'epochs;
            }
            let step_t0 = std::time::Instant::now();
            let batch_tokens = batch.input_ids.size();
            let input_hidden = embed_w.take_axis(&batch.input_ids, 0);
            input_hidden.eval();
            let labels = batch.labels;

            let stats = trainer
                .step(
                    &input_hidden,
                    |hidden_out| {
                        let normed = pmetal_runtime::compat::fast::rms_norm(
                            hidden_out,
                            &norm_w,
                            rms_norm_eps,
                        );
                        let logits = normed.matmul(&lm_head_w.t());
                        pmetal_runtime::training::causal_lm_loss(
                            &logits,
                            &labels,
                            pmetal_data::IGNORE_INDEX as i32,
                        )
                    },
                    |layer_idx, params, grads| {
                        for (k, g) in grads {
                            if let Some(p) = params.get_mut(&k) {
                                optimizers[layer_idx].update_single(&k, &g, p)?;
                                p.eval();
                            }
                        }
                        Ok(())
                    },
                )
                .map_err(|e| anyhow::anyhow!("StreamedLoraTrainer step {step} failed: {e}"))?;

            step += 1;
            total_tokens += batch_tokens;
            last_loss = stats.loss as f64;
            let step_secs = step_t0.elapsed().as_secs_f64().max(1e-6);
            let tok_s = batch_tokens as f64 / step_secs;
            if step % logging_steps == 0 || step == 1 {
                tracing::info!(
                    step,
                    loss = last_loss,
                    tokens_per_s = tok_s,
                    layers_streamed = stats.layers_streamed,
                    "streamed-lora step"
                );
            }
            let mut metrics = pmetal_core::StepMetrics::default();
            metrics.step = step;
            metrics.epoch = epoch;
            metrics.total_epochs = num_epochs;
            metrics.loss = last_loss;
            metrics.lr = full_config.training.learning_rate;
            metrics.tok_sec = tok_s;
            metrics.tokens = batch_tokens;
            for cb in &mut all_callbacks {
                cb.on_step_end_with_metrics(&metrics);
            }
        }
    }

    let train_elapsed_secs = train_start.elapsed().as_secs_f64();

    // Save PEFT-compatible adapter_model.safetensors + adapter_config.json.
    let out_path = Path::new(output_dir);
    std::fs::create_dir_all(out_path)?;
    let mut flat_peft = std::collections::HashMap::new();
    let mut target_set = std::collections::BTreeSet::new();
    for (layer_idx, layer_map) in trainer.adapters().iter().enumerate() {
        for (k, arr) in layer_map {
            let Some((proj, side)) = k.rsplit_once('.') else {
                continue;
            };
            target_set.insert(proj.to_string());
            let submod = match proj {
                "q_proj" | "k_proj" | "v_proj" | "o_proj" => "self_attn",
                _ => "mlp",
            };
            let peft_side = if side == "lora_a" { "lora_A" } else { "lora_B" };
            let peft_key = format!(
                "base_model.model.model.layers.{layer_idx}.{submod}.{proj}.{peft_side}.weight"
            );
            flat_peft.insert(peft_key, arr.clone());
        }
    }
    let weights_path = out_path.join(pmetal_lora::peft::ADAPTER_WEIGHTS);
    pmetal_lora::save_safetensors_map(&weights_path, &flat_peft)?;
    let target_list: Vec<String> = target_set.into_iter().collect();
    pmetal_lora::peft::write_adapter_config(
        out_path,
        &config.lora,
        &target_list,
        Some(&full_config.model.model_id),
    )?;
    tracing::info!("Saved streamed LoRA adapter to {}", out_path.display());

    if has_metrics_cb && metrics_callback.is_none() && !all_callbacks.is_empty() {
        *metrics_callback = Some(all_callbacks.remove(0));
    }

    Ok((last_loss, step, total_tokens, true, train_elapsed_secs))
}
