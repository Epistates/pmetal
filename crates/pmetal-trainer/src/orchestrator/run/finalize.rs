//! Metrics callback setup and post-training finalization (manifest & result).

#[allow(unused_imports)]
use super::super::*;

type MetricsCallbackResult = (Option<PathBuf>, bool, Option<Box<dyn TrainingCallback>>);

/// Resolve the metrics path and construct `MetricsJsonCallback` after any ANE attempt.
pub(super) fn create_metrics_callback(
    config: &TrainingJobConfig,
    full_config: &FullTrainingConfig,
    output_dir: &str,
) -> anyhow::Result<MetricsCallbackResult> {
    // -----------------------------------------------------------------------
    // Phase 7: Resolve metrics path (absolute, using canonicalized output_dir)
    // Actual MetricsJsonCallback creation is deferred to AFTER ANE attempt
    // to avoid truncating the metrics file if ANE writes to it first.
    // -----------------------------------------------------------------------
    let metrics_path_resolved = config
        .log_metrics
        .as_ref()
        .map(|metrics_path| pmetal_core::paths::resolve_in(Path::new(output_dir), metrics_path));
    let has_metrics_cb = metrics_path_resolved.is_some();
    let metrics_callback: Option<Box<dyn TrainingCallback>> = if let Some(ref path) =
        metrics_path_resolved
    {
        // Create the metrics callback NOW (after ANE attempt).
        // This truncates the file — safe because ANE either succeeded
        // (and we returned early) or failed (and its partial metrics are stale).
        let callback = MetricsJsonCallback::new(path)?
            .with_run_name(format!(
                "{}-{}",
                full_config.model.model_id.replace('/', "-"),
                chrono::Utc::now().format("%Y%m%d-%H%M%S")
            ))
            .with_config(serde_json::json!({
                "model": full_config.model.model_id,
                "lora_r": config.lora.r,
                "learning_rate": full_config.training.learning_rate,
                "batch_size": full_config.training.batch_size,
                "epochs": full_config.training.num_epochs,
                "max_seq_len": full_config.training.max_seq_len,
                "gradient_accumulation_steps": full_config.training.gradient_accumulation_steps,
                "gradient_checkpointing": config.dispatch.gradient_checkpointing,
                "quantization": format!("{:?}", config.qlora.as_ref().map(|q| q.scheme).unwrap_or_default()),
            }));
        Some(Box::new(callback) as Box<dyn TrainingCallback>)
    } else {
        None
    };
    Ok((metrics_path_resolved, has_metrics_cb, metrics_callback))
}

/// Inputs for [`finalize_training`].
pub(super) struct FinalizeInput<'a> {
    pub config: &'a TrainingJobConfig,
    pub full_config: &'a FullTrainingConfig,
    pub output_dir: String,
    pub model_path: PathBuf,
    pub dataset_path_resolved: PathBuf,
    pub train_samples: usize,
    pub eval_path_resolved: Option<PathBuf>,
    pub eval_samples: Option<usize>,
    pub metrics_path_resolved: Option<PathBuf>,
    pub metrics_callback: Option<Box<dyn TrainingCallback>>,
    pub phase_cb: Option<&'a dyn PhaseCallback>,
    pub run_start: std::time::Instant,
    pub final_loss: f64,
    pub final_step: usize,
    pub total_tokens: usize,
    pub effective_grad_ckpt: bool,
    pub train_elapsed_secs: f64,
}

/// Finalize metrics callback, write atomic `run_manifest.json`, and build `TrainingResult`.
pub(super) fn finalize_training(input: FinalizeInput<'_>) -> anyhow::Result<TrainingResult> {
    let FinalizeInput {
        config,
        full_config,
        output_dir,
        model_path,
        dataset_path_resolved,
        train_samples,
        eval_path_resolved,
        eval_samples,
        metrics_path_resolved,
        mut metrics_callback,
        phase_cb,
        run_start,
        final_loss,
        final_step,
        total_tokens,
        effective_grad_ckpt,
        train_elapsed_secs,
    } = input;

    // -----------------------------------------------------------------------
    // Phase 10: Finalize
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::SavingWeights);

    // Finalize metrics callback
    if let Some(ref mut callback) = metrics_callback {
        let mut eval = pmetal_core::EvalMetrics::default();
        eval.loss = final_loss;
        eval.perplexity = final_loss.exp();
        eval.custom
            .insert("total_tokens".to_string(), total_tokens as f64);
        eval.custom
            .insert("total_steps".to_string(), final_step as f64);
        callback.on_epoch_end(full_config.training.num_epochs.saturating_sub(1), &eval);
        callback.on_train_end();
        if let Some(ref path) = metrics_path_resolved {
            tracing::info!("Metrics saved to {:?}", path);
        }
    }

    tracing::info!(
        final_loss,
        steps = final_step,
        tokens = total_tokens,
        output = output_dir,
        "Training complete"
    );
    let next_steps = if config.full.is_some() {
        vec![
            format!("Inference:  pmetal infer -m {output_dir} -p \"Your prompt\""),
            format!("Serve:      pmetal serve -m {output_dir}"),
        ]
    } else {
        let adapter = format!("{output_dir}/{}", pmetal_lora::peft::ADAPTER_WEIGHTS);
        let model = &full_config.model.model_id;
        vec![
            format!("Inference:  pmetal infer -m {model} --lora {adapter} -p \"Your prompt\""),
            format!("Quantize:   pmetal quantize -m {model} --lora {adapter} -o model.gguf"),
        ]
    };

    // The trained weights: an adapter, or for a full fine-tune the model itself
    // (a single file, or the index of its shards).
    let lora_weights_path = if config.full.is_some() {
        let single = PathBuf::from(&output_dir).join("model.safetensors");
        if single.exists() {
            single
        } else {
            PathBuf::from(&output_dir).join("model.safetensors.index.json")
        }
    } else {
        PathBuf::from(&output_dir).join(pmetal_lora::peft::ADAPTER_WEIGHTS)
    };

    // Write atomic enterprise run ledger (`run_manifest.json`).
    {
        let _ = &run_start;
        let peak_mem = pmetal_runtime::inline_array::get_peak_memory();
        let method = if config.full.is_some() {
            "full"
        } else if config.qlora.is_some() {
            if full_config.lora.use_dora {
                "qdora"
            } else {
                "qlora"
            }
        } else if full_config.lora.use_dora {
            "dora"
        } else {
            "lora"
        };
        let quantization = config
            .qlora
            .as_ref()
            .filter(|q| !matches!(q.scheme, QuantizationScheme::None))
            .map(|q| format!("{:?}", q.scheme).to_lowercase());
        write_run_manifest(RunManifestInput {
            output_dir: Path::new(&output_dir),
            model_id: &full_config.model.model_id,
            model_path: &model_path,
            method,
            quantization,
            qat_scheme: config.qat.as_ref().map(|q| q.scheme.clone()),
            train_path: &dataset_path_resolved,
            train_samples,
            eval_path: eval_path_resolved.as_deref(),
            eval_samples,
            full_config,
            lora_r: config.full.is_none().then_some(config.lora.r),
            lora_alpha: config.full.is_none().then_some(config.lora.alpha),
            gradient_checkpointing: effective_grad_ckpt,
            cut_cross_entropy: config.dispatch.cut_cross_entropy,
            auto_fit: config.dispatch.auto_fit,
            seed: config.seed,
            total_steps: final_step,
            total_tokens,
            final_loss,
            elapsed_secs: train_elapsed_secs.max(1e-6),
            peak_memory_bytes: (peak_mem > 0).then_some(peak_mem),
            weights_path: &lora_weights_path,
        });
    }

    emit_phase(phase_cb, TrainingPhase::Complete);

    Ok(TrainingResult {
        final_loss,
        total_steps: final_step,
        total_tokens,
        output_dir: PathBuf::from(&output_dir),
        lora_weights_path,
        next_steps,
    })
}
