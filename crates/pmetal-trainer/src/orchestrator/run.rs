//! Main `run_training` orchestrator pipeline.

#[allow(unused_imports)]
use super::*;

/// Run a complete training pipeline.
///
/// All async work (model/dataset download) completes before any runtime
/// arrays are created, avoiding `!Send` issues with `Rc`-based array handles.
pub async fn run_training(
    mut config: TrainingJobConfig,
    phase_cb: Option<&dyn PhaseCallback>,
    callbacks: Vec<Box<dyn TrainingCallback>>,
) -> anyhow::Result<TrainingResult> {
    // Log MLX's default memory configuration for diagnostics.
    // We do NOT override MLX's defaults — it auto-configures based on
    // the Metal device's recommendedMaxWorkingSetSize.
    pmetal_runtime::memory::log_memory_stats();

    // -----------------------------------------------------------------------
    // Phase 1: Load or create YAML configuration and merge with job config
    // -----------------------------------------------------------------------
    let has_config_file = config.config_path.is_some();
    let mut full_config = if let Some(ref path) = config.config_path {
        let loaded = FullTrainingConfig::from_yaml_file(path)?;
        for note in &loaded.notes {
            tracing::warn!("{path}: {note}");
        }
        loaded.config
    } else {
        FullTrainingConfig::default()
    };

    if has_config_file {
        merge_job_overrides_into_full_config(&mut full_config, &config);
    } else {
        full_config.model.model_id = config.model_id.clone();
        full_config.dataset.dataset_id = config.dataset.clone();
        full_config.lora = config.lora.clone();
        full_config.training = config.training.clone();
    }

    // The merged config is what runs: a file that was valid alone can still
    // contradict the command line (a warmup ratio against `--warmup-steps`).
    full_config.validate()?;

    // Validate required fields after the YAML file has had a chance to provide them.
    if full_config.model.model_id.is_empty() {
        anyhow::bail!("A model is required. Specify --model <model_id> or set model_id in config.");
    }
    if full_config.dataset.dataset_id.is_empty() {
        anyhow::bail!("A dataset is required. Specify --dataset <path> or set dataset in config.");
    }

    let output_candidate = if has_config_file && !config.explicit.is_set("--output") {
        full_config.training.output_dir.clone()
    } else {
        config.output_dir.clone()
    };
    let validated_output = pmetal_core::paths::output_path(&output_candidate, "output directory")?;
    let output_dir = validated_output.to_string_lossy().to_string();
    full_config.training.output_dir = output_dir.clone();

    if !has_config_file || config.explicit.is_set("--seed") {
        full_config.training.seed = config.seed;
    }

    config.model_id = full_config.model.model_id.clone();
    config.dataset = full_config.dataset.dataset_id.clone();
    config.output_dir = output_dir.clone();
    config.lora = full_config.lora.clone();
    config.training = full_config.training.clone();
    config.seed = full_config.training.seed;

    // MLX draws LoRA's A matrices (and dropout masks) from its own random key,
    // separate from the data pipeline's seed. Seed it before anything builds
    // the model, or runs with the same seed start from different weights.
    pmetal_runtime::compat::random::seed(config.seed);

    if has_config_file && !config.explicit.is_set("--no-sequence-packing") {
        config.dispatch.sequence_packing = full_config.training.use_packing;
    }

    // -----------------------------------------------------------------------
    // Phase 2: Resolve model (async — may download from HF)
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::ResolvingModel);
    tokio::task::yield_now().await;
    tracing::info!("Loading model: {}", full_config.model.model_id);
    let model_path = resolve_model_path(&full_config.model.model_id).await?;

    // What this run starts from, beside its results: the terminal UI and the
    // desktop app list an adapter with its base model from it. A resumed run
    // keeps the record of the run it continues.
    let record_dir = Path::new(&output_dir);
    if !(config.resume && TrainingInfo::read(record_dir).is_some()) {
        let method = if config.dispatch.ane {
            "ane"
        } else if config.full.is_some() {
            "full"
        } else {
            match (config.qlora.is_some(), config.lora.use_dora) {
                (false, false) => "lora",
                (true, false) => "qlora",
                (false, true) => "dora",
                (true, true) => "qdora",
            }
        };
        let mut info = TrainingInfo::starting(full_config.model.model_id.clone());
        info.base_model_path = Some(model_path.display().to_string());
        info.dataset = Some(full_config.dataset.dataset_id.clone());
        info.method = Some(method.to_string());
        info.write_or_warn(record_dir);
    }

    // -----------------------------------------------------------------------
    // Phase 3: Load model config
    // -----------------------------------------------------------------------
    // Parse config.json as a generic JSON value for architecture-agnostic field extraction.
    // Previous versions parsed as LlamaConfig which crashed for non-Llama models.
    let model_config_path = model_path.join("config.json");
    let model_config_json: Option<serde_json::Value> = if model_config_path.exists() {
        let content = std::fs::read_to_string(&model_config_path)?;
        Some(serde_json::from_str(&content)?)
    } else {
        if WeightFormat::detect(&model_path) != Some(WeightFormat::Gguf) {
            anyhow::bail!(
                "Model config.json not found at {:?}. If using GGUF, pass the .gguf file directly.",
                model_config_path
            );
        }
        None
    };

    if config.full.is_some() {
        if config.qlora.is_some() {
            anyhow::bail!(
                "--full trains the weights themselves, which a quantized base cannot take; \
                 drop --quantization (QLoRA is the quantized way to fine-tune)"
            );
        }
        if config.dispatch.ane {
            anyhow::bail!(
                "--ane already trains every weight of the model on the Neural Engine; use \
                 either --ane or --full"
            );
        }
        if WeightFormat::detect(&model_path) == Some(WeightFormat::Gguf) {
            anyhow::bail!(
                "--full fine-tunes a safetensors checkpoint and saves one; a GGUF file is \
                 quantized. Point at the safetensors checkpoint."
            );
        }
    }

    if config.dispatch.auto_fit {
        if let Some(hw) = crate::planner::HardwareProfile::detect() {
            if let Ok(model_profile) = crate::planner::ModelProfile::from_model_dir(&model_path) {
                let goal = crate::planner::PlanGoal {
                    max_seq_len: (full_config.training.max_seq_len > 0)
                        .then_some(full_config.training.max_seq_len),
                    full_finetune: config.full.is_some(),
                    target_effective_tokens: None,
                };
                let plan = crate::planner::plan_training(&hw, &model_profile, &goal);
                tracing::info!(
                    "Auto-fit planner ({}): mode={:?}, batch={}, grad_accum={}, seq_len={}, cce={}, ckpt={}, packing={}, est_peak={:.1} GiB / {:.1} GiB budget",
                    plan.device_name,
                    plan.mode,
                    plan.batch_size,
                    plan.gradient_accumulation_steps,
                    plan.max_seq_len,
                    plan.cut_cross_entropy,
                    plan.gradient_checkpointing,
                    plan.sequence_packing,
                    plan.estimated_peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    plan.safe_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                for reason in &plan.reasons {
                    tracing::info!("  auto-fit: {reason}");
                }
                if config.qlora.is_none() && config.full.is_none() {
                    if let Some(qname) = plan.mode.quantization_name() {
                        if let Ok(scheme) = qname.parse::<QuantizationScheme>() {
                            config.qlora = Some(QLoraOrchConfig {
                                scheme,
                                block_size: 64,
                                double_quant: plan.mode.double_quant(),
                            });
                        }
                    } else if matches!(plan.mode, crate::planner::PlannedMode::StreamedLora) {
                        if !config.dispatch.stream_layers
                            && crate::streamed_lora::SafetensorsDecoderSource::open(
                                &model_path,
                                config.lora.scaling(),
                            )
                            .is_ok()
                        {
                            tracing::info!(
                                "Auto-fit planner selected StreamedLora (streaming frozen decoder layers from safetensors)"
                            );
                            config.dispatch.stream_layers = true;
                        } else if !config.dispatch.stream_layers {
                            tracing::warn!(
                                "Auto-fit planner recommended StreamedLora (estimated peak exceeds safe UMA budget), \
                                 falling back to NF4 double-quant QLoRA + gradient checkpointing"
                            );
                            config.qlora = Some(QLoraOrchConfig {
                                scheme: QuantizationScheme::Nf4,
                                block_size: 64,
                                double_quant: true,
                            });
                        }
                    }
                }
                // Respect explicit CLI flags when `--auto` is paired with overrides
                // (e.g. `pmetal train --auto --learning-rate 1e-4 --lora-r 32`).
                // Surfaces that build specs via `Explicit::All` still get full planner defaults.
                let allow_auto = |flag: &str| match &config.explicit {
                    Explicit::All => true,
                    Explicit::Only(flags) => !flags.contains(flag),
                };
                if allow_auto("--batch-size") {
                    full_config.training.batch_size = plan.batch_size;
                }
                if allow_auto("--gradient-accumulation-steps") {
                    full_config.training.gradient_accumulation_steps =
                        plan.gradient_accumulation_steps;
                }
                if allow_auto("--max-seq-len") {
                    full_config.training.max_seq_len = plan.max_seq_len;
                }
                if allow_auto("--learning-rate") {
                    full_config.training.learning_rate = plan.learning_rate;
                }
                if allow_auto("--optimizer") {
                    full_config.training.optimizer = plan.optimizer;
                }
                if allow_auto("--lora-r") {
                    full_config.lora.r = plan.lora_r;
                    config.lora.r = plan.lora_r;
                }
                if allow_auto("--lora-alpha") {
                    full_config.lora.alpha = plan.lora_alpha;
                    config.lora.alpha = plan.lora_alpha;
                }
                if allow_auto("--loraplus-lr-ratio") {
                    full_config.lora.loraplus_lr_ratio = plan.loraplus_lr_ratio;
                    config.lora.loraplus_lr_ratio = plan.loraplus_lr_ratio;
                }
                if allow_auto("--cut-cross-entropy") {
                    config.dispatch.cut_cross_entropy = plan.cut_cross_entropy;
                }
                if allow_auto("--no-gradient-checkpointing") {
                    config.dispatch.gradient_checkpointing = plan.gradient_checkpointing;
                }
                if allow_auto("--no-sequence-packing") {
                    config.dispatch.sequence_packing = plan.sequence_packing;
                }
            }
        }
    }

    // Auto-detect max_seq_len if requested (0)
    if full_config.training.max_seq_len == 0 {
        if let Some(ref cfg) = model_config_json {
            let text_cfg = cfg.get("text_config").unwrap_or(cfg);
            // Try common field names across architectures (including nested VLM `text_config`)
            let model_max = text_cfg
                .get("max_position_embeddings")
                .or_else(|| cfg.get("max_position_embeddings"))
                .and_then(|v| v.as_u64())
                .unwrap_or(8192) as usize;
            full_config.training.max_seq_len = model_max.min(8192);
            tracing::info!(
                "Auto-detected max_seq_len: {} (model supports {}, capped at 8192)",
                full_config.training.max_seq_len,
                model_max
            );
        } else {
            full_config.training.max_seq_len = 8192;
            tracing::info!(
                "Defaulting max_seq_len to {} (GGUF or unknown config)",
                full_config.training.max_seq_len
            );
        }
    }

    if let Some(ref cfg) = model_config_json {
        let text_cfg = cfg.get("text_config").unwrap_or(cfg);
        let hidden = text_cfg
            .get("hidden_size")
            .or_else(|| cfg.get("hidden_size"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let layers = text_cfg
            .get("num_hidden_layers")
            .or_else(|| cfg.get("num_hidden_layers"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let heads = text_cfg
            .get("num_attention_heads")
            .or_else(|| cfg.get("num_attention_heads"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        tracing::info!(
            "Model: {} hidden, {} layers, {} heads",
            hidden,
            layers,
            heads
        );
    } else {
        tracing::info!("Model config will be extracted from GGUF metadata");
    }

    // -----------------------------------------------------------------------
    // Phase 5: Load tokenizer + detect chat template
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::LoadingTokenizer);
    tokio::task::yield_now().await;
    tracing::info!("Loading tokenizer...");
    let tokenizer_path = model_path.join("tokenizer.json");
    let tokenizer = if tokenizer_path.exists() {
        Tokenizer::from_model_dir(&model_path)?
    } else {
        anyhow::bail!(
            "Tokenizer not found at {:?}. GGUF models don't bundle a tokenizer — \
             download the source model first with: pmetal download {}",
            tokenizer_path,
            full_config.model.model_id
        );
    };

    let chat_template =
        pmetal_data::chat_templates::detect_chat_template(&model_path, &full_config.model.model_id);

    // -----------------------------------------------------------------------
    // Phase 6: Resolve + tokenize dataset (async for HF download, then sync)
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::ResolvingDataset);
    tokio::task::yield_now().await;
    let dataset_path_resolved = resolve_dataset_path(&full_config.dataset.dataset_id).await?;

    emit_phase(phase_cb, TrainingPhase::TokenizingDataset);
    tokio::task::yield_now().await;
    tracing::info!(
        "Loading training dataset: {}",
        dataset_path_resolved.display()
    );
    let train_dataset = load_dataset(
        &dataset_path_resolved,
        &tokenizer,
        full_config.training.max_seq_len,
        &chat_template,
        config.columns.as_ref(),
    )?;
    tracing::info!("Training dataset loaded: {} samples", train_dataset.len());

    // Log sequence-length statistics
    {
        let stats = train_dataset.compute_statistics(full_config.training.max_seq_len);
        tracing::info!(
            "Dataset: {} samples | lengths: mean={:.0}, median={}, p95={}, p99={}, max={} | truncated: {:.1}%",
            stats.total_samples,
            stats.mean_length,
            stats.median_length,
            stats.p95_length,
            stats.p99_length,
            stats.max_length,
            stats.truncated_pct,
        );
        let warnings = train_dataset.validate_seq_len(full_config.training.max_seq_len);
        for w in &warnings {
            tracing::warn!("{}", w);
        }
    }

    let run_start = std::time::Instant::now();
    let train_samples = train_dataset.len();

    // Load evaluation dataset if provided (supports local paths & HF dataset IDs)
    let (eval_dataset, eval_path_resolved, eval_samples) =
        if let Some(ref eval_path) = config.eval_dataset {
            tracing::info!("Loading evaluation dataset: {}", eval_path);
            let resolved_eval = resolve_dataset_path(eval_path).await?;
            let ds = TrainingDataset::from_jsonl_tokenized(
                &resolved_eval,
                &tokenizer,
                DatasetFormat::Auto,
                full_config.training.max_seq_len,
                Some(&chat_template),
                config.columns.as_ref(),
            )?;
            let count = ds.len();
            tracing::info!("Evaluation dataset loaded: {} samples", count);
            (Some(ds), Some(resolved_eval), Some(count))
        } else {
            (None, None, None)
        };

    // -----------------------------------------------------------------------
    // Phase 7: ANE full-parameter training (if requested and compatible)
    //
    // ANE training uses full model weights (not LoRA adapters). When ANE is
    // requested and the model is compatible (dense transformer, no MoE), we
    // attempt the ANE path first. On failure, fall back to GPU LoRA training.
    // -----------------------------------------------------------------------
    let mut extra_callbacks = Some(callbacks);

    #[cfg(feature = "ane")]
    if config.dispatch.ane {
        use crate::DynamicAneTrainerConfig;

        // Check ANE compatibility from config.json
        let config_text = std::fs::read_to_string(model_path.join("config.json"))?;
        let config_json: serde_json::Value = serde_json::from_str(&config_text)?;

        match DynamicAneTrainerConfig::is_ane_trainable(&config_json) {
            Ok(()) => {
                tracing::info!("Model is ANE-compatible — attempting ANE full-parameter training");
                emit_phase(phase_cb, TrainingPhase::CompilingAneKernels);

                match attempt_ane_training(
                    &config,
                    &full_config,
                    &model_path,
                    &output_dir,
                    phase_cb,
                    &mut extra_callbacks,
                    &train_dataset,
                )
                .await
                {
                    Ok(result) => {
                        // ANE training succeeded — save and return
                        emit_phase(phase_cb, TrainingPhase::SavingWeights);

                        write_run_manifest(RunManifestInput {
                            output_dir: Path::new(&output_dir),
                            model_id: &full_config.model.model_id,
                            model_path: &model_path,
                            method: "ane",
                            quantization: None,
                            qat_scheme: None,
                            train_path: &dataset_path_resolved,
                            train_samples,
                            eval_path: eval_path_resolved.as_deref(),
                            eval_samples,
                            full_config: &full_config,
                            lora_r: None,
                            lora_alpha: None,
                            gradient_checkpointing: config.dispatch.gradient_checkpointing,
                            cut_cross_entropy: config.dispatch.cut_cross_entropy,
                            auto_fit: config.dispatch.auto_fit,
                            seed: config.seed,
                            total_steps: result.total_steps,
                            total_tokens: result.total_tokens,
                            final_loss: result.final_loss,
                            elapsed_secs: run_start.elapsed().as_secs_f64().max(1e-6),
                            peak_memory_bytes: None,
                            weights_path: &result.lora_weights_path,
                        });

                        tracing::info!(
                            loss = format!("{:.4}", result.final_loss),
                            steps = result.total_steps,
                            tokens = result.total_tokens,
                            "ANE training complete"
                        );

                        emit_phase(phase_cb, TrainingPhase::Complete);
                        return Ok(result);
                    }
                    Err(e) => {
                        // ANE failed — fall back to GPU LoRA
                        let reason = format!("{e}");
                        tracing::warn!("ANE training failed, falling back to GPU: {reason}");
                        emit_phase(phase_cb, TrainingPhase::AneFallback(reason));
                    }
                }
            }
            Err(reason) => {
                tracing::info!("Model not ANE-compatible ({reason}), using GPU training");
                emit_phase(phase_cb, TrainingPhase::AneFallback(reason));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Phase 7: Resolve metrics path (absolute, using canonicalized output_dir)
    // Actual MetricsJsonCallback creation is deferred to AFTER ANE attempt
    // to avoid truncating the metrics file if ANE writes to it first.
    // -----------------------------------------------------------------------
    let metrics_path_resolved = config
        .log_metrics
        .as_ref()
        .map(|metrics_path| pmetal_core::paths::resolve_in(Path::new(&output_dir), metrics_path));
    let has_metrics_cb = metrics_path_resolved.is_some();
    let mut metrics_callback: Option<Box<dyn TrainingCallback>> = if let Some(ref path) =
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

    // -----------------------------------------------------------------------
    // Phase 8: Set up training infrastructure
    // -----------------------------------------------------------------------
    // A full fine-tune's checkpoint is the whole model and its optimizer's
    // state, so only the latest, the one a resume reads, is kept.
    let checkpoint_dir = PathBuf::from(&output_dir).join("checkpoints");
    let checkpoint_manager = CheckpointManager::new(&checkpoint_dir)?
        .with_max_checkpoints(if config.full.is_some() { 1 } else { 3 });

    if let Some(full) = &config.full {
        full_finetune::check_memory(
            full,
            &model_path,
            &full_finetune::RunShape {
                optimizer: full_config.training.optimizer,
                batch_size: full_config.training.batch_size,
                seq_len: full_config.training.max_seq_len,
                gradient_checkpointing: config.dispatch.gradient_checkpointing,
                cut_cross_entropy: config.dispatch.cut_cross_entropy,
            },
        )?;
    }

    let dataloader_config = DataLoaderConfig::builder()
        .batch_size(full_config.training.batch_size)
        .max_seq_len(full_config.training.max_seq_len)
        .shuffle(full_config.dataset.shuffle)
        .seed(config.seed)
        .pad_token_id(tokenizer.pad_token_id().unwrap_or(0))
        .drop_last(false)
        .build();

    #[cfg(feature = "distributed")]
    let mut distributed_sync: DistributedSyncOption = if let Some(ref distributed_config) =
        config.dispatch.distributed
    {
        distributed_config
            .validate()
            .map_err(|e| anyhow::anyhow!("Invalid distributed config: {e}"))?;
        let ctx = crate::distributed_bridge::create_distributed_context(distributed_config)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to initialize distributed training: {e}"))?;
        tracing::info!(
            "Distributed training initialized: rank={}/{}",
            ctx.rank(),
            ctx.world_size()
        );
        let mode = if let Some(sync_every) = distributed_config.diloco_sync_every {
            tracing::info!(
                sync_every,
                outer_lr = distributed_config.diloco_outer_lr,
                outer_momentum = distributed_config.diloco_outer_momentum,
                "Using DiLoCo low-communication synchronization"
            );
            let diloco_cfg = crate::distributed_bridge::DiLoCoConfig {
                sync_every,
                outer_lr: distributed_config.diloco_outer_lr,
                outer_momentum: distributed_config.diloco_outer_momentum,
                nesterov: true,
            };
            crate::distributed_bridge::DistributedMode::DiLoCo(
                crate::distributed_bridge::DiLoCoSync::new(ctx, diloco_cfg, distributed_config),
            )
        } else if distributed_config.zero_stage > 0 {
            let stage = if distributed_config.zero_stage >= 2 {
                crate::distributed_bridge::ZeROStage::Stage2
            } else {
                crate::distributed_bridge::ZeROStage::Stage1
            };
            tracing::info!(?stage, "Using ZeRO sharded AdamW optimizer");
            let max_grad_norm = (full_config.training.max_grad_norm > 0.0)
                .then_some(full_config.training.max_grad_norm as f32);
            crate::distributed_bridge::DistributedMode::Zero(
                crate::distributed_bridge::ZeroShardedSync::new(
                    ctx,
                    stage,
                    full_config.training.learning_rate as f32,
                    full_config.training.weight_decay as f32,
                    max_grad_norm,
                ),
            )
        } else {
            crate::distributed_bridge::DistributedMode::Ddp(
                crate::distributed_bridge::DistributedGradientSync::new(ctx, distributed_config),
            )
        };
        Some(mode)
    } else {
        // A process MLX launched into a distributed group trains data-parallel
        // over MLX's collectives, with no peers to name.
        let sync = crate::distributed_bridge::DistributedGradientSync::from_mlx_group(
            &pmetal_core::DistributedTrainingConfig::default(),
        )
        .map_err(|e| anyhow::anyhow!("Failed to join the MLX distributed group: {e}"))?;
        if let Some(sync) = &sync {
            tracing::info!(
                "Distributed training over MLX collectives: rank={}/{}",
                sync.rank(),
                sync.world_size()
            );
        }
        sync.map(crate::distributed_bridge::DistributedMode::Ddp)
    };

    #[cfg(not(feature = "distributed"))]
    let mut distributed_sync: DistributedSyncOption = None;

    let training_loop_config = build_training_loop_config(
        &full_config,
        &config.dispatch,
        &dataloader_config,
        eval_dataset.is_some(),
    );

    // -----------------------------------------------------------------------
    // Phase 9: Load model + run training
    // -----------------------------------------------------------------------
    emit_phase(phase_cb, TrainingPhase::LoadingModel);
    tokio::task::yield_now().await;
    // NOTE: After this point, MLX types (Rc-based) will be created.
    // No more yields — the future becomes !Send.

    // Catch panics from MLX/Metal so all frontends (CLI, TUI, GUI) get a
    // proper error instead of a silent process crash.
    let training_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if config.dispatch.stream_layers && config.full.is_none() {
            run_streamed_lora_path(
                &config,
                &full_config,
                &model_path,
                training_loop_config,
                train_dataset,
                &mut metrics_callback,
                &mut extra_callbacks,
                &output_dir,
                phase_cb,
                has_metrics_cb,
            )
        } else {
            run_lora_path(
                &config,
                &full_config,
                &model_path,
                training_loop_config,
                train_dataset,
                eval_dataset,
                &checkpoint_manager,
                &mut metrics_callback,
                &mut extra_callbacks,
                &output_dir,
                phase_cb,
                has_metrics_cb,
                take_distributed_sync(&mut distributed_sync),
            )
        }
    }));

    // Drop the training result's captured state (model, optimizer, etc.)
    // BEFORE clearing the cache. The catch_unwind closure captures references
    // to the model — those Arrays must be dropped first so their Metal buffers
    // move from "active" to "cache", then clear_cache() returns them to the OS.
    let training_outcome = match training_result {
        Ok(result) => result,
        Err(panic_payload) => {
            let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                format!("Training crashed: {s}")
            } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                format!("Training crashed: {s}")
            } else {
                "Training crashed (internal panic)".to_string()
            };
            // Model + optimizer already dropped (catch_unwind closure ended).
            pmetal_runtime::inline_array::clear_cache();
            pmetal_runtime::memory::log_memory_stats();
            anyhow::bail!(msg);
        }
    };

    // For success/error paths, clear cache after extracting the result
    // (model dropped when catch_unwind closure returned).
    pmetal_runtime::inline_array::clear_cache();
    pmetal_runtime::memory::log_memory_stats();

    let (final_loss, final_step, total_tokens, effective_grad_ckpt, train_elapsed_secs) =
        training_outcome?;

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
            full_config: &full_config,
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
