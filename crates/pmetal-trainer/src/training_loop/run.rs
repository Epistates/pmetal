//! The loop itself: epochs of micro-batches, an optimizer step every
//! `gradient_accumulation_steps` of them, and what follows each step.

use std::sync::Arc;
use std::time::Instant;

use pmetal_data::{DataLoader, TrainingDataset};
use pmetal_lora::TrainableModel;
use pmetal_runtime::compat::{
    Array, ModuleParametersExt,
    optimizers::{Optimizer, StatefulOptimizer, Updatable},
    transforms,
};

use super::compile::{CompiledStepCache, CompiledStepOps};
use super::source::{BatchSource, BatchView};
use super::step::loss_and_grads;
use super::{AdaptiveAction, StepStats, TrainingLoop};
use crate::checkpoint::TrainState;
use crate::step_check::check_step;
#[cfg(feature = "distributed")]
use crate::step_check::{eval_and_check_step, materialize_step};
use crate::{CheckpointManager, ParamGroupOptimizer, Result, SftError};

/// What a micro-batch did.
pub(crate) struct StepOutcome {
    pub(crate) stats: StepStats,
    /// Whether it completed an optimizer step.
    pub(crate) updated: bool,
}

/// Whether the loop goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    Stop,
}

/// What a run holds besides the loop's own counters.
struct Run<'a, M: TrainableModel> {
    model: &'a mut M,
    optimizer: ParamGroupOptimizer,
    /// Where the model's output head sits, for rebuilding the optimizer.
    output_projection: Option<String>,
    source: BatchSource,
    checkpoints: Option<&'a CheckpointManager>,
    eval: Option<DataLoader>,
    best_eval_loss: f64,
}

impl TrainingLoop {
    /// Run training: `num_epochs` over `train_dataset` (or `max_steps`
    /// optimizer steps), evaluating on `eval_dataset` and checkpointing on the
    /// configured intervals.
    ///
    /// The batches are padded, or packed when `use_sequence_packing` is set
    /// and the model and data allow it; see the module documentation for the
    /// rest of what a step is. When the optimizer keeps separate evaluation
    /// weights (schedule-free AdamW), the model holds them when this returns.
    pub fn run<M>(
        &mut self,
        model: &mut M,
        train_dataset: TrainingDataset,
        eval_dataset: Option<TrainingDataset>,
        checkpoint_manager: Option<&CheckpointManager>,
    ) -> Result<()>
    where
        M: TrainableModel,
    {
        let accum = self.config.training.gradient_accumulation_steps.max(1);
        let num_epochs = self.config.training.num_epochs;
        let base_seed = self.config.dataloader.seed;

        // Gradient checkpointing must be on before any forward is traced.
        self.apply_gradient_checkpointing(model, "");

        let output_projection = model.output_projection_path();
        let optimizer = self.build_optimizer(output_projection.clone());
        let source = self.build_source(model, Arc::new(train_dataset))?;
        let total_micro_batches = self.plan_schedule(source.num_batches(), accum);

        // A checkpoint at the step limit already holds evaluation weights.
        // Returning before importing optimizer state preserves those weights.
        if self.reached_max_steps() {
            model.set_training(false);
            return Ok(());
        }

        tracing::info!(
            "Starting training: {} trainable params, batch_size={}, grad_accum={}, {} micro-batches per epoch",
            model.num_trainable_params(),
            self.config.training.batch_size,
            accum,
            source.num_batches(),
        );

        let eval = eval_dataset.map(|d| self.eval_loader(Arc::new(d)));
        let mut run = Run {
            model,
            optimizer,
            output_projection,
            source,
            checkpoints: checkpoint_manager,
            eval,
            best_eval_loss: self.best_eval_loss,
        };

        // Continue from a checkpoint [`Self::resume_from`] loaded.
        let mut mid_epoch = false;
        if let Some(state) = self.pending_resume.take() {
            if let Some(optimizer_state) = &state.optimizer {
                run.optimizer
                    .import_state(optimizer_state)
                    .map_err(SftError::Mlx)?;
                // Schedule-free AdamW's checkpoints hold the averaged weights.
                run.optimizer.train_weights(run.model);
            } else {
                tracing::warn!(
                    "The checkpoint holds no optimizer state (it predates it): the optimizer \
                     starts from zero moments at step {}",
                    self.step
                );
            }
            if let Some(loader) = state.loader {
                run.source.restore(loader)?;
                mid_epoch = true;
            }
        }

        self.reset_log_interval();
        run.model.set_training(true);

        let qat_activate_at = self
            .config
            .qat_delay_fraction
            .map(|frac| ((total_micro_batches as f64) * f64::from(frac)).floor() as usize);
        let mut qat_activated = false;
        if let Some(activate_at) = qat_activate_at {
            if self.step >= activate_at {
                let layers = run.model.set_qat_enabled(true);
                qat_activated = true;
                tracing::info!(
                    "Delayed QAT active on resume at micro-step {}/{}: enabled STE fake quantization on {} layers",
                    self.step,
                    total_micro_batches,
                    layers,
                );
            }
        }

        #[cfg(feature = "distributed")]
        if let Some((rank, world_size)) = self.distributed_rank_world() {
            tracing::info!(
                "Distributed training: rank={}/{}, waiting at start barrier...",
                rank,
                world_size
            );
            self.distributed_barrier()?;
            // Broadcast rank 0's initial parameters across DiLoCo workers so
            // all ranks start round 0 from identical weights.
            if let Some(ref mut diloco) = self.diloco {
                let mut params = run.model.flatten_trainable_params();
                crate::distributed_bridge::block_on(diloco.synchronize_initial(&mut params))?;
                run.model.set_lora_parameters(&params);
            }
        }

        // Construct Level 1 shapeless compiled ops (and optional Level 2
        // fixed-shape step cache) locally inside `run` so `CompiledFn` never
        // lives in a `static`/`OnceLock` or on `TrainingLoop` (preserving
        // `Send` moveability and avoiding cross-DSO atexit hazards).
        let mut compiled_ops = match CompiledStepOps::new() {
            Ok(ops) => Some(ops),
            Err(e) => {
                tracing::warn!(
                    "CompiledStepOps unavailable ({e}); continuing with eager step ops"
                );
                None
            }
        };
        let mut step_cache = self.config.compile_step.then(CompiledStepCache::new);

        let first_epoch = self.epoch;
        'epochs: for epoch in first_epoch..num_epochs {
            self.epoch = epoch;
            tracing::info!("Epoch {}/{}", epoch + 1, num_epochs);

            #[cfg(feature = "distributed")]
            if epoch > first_epoch {
                self.distributed_barrier()?;
            }

            // A loader's order is a function of its seed, so each epoch needs
            // its own: the configured seed would serve the same order every
            // epoch. A resumed epoch keeps the order and position it was
            // restored to.
            if mid_epoch {
                mid_epoch = false;
            } else {
                run.source.reset(base_seed.wrapping_add(epoch as u64));
            }

            while let Some(micro) = run.source.next()? {
                if let Some(activate_at) = qat_activate_at {
                    if !qat_activated && self.step >= activate_at {
                        let layers = run.model.set_qat_enabled(true);
                        qat_activated = true;
                        if let Some(cache) = step_cache.as_mut() {
                            cache.invalidate_if_mode_changed(
                                qat_activated,
                                self.config.training.neftune_noise_alpha.map(|a| a as f32),
                            );
                        }
                        tracing::info!(
                            "Delayed QAT activated at micro-step {}/{}: enabled STE fake quantization on {} layers",
                            self.step,
                            total_micro_batches,
                            layers,
                        );
                    }
                }
                run.optimizer.set_learning_rate(self.get_learning_rate());
                let outcome = self.micro_step_compiled(
                    run.model,
                    micro.view(),
                    &mut run.optimizer,
                    compiled_ops.as_mut(),
                    step_cache.as_mut(),
                    qat_activated,
                )?;
                if outcome.updated
                    && self.after_update(&mut run, outcome.stats, total_micro_batches)?
                        == Flow::Stop
                {
                    break 'epochs;
                }
            }
        }

        // Hand back the weights to evaluate and save, with dropout disabled.
        run.model.set_training(false);
        run.optimizer.eval_weights(run.model);
        let trainable = run.model.flatten_trainable_params();
        transforms::eval(trainable.values())?;
        self.finish_pending_checkpoint()?;

        tracing::info!(
            "Training complete: {} steps, {:.4} final loss",
            self.step,
            self.running_loss
        );
        Ok(())
    }

    /// The source `dataset` is trained from: packed rows when asked for and
    /// possible, else padded batches.
    pub(crate) fn build_source<M: TrainableModel>(
        &self,
        model: &M,
        dataset: Arc<TrainingDataset>,
    ) -> Result<BatchSource> {
        let padded = |dataset: Arc<TrainingDataset>, cap: Option<usize>| {
            let mut dl = self.config.dataloader.clone();
            if let Some(pack_cap) = cap {
                dl.max_seq_len = dl.max_seq_len.min(pack_cap);
            }
            BatchSource::padded(dataset, &dl)
        };
        if !self.config.use_sequence_packing {
            return Ok(padded(dataset, None));
        }
        // A gated delta net carries its state from one packed sequence into
        // the next: the block-diagonal mask only reaches attention, so the
        // second sequence in a row would train on the first one's state.
        // (A Mamba-2 layer resets at the position ids' restarts and does not
        // count: `has_recurrent_layers` says false for it.)
        if model.has_recurrent_layers() {
            tracing::info!(
                "Sequence packing is off for this model: its recurrent layers would carry \
                 state across packed sequence boundaries, which the attention mask cannot \
                 stop and they cannot reset. Training on unpacked batches."
            );
            return Ok(padded(dataset, None));
        }
        let (source, stats) = BatchSource::packed(
            &dataset,
            &self.config.dataloader,
            self.config.pack_max_seq_len,
        )?;
        tracing::info!(
            original_tokens = stats.original_tokens,
            retained_tokens = stats.total_tokens,
            excluded_tokens = stats.original_tokens.saturating_sub(stats.total_tokens),
            supervised_tokens = stats.supervised_tokens,
            unsupervised_rows = stats.unsupervised_rows,
            truncated = stats.truncated_sequences,
            dropped = stats.dropped_sequences,
            "Packing: {} sequences → {} rows, {:.1}% efficiency, avg {:.1} seqs/row",
            stats.num_sequences,
            stats.num_batches,
            stats.efficiency * 100.0,
            stats.avg_sequences_per_batch
        );
        if stats.truncated_sequences > 0 || stats.dropped_sequences > 0 {
            tracing::warn!(
                truncated = stats.truncated_sequences,
                dropped = stats.dropped_sequences,
                max_seq_len = self.config.dataloader.max_seq_len,
                "Sequence packing truncated {} sequence(s) and dropped {} sequence(s)",
                stats.truncated_sequences,
                stats.dropped_sequences
            );
        }
        if stats.max_sequences_per_batch <= 1 {
            tracing::info!(
                "Sequence packing produced only single-sequence rows; training on unpacked \
                 batches"
            );
            return Ok(padded(dataset, self.config.pack_max_seq_len));
        }
        // The block-diagonal mask keeps one packed sequence from attending to
        // another; a model that drops the position IDs additionally runs the
        // second sequence in a row at positions continuing from wherever the
        // first ended. Plain RoPE absorbs that — it rotates by the difference
        // between positions, and inside a sealed-off block a uniform shift
        // cancels — but anything reading the absolute position does not.
        if !model.supports_packed_positions() {
            tracing::warn!(
                "Sequence packing is on, but this model ignores the position IDs, so packed \
                 sequences run at positions continuing from the previous one rather than \
                 restarting at zero. Attention is still blocked across sequences by the \
                 mask, and relative RoPE is unaffected by the shift; what it does reach is \
                 absolute-position terms (Llama 4 attention temperature tuning, Phi-3 \
                 LongRoPE table selection) and positions running past the trained window. \
                 Pass --no-sequence-packing to train on unpacked batches instead."
            );
        }
        Ok(source)
    }

    /// Continue from the latest checkpoint of `manager`, if it has one: load
    /// its weights into `model`, and its optimizer state, data position and
    /// counters into the loop, for [`Self::run`] to pick up. Returns whether
    /// there was a checkpoint.
    ///
    /// The checkpoint must have been taken by a run of the same configuration
    /// on the same data: the data position is an offset into the order the
    /// seed makes.
    pub fn resume_from<M: TrainableModel>(
        &mut self,
        model: &mut M,
        manager: &CheckpointManager,
    ) -> Result<bool> {
        let Some(dir) = manager.latest_dir()? else {
            return Ok(false);
        };
        let (params, metadata) = CheckpointManager::load_checkpoint(&dir)?;
        let state = TrainState::load(&dir)?;
        if let Some(expected) = &self.resume_identity {
            if !dir
                .join(crate::checkpoint::CHECKPOINT_COMMIT_FILE)
                .is_file()
            {
                return Err(SftError::Config(
                    "strict resume requires a committed checkpoint".into(),
                ));
            }
            let current = model.lora_parameters();
            if params.len() != current.len()
                || current.iter().any(|(name, value)| {
                    params.get(name).is_none_or(|saved| {
                        saved.shape() != value.shape() || saved.dtype() != value.dtype()
                    })
                })
            {
                return Err(SftError::Config(
                    "checkpoint parameter names, shapes or dtypes differ from this model".into(),
                ));
            }
            if metadata.resume_identity.as_ref() != Some(expected) {
                return Err(SftError::Config("checkpoint identity missing or different (model, tokenizer, ordered data, masks or training settings). Start a new run in a separate output directory".into()));
            }
            if !state
                .as_ref()
                .is_some_and(|s| s.loader.is_some() && s.optimizer.is_some())
            {
                return Err(SftError::Config(
                    "strict resume requires both optimizer and loader state".into(),
                ));
            }
        }
        tracing::info!("Resuming from checkpoint at step {}", metadata.step);
        model.set_lora_parameters(&params);
        self.step = metadata.step;
        self.epoch = metadata.epoch;
        self.running_loss = metadata.running_loss;
        if let Some(best) = state
            .as_ref()
            .and_then(|s| s.best_eval_loss)
            .or(metadata.best_val_loss)
        {
            self.best_eval_loss = best;
        }
        if let Some(tokens) = state.as_ref().and_then(|s| s.total_tokens) {
            self.total_tokens = tokens;
        }
        let rng_seed = state
            .as_ref()
            .and_then(|s| s.rng_seed)
            .unwrap_or(metadata.seed);
        pmetal_runtime::compat::random::seed(rng_seed.wrapping_add(metadata.step as u64));
        let saved_adaptive_lr = state.as_ref().and_then(|s| s.adaptive_lr.clone());
        self.pending_resume = state;
        if let (Some(ctrl), Some(ctrl_state)) =
            (self.adaptive_lr.as_mut(), saved_adaptive_lr.as_ref())
        {
            ctrl.restore_state(ctrl_state);
            self.adaptive_lr_override = None;
        }

        // Restore the persisted best-loss snapshot so rollback works after resume.
        if let Some(snapshot) = crate::checkpoint::load_best_snapshot(manager.checkpoint_dir()) {
            self.best_lora_snapshot = Some(snapshot);
            if let Some(ctrl) = self.adaptive_lr.as_mut() {
                if saved_adaptive_lr.is_none() {
                    // Legacy checkpoint fallback (no persisted AdaptiveLrState).
                    ctrl.set_has_snapshot(metadata.running_loss, metadata.step);
                } else if !ctrl.has_best_snapshot() {
                    ctrl.set_has_snapshot(ctrl.best_ema_loss(), ctrl.best_ema_step());
                }
            }
            tracing::info!("Restored best snapshot from disk for rollback-on-resume");
        }
        Ok(true)
    }

    /// One micro-batch: its loss and gradients, folded into the optimizer
    /// step in progress, which it completes when it is the last of its
    /// `gradient_accumulation_steps`.
    ///
    /// Evaluates once; see the module documentation.
    pub(crate) fn micro_step<M, O>(
        &mut self,
        model: &mut M,
        batch: BatchView<'_>,
        optimizer: &mut O,
    ) -> Result<StepOutcome>
    where
        M: TrainableModel,
        O: Optimizer + Updatable,
    {
        let start = Instant::now();
        let tokens = batch.tokens();
        let images = matches!(batch, BatchView::Padded(b) if b.pixel_values.is_some());
        let spec = self.loss_spec(model, images);

        if self.step <= 1 {
            tracing::debug!(
                step = self.step,
                tokens,
                "micro_step: computing loss and gradients"
            );
        }
        let out = loss_and_grads(model, batch, &spec)?;
        // Surface any bridge error from forward/backward immediately before
        // `CompiledStepOps` runs, so a compiled op can never observe and
        // swallow an earlier failure as a compile fallback.
        pmetal_runtime::error::check_unobserved_error().map_err(|e| {
            SftError::Mlx(pmetal_runtime::compat::Exception::custom(format!(
                "training step {} failed: {e}",
                self.step + 1
            )))
        })?;
        let micro_loss = out
            .loss_sum
            .divide(&out.count.maximum(&Array::from_f32(1.0)));
        self.accumulator.add(out);

        let updated = self.should_apply_gradients();
        let (loss, grad_norm) = if updated {
            let max_norm = self.config.training.max_grad_norm as f32;
            #[cfg(feature = "distributed")]
            let defer_clip = self.distributed.is_some() || self.zero.is_some();
            #[cfg(not(feature = "distributed"))]
            let defer_clip = false;

            let Some(mut finished) = self
                .accumulator
                .finish(if defer_clip { 0.0 } else { max_norm })
            else {
                return Err(SftError::Mlx(pmetal_runtime::compat::Exception::custom(
                    "no gradients to apply",
                )));
            };
            let mut grads = finished.grads;
            #[cfg(feature = "distributed")]
            if let Some(ref mut dist) = self.distributed {
                crate::distributed_bridge::block_on(dist.sync_gradients(&mut grads))?;
                finished.grad_norm =
                    super::step::GradAccumulator::clip_averaged_grads(&mut grads, max_norm);
            }
            let grad_norm_arr = finished.grad_norm.take();
            optimizer
                .update(model, std::mem::take(&mut grads))
                .map_err(|e| {
                    SftError::Mlx(pmetal_runtime::compat::Exception::custom(format!(
                        "training step {} failed: {e}",
                        self.step + 1
                    )))
                })?;
            let trainable = model.flatten_trainable_params();
            let mut arrays: Vec<&Array> =
                Vec::with_capacity(2 + trainable.len() + optimizer.updatable_states_len());
            arrays.push(&finished.loss);
            if let Some(ref g) = grad_norm_arr {
                arrays.push(g);
            }
            arrays.extend(trainable.values());
            arrays.extend(optimizer.updatable_states());
            transforms::eval(arrays)?;
            let loss_val = check_step(self.step + 1, finished.loss.item_f32())?;
            let norm_val = grad_norm_arr
                .as_ref()
                .map(|n| crate::step_check::check_grad_norm(self.step + 1, n.item_f32()))
                .transpose()?;
            (loss_val, norm_val)
        } else {
            self.accumulator.eval_held(&[&micro_loss])?;
            (check_step(self.step + 1, micro_loss.item_f32())?, None)
        };

        self.record_micro_step(tokens, loss);
        Ok(StepOutcome {
            stats: StepStats {
                step: self.step,
                loss,
                learning_rate: self.get_learning_rate(),
                tokens,
                grad_norm,
                step_time_ms: start.elapsed().as_millis() as u64,
            },
            updated,
        })
    }

    fn micro_step_compiled<M>(
        &mut self,
        model: &mut M,
        batch: BatchView<'_>,
        optimizer: &mut ParamGroupOptimizer,
        compiled_ops: Option<&mut CompiledStepOps>,
        step_cache: Option<&mut CompiledStepCache>,
        qat_activated: bool,
    ) -> Result<StepOutcome>
    where
        M: TrainableModel,
    {
        let start = Instant::now();
        let tokens = batch.tokens();
        let images = matches!(batch, BatchView::Padded(b) if b.pixel_values.is_some());
        let spec = self.loss_spec(model, images);

        if self.step <= 1 {
            tracing::debug!(
                step = self.step,
                tokens,
                "micro_step: computing loss and gradients"
            );
        }
        let out = loss_and_grads(model, batch, &spec)?;
        // Surface any bridge error from forward/backward immediately before
        // `CompiledStepOps` runs, so a compiled op can never observe and
        // swallow an earlier failure as a compile fallback.
        pmetal_runtime::error::check_unobserved_error().map_err(|e| {
            SftError::Mlx(pmetal_runtime::compat::Exception::custom(format!(
                "training step {} failed: {e}",
                self.step + 1
            )))
        })?;
        let micro_loss = out
            .loss_sum
            .divide(&out.count.maximum(&Array::from_f32(1.0)));
        let mut compiled_ops = compiled_ops;
        self.accumulator
            .add_with_compiled(out, compiled_ops.as_deref_mut());

        let updated = self.should_apply_gradients();
        let (loss, grad_norm) = if updated {
            self.apply_step_param_groups(
                model,
                optimizer,
                compiled_ops,
                step_cache,
                qat_activated,
                spec.neftune_alpha,
            )?
        } else {
            // More micro-batches follow: evaluate what is held, which frees
            // this micro-batch's graph, and read its loss.
            self.accumulator.eval_held(&[&micro_loss])?;
            (check_step(self.step + 1, micro_loss.item_f32())?, None)
        };

        self.record_micro_step(tokens, loss);
        Ok(StepOutcome {
            stats: StepStats {
                step: self.step,
                loss,
                learning_rate: self.get_learning_rate(),
                tokens,
                grad_norm,
                step_time_ms: start.elapsed().as_millis() as u64,
            },
            updated,
        })
    }

    fn record_micro_step(&mut self, tokens: usize, loss: f32) {
        self.step += 1;
        self.total_tokens += tokens;
        self.tokens_since_log += tokens;
        // Adaptive EMA: tracks early convergence without a 100-step lag while
        // still smoothing late-run noise (floor alpha = 0.05 ≈ 20-step window).
        let ema_alpha = (1.0 / self.step as f64).max(0.05);
        self.running_loss = if self.step == 1 {
            f64::from(loss)
        } else {
            (1.0 - ema_alpha) * self.running_loss + ema_alpha * f64::from(loss)
        };
    }

    /// Finish the optimizer step in progress: clip, exchange with the other
    /// ranks, update, and evaluate everything in one call. Returns the
    /// step's mean loss and, when clipping is on, its gradient norm.
    fn apply_step_param_groups<M>(
        &mut self,
        model: &mut M,
        optimizer: &mut ParamGroupOptimizer,
        mut compiled_ops: Option<&mut CompiledStepOps>,
        step_cache: Option<&mut CompiledStepCache>,
        qat_activated: bool,
        neftune_alpha: Option<f32>,
    ) -> Result<(f32, Option<f32>)>
    where
        M: TrainableModel,
    {
        let max_norm = self.config.training.max_grad_norm as f32;
        #[cfg(feature = "distributed")]
        let defer_clip = self.distributed.is_some() || self.zero.is_some();
        #[cfg(not(feature = "distributed"))]
        let defer_clip = false;

        // Level 2 opt-in fixed-shape fused step: norm_sq -> clip -> scale -> AdamW.
        if !defer_clip
            && let Some(cache) = step_cache
            && let Some((raw_grads, loss_sum, count)) = self.accumulator.take_raw()
        {
            match optimizer.apply_fused_adamw_step(
                model,
                &raw_grads,
                &loss_sum,
                &count,
                max_norm,
                cache,
                qat_activated,
                neftune_alpha,
            )? {
                Some((loss_arr, grad_norm_arr)) => {
                    let (loss, norm) = {
                        let trainable = model.flatten_trainable_params();
                        let mut arrays: Vec<&Array> = Vec::with_capacity(
                            2 + trainable.len() + optimizer.updatable_states_len(),
                        );
                        arrays.push(&loss_arr);
                        if let Some(ref g) = grad_norm_arr {
                            arrays.push(g);
                        }
                        arrays.extend(trainable.values());
                        arrays.extend(optimizer.updatable_states());
                        transforms::eval(arrays)?;
                        let loss_val = check_step(self.step + 1, loss_arr.item_f32())?;
                        let norm_val = grad_norm_arr
                            .as_ref()
                            .map(|n| {
                                crate::step_check::check_grad_norm(self.step + 1, n.item_f32())
                            })
                            .transpose()?;
                        (loss_val, norm_val)
                    };
                    #[cfg(feature = "distributed")]
                    if let Some(ref mut diloco) = self.diloco {
                        let mut params = model.flatten_trainable_params();
                        if let Some(stats) = diloco.step_and_maybe_sync_blocking(&mut params)? {
                            tracing::info!(
                                round = stats.round,
                                pseudo_grad_norm = format!("{:.4}", stats.pseudo_gradient_norm),
                                bytes_sent = stats.bytes_sent,
                                "DiLoCo outer synchronization complete"
                            );
                            model.set_lora_parameters(&params);
                            materialize_step(model, optimizer)?;
                        }
                    }
                    return Ok((loss, norm));
                }
                None => {
                    // Non-AdamW or empty gradients: restore accumulator and use Level 1 / eager.
                    self.accumulator.add(super::step::MicroOutput {
                        loss_sum,
                        count,
                        grads: raw_grads,
                    });
                }
            }
        }

        #[cfg_attr(not(feature = "distributed"), allow(unused_mut))]
        let Some(mut finished) = self.accumulator.finish_with_compiled(
            if defer_clip { 0.0 } else { max_norm },
            compiled_ops.as_deref_mut(),
        ) else {
            return Err(SftError::Mlx(pmetal_runtime::compat::Exception::custom(
                "no gradients to apply",
            )));
        };
        let mut grads = finished.grads;

        // ZeRO-1 / ZeRO-2: reduce-scatter gradients, globally clip, update this
        // rank's sharded AdamW slice, and all-gather updated parameters back into `model`.
        #[cfg(feature = "distributed")]
        {
            let lr = self.get_learning_rate();
            if let Some(ref mut zero) = self.zero {
                let (loss, _) =
                    eval_and_check_step(self.step + 1, &finished.loss, None, std::iter::empty())?;
                let mut params = model.flatten_trainable_params();
                zero.set_learning_rate(lr);
                let stats = zero.step_blocking(&mut params, &grads)?;
                model.set_lora_parameters(&params);
                materialize_step(model, optimizer)?;
                return Ok((loss, Some(stats.grad_norm as f32)));
            }
        }

        // Data parallelism: all-reduce gradients FIRST, then clip the global
        // averaged gradient so every rank clips identically without bias.
        #[cfg(feature = "distributed")]
        if let Some(ref mut dist) = self.distributed {
            crate::distributed_bridge::block_on(dist.sync_gradients(&mut grads))?;
            finished.grad_norm = super::step::GradAccumulator::clip_averaged_grads_with_compiled(
                &mut grads,
                max_norm,
                compiled_ops.as_deref_mut(),
            );
        }

        // Apply the optimizer update, then materialize loss, optional grad_norm,
        // updated trainable parameters, and optimizer states in ONE GPU sync
        // per optimizer step (checking finiteness immediately after so a
        // NaN/Inf step aborts before any checkpoint is written).
        let grad_norm_arr = finished.grad_norm.take();
        optimizer
            .update_with_compiled(model, std::mem::take(&mut grads), compiled_ops)
            .map_err(|e| {
                SftError::Mlx(pmetal_runtime::compat::Exception::custom(format!(
                    "training step {} failed: {e}",
                    self.step + 1
                )))
            })?;

        let (loss, norm) = {
            let trainable = model.flatten_trainable_params();
            let mut arrays: Vec<&Array> =
                Vec::with_capacity(2 + trainable.len() + optimizer.updatable_states_len());
            arrays.push(&finished.loss);
            if let Some(ref g) = grad_norm_arr {
                arrays.push(g);
            }
            arrays.extend(trainable.values());
            arrays.extend(optimizer.updatable_states());
            transforms::eval(arrays)?;
            let loss_val = check_step(self.step + 1, finished.loss.item_f32())?;
            let norm_val = grad_norm_arr
                .as_ref()
                .map(|n| crate::step_check::check_grad_norm(self.step + 1, n.item_f32()))
                .transpose()?;
            (loss_val, norm_val)
        };

        // DiLoCo: after H local inner optimizer steps, exchange averaged
        // pseudo-gradients with outer Nesterov momentum and reload global weights.
        #[cfg(feature = "distributed")]
        if let Some(ref mut diloco) = self.diloco {
            let mut params = model.flatten_trainable_params();
            if let Some(stats) = diloco.step_and_maybe_sync_blocking(&mut params)? {
                tracing::info!(
                    round = stats.round,
                    pseudo_grad_norm = format!("{:.4}", stats.pseudo_gradient_norm),
                    bytes_sent = stats.bytes_sent,
                    "DiLoCo outer synchronization complete"
                );
                model.set_lora_parameters(&params);
                materialize_step(model, optimizer)?;
            }
        }

        Ok((loss, norm))
    }

    /// Fold in the gradients of a micro-batch whose mean loss the caller
    /// computed itself (distillation), at equal weight with the others of its
    /// optimizer step; the loop's own steps weight by tokens instead.
    ///
    /// Evaluates what is held together with `also` (the micro-batch's loss,
    /// which the caller reads next), in one evaluation.
    pub(crate) fn accumulate_gradients(
        &mut self,
        grads: pmetal_runtime::compat::FlattenedModuleParam,
        also: &[&Array],
    ) -> Result<()> {
        self.accumulator.add(super::step::MicroOutput {
            loss_sum: Array::from_f32(0.0),
            count: Array::from_f32(1.0),
            grads,
        });
        self.accumulator.eval_held(also)
    }

    /// Apply a full accumulation, or the short one at the end of the run.
    pub(crate) fn should_apply_gradients(&self) -> bool {
        self.accumulator.micro_batches() >= self.config.training.gradient_accumulation_steps.max(1)
            || self
                .planned_micro_batches
                .is_some_and(|n| n == self.step + 1)
    }

    /// The mean of the micro-batches' gradients held by
    /// [`accumulate_gradients`](Self::accumulate_gradients), emptying the
    /// accumulator.
    pub(crate) fn take_accumulated_gradients(
        &mut self,
    ) -> Option<pmetal_runtime::compat::FlattenedModuleParam> {
        self.accumulator.finish(0.0).map(|finished| finished.grads)
    }

    /// Clip `grads` to `max_grad_norm` by global norm, lazily; the pre-clip
    /// norm, when clipping is on.
    pub(crate) fn clip_gradients_gpu(
        &self,
        grads: &mut pmetal_runtime::compat::FlattenedModuleParam,
    ) -> Result<Option<Array>> {
        let max_norm = self.config.training.max_grad_norm as f32;
        if max_norm <= 0.0 {
            return Ok(None);
        }
        Ok(Some(pmetal_runtime::training::clip_grad_norm_map(
            grads, max_norm,
        )))
    }

    /// One micro-batch of a padded run, outside the loop: the primitive
    /// [`Self::run`] is made of, for callers with their own data or their own
    /// optimizer. `step` counts micro-batches; the optimizer steps on the
    /// last of each `gradient_accumulation_steps`, and the stats then carry
    /// the gradient norm (when clipping is on).
    pub fn train_step<M, O>(
        &mut self,
        model: &mut M,
        batch: &pmetal_data::TrainingBatch,
        optimizer: &mut O,
    ) -> Result<StepStats>
    where
        M: TrainableModel,
        O: Optimizer + Updatable,
    {
        Ok(self
            .micro_step(model, BatchView::Padded(batch), optimizer)?
            .stats)
    }

    /// What follows an optimizer step: adaptive control, logging and
    /// callbacks, evaluation, checkpointing, and the stop conditions.
    fn after_update<M: TrainableModel>(
        &mut self,
        run: &mut Run<'_, M>,
        stats: StepStats,
        total_micro_batches: usize,
    ) -> Result<Flow> {
        let stats = self.sync_step_loss(stats)?;

        if self.post_step_adaptive_with_checkpoint(stats.loss as f64, run)? {
            return Ok(Flow::Stop);
        }

        let optimizer_step = self.optimizer_steps_taken();
        if optimizer_step % self.config.log_every == 0 || optimizer_step == 1 {
            let now = Instant::now();
            let interval = self.take_log_interval_metrics(now);

            tracing::info!(
                "Step {}: loss={:.4} (ema={:.4}), lr={:.2e}, tokens/s={:.0}{}",
                stats.step,
                stats.loss,
                self.running_loss,
                stats.learning_rate,
                interval.tok_sec,
                stats
                    .grad_norm
                    .map(|n| format!(", grad_norm={n:.2}"))
                    .unwrap_or_default()
            );

            if !self.callbacks.is_empty() {
                let mut step_metrics = pmetal_core::StepMetrics::default();
                step_metrics.step = self.step;
                step_metrics.epoch = self.epoch;
                step_metrics.total_epochs = self.config.training.num_epochs;
                step_metrics.total_steps = total_micro_batches;
                step_metrics.loss = f64::from(stats.loss);
                step_metrics.lr = stats.learning_rate as f64;
                step_metrics.tok_sec = interval.tok_sec;
                step_metrics.total_ms = interval.total_ms / interval.steps as f64;
                step_metrics.tokens = interval.tokens;
                step_metrics.grad_norm = stats.grad_norm.map(|n| n as f64);
                for cb in &mut self.callbacks {
                    cb.on_step_end_with_metrics(&step_metrics);
                }
            }
        }

        // After every optimizer step, not only the logged ones: a request to
        // stop (a caller's Ctrl-C, say) must not wait for the next log line,
        // which at `log_every = 10` is ten steps off. The run ends as it does
        // at `max_steps`, so the caller saves what has been trained.
        if self.check_cancelled() {
            tracing::info!("Training stopped by a callback after step {}", self.step);
            return Ok(Flow::Stop);
        }

        let saved_eval_checkpoint = self.maybe_evaluate(run)?;
        if !saved_eval_checkpoint {
            self.maybe_save_regular_checkpoint(run)?;
        }

        if self.reached_max_steps() {
            tracing::info!(
                "Reached max_steps={:?} optimizer steps, stopping",
                self.config.training.max_steps
            );
            return Ok(Flow::Stop);
        }
        Ok(Flow::Continue)
    }

    /// Feed the loss to the adaptive LR controller and act on what it says:
    /// snapshot the best weights, roll back (restoring the weights and
    /// starting the optimizer's moments afresh), or stop with a final
    /// checkpoint. Returns whether the run should stop.
    fn post_step_adaptive_with_checkpoint<M: TrainableModel>(
        &mut self,
        loss: f64,
        run: &mut Run<'_, M>,
    ) -> Result<bool> {
        match self.apply_adaptive_lr(loss) {
            AdaptiveAction::Continue => {
                if self.should_snapshot_best() {
                    self.snapshot_best_weights(run.model);
                }
                Ok(false)
            }
            AdaptiveAction::Rollback => {
                tracing::warn!(
                    step = self.step,
                    "Divergence detected — rolling back to best snapshot"
                );
                if self.restore_best_weights(run.model) {
                    // The moments the diverged trajectory built point away
                    // from the restored weights.
                    let rollback_lr = self.get_learning_rate();
                    run.optimizer = self.build_optimizer(run.output_projection.clone());
                    run.optimizer.set_learning_rate(rollback_lr);
                    #[cfg(feature = "distributed")]
                    if let Some(ref mut zero) = self.zero {
                        zero.reset_state();
                        zero.set_learning_rate(rollback_lr);
                    }
                    #[cfg(feature = "distributed")]
                    if let Some(ref mut diloco) = self.diloco {
                        diloco.reset_state();
                    }
                }
                Ok(false)
            }
            AdaptiveAction::EarlyStop => {
                tracing::warn!(step = self.step, "Max rollbacks exhausted — early stopping");
                self.stop_with_checkpoint(run)?;
                Ok(true)
            }
            AdaptiveAction::SaveCheckpoint => {
                tracing::info!(step = self.step, "External checkpoint save requested");
                if self.is_checkpoint_master() && run.checkpoints.is_some() {
                    self.save_run_checkpoint(run, false, Some(self.running_loss))?;
                }
                Ok(false)
            }
            AdaptiveAction::GracefulStop => {
                tracing::info!(step = self.step, "External graceful stop requested");
                self.restore_best_weights(run.model);
                self.stop_with_checkpoint(run)?;
                Ok(true)
            }
        }
    }

    /// Write the final "best" checkpoint when the controller ends the run.
    fn stop_with_checkpoint<M: TrainableModel>(&mut self, run: &mut Run<'_, M>) -> Result<()> {
        if self.is_checkpoint_master() && run.checkpoints.is_some() {
            self.save_run_checkpoint(run, true, Some(self.running_loss))?;
        }
        Ok(())
    }

    /// Run evaluation if the schedule calls for it and write a "best"
    /// checkpoint on improvement. The model is evaluated at the weights it
    /// would be saved at.
    fn maybe_evaluate<M: TrainableModel>(&mut self, run: &mut Run<'_, M>) -> Result<bool> {
        let every = self.config.eval_every;
        if every == 0 || self.optimizer_steps_taken() % every != 0 {
            return Ok(false);
        }
        let Some(eval) = run.eval.as_mut() else {
            return Ok(false);
        };
        run.model.set_training(false);
        run.optimizer.eval_weights(run.model);
        let metrics = self.evaluate_with(run.model, eval);
        run.optimizer.train_weights(run.model);
        run.model.set_training(true);
        let metrics = metrics?;

        let acc_str = metrics
            .accuracy
            .map(|a| format!(", acc={a:.2}%"))
            .unwrap_or_default();
        tracing::info!(
            "Step {}: eval_loss={:.4}, ppl={:.2}{}",
            self.step,
            metrics.loss,
            metrics.perplexity,
            acc_str
        );
        let mut saved_checkpoint = false;
        if metrics.loss < run.best_eval_loss {
            run.best_eval_loss = metrics.loss;
            self.best_eval_loss = metrics.loss;
            if self.is_checkpoint_master() && run.checkpoints.is_some() {
                self.save_run_checkpoint(run, true, Some(metrics.loss))?;
                saved_checkpoint = true;
            }
        }
        Ok(saved_checkpoint)
    }

    /// Save a regular checkpoint if the schedule calls for it and this rank
    /// is the checkpoint master.
    fn maybe_save_regular_checkpoint<M: TrainableModel>(
        &mut self,
        run: &mut Run<'_, M>,
    ) -> Result<()> {
        let every = self.config.checkpoint_every;
        if every > 0
            && self.optimizer_steps_taken() % every == 0
            && self.is_checkpoint_master()
            && run.checkpoints.is_some()
        {
            self.save_run_checkpoint(run, false, None)?;
        }
        Ok(())
    }

    /// Write a checkpoint a resume can continue from: the weights to
    /// evaluate, the optimizer's state, and the data position.
    fn save_run_checkpoint<M: TrainableModel>(
        &mut self,
        run: &mut Run<'_, M>,
        is_best: bool,
        eval_loss: Option<f64>,
    ) -> Result<()> {
        let Some(manager) = run.checkpoints else {
            return Ok(());
        };
        // Schedule-free AdamW saves its averaged weights, and says so in its
        // state, which is taken in the same mode.
        run.optimizer.eval_weights(run.model);
        let state = TrainState {
            optimizer: Some(run.optimizer.export_state()),
            loader: Some(run.source.state()),
            adaptive_lr: self.adaptive_lr.as_ref().map(|c| c.export_state()),
            best_eval_loss: (run.best_eval_loss < f64::MAX).then_some(run.best_eval_loss),
            total_tokens: Some(self.total_tokens),
            rng_seed: Some(self.config.dataloader.seed),
            taid: None,
        };
        let saved =
            self.save_checkpoint_with_state(run.model, manager, is_best, eval_loss, Some(state));
        run.optimizer.train_weights(run.model);
        saved.map(|_| ())
    }
}

impl TrainingLoop {
    /// A loader over `dataset` for evaluation: in order, nothing dropped.
    pub(crate) fn eval_loader(&self, dataset: Arc<TrainingDataset>) -> DataLoader {
        let mut config = self.config.dataloader.clone();
        config.shuffle = false;
        config.drop_last = false;
        DataLoader::new(dataset, config, None)
    }
}
