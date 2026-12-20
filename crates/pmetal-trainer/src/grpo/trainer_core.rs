//! GRPO trainer construction, scheduling, checkpointing, and loss/batch helpers.

#[allow(unused_imports)]
use super::*;

impl GrpoTrainer {
    /// A trainer for `config` and `training_config`, both validated.
    pub fn new(config: GrpoConfig, training_config: TrainingConfig) -> GrpoResult<Self> {
        config.validate()?;
        training_config
            .validate()
            .map_err(|e| GrpoError::Config(e.to_string()))?;
        Ok(Self {
            config,
            training_config,
            step: 0,
            epoch: 0,
            rollouts: 0,
            learned: 0,
            adaptive_lr: None,
            adaptive_lr_override: None,
            callbacks: Vec::new(),
            best_lora_snapshot: None,
            checkpoint_manager: None,
            best_checkpoint_loss: f64::MAX,
            last_loss: None,
            last_checkpoint_step: 0,
            schedule_total_steps: None,
            cached_head_dim: None,
            total_tokens: 0,
        })
    }

    /// Add a training callback for metrics logging or dashboard integration.
    pub fn add_callback(&mut self, callback: Box<dyn pmetal_core::TrainingCallback>) {
        self.callbacks.push(callback);
    }

    /// Save checkpoints through `manager`, every `save_steps` optimizer steps
    /// and at the end.
    pub fn set_checkpoint_manager(&mut self, manager: crate::CheckpointManager) {
        self.checkpoint_manager = Some(manager);
    }

    /// Resume at optimizer step `step`.
    pub fn set_step(&mut self, step: usize) {
        self.step = step;
        self.last_checkpoint_step = step;
    }

    /// Enable adaptive LR with control file for TUI communication.
    pub fn enable_adaptive_lr_with_control(
        &mut self,
        config: crate::adaptive_lr::AdaptiveLrConfig,
        control_file: std::path::PathBuf,
    ) {
        self.adaptive_lr = Some(
            crate::adaptive_lr::AdaptiveLrController::new(config).with_control_file(control_file),
        );
    }

    /// Get the current learning rate, respecting adaptive override.
    pub(super) fn get_learning_rate(&self) -> f32 {
        if let Some(lr) = self.adaptive_lr_override {
            return lr;
        }
        self.scheduled_lr()
    }

    /// The training config's schedule at the current optimizer step, over
    /// [`Self::plan_schedule`]'s total.
    pub(super) fn scheduled_lr(&self) -> f32 {
        let total = self
            .schedule_total_steps
            .or(self.training_config.max_steps)
            .unwrap_or(0);
        pmetal_core::LearningRateScheduler::for_training(&self.training_config, total)
            .get_lr(self.step) as f32
    }

    /// Size the schedule for `generation_batches` batches an epoch, each
    /// taking `num_iterations` optimizer steps (or `max_steps`), and return
    /// the total.
    pub fn plan_schedule(&mut self, generation_batches: usize) -> usize {
        let iterations = self.config.num_iterations.max(1);
        let total = pmetal_core::total_training_steps(
            &self.training_config,
            generation_batches * iterations,
            1,
            true,
        );
        let warmup = pmetal_core::warmup_steps_for(&self.training_config, total);
        info!(
            "LR schedule: {:?} over {total} optimizer steps ({} epoch(s) of {generation_batches} \
             generation batches, {iterations} update(s) each{}), {warmup} warmup steps, peak lr {:.2e}",
            self.training_config.lr_scheduler,
            self.training_config.num_epochs.max(1),
            if self.training_config.max_steps.is_some() {
                ", capped by max_steps"
            } else {
                ""
            },
            self.training_config.learning_rate,
        );
        self.schedule_total_steps = Some(total);
        if let Some(ref mut ctrl) = self.adaptive_lr {
            ctrl.set_total_steps(total);
            ctrl.set_warmup_steps(warmup);
        }
        total
    }

    /// Whether `max_steps` optimizer steps have been taken.
    pub(super) fn reached_max_steps(&self) -> bool {
        self.training_config
            .max_steps
            .is_some_and(|max| self.step >= max)
    }

    /// Take a snapshot of the model's LoRA weights as the current best.
    ///
    /// Called when the adaptive LR controller indicates the EMA loss has reached a new
    /// minimum.  The snapshot is held in memory for fast rollback (LoRA params are small).
    pub(super) fn snapshot_best_weights<M: pmetal_lora::TrainableModel>(&mut self, model: &M) {
        let params = model.lora_parameters();
        tracing::debug!(
            "GRPO snapshot: saved best LoRA weights at step {} ({} params, ~{:.1} MB)",
            self.step,
            params.len(),
            params.values().map(|a| a.nbytes()).sum::<usize>() as f64 / 1_048_576.0,
        );
        self.best_lora_snapshot = Some(params);
    }

    /// Restore model weights from the best in-memory snapshot.
    ///
    /// Returns `true` if weights were successfully restored.
    pub(super) fn restore_best_weights<M: pmetal_lora::TrainableModel>(
        &mut self,
        model: &mut M,
    ) -> bool {
        if let Some(ref snapshot) = self.best_lora_snapshot {
            model.set_lora_parameters(snapshot);

            if let Some(ref mut ctrl) = self.adaptive_lr {
                ctrl.on_rollback_complete();
            }

            tracing::info!(
                "GRPO rollback: restored best LoRA weights at step {}",
                self.step
            );
            true
        } else {
            tracing::warn!("GRPO rollback requested but no best snapshot available");
            false
        }
    }

    /// Save a checkpoint when `save_steps` optimizer steps have passed since
    /// the last (or `force`). A batch takes `num_iterations` steps, so the
    /// step count need not land on a multiple of `save_steps`.
    pub(super) fn maybe_save_checkpoint<M: TrainableModel>(
        &mut self,
        model: &M,
        loss: f64,
        force: bool,
    ) -> GrpoResult<()> {
        self.last_loss = Some(loss);
        let every = self.training_config.save_steps.unwrap_or(0);
        let due = every > 0 && self.step >= self.last_checkpoint_step + every;
        if !force && !due {
            return Ok(());
        }

        let Some(manager) = self.checkpoint_manager.as_ref() else {
            return Ok(());
        };

        let is_best = loss < self.best_checkpoint_loss;
        if is_best {
            self.best_checkpoint_loss = loss;
        }

        let params = model.lora_parameters();
        let metadata = crate::CheckpointMetadata::new(
            self.step,
            self.epoch,
            loss,
            self.get_learning_rate() as f64,
        );
        manager
            .save_checkpoint(&params, &metadata, is_best)
            .map_err(|e| GrpoError::Io(std::io::Error::other(e.to_string())))?;
        self.last_checkpoint_step = self.step;
        Ok(())
    }

    /// Feed loss to the adaptive LR controller and update the override.
    ///
    /// Returns an `AdaptiveAction` indicating how the training loop should proceed.
    pub(super) fn apply_adaptive_lr_action(
        &mut self,
        loss: f64,
    ) -> crate::training_loop::AdaptiveAction {
        let scheduled = self.scheduled_lr() as f64;
        let step = self.step;
        if let Some(ref mut ctrl) = self.adaptive_lr {
            let (adjusted, event) = ctrl.step(step, loss, scheduled);
            self.adaptive_lr_override = Some(adjusted as f32);

            let action = match &event {
                crate::adaptive_lr::LrEvent::RollbackTriggered { new_lr, .. } => {
                    // Reduce the adaptive LR override to the rollback-reduced value
                    self.adaptive_lr_override = Some(*new_lr as f32);
                    crate::training_loop::AdaptiveAction::Rollback
                }
                crate::adaptive_lr::LrEvent::EarlyStop { .. } => {
                    crate::training_loop::AdaptiveAction::EarlyStop
                }
                _ => crate::training_loop::AdaptiveAction::Continue,
            };

            if !matches!(event, crate::adaptive_lr::LrEvent::Scheduled) {
                for cb in &mut self.callbacks {
                    cb.on_lr_event(&format!("{event}"));
                }
            }

            action
        } else {
            crate::training_loop::AdaptiveAction::Continue
        }
    }

    /// Check if the adaptive LR controller recommends snapshotting the current weights.
    /// Must call `ctrl.should_snapshot_best(step)` to update `best_ema_step` — without
    /// this call, `best_ema_step` is never set and snapshots never trigger.
    pub(super) fn should_snapshot_best(&mut self) -> bool {
        if let Some(ref mut ctrl) = self.adaptive_lr {
            ctrl.should_snapshot_best(self.step)
        } else {
            false
        }
    }

    /// Compute per-token log probabilities for a sequence.
    ///
    /// Gathers each token's log-prob without materializing the full
    /// `[B, S, V]` log_softmax tensor (~4 GB for 128K-vocab models at typical
    /// batch sizes), in f32 whatever the logits' dtype.
    ///
    /// Returns `(per_token_logps, completion_mask)` both `[B, T]` where `T = seq_len - 1`
    /// (shifted for next-token prediction). The mask is 1.0 for valid completion
    /// tokens and 0.0 for prompt/padding tokens.
    pub fn compute_per_token_logps(
        &self,
        logits: &Array,
        labels: &Array,
        temperature: Option<f32>,
    ) -> GrpoResult<(Array, Array)> {
        Ok(crate::logprob_utils::shifted_selective_log_softmax(
            logits,
            labels,
            temperature,
        )?)
    }

    /// Compute per-token log probabilities directly from hidden states and
    /// the LM head via CutCrossEntropy when possible, avoiding `[B, S, V]`
    /// logit materialization.
    pub(super) fn compute_policy_logps_cce<M: TrainableModel>(
        model: &mut M,
        input_ids: &Array,
        labels: &Array,
        temperature: Option<f32>,
    ) -> std::result::Result<Option<(Array, Array)>, Exception> {
        let Some(head) = model.lm_head() else {
            return Ok(None);
        };
        let Some(hidden_res) = model.forward_hidden(input_ids, None) else {
            return Ok(None);
        };
        let hidden = hidden_res.map_err(|e| Exception::custom(e.to_string()))?;
        head.shifted_per_token_logps(&hidden, labels, temperature)
    }

    /// Compute advantages using group-relative normalization
    /// ([`group_advantages`], whitened as the config says).
    pub fn compute_advantages(&self, rewards: &[f64], num_prompts: usize) -> GrpoResult<Vec<f64>> {
        group_advantages(rewards, num_prompts, self.config.whiten_advantages)
    }

    /// Apply the overlong penalty and dynamic sampling to a scored group;
    /// `false` when the group should not be trained on.
    pub(super) fn prepare_group_for_loss(&self, group: &mut CompletionGroup) -> bool {
        if let Some(penalty) = self.config.dapo_overlong_penalty {
            for (reward, stopped_by_length) in
                group.rewards.iter_mut().zip(group.stopped_by_length.iter())
            {
                if *stopped_by_length {
                    *reward += penalty;
                }
            }
        }

        if group.rewards.len() < self.config.dapo_min_group_size {
            tracing::debug!(
                "DAPO: skipping group with {} completions (< {})",
                group.rewards.len(),
                self.config.dapo_min_group_size
            );
            return false;
        }

        if self.config.dapo_dynamic_sampling {
            let correct = group
                .rewards
                .iter()
                .filter(|&&reward| reward > self.config.dapo_accuracy_reward_threshold)
                .count();
            let accuracy = correct as f64 / group.rewards.len() as f64;
            let min_acc = self.config.dapo_dynamic_sampling_min_accuracy;
            let max_acc = 1.0 - min_acc;
            if accuracy <= min_acc || accuracy >= max_acc {
                tracing::debug!(
                    "DAPO: dynamic sampling skipped group with accuracy={:.3}",
                    accuracy
                );
                return false;
            }
        }

        true
    }

    /// The GRPO loss for one batch of completions: [`grpo_loss`] under this
    /// trainer's configuration.
    pub fn compute_grpo_loss(
        &self,
        per_token_logps: &Array,
        old_per_token_logps: &Array,
        ref_per_token_logps: Option<&Array>,
        advantages: &Array,
        completion_mask: &Array,
    ) -> GrpoLoss {
        grpo_loss(
            &self.config,
            per_token_logps,
            old_per_token_logps,
            ref_per_token_logps,
            advantages,
            completion_mask,
        )
    }

    /// Prepare a training batch from completion groups.
    pub fn prepare_batch(&mut self, groups: &[CompletionGroup]) -> GrpoResult<PreparedBatch> {
        let mut all_prompts = Vec::new();
        let mut all_completions = Vec::new();
        let mut all_rewards = Vec::new();

        for group in groups {
            for completion in &group.completion_ids {
                all_prompts.push(group.prompt_ids.clone());
                all_completions.push(completion.clone());
            }
            all_rewards.extend(&group.rewards);
        }

        let advantages = self.compute_advantages(&all_rewards, groups.len())?;

        Ok((all_prompts, all_completions, advantages))
    }
}
