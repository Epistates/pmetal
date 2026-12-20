//! GRPO rollout generation, multi-turn sampling, and outer training loops.

#[allow(unused_imports)]
use super::*;

impl GrpoTrainer {
    /// Generate the group of completions for a prompt: the prompt prefilled
    /// once (from the prefix cache where a repeat allows) and every
    /// completion decoded together, one batched forward per step.
    ///
    /// The completions are sampled from the policy itself, which GRPO's
    /// importance ratios assume, so no draft model is involved. A configured
    /// seed gives each rollout its own stream.
    pub fn generate_completions<M>(
        &mut self,
        model: &mut M,
        prompt_tokens: &[u32],
        tokenizer: &pmetal_data::Tokenizer,
    ) -> GrpoResult<pmetal_models::rl_generation::BatchedGenerationOutput>
    where
        M: TrainableModel,
    {
        let stop_tokens = if self.config.stop_tokens.is_empty() {
            tokenizer.eos_token_id().into_iter().collect()
        } else {
            self.config.stop_tokens.clone()
        };
        let seed = self
            .config
            .seed
            .map(|seed| pmetal_runtime::decode::draw_bits(seed, self.rollouts));
        self.rollouts += 1;
        let kv_cache_mode = match self.config.kv_cache_mode.as_deref() {
            Some(spec) => {
                let head_dim = match self.cached_head_dim {
                    Some(d) => d,
                    None => {
                        let d = model
                            .create_cache(1)
                            .map(|c| c.config().head_dim)
                            .unwrap_or(128);
                        self.cached_head_dim = Some(d);
                        d
                    }
                };
                crate::rollout::parse_kv_cache_mode(spec, head_dim).map_err(GrpoError::Config)?
            }
            None => None,
        };
        crate::rollout::sample_completions(
            model,
            prompt_tokens,
            &crate::rollout::RolloutConfig {
                num_generations: self.config.num_generations,
                max_new_tokens: self.config.max_completion_length,
                temperature: self.config.temperature as f32,
                top_p: self.config.top_p as f32,
                top_k: self.config.top_k,
                min_p: self.config.min_p as f32,
                stop_tokens,
                seed,
                max_len: self.config.max_prompt_length + self.config.max_completion_length,
                kv_cache_bits: self.config.kv_cache_bits,
                kv_cache_mode,
            },
        )
        .map_err(|e| GrpoError::Generation(e.to_string()))
    }

    /// Sample a multi-turn agentic RLVR [`CompletionGroup`] against `env`
    /// using [`crate::rollout::sample_multiturn_trajectories`], preserving
    /// observation-token loss masking (`completion_masks`) ready for
    /// [`Self::train_step`].
    pub fn sample_multiturn_group<M, E>(
        &mut self,
        model: &mut M,
        prompt_tokens: &[u32],
        tokenizer: &pmetal_data::Tokenizer,
        env: &mut E,
        max_turns: usize,
        max_tokens_per_turn: usize,
    ) -> GrpoResult<CompletionGroup>
    where
        M: TrainableModel,
        E: crate::rollout::RolloutEnvironment,
    {
        let stop_tokens = if self.config.stop_tokens.is_empty() {
            tokenizer.eos_token_id().into_iter().collect()
        } else {
            self.config.stop_tokens.clone()
        };
        let seed = self
            .config
            .seed
            .map(|seed| pmetal_runtime::decode::draw_bits(seed, self.rollouts));
        self.rollouts += 1;
        let kv_cache_mode = match self.config.kv_cache_mode.as_deref() {
            Some(spec) => {
                let head_dim = match self.cached_head_dim {
                    Some(d) => d,
                    None => {
                        let d = model
                            .create_cache(1)
                            .map(|c| c.config().head_dim)
                            .unwrap_or(128);
                        self.cached_head_dim = Some(d);
                        d
                    }
                };
                crate::rollout::parse_kv_cache_mode(spec, head_dim).map_err(GrpoError::Config)?
            }
            None => None,
        };
        let cfg = crate::rollout::MultiTurnConfig {
            rollout: crate::rollout::RolloutConfig {
                num_generations: self.config.num_generations,
                max_new_tokens: self.config.max_completion_length,
                temperature: self.config.temperature as f32,
                top_p: self.config.top_p as f32,
                top_k: self.config.top_k,
                min_p: self.config.min_p as f32,
                stop_tokens,
                seed,
                max_len: self.config.max_prompt_length + self.config.max_completion_length,
                kv_cache_bits: self.config.kv_cache_bits,
                kv_cache_mode,
            },
            max_turns,
            max_tokens_per_turn,
        };
        let trajectories =
            crate::rollout::sample_multiturn_trajectories(model, prompt_tokens, env, &cfg)
                .map_err(|e| GrpoError::Generation(e.to_string()))?;
        let completion_ids = trajectories
            .iter()
            .map(|t| t.completion_ids.clone())
            .collect();
        let rewards = trajectories.iter().map(|t| t.reward).collect();
        let stopped_by_length = trajectories.iter().map(|t| t.stopped_by_length).collect();
        let masks = trajectories.iter().map(|t| t.loss_mask.clone()).collect();
        Ok(CompletionGroup {
            prompt_ids: prompt_tokens.to_vec(),
            completion_ids,
            rewards,
            stopped_by_length,
            completion_masks: Some(masks),
            pixel_values: None,
        })
    }

    /// Run the full GRPO training loop: every prompt in turn, for the
    /// configured epochs, sample, score, learn.
    #[expect(
        clippy::too_many_arguments,
        reason = "public API: the models, data and optimizer"
    )]
    pub fn run<M, R, O, F>(
        &mut self,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        tokenizer: &pmetal_data::Tokenizer,
        prompts: &[GrpoPrompt],
        reward_fn: &CombinedReward,
        optimizer: &mut O,
        set_optimizer_lr: F,
    ) -> GrpoResult<()>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
        F: FnMut(&mut O, f32),
    {
        info!("Starting GRPO training loop...");
        self.drive(
            policy_model,
            ref_model,
            tokenizer,
            prompts,
            &mut SyncScorer(reward_fn),
            None,
            optimizer,
            set_optimizer_lr,
        )
    }

    /// Run an agentic multi-turn RLVR GRPO training loop against `env`.
    ///
    /// Samples [`CompletionGroup`]s with observation-token loss masks via
    /// [`sample_multiturn_group`](Self::sample_multiturn_group) and runs the
    /// same adaptive-LR, checkpointing, logging, and callback lifecycle as
    /// [`run`](Self::run).
    #[expect(
        clippy::too_many_arguments,
        reason = "public API: the models, data, environment, turn limits and optimizer"
    )]
    pub fn run_multiturn<M, R, E, O, F>(
        &mut self,
        policy_model: &mut M,
        mut ref_model: Option<&mut R>,
        tokenizer: &pmetal_data::Tokenizer,
        prompts: &[GrpoPrompt],
        env: &mut E,
        max_turns: usize,
        max_tokens_per_turn: usize,
        optimizer: &mut O,
        mut set_optimizer_lr: F,
    ) -> GrpoResult<()>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        E: crate::rollout::RolloutEnvironment,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
        F: FnMut(&mut O, f32),
    {
        if prompts.is_empty() {
            return Err(GrpoError::Config("no prompts to train on".into()));
        }
        let n_epochs = self.training_config.num_epochs;
        let total_steps = self.plan_schedule(prompts.len());

        for cb in &mut self.callbacks {
            cb.on_train_start();
        }

        let mut flow = Flow::Continue;
        let outcome = (|| -> GrpoResult<()> {
            'epochs: for epoch in 0..n_epochs {
                self.epoch = epoch;
                info!("Epoch {}/{}", epoch + 1, n_epochs);

                for prompt in prompts {
                    let started = Instant::now();
                    let group = self.sample_multiturn_group(
                        policy_model,
                        &prompt.input_ids,
                        tokenizer,
                        env,
                        max_turns,
                        max_tokens_per_turn,
                    )?;
                    flow = self.learn_group(
                        group,
                        started,
                        policy_model,
                        ref_model.as_deref_mut(),
                        optimizer,
                        &mut set_optimizer_lr,
                        None,
                        total_steps,
                    )?;
                    if flow != Flow::Continue {
                        break 'epochs;
                    }
                    if self.reached_max_steps() {
                        info!("Reached max_steps={} optimizer steps, stopping", self.step);
                        return Ok(());
                    }
                }
            }
            Ok(())
        })();

        for cb in &mut self.callbacks {
            cb.on_train_end();
        }
        outcome?;
        match flow {
            Flow::Cancelled => Err(GrpoError::Cancelled),
            Flow::EarlyStop => Ok(()),
            Flow::Continue => {
                self.maybe_save_checkpoint(policy_model, self.last_loss.unwrap_or(0.0), true)
            }
        }
    }

    /// Run GRPO training with pipelined (asynchronous) reward scoring.
    ///
    /// Identical to [`run`](Self::run) except that `reward_fn` is scored on a
    /// background thread, so the scoring of one batch overlaps the generation
    /// of the next:
    ///
    /// ```text
    /// Step N:   Generate → Submit score (bg thread)
    /// Step N+1: Generate → Collect N, Submit N+1 → Train on N
    /// ```
    ///
    /// The batch trained on was generated one step earlier (see
    /// [`GrpoConfig::async_rewards`]), and the thread sees prompts, texts and
    /// reference answers but not images.
    ///
    /// # Errors
    ///
    /// Same as `run`, plus [`GrpoError::Reward`] if the background scorer
    /// thread terminates unexpectedly.
    #[expect(
        clippy::too_many_arguments,
        reason = "public API: the models, data and optimizer"
    )]
    pub fn run_async<M, R, O, F>(
        &mut self,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        tokenizer: &pmetal_data::Tokenizer,
        prompts: &[GrpoPrompt],
        reward_fn: Box<dyn RewardFunction>,
        optimizer: &mut O,
        set_optimizer_lr: F,
    ) -> GrpoResult<()>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
        F: FnMut(&mut O, f32),
    {
        use crate::ane_reward::{AsyncRewardModel, PipelinedGrpoSession};

        info!("Starting GRPO training loop (pipelined reward scoring via AsyncRewardModel)...");
        let async_reward = AsyncRewardModel::new(reward_fn);
        let mut scorer = AsyncScorer(PipelinedGrpoSession::new(&async_reward));
        self.drive(
            policy_model,
            ref_model,
            tokenizer,
            prompts,
            &mut scorer,
            None,
            optimizer,
            set_optimizer_lr,
        )
    }

    /// The loop both entry points share. The scorer decides when a batch's
    /// rewards are ready: at once, or a step later.
    #[expect(
        clippy::too_many_arguments,
        reason = "the models, data, scorer and optimizer of one run"
    )]
    pub(super) fn drive<M, R, O, F>(
        &mut self,
        policy_model: &mut M,
        mut ref_model: Option<&mut R>,
        tokenizer: &pmetal_data::Tokenizer,
        prompts: &[GrpoPrompt],
        scorer: &mut dyn Scorer,
        mut teacher: Option<&mut TeacherTerm<'_>>,
        optimizer: &mut O,
        mut set_optimizer_lr: F,
    ) -> GrpoResult<()>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
        F: FnMut(&mut O, f32),
    {
        if prompts.is_empty() {
            return Err(GrpoError::Config("no prompts to train on".into()));
        }
        let n_epochs = self.training_config.num_epochs;
        let total_steps = self.plan_schedule(prompts.len());

        for cb in &mut self.callbacks {
            cb.on_train_start();
        }

        let mut flow = Flow::Continue;
        let outcome = (|| -> GrpoResult<()> {
            let mut pending: VecDeque<PendingBatch> = VecDeque::new();
            'epochs: for epoch in 0..n_epochs {
                self.epoch = epoch;
                info!("Epoch {}/{}", epoch + 1, n_epochs);

                for prompt in prompts {
                    let started = Instant::now();
                    let generated =
                        self.generate_completions(policy_model, &prompt.input_ids, tokenizer)?;

                    let prompt_text = tokenizer
                        .decode(&prompt.input_ids)
                        .map_err(|e| GrpoError::Tokenizer(e.to_string()))?;
                    let n = generated.token_ids.len();
                    let mut completions_text = Vec::with_capacity(n);
                    for ids in &generated.token_ids {
                        completions_text.push(
                            tokenizer
                                .decode(&ids[prompt.input_ids.len()..])
                                .map_err(|e| GrpoError::Tokenizer(e.to_string()))?,
                        );
                    }

                    // Images load once per prompt; a failure falls back to text.
                    let sample_images: Option<Vec<Array>> = if self.config.vlm_mode {
                        match &prompt.images {
                            Some(paths) if !paths.is_empty() => {
                                match load_images(paths, self.config.max_image_size) {
                                    Ok(imgs) => Some(imgs),
                                    Err(e) => {
                                        tracing::warn!("VLM: failed to load images: {e}");
                                        None
                                    }
                                }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let images = sample_images.as_ref().map(|imgs| vec![imgs.clone(); n]);

                    let ready = scorer.submit(ScoreRequest {
                        prompts: vec![prompt_text; n],
                        completions: completions_text,
                        references: vec![prompt.reference.clone(); n],
                        columns: vec![prompt.columns.clone(); n],
                        images,
                    })?;
                    pending.push_back(PendingBatch {
                        prompt_ids: prompt.input_ids.clone(),
                        completions: generated
                            .token_ids
                            .iter()
                            .zip(&generated.stopped_by_length)
                            .map(|(ids, &by_length)| {
                                (ids[prompt.input_ids.len()..].to_vec(), by_length)
                            })
                            .collect(),
                        pixel_values: sample_images,
                        started,
                    });

                    if let Some(rewards) = ready {
                        let batch = pending
                            .pop_front()
                            .expect("a batch is pending for every scored request");
                        flow = self.learn(
                            batch,
                            rewards,
                            policy_model,
                            ref_model.as_deref_mut(),
                            optimizer,
                            &mut set_optimizer_lr,
                            teacher.as_deref_mut(),
                            total_steps,
                        )?;
                        if flow != Flow::Continue {
                            break 'epochs;
                        }
                    }
                    if self.reached_max_steps() {
                        info!("Reached max_steps={} optimizer steps, stopping", self.step);
                        // Let the scorer finish what is in flight, untrained.
                        let _ = scorer.flush();
                        return Ok(());
                    }
                }
            }

            // The batch still being scored when the data ran out.
            while flow == Flow::Continue {
                let Some(rewards) = scorer.flush()? else {
                    break;
                };
                let batch = pending
                    .pop_front()
                    .expect("a batch is pending for every scored request");
                flow = self.learn(
                    batch,
                    rewards,
                    policy_model,
                    ref_model.as_deref_mut(),
                    optimizer,
                    &mut set_optimizer_lr,
                    teacher.as_deref_mut(),
                    total_steps,
                )?;
                if self.reached_max_steps() {
                    break;
                }
            }
            if flow != Flow::Continue {
                // Drain the worker so it is not left blocked on a response.
                let _ = scorer.flush();
            }
            Ok(())
        })();

        for cb in &mut self.callbacks {
            cb.on_train_end();
        }
        outcome?;
        match flow {
            Flow::Cancelled => Err(GrpoError::Cancelled),
            Flow::EarlyStop => Ok(()),
            Flow::Continue => {
                self.maybe_save_checkpoint(policy_model, self.last_loss.unwrap_or(0.0), true)
            }
        }
    }

    /// Learn from a scored batch: build a [`CompletionGroup`] and delegate to
    /// [`learn_group`](Self::learn_group).
    #[expect(
        clippy::too_many_arguments,
        reason = "the batch, the models and the optimizer of one step"
    )]
    pub(super) fn learn<M, R, O>(
        &mut self,
        batch: PendingBatch,
        rewards: Vec<f64>,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        optimizer: &mut O,
        set_optimizer_lr: &mut impl FnMut(&mut O, f32),
        teacher: Option<&mut TeacherTerm<'_>>,
        total_steps: usize,
    ) -> GrpoResult<Flow>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
    {
        let mut group = CompletionGroup::new(batch.prompt_ids, self.config.num_generations);
        for ((ids, by_length), reward) in batch.completions.into_iter().zip(rewards) {
            group.add_completion(ids, reward, by_length);
        }
        group.pixel_values = batch.pixel_values;
        self.learn_group(
            group,
            batch.started,
            policy_model,
            ref_model,
            optimizer,
            set_optimizer_lr,
            teacher,
            total_steps,
        )
    }

    /// Train one step from a [`CompletionGroup`] and run the adaptive-LR,
    /// checkpointing, logging, and callback lifecycle shared by single-turn
    /// and multi-turn GRPO loops.
    #[expect(
        clippy::too_many_arguments,
        reason = "the group, the models and the optimizer of one step"
    )]
    pub(super) fn learn_group<M, R, O>(
        &mut self,
        mut group: CompletionGroup,
        started: Instant,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        optimizer: &mut O,
        set_optimizer_lr: &mut impl FnMut(&mut O, f32),
        teacher: Option<&mut TeacherTerm<'_>>,
        total_steps: usize,
    ) -> GrpoResult<Flow>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
    {
        if !self.prepare_group_for_loss(&mut group) {
            return Ok(Flow::Continue);
        }

        let group_tokens: usize = group
            .completion_ids
            .iter()
            .map(|c| group.prompt_ids.len() + c.len())
            .sum();
        let stats = self.train_step_inner(
            policy_model,
            ref_model,
            std::slice::from_ref(&group),
            optimizer,
            set_optimizer_lr,
            teacher,
        )?;
        self.learned += 1;
        self.total_tokens = self.total_tokens.saturating_add(group_tokens);

        let action = self.apply_adaptive_lr_action(stats.loss as f64);

        // Snapshot best weights when loss reaches a new minimum
        if action == crate::training_loop::AdaptiveAction::Continue && self.should_snapshot_best() {
            self.snapshot_best_weights(policy_model);
        }

        // Rollback: restore best weights and reduce LR
        if action == crate::training_loop::AdaptiveAction::Rollback {
            self.restore_best_weights(policy_model);
            let rollback_lr = self
                .adaptive_lr_override
                .unwrap_or(self.training_config.learning_rate as f32);
            set_optimizer_lr(optimizer, rollback_lr);
            tracing::info!(
                "GRPO rollback at step {}: new lr={:.2e}",
                self.step,
                rollback_lr
            );
        }

        // External checkpoint save request via control file
        if action == crate::training_loop::AdaptiveAction::SaveCheckpoint {
            tracing::info!(
                step = self.step,
                "External checkpoint save requested during GRPO"
            );
            self.maybe_save_checkpoint(policy_model, stats.loss as f64, true)?;
        }

        // Graceful stop request via control file
        if action == crate::training_loop::AdaptiveAction::GracefulStop {
            tracing::info!(
                step = self.step,
                "External graceful stop requested during GRPO"
            );
            self.restore_best_weights(policy_model);
            self.maybe_save_checkpoint(policy_model, stats.loss as f64, true)?;
            return Ok(Flow::EarlyStop);
        }

        // Early stop: restore best weights and finish
        if action == crate::training_loop::AdaptiveAction::EarlyStop {
            self.restore_best_weights(policy_model);
            tracing::info!("Early stopping GRPO training — adaptive LR exhausted rollbacks.");
            self.maybe_save_checkpoint(policy_model, stats.loss as f64, true)?;
            return Ok(Flow::EarlyStop);
        }

        self.maybe_save_checkpoint(policy_model, stats.loss as f64, false)?;

        let step_ms = started.elapsed().as_secs_f64() * 1000.0;
        let lr = self.get_learning_rate();
        let log_every = self.training_config.logging_steps.max(1);
        if (self.learned - 1) % log_every == 0 {
            info!(
                "Step {}: loss={:.4}, kl={:.4}, reward={:.4}, clip_fraction={:.3} over {} update(s), \
                 lr={:.2e}, completion_len={:.1}",
                stats.step,
                stats.loss,
                stats.kl,
                stats.reward,
                stats.clip_fraction,
                stats.iterations,
                lr,
                stats.completion_length,
            );
        }

        if !self.callbacks.is_empty() {
            // GRPO doesn't track tokens the same way, so `tok_sec` and
            // `tokens` stay 0.
            let mut metrics = pmetal_core::StepMetrics::default();
            metrics.step = self.step;
            metrics.epoch = self.epoch;
            metrics.total_epochs = self.training_config.num_epochs;
            metrics.total_steps = total_steps;
            metrics.loss = stats.loss as f64;
            metrics.lr = lr as f64;
            metrics.total_ms = step_ms;
            for cb in &mut self.callbacks {
                cb.on_step_end_with_metrics(&metrics);
            }
            if self.callbacks.iter().any(|cb| cb.should_stop()) {
                return Ok(Flow::Cancelled);
            }
        }
        Ok(Flow::Continue)
    }
}
