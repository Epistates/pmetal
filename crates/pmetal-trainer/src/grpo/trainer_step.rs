//! GRPO single-step training loop.

#[allow(unused_imports)]
use super::*;

impl GrpoTrainer {
    /// Train on one generation batch of completion groups.
    ///
    /// 1. Build padded input_ids / labels / completion_mask tensors.
    /// 2. With `beta > 0`, compute the reference model's log-probs once.
    /// 3. `num_iterations` times: set the scheduled learning rate through
    ///    `set_lr`, take `value_and_grad` of [`grpo_loss`], clip the gradient
    ///    to `max_grad_norm` and update.
    ///
    /// The policy that generated the batch is the policy before the first
    /// update, so its log-probs are the first update's own forward, detached:
    /// the ratio of that update is exactly 1 and no separate forward is spent
    /// on it. The later updates take their ratios against those log-probs,
    /// which is what clipping bounds.
    ///
    /// When `vlm_mode` is enabled and the groups contain `pixel_values`, the policy
    /// forward passes use `forward_with_images` to condition on visual inputs.
    pub fn train_step<M, R, O>(
        &mut self,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        groups: &[CompletionGroup],
        optimizer: &mut O,
        set_lr: &mut impl FnMut(&mut O, f32),
    ) -> GrpoResult<GrpoIterationStats>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
    {
        self.train_step_inner(policy_model, ref_model, groups, optimizer, set_lr, None)
    }

    /// [`train_step`](Self::train_step) with a teacher term blended into the
    /// loss (RLKD).
    pub(crate) fn train_step_with_teacher<M, R, O>(
        &mut self,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        groups: &[CompletionGroup],
        optimizer: &mut O,
        set_lr: &mut impl FnMut(&mut O, f32),
        teacher: &mut TeacherTerm<'_>,
    ) -> GrpoResult<GrpoIterationStats>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
    {
        self.train_step_inner(
            policy_model,
            ref_model,
            groups,
            optimizer,
            set_lr,
            Some(teacher),
        )
    }

    /// [`run`](Self::run) with a teacher term blended into the loss (RLKD).
    #[expect(
        clippy::too_many_arguments,
        reason = "the models, data, teacher and optimizer of one run"
    )]
    pub(crate) fn run_with_teacher<M, R, O, F>(
        &mut self,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        tokenizer: &pmetal_data::Tokenizer,
        prompts: &[GrpoPrompt],
        reward_fn: &CombinedReward,
        teacher: &mut TeacherTerm<'_>,
        optimizer: &mut O,
        set_optimizer_lr: F,
    ) -> GrpoResult<()>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
        F: FnMut(&mut O, f32),
    {
        self.drive(
            policy_model,
            ref_model,
            tokenizer,
            prompts,
            &mut SyncScorer(reward_fn),
            Some(teacher),
            optimizer,
            set_optimizer_lr,
        )
    }

    pub(crate) fn train_step_inner<M, R, O>(
        &mut self,
        policy_model: &mut M,
        ref_model: Option<&mut R>,
        groups: &[CompletionGroup],
        optimizer: &mut O,
        set_lr: &mut impl FnMut(&mut O, f32),
        mut teacher: Option<&mut TeacherTerm<'_>>,
    ) -> GrpoResult<GrpoIterationStats>
    where
        M: TrainableModel,
        R: ReferenceLogpsModel,
        O: Optimizer + pmetal_runtime::compat::optimizers::Updatable,
    {
        let start_time = Instant::now();
        let use_adapter_bypass_ref =
            self.config.beta > 0.0 && ref_model.is_none() && policy_model.supports_adapter_bypass();
        if self.config.beta > 0.0 && ref_model.is_none() && !use_adapter_bypass_ref {
            return Err(GrpoError::Config(format!(
                "beta is {} but no reference model was given: the KL penalty needs one \
                 (or set beta to 0)",
                self.config.beta
            )));
        }
        let (all_prompts, all_completions, advantages) = self.prepare_batch(groups)?;

        // Collect raw rewards for logging before they're normalized into advantages
        let raw_rewards: Vec<f64> = groups
            .iter()
            .flat_map(|g| g.rewards.iter().copied())
            .collect();

        let n_completions = all_completions.len();
        if n_completions == 0 {
            return Err(GrpoError::Config("no completions to train on".into()));
        }
        let adv_array = Array::from_slice(
            &advantages.iter().map(|&a| a as f32).collect::<Vec<_>>(),
            &[n_completions as i32],
        );

        let max_len = all_prompts
            .iter()
            .zip(all_completions.iter())
            .map(|(p, c)| p.len() + c.len())
            .max()
            .unwrap_or(0);

        let mut input_ids_vec = Vec::with_capacity(n_completions * max_len);
        let mut labels_vec = Vec::with_capacity(n_completions * max_len);

        // Flatten optional per-completion observation masks alongside the groups.
        let all_masks: Vec<Option<&[bool]>> = groups
            .iter()
            .flat_map(|g| {
                let n = g.completion_ids.len();
                (0..n).map(move |i| {
                    g.completion_masks
                        .as_ref()
                        .and_then(|ms| ms.get(i))
                        .map(Vec::as_slice)
                })
            })
            .collect();

        for ((p, c), token_mask) in all_prompts
            .iter()
            .zip(all_completions.iter())
            .zip(all_masks.iter())
        {
            let mut ids = p.clone();
            ids.extend(c);

            let mut labels = vec![-100i32; p.len()];
            match token_mask {
                Some(mask_slice) => {
                    labels.extend(c.iter().enumerate().map(|(idx, &id)| {
                        if mask_slice.get(idx).copied().unwrap_or(true) {
                            id as i32
                        } else {
                            -100
                        }
                    }));
                }
                None => labels.extend(c.iter().map(|&id| id as i32)),
            }

            let pad_len = max_len - ids.len();
            ids.extend(vec![0; pad_len]);
            labels.extend(vec![-100; pad_len]);

            input_ids_vec.extend(ids.iter().map(|&id| id as i32));
            labels_vec.extend(labels);
        }

        let input_ids = Array::from_slice(&input_ids_vec, &[n_completions as i32, max_len as i32]);
        let labels = Array::from_slice(&labels_vec, &[n_completions as i32, max_len as i32]);
        let mask = completion_mask(&labels);

        // Collect pixel values from groups for VLM forward passes. Each
        // group's images are replicated once per completion so the pixel
        // tensor's batch matches `input_ids`' `[n_completions, seq_len]`.
        let pixel_values: Option<Array> = if self.config.vlm_mode {
            let all_images: Vec<Array> = groups
                .iter()
                .filter_map(|g| {
                    g.pixel_values
                        .as_ref()
                        .map(|imgs| (imgs, g.completion_ids.len()))
                })
                .flat_map(|(imgs, n_completions)| {
                    std::iter::repeat_n(imgs.iter().cloned(), n_completions).flatten()
                })
                .collect();
            stack_pixel_values(&all_images)
        } else {
            None
        };

        // Temperature for log-prob computation (None = 1.0, no scaling)
        let temperature = if (self.config.temperature - 1.0).abs() > 1e-8 {
            Some(self.config.temperature as f32)
        } else {
            None
        };

        // The reference model's log-probs, computed once for the batch. When
        // no separate reference model is provided on a LoRA policy, temporarily
        // bypass adapters so the frozen base weights serve as the reference
        // model at zero extra VRAM cost.
        let ref_per_token_logps = match ref_model {
            Some(ref_m) if self.config.beta > 0.0 => {
                let ref_logps = if pixel_values.is_some() {
                    let ref_logits =
                        ref_m.forward_with_images(&input_ids, pixel_values.as_ref())?;
                    let (logps, _) =
                        self.compute_per_token_logps(&ref_logits, &labels, temperature)?;
                    logps
                } else {
                    match ref_m.shifted_per_token_logps_cce(&input_ids, &labels, temperature)? {
                        Some((logps, _)) => logps,
                        None => {
                            let ref_logits = ref_m.forward(input_ids.clone())?;
                            let (logps, _) =
                                self.compute_per_token_logps(&ref_logits, &labels, temperature)?;
                            logps
                        }
                    }
                };
                ref_logps.eval();
                Some(ref_logps)
            }
            None if use_adapter_bypass_ref => {
                policy_model.set_adapters_enabled(false);
                let ref_res = if pixel_values.is_none() {
                    match Self::compute_policy_logps_cce(
                        policy_model,
                        &input_ids,
                        &labels,
                        temperature,
                    ) {
                        Ok(Some((ref_logps, _))) => Ok(ref_logps),
                        Ok(None) => policy_model
                            .forward(&input_ids, None)
                            .map_err(|e| Exception::custom(e.to_string()))
                            .and_then(|logits| {
                                self.compute_per_token_logps(&logits, &labels, temperature)
                                    .map(|(lp, _)| lp)
                                    .map_err(|e| Exception::custom(e.to_string()))
                            }),
                        Err(e) => Err(e),
                    }
                } else {
                    policy_model
                        .forward_with_images(&input_ids, None, pixel_values.as_ref())
                        .map_err(|e| Exception::custom(e.to_string()))
                        .and_then(|logits| {
                            self.compute_per_token_logps(&logits, &labels, temperature)
                                .map(|(lp, _)| lp)
                                .map_err(|e| Exception::custom(e.to_string()))
                        })
                };
                policy_model.set_adapters_enabled(true);
                let ref_logps = ref_res.map_err(GrpoError::Mlx)?;
                ref_logps.eval();
                Some(ref_logps)
            }
            _ => None,
        };

        // The teacher's logits, once for the batch and outside the gradient:
        // a constant of every update.
        let teacher_logits = match teacher.as_deref_mut() {
            Some(term) => {
                let logits = term
                    .model
                    .forward_teacher_with_images(&input_ids, pixel_values.as_ref())?;
                logits.eval();
                Some(logits)
            }
            None => None,
        };

        let pixel_values_ref = pixel_values.as_ref();
        let iterations = self.config.num_iterations.max(1);
        let max_grad_norm = self.training_config.max_grad_norm as f32;
        let mut losses = Vec::with_capacity(iterations);
        let mut policy_losses = Vec::with_capacity(iterations);
        let mut kls = Vec::with_capacity(iterations);
        let mut clip_fractions = Vec::with_capacity(iterations);
        let mut distill_losses = Vec::with_capacity(iterations);
        let mut rl_losses = Vec::with_capacity(iterations);
        let mut alphas = Vec::with_capacity(iterations);
        // The generating policy's log-probs: the first update's, detached.
        let mut old_per_token_logps: Option<Array> = None;

        for _ in 0..iterations {
            let stash: std::cell::RefCell<Option<(GrpoLoss, Array, Option<Array>)>> =
                std::cell::RefCell::new(None);
            let old_ref = old_per_token_logps.as_ref();
            let total_steps = self.schedule_total_steps.unwrap_or(0);
            let blend = teacher
                .as_deref()
                .map(|term| (term.alpha_at(self.step, total_steps), term));
            if let Some((alpha, _)) = &blend {
                alphas.push(*alpha);
            }
            let teacher_logits_ref = teacher_logits.as_ref();
            let loss_fn =
                |model: &mut M,
                 (input_ids, labels, adv_array, mask): (&Array, &Array, &Array, &Array)|
                 -> std::result::Result<Array, Exception> {
                    let (per_token_logps, logits_for_teacher) = if pixel_values_ref.is_none()
                        && teacher_logits_ref.is_none()
                    {
                        match Self::compute_policy_logps_cce(model, input_ids, labels, temperature)?
                        {
                            Some((logps, _)) => (logps, None),
                            None => {
                                let logits = model
                                    .forward_with_images(input_ids, None, pixel_values_ref)
                                    .map_err(|e| Exception::custom(e.to_string()))?;
                                let (logps, _) = self
                                    .compute_per_token_logps(&logits, labels, temperature)
                                    .map_err(|e| Exception::custom(e.to_string()))?;
                                (logps, Some(logits))
                            }
                        }
                    } else {
                        let logits = model
                            .forward_with_images(input_ids, None, pixel_values_ref)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                        let (logps, _) = self
                            .compute_per_token_logps(&logits, labels, temperature)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                        (logps, Some(logits))
                    };
                    let detached = per_token_logps.stop_gradient();
                    let parts = self.compute_grpo_loss(
                        &per_token_logps,
                        old_ref.unwrap_or(&detached),
                        ref_per_token_logps.as_ref(),
                        adv_array,
                        mask,
                    );
                    // (1 − α) · RL + α · distillation, over the completion tokens.
                    let (total, distill) =
                        match (&blend, teacher_logits_ref, logits_for_teacher.as_ref()) {
                            (Some((alpha, term)), Some(teacher_logits), Some(logits)) => {
                                let distill = term.distillation(teacher_logits, logits, mask)?;
                                let total = parts
                                    .total
                                    .multiply(&Array::from_f32(1.0 - alpha))
                                    .add(&distill.multiply(&Array::from_f32(*alpha)));
                                (total, Some(distill))
                            }
                            _ => (parts.total.clone(), None),
                        };
                    *stash.borrow_mut() = Some((parts, detached, distill));
                    Ok(total)
                };

            set_lr(optimizer, self.get_learning_rate());
            let (loss, mut grads) = {
                let mut loss_and_grad_fn = nn::value_and_grad(loss_fn);
                loss_and_grad_fn(policy_model, (&input_ids, &labels, &adv_array, &mask))?
            };
            let (parts, detached, distill) = stash
                .into_inner()
                .expect("value_and_grad calls the loss closure once");
            let (step_loss, _) = crate::step_check::clip_and_check_step(
                self.step + 1,
                &mut grads,
                max_grad_norm,
                &loss,
                [
                    &detached,
                    &parts.total,
                    &parts.policy,
                    &parts.kl,
                    &parts.clip_fraction,
                ]
                .into_iter()
                .chain(distill.iter()),
            )?;
            crate::step_check::apply_and_materialize(policy_model, optimizer, grads)?;

            rl_losses.push(parts.total.item_f32());
            if let Some(distill) = &distill {
                distill_losses.push(distill.item_f32());
            }
            if old_per_token_logps.is_none() {
                old_per_token_logps = Some(detached);
            }
            losses.push(step_loss);
            policy_losses.push(parts.policy.item_f32());
            kls.push(parts.kl.item_f32());
            clip_fractions.push(parts.clip_fraction.item_f32());
            self.step += 1;
        }

        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        let mean_reward = raw_rewards.iter().sum::<f64>() / raw_rewards.len().max(1) as f64;
        let mean_adv = advantages.iter().sum::<f64>() / advantages.len().max(1) as f64;
        let tokens: usize = all_completions.iter().map(Vec::len).sum();

        Ok(GrpoIterationStats {
            step: self.step,
            loss: mean(&losses),
            kl: mean(&kls),
            policy_loss: mean(&policy_losses),
            clip_fraction: mean(&clip_fractions),
            iterations,
            reward: mean_reward as f32,
            advantage: mean_adv as f32,
            rl_loss: mean(&rl_losses),
            distill_loss: mean(&distill_losses),
            alpha: mean(&alphas),
            completion_length: tokens as f32 / n_completions as f32,
            completions_per_second: n_completions as f32
                / start_time.elapsed().as_secs_f32().max(1e-9),
        })
    }
}
