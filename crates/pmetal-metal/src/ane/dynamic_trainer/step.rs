#![allow(unsafe_code)]
//! Single training step and batched training loop.

#[allow(unused_imports)]
use super::*;

impl DynamicAneTrainer {
    /// Run a single training step (forward + backward + grad accumulation).
    ///
    /// Tokens are compact ids when a vocab map is installed; targets may be
    /// [`IGNORE_TARGET`]. The loss is the cross-entropy over the whole
    /// vocabulary, in f32 on the CPU.
    ///
    /// Weight gradient GEMMs are encoded into `batch` (GPU) or run inline (CPU).
    /// The caller (`train_batch`) creates the batch and calls `execute()`.
    pub fn train_step(
        &mut self,
        input_tokens: &[u16],
        target_tokens: &[u16],
        batch: &mut Option<BatchedCommandBuffer>,
    ) -> Result<f32> {
        self.train_step_weighted(input_tokens, target_tokens, batch, 1.0)
            .map(|(loss, _)| loss)
    }

    /// [`Self::train_step`] with the sequence's gradient weighted by `weight`:
    /// the loss is the sequence's own mean, so `train_batch` weights each
    /// sequence by its share of the batch's counted tokens to make the update
    /// the gradient of the mean over *tokens*, not over sequences. Returns the
    /// sequence's mean loss and how many positions counted.
    pub(super) fn train_step_weighted(
        &mut self,
        input_tokens: &[u16],
        target_tokens: &[u16],
        batch: &mut Option<BatchedCommandBuffer>,
        weight: f32,
    ) -> Result<(f32, usize)> {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        let s = self.config.seq_len;
        let v = self.config.vocab_size;
        let qd = self.kernel_config.q_dim();
        let kvd = self.kernel_config.kv_dim();

        assert_eq!(input_tokens.len(), s);
        assert_eq!(target_tokens.len(), s);

        let inputs = self.model_ids(input_tokens);
        let targets = self.model_ids(target_tokens);

        // Take ownership of the reusable step buffers for the duration of this
        // micro-step (returned before exit) so `forward_layer` and `backward_layer`
        // can borrow `&mut self` freely without re-allocating ~300 MB per step.
        let mut bufs = self
            .step_bufs
            .take()
            .unwrap_or_else(|| StepBuffers::new(d, h, s, v, qd, kvd));

        let step_result = (|| -> Result<(f32, usize)> {
            // === Forward pass ===
            accelerate::embed_lookup(&mut bufs.x, &self.embed_weights, &inputs, d, s);

            let fwd_start = std::time::Instant::now();
            for l in 0..self.config.n_layers {
                self.layer_acts[l].layer_in.copy_from_slice(&bufs.x);
                self.forward_layer(l, &mut bufs.x, &mut bufs.sdpa_taps, &mut bufs.ffn_taps)?;
            }
            // Flip the dual-die toggle after all layers have run.
            // All layers in a given step use the same kernel set (A or B), so we
            // flip once here rather than inside forward_layer.
            if self.kernels_b.is_some() {
                self.use_kernel_set_b = !self.use_kernel_set_b;
            }
            self.last_timings.ane_fwd_us += fwd_start.elapsed().as_micros() as u64;

            // Final RMSNorm (timed)
            let rms_start = std::time::Instant::now();
            accelerate::rmsnorm(
                &mut bufs.x_final,
                &bufs.x,
                &self.rms_final,
                d,
                s,
                self.config.rms_norm_eps,
            );
            self.last_timings.rmsnorm_us += rms_start.elapsed().as_micros() as u64;

            // Classifier + loss + backward. When a VocabMap is installed with
            // `compact_vocab < vocab_size`, gather only the active embedding
            // rows for the classifier GEMM and cross-entropy pass, then scatter
            // embedding gradients back to full-vocab ids.
            let grad_scale = self.grad_scale() * weight;
            let loss_fn = self.loss_fn.as_mut().ok_or_else(|| {
                MetalError::InvalidConfig(
                    "Loss function not initialized — call compile_kernels() or set_loss() first"
                        .into(),
                )
            })?;
            let (loss, tokens) = if let Some(ref vm) = self.vocab_map
                && vm.compact_vocab > 0
                && vm.compact_vocab < v
            {
                let cv = vm.compact_vocab;
                bufs.compact_embed.resize(cv * d, 0.0);
                bufs.compact_embed_grad.clear();
                bufs.compact_embed_grad.resize(cv * d, 0.0);
                for (ci, &full_id) in vm.compact_to_full.iter().enumerate() {
                    bufs.compact_embed[ci * d..(ci + 1) * d]
                        .copy_from_slice(&self.embed_weights[full_id * d..(full_id + 1) * d]);
                }
                let compact_targets: Vec<u32> = target_tokens
                    .iter()
                    .map(|&t| {
                        if t == IGNORE_TARGET {
                            IGNORE_INDEX
                        } else {
                            u32::from(t)
                        }
                    })
                    .collect();
                accelerate::gemm(
                    &bufs.compact_embed,
                    &bufs.x_final,
                    &mut bufs.logits[..cv * s],
                    cv,
                    s,
                    d,
                    1.0,
                    0.0,
                    false,
                    false,
                );
                bufs.dlogits[..cv * s].fill(0.0);
                let output = loss_fn.compute(
                    &bufs.logits[..cv * s],
                    &compact_targets,
                    cv,
                    s,
                    grad_scale,
                    &mut bufs.dlogits[..cv * s],
                );
                accelerate::gemm(
                    &bufs.compact_embed,
                    &bufs.dlogits[..cv * s],
                    &mut bufs.dx,
                    d,
                    s,
                    cv,
                    1.0,
                    0.0,
                    true,
                    false,
                );
                accelerate::gemm(
                    &bufs.dlogits[..cv * s],
                    &bufs.x_final,
                    &mut bufs.compact_embed_grad,
                    cv,
                    d,
                    s,
                    1.0,
                    0.0,
                    false,
                    true,
                );
                for (ci, &full_id) in vm.compact_to_full.iter().enumerate() {
                    let src = &bufs.compact_embed_grad[ci * d..(ci + 1) * d];
                    let dst = &mut self.embed_grad[full_id * d..(full_id + 1) * d];
                    for (g, &cg) in dst.iter_mut().zip(src.iter()) {
                        *g += cg;
                    }
                }
                (output.loss, output.tokens)
            } else {
                accelerate::gemm(
                    &self.embed_weights,
                    &bufs.x_final,
                    &mut bufs.logits,
                    v,
                    s,
                    d,
                    1.0,
                    0.0,
                    false,
                    false,
                );

                bufs.dlogits.fill(0.0);
                let output =
                    loss_fn.compute(&bufs.logits, &targets, v, s, grad_scale, &mut bufs.dlogits);

                accelerate::gemm(
                    &self.embed_weights,
                    &bufs.dlogits,
                    &mut bufs.dx,
                    d,
                    s,
                    v,
                    1.0,
                    0.0,
                    true,
                    false,
                );

                // Full embed gradient accumulation (stays on CPU — too large for GPU scratch)
                accelerate::gemm(
                    &bufs.dlogits,
                    &bufs.x_final,
                    &mut self.embed_grad,
                    v,
                    d,
                    s,
                    1.0,
                    1.0,
                    false,
                    true,
                );
                (output.loss, output.tokens)
            };

            // Final RMSNorm backward
            bufs.dy_final.copy_from_slice(&bufs.dx);
            accelerate::rmsnorm_backward(
                &mut bufs.dx,
                &mut self.rms_final_grad,
                &bufs.dy_final,
                &bufs.x,
                &self.rms_final,
                d,
                s,
                self.config.rms_norm_eps,
            );

            // Per-layer backward (reverse order, timed).
            // Commit each layer's GPU dW GEMM batch asynchronously right after
            // encoding it so GPU dW executes concurrently with the next layer's
            // ANE dx backward pass. Every layer writes to its own `layer_grads[l]`
            // buffers and fresh `ScratchPool` slots, so there is zero aliasing.
            let bwd_start = std::time::Instant::now();
            let mut in_flight_gpu = Vec::new();
            let mut first_err: Option<MetalError> = None;
            for l in (0..self.config.n_layers).rev() {
                if let Err(e) = self.backward_layer(l, &mut bufs.dx, batch) {
                    first_err = Some(e);
                    break;
                }
                if self.gpu_dw.is_some()
                    && batch.as_ref().is_some_and(|b| b.dispatch_count() > 0)
                    && let Some(layer_batch) = batch.take()
                {
                    match layer_batch.execute_async() {
                        Ok(cb) => in_flight_gpu.push(cb),
                        Err(e) => {
                            first_err = Some(e);
                            break;
                        }
                    }
                    if l > 0
                        && let Some(ref ctx) = self.metal_ctx
                    {
                        *batch = BatchedCommandBuffer::new(ctx.clone()).ok();
                    }
                }
            }
            for cb in in_flight_gpu {
                objc2_metal::MTLCommandBuffer::waitUntilCompleted(&*cb);
                if first_err.is_none()
                    && let Some(error) = objc2_metal::MTLCommandBuffer::error(&*cb)
                {
                    first_err = Some(MetalError::ExecutionFailed(error.to_string()));
                }
            }
            if let Some(e) = first_err {
                return Err(e);
            }
            self.last_timings.ane_bwd_us += bwd_start.elapsed().as_micros() as u64;

            // Embedding backward (scatter: stays CPU, sparse op)
            accelerate::embed_backward(&mut self.embed_grad, &bufs.dx, &inputs, d, s);

            Ok((loss, tokens))
        })();

        self.step_bufs = Some(bufs);
        step_result
    }

    /// The factor the gradient carries through the backward pass, undone on
    /// the f32 weight gradients after it. The loss is a mean over the
    /// sequence, so each position's gradient is 1/seq of a sum's; at 1024
    /// positions that put the fp16 kernels' gradients below fp16's normal
    /// range and flipped their signs. Scaling by `seq_len` keeps them O(1)
    /// at any length; `loss_scale` applies on top.
    pub(super) fn grad_scale(&self) -> f32 {
        self.config.loss_scale * self.config.seq_len as f32
    }

    /// Learning rate at optimizer `step` of a `max_steps` run: linear warmup,
    /// then cosine to `learning_rate * min_lr_ratio`, which it holds past the
    /// last step. The schedule is `pmetal_core`'s, the one every trainer uses.
    pub(super) fn get_lr(&self, step: usize, max_steps: usize) -> f32 {
        let base_lr = f64::from(self.config.learning_rate);
        LearningRateScheduler::new(
            base_lr,
            max_steps,
            self.config.warmup_steps,
            LrSchedulerType::Cosine,
        )
        .with_min_lr(base_lr * f64::from(self.config.min_lr_ratio))
        .get_lr(step) as f32
    }

    /// Run a complete training batch (accumulate + Adam update).
    ///
    /// No recompilation needed — weights are injected via IOSurface writes.
    /// GPU dW GEMMs are batched per train_step and executed before gradient ops.
    pub fn train_batch(&mut self, data: &[(Vec<u16>, Vec<u16>)], max_steps: usize) -> Result<f32> {
        // Reset step timings
        self.last_timings = StepTimings::default();
        let step_start = std::time::Instant::now();

        // Zero gradients
        for lg in &mut self.layer_grads {
            lg.zero();
        }
        self.embed_grad.fill(0.0);
        self.rms_final_grad.fill(0.0);

        // Accumulate gradients
        let steps = data.len().min(self.config.accum_steps);
        if steps == 0 {
            return Err(MetalError::InvalidConfig(
                "train_batch called with empty data or accum_steps == 0".into(),
            ));
        }
        // The loss and the gradient are means over the batch's *tokens*: each
        // sequence carries its own mean, so it is weighted by its share of the
        // counted positions (a sequence padded with ignored targets counts for
        // less), not averaged equally with the rest.
        let counted: Vec<usize> = data
            .iter()
            .take(steps)
            .map(|(_, target)| target.iter().filter(|&&t| t != IGNORE_TARGET).count())
            .collect();
        let batch_tokens: usize = counted.iter().sum();
        let mut weighted_loss = 0.0f64;

        for ((input, target), &tokens) in data.iter().take(steps).zip(&counted) {
            // The previous step's batch has executed (or was dropped unrun), so
            // the operands staged for it are free to be overwritten.
            if let Some(scratch) = &self.dw_scratch {
                scratch.reset();
            }

            // Create a BatchedCommandBuffer for this step's dW GEMMs (GPU path).
            // CPU fallback: batch stays None, dispatch_dw runs cblas inline.
            let mut batch = if let Some(ref ctx) = self.metal_ctx {
                BatchedCommandBuffer::new(ctx.clone()).ok()
            } else {
                None
            };

            // The accumulated gradient is divided by `steps` below, so a
            // weight of `steps · n_i / N` makes it Σ (n_i / N) · g_i.
            let weight = if batch_tokens == 0 {
                1.0
            } else {
                steps as f32 * tokens as f32 / batch_tokens as f32
            };
            let (loss, _) = self.train_step_weighted(input, target, &mut batch, weight)?;
            weighted_loss += f64::from(loss) * tokens as f64;

            // Execute all encoded dW GEMMs for this step (single GPU-CPU sync)
            if let Some(b) = batch {
                if b.dispatch_count() > 0 {
                    b.execute()?;
                }
            }
        }

        // No wait_dw() needed — each step's batch.execute() is synchronous

        // Scale gradients: divide by accum_steps and undo loss scaling.
        // Combined into a single scale pass for efficiency.
        let scale = 1.0 / (steps as f32 * self.grad_scale());
        for lg in &mut self.layer_grads {
            accelerate::scale_inplace(lg.wq.as_mut_slice(), scale);
            accelerate::scale_inplace(lg.wk.as_mut_slice(), scale);
            accelerate::scale_inplace(lg.wv.as_mut_slice(), scale);
            accelerate::scale_inplace(lg.wo.as_mut_slice(), scale);
            accelerate::scale_inplace(lg.w1.as_mut_slice(), scale);
            accelerate::scale_inplace(lg.w2.as_mut_slice(), scale);
            accelerate::scale_inplace(lg.w3.as_mut_slice(), scale);
            accelerate::scale_inplace(&mut lg.rms_att, scale);
            accelerate::scale_inplace(&mut lg.rms_ffn, scale);
        }
        accelerate::scale_inplace(&mut self.embed_grad, scale);
        accelerate::scale_inplace(&mut self.rms_final_grad, scale);

        // Gradient clipping
        let mut grad_norm_sq = 0.0f32;
        for lg in &self.layer_grads {
            grad_norm_sq += accelerate::sum_of_squares(lg.wq.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(lg.wk.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(lg.wv.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(lg.wo.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(lg.w1.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(lg.w2.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(lg.w3.as_slice());
            grad_norm_sq += accelerate::sum_of_squares(&lg.rms_att);
            grad_norm_sq += accelerate::sum_of_squares(&lg.rms_ffn);
        }
        grad_norm_sq += accelerate::sum_of_squares(&self.embed_grad);
        grad_norm_sq += accelerate::sum_of_squares(&self.rms_final_grad);

        let grad_norm = grad_norm_sq.sqrt();
        if !grad_norm.is_finite() {
            tracing::warn!(
                step = self.adam_t + 1,
                grad_norm,
                "ANE training step produced non-finite gradients; skipping optimizer update to preserve weights"
            );
            return Err(MetalError::ExecutionFailed(format!(
                "non-finite gradient norm ({grad_norm}) at step {}; optimizer update skipped",
                self.adam_t + 1
            )));
        }
        if grad_norm > self.config.gradient_clip_norm {
            let clip_scale = self.config.gradient_clip_norm / grad_norm;
            for lg in &mut self.layer_grads {
                accelerate::scale_inplace(lg.wq.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(lg.wk.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(lg.wv.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(lg.wo.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(lg.w1.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(lg.w2.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(lg.w3.as_mut_slice(), clip_scale);
                accelerate::scale_inplace(&mut lg.rms_att, clip_scale);
                accelerate::scale_inplace(&mut lg.rms_ffn, clip_scale);
            }
            accelerate::scale_inplace(&mut self.embed_grad, clip_scale);
            accelerate::scale_inplace(&mut self.rms_final_grad, clip_scale);
        }

        // AdamW update (timed), as torch.optim.AdamW computes it. The
        // projection and embedding weights decay; RMSNorm weights do not.
        let adam_start = std::time::Instant::now();
        self.adam_t += 1;
        let t = self.adam_t;
        let lr = self.get_lr(t, max_steps);
        self.last_lr = lr;
        // Embedding uses a separate LR if configured (prevents divergence
        // from sparse token updates and magnitude drift through many layers)
        let embed_lr = self.config.embedding_lr.unwrap_or(lr);
        let scalars = |learning_rate: f32, weight_decay: f32| {
            AdamWStepScalars::new(
                learning_rate,
                weight_decay,
                self.config.adam_beta1,
                self.config.adam_beta2,
                self.config.adam_eps,
                t as u64,
            )
        };
        let weights = scalars(lr, self.config.weight_decay);
        let norms = scalars(lr, 0.0);
        let embedding = scalars(embed_lr, self.config.weight_decay);

        for l in 0..self.config.n_layers {
            let lw = &mut self.layer_weights[l];
            let lg = &self.layer_grads[l];
            let la = &mut self.layer_adam[l];

            // Weight gradient fields are MetalBuffer — access via as_slice()
            macro_rules! adam_weight {
                ($w:ident) => {
                    adamw_update(
                        &mut lw.$w,
                        lg.$w.as_slice(),
                        &mut la.$w.m,
                        &mut la.$w.v,
                        &weights,
                    );
                };
            }
            // RMSNorm gradient fields are Vec<f32>
            macro_rules! adam_norm {
                ($w:ident) => {
                    adamw_update(&mut lw.$w, &lg.$w, &mut la.$w.m, &mut la.$w.v, &norms);
                };
            }

            adam_weight!(wq);
            adam_weight!(wk);
            adam_weight!(wv);
            adam_weight!(wo);
            adam_weight!(w1);
            adam_weight!(w2);
            adam_weight!(w3);
            adam_norm!(rms_att);
            adam_norm!(rms_ffn);
        }

        adamw_update(
            &mut self.embed_weights,
            &self.embed_grad,
            &mut self.embed_adam.m,
            &mut self.embed_adam.v,
            &embedding,
        );

        adamw_update(
            &mut self.rms_final,
            &self.rms_final_grad,
            &mut self.rms_final_adam.m,
            &mut self.rms_final_adam.v,
            &norms,
        );

        self.last_timings.adam_us = adam_start.elapsed().as_micros() as u64;

        // Refresh transposed weights for backward kernels
        self.refresh_transposed_weights();

        // Record total step time
        self.last_timings.total_us = step_start.elapsed().as_micros() as u64;

        self.last_batch_tokens = batch_tokens;
        Ok(if batch_tokens == 0 {
            0.0
        } else {
            (weighted_loss / batch_tokens as f64) as f32
        })
    }
}
