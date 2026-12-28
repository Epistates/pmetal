#![allow(unsafe_code)]
//! Loss configuration and layer forward pass.

#[allow(unused_imports)]
use super::*;

impl DynamicAneTrainer {
    /// Set a custom loss function for training.
    ///
    /// Must be called before `compile_kernels()` or after it (the loss function
    /// is independent of kernel compilation). Default is `CrossEntropyLoss`.
    pub fn set_loss(&mut self, loss: Box<dyn AneTrainingLoss>) {
        self.loss_fn = Some(loss);
    }

    /// Refresh transposed weight buffers after Adam update.
    pub(super) fn refresh_transposed_weights(&mut self) {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        let qd = self.kernel_config.q_dim();
        let kvd = self.kernel_config.kv_dim();

        for lw in &mut self.layer_weights {
            transpose_weight(&lw.wq, &mut lw.wq_t, qd, d); // [qd, d] → [d, qd]
            transpose_weight(&lw.wk, &mut lw.wk_t, kvd, d); // [kvd, d] → [d, kvd]
            transpose_weight(&lw.wv, &mut lw.wv_t, kvd, d); // [kvd, d] → [d, kvd]
            transpose_weight(&lw.wo, &mut lw.wo_t, d, qd); // [d, qd] → [qd, d]
            transpose_weight(&lw.w1, &mut lw.w1_t, h, d);
            transpose_weight(&lw.w2, &mut lw.w2_t, d, h);
            transpose_weight(&lw.w3, &mut lw.w3_t, h, d);
        }
    }

    // dispatch_dw is a free function below (encode_dw_gemm) to avoid borrow conflicts.

    /// Execute a single projection kernel: act @ W → output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_projection(
        kernels: &DynamicKernels,
        io: &DynIoPool,
        ic: usize,
        oc: usize,
        seq: usize,
        act: &[f32],
        weight: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let key = (ic, oc);
        let kernel = kernels.projections.get(&key).ok_or_else(|| {
            MetalError::InvalidConfig(format!("No projection kernel for ({ic}, {oc})"))
        })?;
        let io_in = io.proj_inputs.get(&key).ok_or_else(|| {
            MetalError::InvalidConfig(format!("No input IOSurface for projection ({ic}, {oc})"))
        })?;
        let io_out = io.proj_outputs.get(&key).ok_or_else(|| {
            MetalError::InvalidConfig(format!("No output IOSurface for projection ({ic}, {oc})"))
        })?;

        io_in.write_packed_f32(act, &[(weight, oc)], ic, seq);
        kernel.evaluate(&[io_in], &[io_out])?;
        io_out.read_f32(output, 0, oc, seq);
        Ok(())
    }

    /// Forward pass for a single layer using decomposed ANE kernels.
    ///
    /// Each projection (Q, K, V, Wo, W1, W3, W2) is a separate ANE kernel.
    /// Attention is a standalone weight-free kernel. SiLU gate runs on CPU.
    pub(super) fn forward_layer(
        &mut self,
        l: usize,
        x: &mut [f32],
        sdpa_taps: &mut [f32],
        ffn_taps: &mut [f32],
    ) -> Result<()> {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        let s = self.config.seq_len;
        let qd = self.kernel_config.q_dim();
        let kvd = self.kernel_config.kv_dim();
        let lw = &self.layer_weights[l];
        let acts = &mut self.layer_acts[l];

        // hw_sample collects a single hw_execution_time_ns reading (layer 0 only).
        // We defer the call to record_hw_sample() until after all borrows are
        // released at the end of the function, to satisfy the borrow checker.
        let mut hw_sample: Option<u64> = None;

        // Dual-die selection: choose kernel set A or B based on the per-step toggle.
        // Both fields are borrowed as shared refs here.  The toggle is flipped once
        // per full step (not per layer) in train_step() after the forward loop.
        let (kernels, io) = if self.use_kernel_set_b {
            if let (Some(kb), Some(ib)) = (self.kernels_b.as_ref(), self.io_pool_b.as_ref()) {
                (kb, ib)
            } else {
                (
                    self.kernels
                        .as_ref()
                        .ok_or_else(|| MetalError::InvalidConfig("Kernels not compiled".into()))?,
                    self.io_pool
                        .as_ref()
                        .ok_or_else(|| MetalError::InvalidConfig("IO pool not allocated".into()))?,
                )
            }
        } else {
            (
                self.kernels
                    .as_ref()
                    .ok_or_else(|| MetalError::InvalidConfig("Kernels not compiled".into()))?,
                self.io_pool
                    .as_ref()
                    .ok_or_else(|| MetalError::InvalidConfig("IO pool not allocated".into()))?,
            )
        };

        // RMSNorm on the CPU in f32 for both paths. In fp16 on the ANE, the
        // sum of squares overflows once the residual's RMS passes
        // sqrt(65504 / dim), about 11 for a 576-wide model: every real
        // checkpoint, and the loss came out NaN.
        accelerate::rmsnorm(
            &mut acts.xnorm,
            x,
            &lw.rms_att,
            d,
            s,
            self.config.rms_norm_eps,
        );

        if self.decomposed_attn {
            // ====== Decomposed Attention (ANE projections + CPU BLAS attention) ======
            // Used when the attention matrix [heads, seq, seq] exceeds ANE SRAM.

            // Q, K, V projections via ANE (individual projection kernels).
            // On layer 0, use evaluate_with_stats on the Q projection to collect
            // hw timing for degradation detection.  The result is stored in
            // `hw_sample` and forwarded to record_hw_sample() at function exit,
            // after all mutable borrows of `self` fields are released.
            if l == 0 {
                let q_key = (d, qd);
                let q_kernel = kernels.projections.get(&q_key).ok_or_else(|| {
                    MetalError::InvalidConfig(format!("No projection kernel for ({d}, {qd})"))
                })?;
                let io_in = io.proj_inputs.get(&q_key).ok_or_else(|| {
                    MetalError::InvalidConfig(format!(
                        "No input IOSurface for projection ({d}, {qd})"
                    ))
                })?;
                let io_out = io.proj_outputs.get(&q_key).ok_or_else(|| {
                    MetalError::InvalidConfig(format!(
                        "No output IOSurface for projection ({d}, {qd})"
                    ))
                })?;
                io_in.write_packed_f32(&acts.xnorm, &[(&lw.wq_t, qd)], d, s);
                let eval_start = std::time::Instant::now();
                let stats = q_kernel.evaluate_with_stats(&[io_in], &[io_out])?;
                let elapsed_ns = eval_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                io_out.read_f32(&mut acts.q, 0, qd, s);
                hw_sample = Some(if stats.hw_execution_time_ns > 0 {
                    stats.hw_execution_time_ns
                } else {
                    elapsed_ns
                });
            } else {
                Self::run_projection(kernels, io, d, qd, s, &acts.xnorm, &lw.wq_t, &mut acts.q)?;
            }
            Self::run_projection(kernels, io, d, kvd, s, &acts.xnorm, &lw.wk_t, &mut acts.k)?;
            Self::run_projection(kernels, io, d, kvd, s, &acts.xnorm, &lw.wv_t, &mut acts.v)?;

            let n_heads = self.kernel_config.n_heads;
            let n_kv_heads = self.kernel_config.n_kv_heads;
            let hd = self.kernel_config.head_dim;
            let theta = self.kernel_config.rope_theta;
            kernel::rope_channel_first(&mut acts.q, n_heads, hd, s, theta, false);
            kernel::rope_channel_first(&mut acts.k, n_kv_heads, hd, s, theta, false);

            // 3. Attention on CPU via Accelerate BLAS
            // Layout: Q [qd, s] channel-first, K [kvd, s], V [kvd, s]
            // Reshape to [heads, hd, s] → [heads, s, hd] for BLAS matmul
            let scale = 1.0 / (hd as f32).sqrt();
            let gqa_ratio = n_heads / n_kv_heads;

            // Compute scores, softmax, and output per head (avoids materializing full [heads, s, s])
            acts.attn_out.fill(0.0);
            for h_idx in 0..n_heads {
                let kv_idx = h_idx / gqa_ratio;
                let q_off = h_idx * hd * s;
                let k_off = kv_idx * hd * s;
                let v_off = kv_idx * hd * s;

                // scores = Q_h^T @ K_h * scale: [s, hd] @ [hd, s] → [s, s]
                let mut scores = vec![0.0f32; s * s];
                accelerate::gemm(
                    &acts.q[q_off..q_off + hd * s],
                    &acts.k[k_off..k_off + hd * s],
                    &mut scores,
                    s,
                    s,
                    hd,
                    scale,
                    0.0,
                    true,
                    false,
                );

                // Causal mask: set upper triangle to -inf
                for row in 0..s {
                    for col in (row + 1)..s {
                        scores[row * s + col] = f32::NEG_INFINITY;
                    }
                }

                // Softmax per row
                for row in 0..s {
                    let row_slice = &mut scores[row * s..(row + 1) * s];
                    let max_val = row_slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for v in row_slice.iter_mut() {
                        *v = (*v - max_val).exp();
                        sum += *v;
                    }
                    let inv_sum = 1.0 / sum;
                    for v in row_slice.iter_mut() {
                        *v *= inv_sum;
                    }
                }

                // attn_out_h[i, t] = sum_u V_h[i, u] * probs[t, u], channel-first
                // [hd, s]: V_h [hd, s] @ probs^T. This was probs @ V_h^T with
                // the operands' shapes swapped, which read past V_h (NaN at
                // long sequences) and was wrong when it didn't.
                let attn_off = h_idx * hd * s;
                accelerate::gemm(
                    &acts.v[v_off..v_off + hd * s],
                    &scores,
                    &mut acts.attn_out[attn_off..attn_off + hd * s],
                    hd,
                    s,
                    s,
                    1.0,
                    0.0,
                    false,
                    true,
                );
            }

            // 4. Wo projection via ANE
            Self::run_projection(
                kernels,
                io,
                qd,
                d,
                s,
                &acts.attn_out,
                &lw.wo_t,
                &mut acts.o_out,
            )?;

            // 5. Residual
            accelerate::vadd(x, &acts.o_out, &mut acts.x2);
        } else {
            // ====== Fused Attention Block (ANE) ======
            // Input layout: xnorm [d, s], wq [d, qd], wk [d, kvd], wv [d, kvd], wo [d, qd]
            io.sdpa_fwd_in.write_packed_f32(
                &acts.xnorm,
                &[
                    (&lw.wq_t, qd),
                    (&lw.wk_t, kvd),
                    (&lw.wv_t, kvd),
                    (&lw.wo, qd),
                ],
                d,
                s,
            );

            let sdpa_model = kernels.sdpa_fwd.as_ref().ok_or_else(|| {
                MetalError::InvalidConfig("Fused SDPA kernel not compiled".into())
            })?;
            // Use evaluate_with_stats on layer 0 to collect hw timing for
            // degradation detection.  Result stored in `hw_sample` and forwarded
            // to record_hw_sample() at function exit after borrows are released.
            if l == 0 {
                let eval_start = std::time::Instant::now();
                let stats =
                    sdpa_model.evaluate_with_stats(&[&io.sdpa_fwd_in], &[&io.sdpa_fwd_out])?;
                let elapsed_ns = eval_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                hw_sample = Some(if stats.hw_execution_time_ns > 0 {
                    stats.hw_execution_time_ns
                } else {
                    elapsed_ns
                });
            } else {
                sdpa_model.evaluate(&[&io.sdpa_fwd_in], &[&io.sdpa_fwd_out])?;
            }

            // Read back all taps for backward pass
            // Taps: [o_out, q, k, v, attn_flat], q and k after RoPE
            let out_ch = d + 2 * qd + 2 * kvd;
            io.sdpa_fwd_out.read_f32(sdpa_taps, 0, out_ch, s);

            // De-interleave taps into acts
            let mut tap_off = 0;
            let mut copy_tap = |dst: &mut [f32], ch: usize| {
                dst.copy_from_slice(&sdpa_taps[tap_off * s..(tap_off + ch) * s]);
                tap_off += ch;
            };

            copy_tap(&mut acts.o_out, d);
            copy_tap(&mut acts.q, qd);
            copy_tap(&mut acts.k, kvd);
            copy_tap(&mut acts.v, kvd);
            copy_tap(&mut acts.attn_out, qd);

            // Residual: x2 = x + o_out
            accelerate::vadd(x, &acts.o_out, &mut acts.x2);
        }

        // Compute x2norm = RMSNorm(x2) on CPU for the backward pass.
        //
        // The fused FFN kernel computes this internally but does not surface it
        // as a tap.  We need it to form dW1 = dh1 @ x2norm^T and
        // dW3 = dh3 @ x2norm^T in backward_layer.  This is a tiny CPU cost
        // (one RMSNorm of [d, s]) — negligible compared to the ANE kernel.
        accelerate::rmsnorm(
            &mut acts.x2norm,
            &acts.x2,
            &lw.rms_ffn,
            d,
            s,
            self.config.rms_norm_eps,
        );

        if self.decomposed_ffn {
            // ====== Decomposed FFN (ANE projections + CPU SiLU) ======
            // Used when hidden_dim × seq exceeds ANE SRAM for the fused kernel.

            // W1, W3 projections via ANE: x2norm @ W1, x2norm @ W3
            Self::run_projection(kernels, io, d, h, s, &acts.x2norm, &lw.w1_t, &mut acts.h1)?;
            Self::run_projection(kernels, io, d, h, s, &acts.x2norm, &lw.w3_t, &mut acts.h3)?;

            // SiLU gate on CPU: silu_out = SiLU(h1) * h3
            for i in 0..(h * s) {
                let sig = 1.0 / (1.0 + (-acts.h1[i]).exp());
                acts.silu_out[i] = acts.h1[i] * sig * acts.h3[i];
            }

            // W2 projection via ANE
            Self::run_projection(
                kernels,
                io,
                h,
                d,
                s,
                &acts.silu_out,
                &lw.w2_t,
                &mut acts.ffn_out,
            )?;

            // Final residual
            accelerate::vadd(&acts.x2, &acts.ffn_out, x);
        } else {
            // ====== Fused FFN Block (ANE) ======
            // Input layout: x2norm [d, s], w1 [d, h], w3 [d, h]
            io.ffn_fwd_in
                .write_packed_f32(&acts.x2norm, &[(&lw.w1_t, h), (&lw.w3_t, h)], d, s);

            let ffn_model = kernels
                .ffn_fwd
                .as_ref()
                .ok_or_else(|| MetalError::InvalidConfig("Fused FFN kernel not compiled".into()))?;
            ffn_model.evaluate(&[&io.ffn_fwd_in], &[&io.ffn_fwd_out])?;

            // Read back taps: [h1, h3, gate]
            let ffn_out_ch = 3 * h;
            io.ffn_fwd_out.read_f32(ffn_taps, 0, ffn_out_ch, s);

            let mut ft_off = 0;
            let mut copy_ft = |dst: &mut [f32], ch: usize| {
                dst.copy_from_slice(&ffn_taps[ft_off * s..(ft_off + ch) * s]);
                ft_off += ch;
            };
            copy_ft(&mut acts.h1, h);
            copy_ft(&mut acts.h3, h);
            copy_ft(&mut acts.silu_out, h); // ANE gen_dynamic_ffn_w13 outputs 'gate' here

            // W2 projection (standalone)
            Self::run_projection(
                kernels,
                io,
                h,
                d,
                s,
                &acts.silu_out,
                &lw.w2_t,
                &mut acts.ffn_out,
            )?;

            // Final residual
            accelerate::vadd(&acts.x2, &acts.ffn_out, x);
        }

        // All borrows of self.layer_acts[l] and self.kernels/io_pool are released
        // here.  Record the hw sample now so that record_hw_sample can take &mut self.
        if let Some(ns) = hw_sample {
            self.record_hw_sample(ns);
        }

        Ok(())
    }
}
