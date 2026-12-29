#![allow(unsafe_code)]
//! Layer backward pass.

#[allow(unused_imports)]
use super::*;

impl DynamicAneTrainer {
    /// Backward pass for a single layer using decomposed ANE kernels.
    ///
    /// Each weight-transpose projection is a separate ANE kernel dispatch.
    /// Weight gradient GEMMs are encoded into `batch` (GPU) or run inline (CPU fallback).
    /// Results are combined on CPU via vadd.
    pub(super) fn backward_layer(
        &mut self,
        l: usize,
        dx: &mut [f32],
        batch: &mut Option<BatchedCommandBuffer>,
    ) -> Result<()> {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        let s = self.config.seq_len;
        let qd = self.kernel_config.q_dim();
        let kvd = self.kernel_config.kv_dim();
        let eps = self.config.rms_norm_eps;

        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| MetalError::InvalidConfig("Kernels not compiled".into()))?;
        let io = self
            .io_pool
            .as_ref()
            .ok_or_else(|| MetalError::InvalidConfig("IO pool not allocated".into()))?;

        // GPU dW references (immutable borrows of Option fields)
        let gpu_dw = self.gpu_dw.as_ref();
        let dw_scratch = self.dw_scratch.as_ref();

        let scratch = self
            .bwd_scratch
            .as_mut()
            .expect("backward scratch not initialized — call compile_kernels() first");
        let ids = self
            .bwd_ids
            .as_ref()
            .expect("backward scratch IDs not initialized");

        // ====== FFN Backward ======

        // 1. dffn @ W2^T → dsilu_raw (fused ANE kernel)
        io.ffn_bwd_w2t_in
            .write_packed_f32(dx, &[(&self.layer_weights[l].w2, h)], d, s);
        let ffn_bwd_w2t = kernels
            .ffn_bwd_w2t
            .as_ref()
            .ok_or_else(|| MetalError::InvalidConfig("ffn_bwd_w2t kernel not compiled".into()))?;
        ffn_bwd_w2t.evaluate(&[&io.ffn_bwd_w2t_in], &[&io.ffn_bwd_w2t_out])?;
        io.ffn_bwd_w2t_out
            .read_f32(scratch.get_mut(ids.dsilu_raw), 0, h, s);

        // 2. dW2 = dx @ silu_out^T
        encode_dw_gemm(
            gpu_dw,
            dw_scratch,
            batch.as_mut(),
            &dx[..d * s],
            &self.layer_acts[l].silu_out,
            &self.layer_grads[l].w2,
            d,
            h,
            s,
        )?;

        // 3. SiLU derivative on CPU (zero-copy disjoint scratch borrows)
        let acts = &self.layer_acts[l];
        {
            let (dsilu_data, dh1) = scratch.get_and_mut(ids.dsilu_raw, ids.dh1);
            for i in 0..(h * s) {
                let h1_val = acts.h1[i];
                let sig = 1.0 / (1.0 + (-h1_val).exp());
                let silu_d = sig * (1.0 + h1_val * (1.0 - sig));
                dh1[i] = dsilu_data[i] * acts.h3[i] * silu_d;
            }
        }
        {
            let (dsilu_data, dh3) = scratch.get_and_mut(ids.dsilu_raw, ids.dh3);
            for i in 0..(h * s) {
                let h1_val = acts.h1[i];
                let sig = 1.0 / (1.0 + (-h1_val).exp());
                dh3[i] = dsilu_data[i] * h1_val * sig;
            }
        }

        // dW1, dW3
        encode_dw_gemm(
            gpu_dw,
            dw_scratch,
            batch.as_mut(),
            scratch.get(ids.dh1),
            &self.layer_acts[l].x2norm,
            &self.layer_grads[l].w1,
            h,
            d,
            s,
        )?;
        encode_dw_gemm(
            gpu_dw,
            dw_scratch,
            batch.as_mut(),
            scratch.get(ids.dh3),
            &self.layer_acts[l].x2norm,
            &self.layer_grads[l].w3,
            h,
            d,
            s,
        )?;

        // 4. dh1@W1^T + dh3@W3^T → dx_ffn (fused ANE kernel)
        io.ffn_bwd_w13t_in.write_packed_f32(
            scratch.get(ids.dh1),
            &[
                (scratch.get(ids.dh3), s),
                (&self.layer_weights[l].w1, d),
                (&self.layer_weights[l].w3, d),
            ],
            h,
            s,
        );
        let ffn_bwd_w13t = kernels
            .ffn_bwd_w13t
            .as_ref()
            .ok_or_else(|| MetalError::InvalidConfig("ffn_bwd_w13t kernel not compiled".into()))?;
        ffn_bwd_w13t.evaluate(&[&io.ffn_bwd_w13t_in], &[&io.ffn_bwd_w13t_out])?;
        io.ffn_bwd_w13t_out
            .read_f32(scratch.get_mut(ids.dx_ffn), 0, d, s);

        // 5. FFN RMSNorm backward (CPU, zero-copy disjoint scratch borrow)
        {
            let (dx_ffn, dx_ffn_norm) = scratch.get_and_mut(ids.dx_ffn, ids.dx_ffn_norm);
            accelerate::rmsnorm_backward(
                dx_ffn_norm,
                &mut self.layer_grads[l].rms_ffn,
                dx_ffn,
                &self.layer_acts[l].x2,
                &self.layer_weights[l].rms_ffn,
                d,
                s,
                eps,
            );
        }
        // The residual around the FFN passes dx straight through, so the
        // gradient at x2 (the attention block's output) is dx plus the FFN
        // branch's. Without it neither the attention backward nor the layer
        // below saw the gradient that bypasses this FFN.
        {
            let dx_ffn_norm = scratch.get_mut(ids.dx_ffn_norm);
            for (g, r) in dx_ffn_norm.iter_mut().zip(dx.iter()) {
                *g += r;
            }
        }

        // ====== Attention Backward ======

        if self.decomposed_attn {
            // Decomposed attention backward: ANE projections + CPU BLAS attention grad.
            let n_heads = self.kernel_config.n_heads;
            let n_kv_heads = self.kernel_config.n_kv_heads;
            let hd = self.kernel_config.head_dim;
            let gqa_ratio = n_heads / n_kv_heads;
            let scale = 1.0 / (hd as f32).sqrt();

            // 6a. da = dx_ffn_norm @ Wo^T via ANE projection
            let dx_ffn_norm_copy: Vec<f32> = scratch.get(ids.dx_ffn_norm).to_vec();
            let mut da = vec![0.0f32; qd * s];
            Self::run_projection(
                kernels,
                io,
                d,
                qd,
                s,
                &dx_ffn_norm_copy,
                &self.layer_weights[l].wo,
                &mut da,
            )?;

            // dWo
            encode_dw_gemm(
                gpu_dw,
                dw_scratch,
                batch.as_mut(),
                scratch.get(ids.dx_ffn_norm),
                &self.layer_acts[l].attn_out,
                &self.layer_grads[l].wo,
                d,
                qd,
                s,
            )?;

            // 6b-6c. Per-head attention backward on CPU
            // Recompute: scores = Q @ K^T * scale, softmax → probs
            // Then: dV = probs^T @ da_h, dp = da_h @ V^T
            //        ds = probs * (dp - rowsum(probs * dp)) * scale
            //        dQ = ds @ K, dK = ds^T @ Q
            scratch.get_mut(ids.dq).fill(0.0);
            scratch.get_mut(ids.dk).fill(0.0);
            scratch.get_mut(ids.dv).fill(0.0);

            for h_idx in 0..n_heads {
                let kv_idx = h_idx / gqa_ratio;
                let q_off = h_idx * hd * s;
                let k_off = kv_idx * hd * s;
                let v_off = kv_idx * hd * s;
                let da_off = h_idx * hd * s;

                // Recompute scores = Q_h^T @ K_h * scale: [s, hd] @ [hd, s] → [s, s]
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

                // Causal mask + softmax
                for row in 0..s {
                    for col in (row + 1)..s {
                        scores[row * s + col] = f32::NEG_INFINITY;
                    }
                    let max_val = scores[row * s..(row + 1) * s]
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for col in 0..s {
                        scores[row * s + col] = (scores[row * s + col] - max_val).exp();
                        sum += scores[row * s + col];
                    }
                    let inv = 1.0 / sum;
                    for col in 0..s {
                        scores[row * s + col] *= inv;
                    }
                }
                // scores is now probs [s, s]

                // dp = da_h @ V_h^T: [s, hd] @ [hd, s]^T → but da is [hd, s] channel-first
                // Reshape: da_h [hd, s] → da_h^T [s, hd], V_h [hd, s] → V_h^T [s, hd]
                // dp = da_h^T @ V_h = gemm(da_h, V_h, s, s, hd, trans_a=true, trans_b=false)
                let mut dp = vec![0.0f32; s * s];
                accelerate::gemm(
                    &da[da_off..da_off + hd * s],
                    &acts.v[v_off..v_off + hd * s],
                    &mut dp,
                    s,
                    s,
                    hd,
                    1.0,
                    0.0,
                    true,
                    false,
                );

                // dV_h = probs^T @ da_h^T → [s, s]^T @ [s, hd] → gemm with trans_a
                // dV output is [hd, s] channel-first, so: dV = da_h @ probs = gemm(da_h [hd,s], probs [s,s], hd, s, s)
                let dv_slice = &mut scratch.get_mut(ids.dv)[kv_idx * hd * s..(kv_idx + 1) * hd * s];
                accelerate::gemm(
                    &da[da_off..da_off + hd * s],
                    &scores,
                    dv_slice,
                    hd,
                    s,
                    s,
                    1.0,
                    1.0,
                    false,
                    false,
                ); // accumulate for GQA

                // Softmax backward: ds = probs * (dp - rowsum(probs * dp)) * scale
                let mut ds = vec![0.0f32; s * s];
                for row in 0..s {
                    let mut dot = 0.0f32;
                    for col in 0..s {
                        dot += scores[row * s + col] * dp[row * s + col];
                    }
                    for col in 0..s {
                        ds[row * s + col] =
                            scores[row * s + col] * (dp[row * s + col] - dot) * scale;
                    }
                }

                // dQ_h = ds @ K_h: [s, s] @ [hd, s]^T → [s, hd] → channel-first [hd, s]
                // gemm: K_h [hd, s], ds^T [s, s] → K_h @ ds^T → [hd, s], or
                // dQ = K_h @ ds^T = gemm(K_h [hd,s], ds [s,s], hd, s, s, false, true)
                let dq_slice = &mut scratch.get_mut(ids.dq)[h_idx * hd * s..(h_idx + 1) * hd * s];
                accelerate::gemm(
                    &acts.k[k_off..k_off + hd * s],
                    &ds,
                    dq_slice,
                    hd,
                    s,
                    s,
                    1.0,
                    0.0,
                    false,
                    true,
                );

                // dK_h = ds^T @ Q_h: [s, s]^T @ [hd, s]^T → [s, hd] → channel-first [hd, s]
                // dK = Q_h @ ds = gemm(Q_h [hd,s], ds [s,s], hd, s, s, false, false)
                let dk_off = kv_idx * hd * s;
                let dk_slice = &mut scratch.get_mut(ids.dk)[dk_off..dk_off + hd * s];
                accelerate::gemm(
                    &acts.q[q_off..q_off + hd * s],
                    &ds,
                    dk_slice,
                    hd,
                    s,
                    s,
                    1.0,
                    1.0,
                    false,
                    false,
                ); // accumulate for GQA
            }
        } else {
            // Fused attention backward via ANE kernels
            let score_ch = self.kernel_config.n_heads * s;

            // 6. Fused sdpa_bwd1: computes dA (via Wo^T) and sets up for dV/probs/dp.
            let bwd1_sp = s + qd;
            let bwd1_in_ch = qd + 2 * kvd + d;
            let dy_ch_off = qd + 2 * kvd;

            io.sdpa_bwd1_in
                .zero_channel_range_f32(0, bwd1_in_ch, bwd1_sp);
            io.sdpa_bwd1_in
                .write_f32_strided_at(0, &acts.q, qd, s, bwd1_sp);
            io.sdpa_bwd1_in
                .write_f32_strided_at(qd, &acts.k, kvd, s, bwd1_sp);
            io.sdpa_bwd1_in
                .write_f32_strided_at(qd + kvd, &acts.v, kvd, s, bwd1_sp);
            io.sdpa_bwd1_in.write_f32_strided_at(
                dy_ch_off,
                scratch.get(ids.dx_ffn_norm),
                d,
                s,
                bwd1_sp,
            );
            io.sdpa_bwd1_in.write_f32_at_col_offset(
                dy_ch_off,
                &self.layer_weights[l].wo,
                d,
                qd,
                s,
                bwd1_sp,
            );

            let bwd1_model = kernels.sdpa_bwd1.as_ref().ok_or_else(|| {
                MetalError::InvalidConfig("Fused sdpa_bwd1 kernel not compiled".into())
            })?;
            bwd1_model.evaluate(&[&io.sdpa_bwd1_in], &[&io.sdpa_bwd1_out])?;

            io.sdpa_bwd1_out
                .read_fp16_as_f32(scratch.get_mut(ids.dv), 0, kvd, s);

            // dWo
            encode_dw_gemm(
                gpu_dw,
                dw_scratch,
                batch.as_mut(),
                scratch.get(ids.dx_ffn_norm),
                &self.layer_acts[l].attn_out,
                &self.layer_grads[l].wo,
                d,
                qd,
                s,
            )?;

            // 7. SDPA backward part 2: Q, K, probs, dp → dQ, dK
            io.sdpa_bwd2_in
                .copy_from(0, &io.sdpa_bwd1_out, kvd, 2 * score_ch, s);
            io.sdpa_bwd2_in
                .write_f32_as_fp16_at(2 * score_ch, &acts.q, qd, s);
            io.sdpa_bwd2_in
                .write_f32_as_fp16_at(2 * score_ch + qd, &acts.k, kvd, s);

            let bwd2_model = kernels.sdpa_bwd2.as_ref().ok_or_else(|| {
                MetalError::InvalidConfig("Fused sdpa_bwd2 kernel not compiled".into())
            })?;
            bwd2_model.evaluate(&[&io.sdpa_bwd2_in], &[&io.sdpa_bwd2_out])?;

            io.sdpa_bwd2_out
                .read_fp16_as_f32(scratch.get_mut(ids.dq), 0, qd, s);
            io.sdpa_bwd2_out
                .read_fp16_as_f32(scratch.get_mut(ids.dk), qd, kvd, s);
        }

        // dq and dk are gradients of the rotated q and k. Rotating them back
        // gives the gradients of the projections' outputs.
        let hd = self.kernel_config.head_dim;
        let theta = self.kernel_config.rope_theta;
        let n_heads = self.kernel_config.n_heads;
        let n_kv_heads = self.kernel_config.n_kv_heads;
        kernel::rope_channel_first(scratch.get_mut(ids.dq), n_heads, hd, s, theta, true);
        kernel::rope_channel_first(scratch.get_mut(ids.dk), n_kv_heads, hd, s, theta, true);

        // dWq, dWk, dWv
        encode_dw_gemm(
            gpu_dw,
            dw_scratch,
            batch.as_mut(),
            scratch.get(ids.dq),
            &self.layer_acts[l].xnorm,
            &self.layer_grads[l].wq,
            qd,
            d,
            s,
        )?;
        encode_dw_gemm(
            gpu_dw,
            dw_scratch,
            batch.as_mut(),
            scratch.get(ids.dk),
            &self.layer_acts[l].xnorm,
            &self.layer_grads[l].wk,
            kvd,
            d,
            s,
        )?;
        encode_dw_gemm(
            gpu_dw,
            dw_scratch,
            batch.as_mut(),
            scratch.get(ids.dv),
            &self.layer_acts[l].xnorm,
            &self.layer_grads[l].wv,
            kvd,
            d,
            s,
        )?;

        // 8. QKV backward projections (dxq, dxk, dxv — zero-copy disjoint scratch borrows)
        {
            let (dq, dxq) = scratch.get_and_mut(ids.dq, ids.dxq);
            Self::run_projection(kernels, io, qd, d, s, dq, &self.layer_weights[l].wq, dxq)?;
        }
        {
            let (dk, dxk) = scratch.get_and_mut(ids.dk, ids.dxk);
            Self::run_projection(kernels, io, kvd, d, s, dk, &self.layer_weights[l].wk, dxk)?;
        }
        {
            let (dv, dxv) = scratch.get_and_mut(ids.dv, ids.dxv);
            Self::run_projection(kernels, io, kvd, d, s, dv, &self.layer_weights[l].wv, dxv)?;
        }

        // Combine dxq + dxk + dxv directly into dx_attn with zero allocations
        {
            let (dxq, dxk, dx_attn) = scratch.get2_and_mut(ids.dxq, ids.dxk, ids.dx_attn);
            accelerate::vadd(dxq, dxk, dx_attn);
        }
        {
            let (dxv, dx_attn) = scratch.get_and_mut(ids.dxv, ids.dx_attn);
            for (dst, &src) in dx_attn.iter_mut().zip(dxv.iter()) {
                *dst += src;
            }
        }

        // 9. Attention RMSNorm backward (zero-copy disjoint scratch borrow)
        {
            let (dx_attn, dx_attn_norm) = scratch.get_and_mut(ids.dx_attn, ids.dx_attn_norm);
            accelerate::rmsnorm_backward(
                dx_attn_norm,
                &mut self.layer_grads[l].rms_att,
                dx_attn,
                &self.layer_acts[l].layer_in,
                &self.layer_weights[l].rms_att,
                d,
                s,
                eps,
            );
        }

        // Final dx (residual)
        accelerate::vadd(
            scratch.get(ids.dx_ffn_norm),
            scratch.get(ids.dx_attn_norm),
            dx,
        );

        Ok(())
    }
}
