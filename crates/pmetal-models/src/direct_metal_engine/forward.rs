//! Forward encoding, pre-baked [`pmetal_metal::arena::DispatchTable`] decode replay, and prefill/decode entrypoints.

use std::sync::Arc;

use pmetal_metal::arena::DirectMetalCommandBuffer;
use pmetal_metal::buffer::AsMetalBuffer;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{FlashAttnParams, QuantLinearParams, RopeKvParams};

use super::{DecodePlan, DirectMetalDecoder, DirectWeight};
use crate::gguf_metal_linear::GGUF_GEMM_THRESHOLD_M;

struct RecordedDecodeDispatches {
    rope: Vec<(usize, RopeKvParams)>,
    attn_split: Vec<(usize, FlashAttnParams)>,
    attn_reduce: Vec<(usize, FlashAttnParams)>,
}

impl DirectMetalDecoder {
    #[allow(clippy::too_many_arguments)]
    fn encode_linear(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        weight: &DirectWeight,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        m: usize,
    ) -> Result<()> {
        let n = weight.rows();
        let k = weight.cols();
        match weight {
            DirectWeight::F32 { buffer, .. } => self.pipelines.encode_linear_f32(
                cmd,
                &self.arena,
                buffer,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            ),
            DirectWeight::F16 { buffer, .. } => self.pipelines.encode_linear_f16w(
                cmd,
                &self.arena,
                buffer,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            ),
            DirectWeight::Bf16 { buffer, .. } => self.pipelines.encode_linear_bf16w(
                cmd,
                &self.arena,
                buffer,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            ),
            DirectWeight::Gguf(g) => self.pipelines.encode_gguf_linear_f32(
                cmd,
                &self.arena,
                g.quant_type(),
                g.weight_buffer(),
                g.weight_byte_offset(),
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                m,
                n,
                k,
                GGUF_GEMM_THRESHOLD_M,
            ),
            DirectWeight::AffineQuant {
                weights,
                scales,
                biases,
                bits,
                group_size,
                is_bf16_scales,
                ..
            } => self.quant_pipelines.encode_quant_linear_f32(
                cmd,
                &self.arena,
                weights.as_metal_buffer(),
                scales.as_metal_buffer(),
                biases.as_metal_buffer(),
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.f16_act,
                self.scratch.f16_act_bytes,
                self.scratch.f16_out,
                self.scratch.f16_out_bytes,
                QuantLinearParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    group_size: *group_size,
                    bits: u32::from(*bits),
                    mode: 0,
                    is_bf16_scales: u32::from(*is_bf16_scales),
                    scale_is_ue8m0: 0,
                },
            ),
            DirectWeight::Mxfp4 {
                weights,
                scales_ue8m0,
                ..
            } => self.quant_pipelines.encode_quant_linear_f32(
                cmd,
                &self.arena,
                weights.as_metal_buffer(),
                scales_ue8m0.as_metal_buffer(),
                scales_ue8m0.as_metal_buffer(),
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.f16_act,
                self.scratch.f16_act_bytes,
                self.scratch.f16_out,
                self.scratch.f16_out_bytes,
                QuantLinearParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    group_size: 32,
                    bits: 4,
                    mode: 1,
                    is_bf16_scales: 0,
                    scale_is_ue8m0: 1,
                },
            ),
            DirectWeight::Fp8E4m3 {
                weights,
                scales,
                scale_is_ue8m0,
                block_size,
                ..
            } => self.quant_pipelines.encode_quant_linear_f32(
                cmd,
                &self.arena,
                weights.as_metal_buffer(),
                scales.as_metal_buffer(),
                scales.as_metal_buffer(),
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.f16_act,
                self.scratch.f16_act_bytes,
                self.scratch.f16_out,
                self.scratch.f16_out_bytes,
                QuantLinearParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    group_size: (*block_size).max(1),
                    bits: 8,
                    mode: 2,
                    is_bf16_scales: 0,
                    scale_is_ue8m0: u32::from(*scale_is_ue8m0),
                },
            ),
        }
    }

    fn encode_embed_lookup(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        seq_len: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let s = &self.scratch;
        match self.embed_tokens.as_ref() {
            DirectWeight::F32 { buffer, .. } => self.pipelines.encode_embed_lookup(
                cmd,
                &self.arena,
                s.token_in,
                buffer,
                s.hidden,
                s.hidden_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.vocab_size,
            ),
            DirectWeight::F16 { buffer, .. } => self.quant_pipelines.encode_embed_lookup_16(
                cmd,
                &self.arena,
                s.token_in,
                buffer.as_metal_buffer(),
                false,
                s.hidden,
                s.hidden_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.vocab_size,
            ),
            DirectWeight::Bf16 { buffer, .. } => self.quant_pipelines.encode_embed_lookup_16(
                cmd,
                &self.arena,
                s.token_in,
                buffer.as_metal_buffer(),
                true,
                s.hidden,
                s.hidden_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.vocab_size,
            ),
            DirectWeight::AffineQuant {
                weights,
                scales,
                biases,
                bits,
                group_size,
                is_bf16_scales,
                ..
            } => self.quant_pipelines.encode_embed_lookup_quant(
                cmd,
                &self.arena,
                s.token_in,
                weights.as_metal_buffer(),
                scales.as_metal_buffer(),
                biases.as_metal_buffer(),
                s.hidden,
                s.hidden_bytes,
                QuantLinearParams {
                    m: seq_len as u32,
                    n: cfg.vocab_size as u32,
                    k: cfg.hidden_size as u32,
                    group_size: *group_size,
                    bits: u32::from(*bits),
                    mode: 0,
                    is_bf16_scales: u32::from(*is_bf16_scales),
                    scale_is_ue8m0: 0,
                },
            ),
            DirectWeight::Mxfp4 {
                weights,
                scales_ue8m0,
                ..
            } => self.quant_pipelines.encode_embed_lookup_quant(
                cmd,
                &self.arena,
                s.token_in,
                weights.as_metal_buffer(),
                scales_ue8m0.as_metal_buffer(),
                scales_ue8m0.as_metal_buffer(),
                s.hidden,
                s.hidden_bytes,
                QuantLinearParams {
                    m: seq_len as u32,
                    n: cfg.vocab_size as u32,
                    k: cfg.hidden_size as u32,
                    group_size: 32,
                    bits: 4,
                    mode: 1,
                    is_bf16_scales: 0,
                    scale_is_ue8m0: 1,
                },
            ),
            DirectWeight::Fp8E4m3 {
                weights,
                scales,
                scale_is_ue8m0,
                block_size,
                ..
            } => self.quant_pipelines.encode_embed_lookup_quant(
                cmd,
                &self.arena,
                s.token_in,
                weights.as_metal_buffer(),
                scales.as_metal_buffer(),
                scales.as_metal_buffer(),
                s.hidden,
                s.hidden_bytes,
                QuantLinearParams {
                    m: seq_len as u32,
                    n: cfg.vocab_size as u32,
                    k: cfg.hidden_size as u32,
                    group_size: (*block_size).max(1),
                    bits: 8,
                    mode: 2,
                    is_bf16_scales: 0,
                    scale_is_ue8m0: u32::from(*scale_is_ue8m0),
                },
            ),
            DirectWeight::Gguf(_) => Err(MetalError::UnsupportedDtype(
                "GGUF embed_tokens must be uploaded as F32/F16/BF16".into(),
            )),
        }
    }

    fn encode_graph_into(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        seq_len: usize,
        pos_offset: usize,
        kv_len: usize,
        run_argmax: bool,
    ) -> Result<RecordedDecodeDispatches> {
        let cfg = &self.config;
        let s = &self.scratch;
        let mut rope = Vec::with_capacity(if seq_len == 1 {
            cfg.num_hidden_layers
        } else {
            0
        });
        let mut attn_split = Vec::with_capacity(rope.capacity());
        let mut attn_reduce = Vec::with_capacity(rope.capacity());

        // 1. GPU token embedding lookup
        self.encode_embed_lookup(cmd, seq_len)?;

        let hidden_elems = seq_len * cfg.hidden_size;
        let ffn_elems = seq_len * cfg.intermediate_size;
        let scale = (cfg.head_dim as f32).sqrt().recip();

        for l in 0..cfg.num_hidden_layers {
            let lw = &self.layers[l];
            let k_cache = &self.k_caches[l];
            let v_cache = &self.v_caches[l];

            // Input RMSNorm
            self.pipelines.encode_rmsnorm_f32(
                cmd,
                &self.arena,
                s.hidden,
                s.hidden_bytes,
                &lw.input_norm,
                s.normed,
                s.normed_bytes,
                s.dummy,
                s.dummy_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            // Q, K, V projections
            self.encode_linear(
                cmd,
                &lw.q_proj,
                s.normed,
                s.normed_bytes,
                s.q_raw,
                s.q_raw_bytes,
                seq_len,
            )?;
            self.encode_linear(
                cmd,
                &lw.k_proj,
                s.normed,
                s.normed_bytes,
                s.k_raw,
                s.k_raw_bytes,
                seq_len,
            )?;
            self.encode_linear(
                cmd,
                &lw.v_proj,
                s.normed,
                s.normed_bytes,
                s.v_raw,
                s.v_raw_bytes,
                seq_len,
            )?;

            // Fused QK-Norm (optional) + RoPE + KV cache write
            let has_qk = u32::from(lw.q_norm.is_some() && lw.k_norm.is_some());
            let rope_p = RopeKvParams {
                seq_len: seq_len as u32,
                n_q_heads: cfg.num_attention_heads as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                pos_offset: pos_offset as u32,
                kv_capacity: cfg.max_seq_len as u32,
                rope_base: cfg.rope_base,
                rope_scale: cfg.rope_scale,
                eps: cfg.rms_norm_eps,
                traditional: u32::from(cfg.rope_traditional),
                has_qk_norm: has_qk,
                rotary_dim: cfg.head_dim as u32,
            };
            let rope_idx = cmd.dispatch_count();
            self.pipelines.encode_rope_kv(
                cmd,
                &self.arena,
                s.q_raw,
                s.q_raw_bytes,
                s.k_raw,
                s.k_raw_bytes,
                s.v_raw,
                s.v_raw_bytes,
                lw.q_norm.as_ref(),
                lw.k_norm.as_ref(),
                s.q_rot,
                s.q_rot_bytes,
                k_cache,
                v_cache,
                s.dummy,
                rope_p,
            )?;
            if seq_len == 1 {
                rope.push((rope_idx, rope_p));
            }

            // Attention
            let attn_p = FlashAttnParams {
                q_len: seq_len as u32,
                kv_len: kv_len as u32,
                q_pos_offset: pos_offset as u32,
                kv_capacity: cfg.max_seq_len as u32,
                n_q_heads: cfg.num_attention_heads as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                n_splits: self.n_splits as u32,
                scale,
                softcap: cfg.attn_softcap,
                window_size: cfg.sliding_window as u32,
                causal: 1,
                kv_mode: cfg.kv_dtype as u32,
                has_sinks: 0,
            };
            if seq_len == 1 {
                let split_idx = cmd.dispatch_count();
                self.pipelines.encode_flash_decode(
                    cmd,
                    &self.arena,
                    s.q_rot,
                    s.q_rot_bytes,
                    k_cache,
                    v_cache,
                    s.dummy,
                    s.dummy_bytes,
                    s.partial_o,
                    s.partial_o_bytes,
                    s.partial_m,
                    s.partial_m_bytes,
                    s.partial_l,
                    s.partial_l_bytes,
                    s.attn_out,
                    s.attn_out_bytes,
                    attn_p,
                )?;
                attn_split.push((split_idx, attn_p));
                attn_reduce.push((split_idx + 1, attn_p));
            } else {
                self.pipelines.encode_flash_prefill(
                    cmd,
                    &self.arena,
                    s.q_rot,
                    s.q_rot_bytes,
                    k_cache,
                    v_cache,
                    s.dummy,
                    s.dummy_bytes,
                    s.attn_out,
                    s.attn_out_bytes,
                    attn_p,
                )?;
            }

            // O projection + residual add
            self.encode_linear(
                cmd,
                &lw.o_proj,
                s.attn_out,
                s.attn_out_bytes,
                s.proj_out,
                s.proj_out_bytes,
                seq_len,
            )?;
            self.pipelines.encode_vec_add_f32(
                cmd,
                &self.arena,
                s.hidden,
                s.hidden_bytes,
                s.proj_out,
                s.proj_out_bytes,
                s.residual,
                s.residual_bytes,
                hidden_elems,
            )?;

            // Post-attention RMSNorm
            self.pipelines.encode_rmsnorm_f32(
                cmd,
                &self.arena,
                s.residual,
                s.residual_bytes,
                &lw.post_attn_norm,
                s.normed,
                s.normed_bytes,
                s.dummy,
                s.dummy_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            // MLP: gate, up, fused SwiGLU, down, residual add
            self.encode_linear(
                cmd,
                &lw.gate_proj,
                s.normed,
                s.normed_bytes,
                s.gate,
                s.gate_bytes,
                seq_len,
            )?;
            self.encode_linear(
                cmd,
                &lw.up_proj,
                s.normed,
                s.normed_bytes,
                s.up,
                s.up_bytes,
                seq_len,
            )?;
            self.pipelines.encode_swiglu_f32(
                cmd,
                &self.arena,
                s.gate,
                s.gate_bytes,
                s.up,
                s.up_bytes,
                s.swiglu_out,
                s.swiglu_out_bytes,
                ffn_elems,
                cfg.swiglu_limit,
            )?;
            self.encode_linear(
                cmd,
                &lw.down_proj,
                s.swiglu_out,
                s.swiglu_out_bytes,
                s.proj_out,
                s.proj_out_bytes,
                seq_len,
            )?;
            self.pipelines.encode_vec_add_f32(
                cmd,
                &self.arena,
                s.residual,
                s.residual_bytes,
                s.proj_out,
                s.proj_out_bytes,
                s.hidden,
                s.hidden_bytes,
                hidden_elems,
            )?;
        }

        // Final RMSNorm + LM head + optional GPU argmax
        self.pipelines.encode_rmsnorm_f32(
            cmd,
            &self.arena,
            s.hidden,
            s.hidden_bytes,
            &self.final_norm,
            s.normed,
            s.normed_bytes,
            s.dummy,
            s.dummy_bytes,
            seq_len,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        self.encode_linear(
            cmd,
            &self.lm_head,
            s.normed,
            s.normed_bytes,
            s.logits,
            s.logits_bytes,
            seq_len,
        )?;

        if run_argmax {
            let last_logit_off = s.logits + (seq_len - 1) * cfg.vocab_size * 4;
            self.pipelines.encode_gpu_argmax_f32(
                cmd,
                &self.arena,
                last_logit_off,
                s.token_out,
                cfg.vocab_size,
            )?;
        }

        Ok(RecordedDecodeDispatches {
            rope,
            attn_split,
            attn_reduce,
        })
    }

    fn execute_forward_live(&mut self, seq_len: usize, run_argmax: bool) -> Result<()> {
        let pos_offset = self.position;
        let kv_len = pos_offset + seq_len;
        if kv_len > self.config.max_seq_len {
            return Err(MetalError::InvalidConfig(format!(
                "sequence length {kv_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        if seq_len == 0 || seq_len > self.config.max_prefill_tokens {
            return Err(MetalError::InvalidConfig(format!(
                "chunk length {seq_len} outside 1..={}",
                self.config.max_prefill_tokens
            )));
        }
        self.arena.reset();
        let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;
        let _ = self.encode_graph_into(&mut cmd, seq_len, pos_offset, kv_len, run_argmax)?;
        cmd.execute()?;
        self.position = kv_len;
        Ok(())
    }

    pub(super) fn execute_decode_replayed(&mut self, run_argmax: bool) -> Result<()> {
        let pos_offset = self.position;
        let kv_len = pos_offset + 1;
        if kv_len > self.config.max_seq_len {
            return Err(MetalError::InvalidConfig(format!(
                "sequence length {kv_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let needs_record = self
            .decode_plan
            .as_ref()
            .is_none_or(|p| p.run_argmax != run_argmax);
        if needs_record {
            let mut recorder = DirectMetalCommandBuffer::new_recorder(Arc::clone(&self.ctx));
            let rec = self.encode_graph_into(&mut recorder, 1, pos_offset, kv_len, run_argmax)?;
            let table = recorder.into_dispatch_table()?;
            self.decode_plan = Some(DecodePlan {
                table,
                rope_dispatches: rec.rope,
                attn_split_dispatches: rec.attn_split,
                attn_reduce_dispatches: rec.attn_reduce,
                run_argmax,
            });
        }
        self.arena.reset();
        let plan = self.decode_plan.as_mut().expect("decode_plan populated");
        for (idx, params) in &mut plan.rope_dispatches {
            params.pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, 8, params.as_param_bytes())?;
        }
        for (idx, params) in &mut plan.attn_split_dispatches {
            params.kv_len = kv_len as u32;
            params.q_pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, 7, params.as_param_bytes())?;
        }
        for (idx, params) in &mut plan.attn_reduce_dispatches {
            params.kv_len = kv_len as u32;
            params.q_pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, 5, params.as_param_bytes())?;
        }
        let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;
        cmd.replay_dispatch_table(&plan.table)?;
        cmd.execute()?;
        self.decode_replays += 1;
        self.position = kv_len;
        Ok(())
    }

    /// Prefill `token_ids` (chunked if longer than `max_prefill_tokens`) and
    /// return logits for the final prompt token `[vocab_size]`.
    pub fn prefill(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(MetalError::InvalidConfig("empty prefill prompt".into()));
        }
        let chunk_max = self.config.max_prefill_tokens;
        let mut last_len = 0usize;
        for chunk in token_ids.chunks(chunk_max) {
            self.arena.write_slice_at(self.scratch.token_in, chunk)?;
            self.execute_forward_live(chunk.len(), false)?;
            last_len = chunk.len();
        }
        let off = self.scratch.logits + (last_len - 1) * self.config.vocab_size * 4;
        self.arena.read_vec_at(off, self.config.vocab_size)
    }

    /// Decode a single token via pre-baked [`pmetal_metal::arena::DispatchTable`] replay and return full logits.
    pub fn decode_token(&mut self, token_id: u32) -> Result<Vec<f32>> {
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        self.execute_decode_replayed(true)?;
        self.arena
            .read_vec_at(self.scratch.logits, self.config.vocab_size)
    }

    /// Zero-heap-allocation steady-state greedy decode: replays the pre-baked
    /// [`pmetal_metal::arena::DispatchTable`] (updating only `pos_offset` and `kv_len` in place) in
    /// ONE single Metal command buffer and returns the next token ID.
    pub fn decode_greedy_single_cb(&mut self, token_id: u32) -> Result<u32> {
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        self.execute_decode_replayed(true)?;
        self.arena.read_scalar_at(self.scratch.token_out)
    }

    #[cfg(test)]
    pub(super) fn decode_token_live(&mut self, token_id: u32) -> Result<Vec<f32>> {
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        self.execute_forward_live(1, true)?;
        self.arena
            .read_vec_at(self.scratch.logits, self.config.vocab_size)
    }
}
