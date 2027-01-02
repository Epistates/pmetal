//! DirectMetal 2.0 forward encoding, ultra-fused 6-dispatch/layer decode replay,
//! GPU-indirect MoE, TurboQuant KV attention, and prefill/decode entrypoints.

use std::sync::Arc;

use pmetal_metal::arena::DirectMetalCommandBuffer;
use pmetal_metal::buffer::{AsMetalBuffer, MetalBuffer};
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{
    DirectMetalBuffer, DirectMoeQuantParams, DirectMulti3Params, DirectV2LinearParams,
    FlashAttnParams, MoeRouteParams, NormFusedParams, QuantLinearParams, RopeKvParams,
    V2WeightFormat,
};

use super::moe::{DirectDenseMlpWeights, DirectExpertWeight, DirectMlpWeights, DirectMoeWeights};
use super::{DecodePlan, DirectLayerWeights, DirectMetalDecoder, DirectWeight};
use crate::gguf_metal_linear::GGUF_GEMM_THRESHOLD_M;

struct RecordedDecodeDispatches {
    rope: Vec<(usize, usize, RopeKvParams)>,
    attn_fused: Vec<(usize, usize, FlashAttnParams)>,
    attn_split: Vec<(usize, usize, FlashAttnParams)>,
    attn_reduce: Vec<(usize, usize, FlashAttnParams)>,
}

/// Optional fusion mode for a single DirectMetal 2.0 linear projection.
enum LinearAux<'a> {
    None,
    /// Fuse `out = proj + residual` (`add_residual = 1`, `aux` = arena residual offset).
    AddResidual {
        off: usize,
        bytes: usize,
    },
    /// Fuse `out = proj(rmsnorm(x, gamma))` (`has_inline_norm = 1`, `aux` = F32 gamma buffer).
    InlineNorm {
        gamma: &'a MetalBuffer<f32>,
        eps: f32,
    },
}

impl DirectMetalDecoder {
    #[inline]
    fn act_is_f16(&self) -> bool {
        self.config.activation_dtype.is_f16()
    }

    #[inline]
    fn act_bytes(&self, elems: usize) -> usize {
        elems * self.config.activation_dtype.elem_bytes()
    }

    /// Encode a single linear projection through the highest-throughput available path:
    /// 1. Native F16 MXFP4 Metal 4.1 MPP NAX (`M > 8`, zero cast dispatches when `act_is_f16()`)
    /// 2. DirectMetal 2.0 specialized kernels (`v2_q512_*`, `v2_k4_*`, `v2_m3_16x64_*`, `v2_m3_64x64_*`)
    ///    with optional fused `add_residual` or `has_inline_norm`
    /// 3. Legacy fallback (`encode_linear_{f32,f16w,bf16w}`, `encode_gguf_linear_f32`,
    ///    `encode_quant_linear_f32`).
    ///
    /// Returns `Ok(true)` if `aux` (`AddResidual` or `InlineNorm`) was fused by the kernel,
    /// or `Ok(false)` if the fallback path ran without applying `aux` (caller handles `aux`).
    #[allow(clippy::too_many_arguments)]
    fn try_encode_linear_v2(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        weight: &DirectWeight,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        m: usize,
        out_f16: bool,
        aux: LinearAux<'_>,
    ) -> Result<bool> {
        let n = weight.rows();
        let k = weight.cols();

        // 1. Native F16 MXFP4 NAX fast path on Apple10+ (zero F32<->F16 casts!).
        if self.act_is_f16()
            && out_f16
            && matches!(aux, LinearAux::None)
            && let DirectWeight::Mxfp4 {
                weights,
                scales_ue8m0,
                ..
            } = weight
            && self.quant_pipelines.try_encode_mxfp4_nax_native_f16(
                cmd,
                &self.arena,
                weights.as_metal_buffer(),
                scales_ue8m0.as_metal_buffer(),
                x_off,
                y_off,
                m,
                n,
                k,
            )?
        {
            return Ok(true);
        }

        // 2. DirectMetal 2.0 specialized SIMT (`quads512` / `k4`) and M1-M4 `simdgroup_half8x8` MMA.
        if let (Some(meta), Some((w_buf, s_buf, b_buf))) = (weight.v2_meta(), weight.v2_buffers()) {
            let ab = self.arena.metal_buffer();
            let (aux_buf, aux_off, aux_bytes, add_residual, has_inline_norm, norm_eps): (
                &DirectMetalBuffer,
                usize,
                usize,
                u32,
                u32,
                f32,
            ) = match aux {
                LinearAux::None => (ab, self.scratch.dummy, self.scratch.dummy_bytes, 0, 0, 0.0),
                LinearAux::AddResidual { off, bytes } => (ab, off, bytes, 1, 0, 0.0),
                LinearAux::InlineNorm { gamma, eps } => {
                    (gamma.as_metal_buffer(), 0, gamma.len() * 4, 0, 1, eps)
                }
            };
            let params = DirectV2LinearParams {
                stop_addr: self.stop_flag_gpu_addr,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                group_size: meta.group_size,
                out_f16: u32::from(out_f16),
                is_bf16_scales: u32::from(meta.is_bf16_scales),
                scale_is_ue8m0: u32::from(meta.scale_is_ue8m0),
                add_residual,
                has_inline_norm,
                norm_eps,
                tensor_scale: meta.tensor_scale,
                tensor_scale_b: 1.0,
                act_limit: 0.0,
                act_flags: 0,
            };
            if self.v2_pipelines.try_encode_linear(
                cmd,
                &self.arena,
                meta.fmt,
                meta.kind,
                w_buf,
                s_buf,
                b_buf,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                aux_buf,
                aux_off,
                aux_bytes,
                params,
                self.quant_pipelines.has_mxfp4_nax(),
            )? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Encode legacy F32 linear projection (handles GGUF, exotic Q2/Q3/Q5/Q6, unaligned K,
    /// and F32 prefill `M > 8`). Automatically adapts if `self.act_is_f16()`.
    #[allow(clippy::too_many_arguments)]
    fn encode_linear_fallback(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        weight: &DirectWeight,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        m: usize,
        x_is_f16: bool,
        out_f16: bool,
    ) -> Result<()> {
        let n = weight.rows();
        let k = weight.cols();
        let (eff_x_off, eff_x_bytes) = if x_is_f16 {
            let tmp_off = self.scratch.f16_out;
            let tmp_bytes = m * k * 4;
            if tmp_bytes > self.scratch.f16_out_bytes {
                return Err(MetalError::InvalidConfig(
                    "F16->F32 fallback scratch too small".into(),
                ));
            }
            self.quant_pipelines
                .encode_f16_to_f32(cmd, &self.arena, x_off, tmp_off, m * k)?;
            (tmp_off, tmp_bytes)
        } else {
            (x_off, x_bytes)
        };

        let (eff_y_off, eff_y_bytes) = if out_f16 {
            // Write F32 into `y_off` (scratch slots are always sized for F32!), then cast in-place
            // via `f16_act` -> `y_off` when needed.
            (self.scratch.proj_out, m * n * 4)
        } else {
            (y_off, y_bytes)
        };

        match weight {
            DirectWeight::F32 { buffer, .. } => self.pipelines.encode_linear_f32(
                cmd,
                &self.arena,
                buffer,
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            )?,
            DirectWeight::F16 { buffer, .. } => self.pipelines.encode_linear_f16w(
                cmd,
                &self.arena,
                buffer,
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            )?,
            DirectWeight::Bf16 { buffer, .. } => self.pipelines.encode_linear_bf16w(
                cmd,
                &self.arena,
                buffer,
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            )?,
            DirectWeight::Gguf(g) => self.pipelines.encode_gguf_linear_f32(
                cmd,
                &self.arena,
                g.quant_type(),
                g.weight_buffer(),
                g.weight_byte_offset(),
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
                m,
                n,
                k,
                GGUF_GEMM_THRESHOLD_M,
            )?,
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
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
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
            )?,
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
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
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
            )?,
            DirectWeight::Nvfp4 { .. } => {
                return Err(MetalError::InvalidConfig(format!(
                    "NVFP4 projection requires K ({k}) divisible by 16"
                )));
            }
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
                eff_x_off,
                eff_x_bytes,
                eff_y_off,
                eff_y_bytes,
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
            )?,
        }

        if out_f16 {
            self.quant_pipelines
                .encode_f32_to_f16(cmd, &self.arena, eff_y_off, y_off, m * n)?;
        }
        Ok(())
    }

    /// Encode linear projection with V2 fast path + automatic fallback.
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
        out_f16: bool,
    ) -> Result<()> {
        if self.try_encode_linear_v2(
            cmd,
            weight,
            x_off,
            x_bytes,
            y_off,
            y_bytes,
            m,
            out_f16,
            LinearAux::None,
        )? {
            return Ok(());
        }
        self.encode_linear_fallback(
            cmd,
            weight,
            x_off,
            x_bytes,
            y_off,
            y_bytes,
            m,
            self.act_is_f16(),
            out_f16,
        )
    }

    /// Try encoding Q+K+V together in ONE `v2_multi3_*` dispatch (with optional inline RMSNorm).
    fn try_encode_qkv_multi3(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        lw: &DirectLayerWeights,
        x_off: usize,
        x_bytes: usize,
        seq_len: usize,
        inline_norm: bool,
    ) -> Result<bool> {
        if seq_len > 4 {
            return Ok(false);
        }
        if !lw.q_proj.supports_v2_simt_16()
            || !lw.k_proj.supports_v2_simt_16()
            || !lw.v_proj.supports_v2_simt_16()
        {
            return Ok(false);
        }
        let (Some(mq), Some(mk), Some(mv)) = (
            lw.q_proj.v2_meta(),
            lw.k_proj.v2_meta(),
            lw.v_proj.v2_meta(),
        ) else {
            return Ok(false);
        };
        if mq.fmt != mk.fmt
            || mq.fmt != mv.fmt
            || mq.group_size != mk.group_size
            || mq.group_size != mv.group_size
            || mq.is_bf16_scales != mk.is_bf16_scales
            || mq.is_bf16_scales != mv.is_bf16_scales
            || mq.scale_is_ue8m0 != mk.scale_is_ue8m0
            || mq.scale_is_ue8m0 != mv.scale_is_ue8m0
        {
            return Ok(false);
        }
        // `DirectMulti3Params` does not carry per-projection NVFP4 tensor scales.
        if mq.fmt == V2WeightFormat::Nvfp4
            && ((mq.tensor_scale - 1.0).abs() > 1e-6
                || (mk.tensor_scale - 1.0).abs() > 1e-6
                || (mv.tensor_scale - 1.0).abs() > 1e-6)
        {
            return Ok(false);
        }
        let (Some((w0, s0, b0)), Some((w1, s1, b1)), Some((w2, s2, b2))) = (
            lw.q_proj.v2_buffers(),
            lw.k_proj.v2_buffers(),
            lw.v_proj.v2_buffers(),
        ) else {
            return Ok(false);
        };

        let s = &self.scratch;
        let y_span = (s.v_raw + s.v_raw_bytes) - s.q_raw;
        let params = DirectMulti3Params {
            stop_addr: self.stop_flag_gpu_addr,
            m: seq_len as u32,
            k: self.config.hidden_size as u32,
            n0: lw.q_proj.rows() as u32,
            n1: lw.k_proj.rows() as u32,
            n2: lw.v_proj.rows() as u32,
            y0_byte_off: 0,
            y1_byte_off: (s.k_raw - s.q_raw) as u32,
            y2_byte_off: (s.v_raw - s.q_raw) as u32,
            group_size: mq.group_size,
            out_f16: 0, // RoPE + KV write always reads F32 Q/K/V!
            is_bf16_scales: u32::from(mq.is_bf16_scales),
            scale_is_ue8m0: u32::from(mq.scale_is_ue8m0),
            has_inline_norm: u32::from(inline_norm),
            norm_eps: self.config.rms_norm_eps,
        };
        let gamma_buf = lw.input_norm.as_metal_buffer();
        self.v2_pipelines.encode_multi3(
            cmd,
            &self.arena,
            mq.fmt,
            w0,
            s0,
            b0,
            w1,
            s1,
            b1,
            w2,
            s2,
            b2,
            x_off,
            x_bytes,
            s.q_raw,
            y_span,
            gamma_buf,
            0,
            lw.input_norm.len() * 4,
            params,
        )?;
        Ok(true)
    }

    /// Try encoding Gate + Up + SwiGLU/GeGLU in ONE dispatch (`v2_swiglu_simt_*` for `M=1..4`
    /// with optional inline RMSNorm, or `v2_m3_swiglu_16x64_*` for `M=5..16`).
    #[allow(clippy::too_many_arguments)]
    fn try_encode_fused_gate_up(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        dense: &DirectDenseMlpWeights,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        seq_len: usize,
        out_f16: bool,
        inline_gamma: Option<&MetalBuffer<f32>>,
    ) -> Result<bool> {
        if seq_len > 16 || (inline_gamma.is_some() && seq_len > 4) {
            return Ok(false);
        }
        if !dense.gate_proj.supports_v2_simt_16() || !dense.up_proj.supports_v2_simt_16() {
            return Ok(false);
        }
        let (Some(mg), Some(mu)) = (dense.gate_proj.v2_meta(), dense.up_proj.v2_meta()) else {
            return Ok(false);
        };
        if mg.fmt != mu.fmt
            || mg.group_size != mu.group_size
            || mg.is_bf16_scales != mu.is_bf16_scales
            || mg.scale_is_ue8m0 != mu.scale_is_ue8m0
        {
            return Ok(false);
        }
        // `v2_m3_swiglu_16x64` does not exist for F32 (half MMA only).
        if seq_len > 4 && mg.fmt == V2WeightFormat::F32 {
            return Ok(false);
        }
        let (Some((wg, sg, bg)), Some((wu, su, bu))) =
            (dense.gate_proj.v2_buffers(), dense.up_proj.v2_buffers())
        else {
            return Ok(false);
        };
        let ab = self.arena.metal_buffer();
        let (gamma_buf, gamma_off, gamma_bytes, has_inline_norm) = match inline_gamma {
            Some(g) => (g.as_metal_buffer(), 0, g.len() * 4, 1u32),
            None => (ab, self.scratch.dummy, self.scratch.dummy_bytes, 0u32),
        };
        let params = DirectV2LinearParams {
            stop_addr: self.stop_flag_gpu_addr,
            m: seq_len as u32,
            n: dense.gate_proj.rows() as u32,
            k: dense.gate_proj.cols() as u32,
            group_size: mg.group_size,
            out_f16: u32::from(out_f16),
            is_bf16_scales: u32::from(mg.is_bf16_scales),
            scale_is_ue8m0: u32::from(mg.scale_is_ue8m0),
            add_residual: 0,
            has_inline_norm,
            norm_eps: self.config.rms_norm_eps,
            tensor_scale: mg.tensor_scale,
            tensor_scale_b: mu.tensor_scale,
            act_limit: self.config.swiglu_limit,
            act_flags: u32::from(self.config.use_gelu_mlp),
        };
        self.v2_pipelines.try_encode_fused_swiglu(
            cmd,
            &self.arena,
            mg.fmt,
            wg,
            sg,
            bg,
            wu,
            su,
            bu,
            x_off,
            x_bytes,
            y_off,
            y_bytes,
            gamma_buf,
            gamma_off,
            gamma_bytes,
            params,
        )
    }

    /// Encode RMSNorm (or fused Residual Add + RMSNorm) respecting `self.act_is_f16()`.
    #[allow(clippy::too_many_arguments)]
    fn encode_norm_maybe_res(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        x_off: usize,
        x_bytes: usize,
        residual: Option<(usize, usize)>,
        weight_f32: &MetalBuffer<f32>,
        weight_f16: Option<&MetalBuffer<u16>>,
        out_off: usize,
        out_bytes: usize,
        res_out: Option<(usize, usize)>,
        rows: usize,
    ) -> Result<()> {
        let cols = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        if self.act_is_f16() {
            let wf16 = weight_f16.ok_or_else(|| {
                MetalError::Internal("missing F16 norm weight in F16 activation mode".into())
            })?;
            let has_res = residual.is_some();
            let write_res = has_res && res_out.is_some();
            let (res_off, res_bytes) =
                residual.unwrap_or((self.scratch.dummy, self.scratch.dummy_bytes));
            let (res_out_off, res_out_bytes) =
                res_out.unwrap_or((self.scratch.dummy, self.scratch.dummy_bytes));
            self.v2_pipelines.encode_norm_fused_f16(
                cmd,
                &self.arena,
                x_off,
                x_bytes,
                res_off,
                res_bytes,
                wf16.as_metal_buffer(),
                out_off,
                out_bytes,
                res_out_off,
                res_out_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                NormFusedParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    eps,
                    has_residual: u32::from(has_res),
                    has_hadamard: 0,
                    write_residual: u32::from(write_res),
                },
            )
        } else {
            self.pipelines.encode_norm_fused_f32(
                cmd,
                &self.arena,
                x_off,
                x_bytes,
                residual,
                weight_f32,
                out_off,
                out_bytes,
                res_out,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                rows,
                cols,
                eps,
            )
        }
    }

    /// Encode a dense MLP sublayer (`normed -> swiglu_out -> down_proj`) with optional
    /// fused residual add (`add_res`) and optional inline RMSNorm (`inline_gamma`).
    /// Returns `Ok(true)` if `add_res` was fused into `down_proj` (output written directly to `out_off`).
    #[allow(clippy::too_many_arguments)]
    fn encode_dense_mlp(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        dense: &DirectDenseMlpWeights,
        x_off: usize,
        x_bytes: usize,
        out_off: usize,
        out_bytes: usize,
        seq_len: usize,
        out_f16: bool,
        inline_gamma: Option<&MetalBuffer<f32>>,
        add_res: Option<(usize, usize)>,
    ) -> Result<bool> {
        let s = &self.scratch;
        let inter = dense.gate_proj.rows();
        let ffn_elems = seq_len * inter;
        let ffn_bytes = self.act_bytes(ffn_elems);

        let fused_gu = self.try_encode_fused_gate_up(
            cmd,
            dense,
            x_off,
            x_bytes,
            s.swiglu_out,
            ffn_bytes,
            seq_len,
            out_f16,
            inline_gamma,
        )?;
        if !fused_gu {
            // Caller only passes `inline_gamma` when it hasn't normalized `x_off` yet; if fused
            // Gate+Up declined, materialize `s.normed` first.
            let (in_off, in_bytes) = if let Some(g) = inline_gamma {
                // Only called for F32 or when we have F32 norm; fallback norm handles both.
                self.pipelines.encode_rmsnorm_f32(
                    cmd,
                    &self.arena,
                    x_off,
                    x_bytes,
                    g,
                    s.normed,
                    s.normed_bytes,
                    s.dummy,
                    s.dummy_bytes,
                    seq_len,
                    self.config.hidden_size,
                    self.config.rms_norm_eps,
                )?;
                (s.normed, s.normed_bytes)
            } else {
                (x_off, x_bytes)
            };
            self.encode_linear(
                cmd,
                &dense.gate_proj,
                in_off,
                in_bytes,
                s.gate,
                ffn_elems * 4,
                seq_len,
                false,
            )?;
            self.encode_linear(
                cmd,
                &dense.up_proj,
                in_off,
                in_bytes,
                s.up,
                ffn_elems * 4,
                seq_len,
                false,
            )?;
            if self.config.use_gelu_mlp {
                self.v2_pipelines.encode_geglu_f32(
                    cmd,
                    &self.arena,
                    s.gate,
                    ffn_elems * 4,
                    s.up,
                    ffn_elems * 4,
                    s.swiglu_out,
                    ffn_elems * 4,
                    ffn_elems,
                    self.stop_flag_gpu_addr,
                )?;
            } else {
                self.pipelines.encode_swiglu_f32(
                    cmd,
                    &self.arena,
                    s.gate,
                    ffn_elems * 4,
                    s.up,
                    ffn_elems * 4,
                    s.swiglu_out,
                    ffn_elems * 4,
                    ffn_elems,
                    self.config.swiglu_limit,
                )?;
            }
            if out_f16 {
                self.quant_pipelines.encode_f32_to_f16(
                    cmd,
                    &self.arena,
                    s.swiglu_out,
                    s.f16_act,
                    ffn_elems,
                )?;
                let aux = match add_res {
                    Some((off, bytes)) => LinearAux::AddResidual { off, bytes },
                    None => LinearAux::None,
                };
                if self.try_encode_linear_v2(
                    cmd,
                    &dense.down_proj,
                    s.f16_act,
                    ffn_elems * 2,
                    out_off,
                    out_bytes,
                    seq_len,
                    true,
                    aux,
                )? {
                    return Ok(add_res.is_some());
                }
                self.encode_linear_fallback(
                    cmd,
                    &dense.down_proj,
                    s.swiglu_out,
                    ffn_elems * 4,
                    out_off,
                    out_bytes,
                    seq_len,
                    false,
                    true,
                )?;
                return Ok(false);
            }
        }

        // Down projection with optional fused residual add.
        let aux = match add_res {
            Some((off, bytes)) => LinearAux::AddResidual { off, bytes },
            None => LinearAux::None,
        };
        if self.try_encode_linear_v2(
            cmd,
            &dense.down_proj,
            s.swiglu_out,
            ffn_bytes,
            out_off,
            out_bytes,
            seq_len,
            out_f16,
            aux,
        )? {
            return Ok(add_res.is_some());
        }
        self.encode_linear_fallback(
            cmd,
            &dense.down_proj,
            s.swiglu_out,
            ffn_bytes,
            out_off,
            out_bytes,
            seq_len,
            self.act_is_f16(),
            out_f16,
        )?;
        Ok(false)
    }

    /// Encode GPU-indirect MoE FFN (`normed` F32 -> `s.proj_out` F32) with zero CPU sync.
    fn encode_moe_mlp(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        moe: &DirectMoeWeights,
        normed_off: usize,
        normed_bytes: usize,
        seq_len: usize,
    ) -> Result<()> {
        let s = &self.scratch;
        let h = self.config.hidden_size;
        let top_k = moe.top_k;
        let inter = moe.moe_intermediate_size;
        let router_bytes = seq_len * moe.num_experts * 4;
        let ids_bytes = seq_len * top_k * 4;
        let wts_bytes = seq_len * top_k * 4;
        let mid_bytes = seq_len * top_k * inter * 4;
        let out_bytes = seq_len * h * 4;

        // 1. Router projection (`normed -> moe_router_logits` F32).
        // `N = num_experts <= 512` automatically engages `v2_k4_*` 4-SIMD/row parallel K-reduction!
        self.encode_linear(
            cmd,
            &moe.router,
            normed_off,
            normed_bytes,
            s.moe_router_logits,
            router_bytes,
            seq_len,
            false,
        )?;

        // 2. GPU-side Top-K softmax routing (`moe_router_logits -> moe_expert_ids, moe_expert_wts`).
        self.v2_pipelines.encode_moe_route(
            cmd,
            &self.arena,
            s.moe_router_logits,
            router_bytes,
            s.moe_expert_ids,
            ids_bytes,
            s.moe_expert_wts,
            wts_bytes,
            MoeRouteParams {
                num_tokens: seq_len as u32,
                num_experts: moe.num_experts as u32,
                top_k: top_k as u32,
                renorm: u32::from(moe.norm_topk_prob),
            },
        )?;

        // Ensure `x_f32` is in F32 for MoE expert kernels.
        let (x_f32_off, x_f32_bytes) = if self.act_is_f16() {
            self.quant_pipelines.encode_f16_to_f32(
                cmd,
                &self.arena,
                normed_off,
                s.f16_out,
                seq_len * h,
            )?;
            (s.f16_out, seq_len * h * 4)
        } else {
            (normed_off, normed_bytes)
        };

        // 3. GPU-indirect expert Gate+Up+SwiGLU/GeGLU & Down+Combine.
        match (&moe.gate_exps, &moe.up_exps, &moe.down_exps) {
            (
                DirectExpertWeight::Gguf {
                    buffer: gw,
                    quant_type: gq,
                    ..
                },
                DirectExpertWeight::Gguf {
                    buffer: uw,
                    quant_type: uq,
                    ..
                },
                DirectExpertWeight::Gguf {
                    buffer: dw,
                    quant_type: dq,
                    ..
                },
            ) => {
                self.v2_pipelines.encode_moe_gguf_mv_id(
                    cmd,
                    &self.arena,
                    *gq,
                    gw,
                    x_f32_off,
                    x_f32_bytes,
                    s.moe_expert_ids,
                    ids_bytes,
                    s.moe_gguf_gate,
                    mid_bytes,
                    seq_len,
                    top_k,
                    moe.num_experts,
                    inter,
                    h,
                    true,
                )?;
                self.v2_pipelines.encode_moe_gguf_mv_id(
                    cmd,
                    &self.arena,
                    *uq,
                    uw,
                    x_f32_off,
                    x_f32_bytes,
                    s.moe_expert_ids,
                    ids_bytes,
                    s.moe_gguf_up,
                    mid_bytes,
                    seq_len,
                    top_k,
                    moe.num_experts,
                    inter,
                    h,
                    true,
                )?;
                let n_act = seq_len * top_k * inter;
                if self.config.use_gelu_mlp {
                    self.v2_pipelines.encode_geglu_f32(
                        cmd,
                        &self.arena,
                        s.moe_gguf_gate,
                        mid_bytes,
                        s.moe_gguf_up,
                        mid_bytes,
                        s.moe_mid,
                        mid_bytes,
                        n_act,
                        self.stop_flag_gpu_addr,
                    )?;
                } else {
                    self.pipelines.encode_swiglu_f32(
                        cmd,
                        &self.arena,
                        s.moe_gguf_gate,
                        mid_bytes,
                        s.moe_gguf_up,
                        mid_bytes,
                        s.moe_mid,
                        mid_bytes,
                        n_act,
                        self.config.swiglu_limit,
                    )?;
                }
                let down_tk_bytes = seq_len * top_k * h * 4;
                self.v2_pipelines.encode_moe_gguf_mv_id(
                    cmd,
                    &self.arena,
                    *dq,
                    dw,
                    s.moe_mid,
                    mid_bytes,
                    s.moe_expert_ids,
                    ids_bytes,
                    s.moe_gguf_down,
                    down_tk_bytes,
                    seq_len,
                    top_k,
                    moe.num_experts,
                    h,
                    inter,
                    false,
                )?;
                self.v2_pipelines.encode_moe_weighted_combine(
                    cmd,
                    &self.arena,
                    s.moe_gguf_down,
                    down_tk_bytes,
                    s.moe_expert_wts,
                    wts_bytes,
                    s.proj_out,
                    out_bytes,
                    seq_len,
                    top_k,
                    h,
                    self.stop_flag_gpu_addr,
                )?;
            }
            (g_exp, u_exp, d_exp) => {
                let (
                    Some((g_fmt, g_gs, g_bits, g_fl, gw, gs, gb)),
                    Some((u_fmt, u_gs, u_bits, u_fl, uw, us, ub)),
                    Some((d_fmt, d_gs, d_bits, d_fl, dw, ds, db)),
                ) = (
                    g_exp.v2_moe_binding(),
                    u_exp.v2_moe_binding(),
                    d_exp.v2_moe_binding(),
                )
                else {
                    return Err(MetalError::InvalidConfig(
                        "MoE layer cannot mix GGUF and non-GGUF expert tensors".into(),
                    ));
                };
                if g_fmt != u_fmt || g_gs != u_gs || g_bits != u_bits || g_fl != u_fl {
                    return Err(MetalError::InvalidConfig(
                        "MoE gate_exps and up_exps must share quantization format".into(),
                    ));
                }
                let act_bit = if self.config.use_gelu_mlp { 4u32 } else { 0u32 };
                let gu_params = DirectMoeQuantParams {
                    stop_addr: self.stop_flag_gpu_addr,
                    num_tokens: seq_len as u32,
                    top_k: top_k as u32,
                    num_experts: moe.num_experts as u32,
                    hidden_dim: h as u32,
                    inter_dim: inter as u32,
                    group_size: g_gs,
                    bits: g_bits,
                    fmt: g_fmt,
                    flags: g_fl | act_bit,
                    swiglu_limit: self.config.swiglu_limit,
                };
                self.v2_pipelines.encode_moe_gate_up_swiglu_v2(
                    cmd,
                    &self.arena,
                    x_f32_off,
                    x_f32_bytes,
                    gw,
                    gs,
                    gb,
                    uw,
                    us,
                    ub,
                    s.moe_expert_ids,
                    ids_bytes,
                    s.moe_mid,
                    mid_bytes,
                    gu_params,
                )?;
                let d_params = DirectMoeQuantParams {
                    stop_addr: self.stop_flag_gpu_addr,
                    num_tokens: seq_len as u32,
                    top_k: top_k as u32,
                    num_experts: moe.num_experts as u32,
                    hidden_dim: h as u32,
                    inter_dim: inter as u32,
                    group_size: d_gs,
                    bits: d_bits,
                    fmt: d_fmt,
                    flags: d_fl,
                    swiglu_limit: 0.0,
                };
                self.v2_pipelines.encode_moe_down_combine_v2(
                    cmd,
                    &self.arena,
                    s.moe_mid,
                    mid_bytes,
                    dw,
                    ds,
                    db,
                    s.moe_expert_ids,
                    ids_bytes,
                    s.moe_expert_wts,
                    wts_bytes,
                    s.proj_out,
                    out_bytes,
                    d_params,
                )?;
            }
        }

        // 4. Optional always-active shared expert (`proj_out += shared_expert(normed)`).
        if let Some(shared) = &moe.shared_expert {
            let fused_add = self.encode_dense_mlp(
                cmd,
                shared,
                normed_off,
                normed_bytes,
                s.moe_shared_out,
                out_bytes,
                seq_len,
                false,
                None,
                Some((s.proj_out, out_bytes)),
            )?;
            if fused_add {
                // `moe_shared_out` holds `shared + proj_out`; copy in-encoder to `proj_out`.
                let ab = self.arena.metal_buffer();
                self.v2_pipelines.encode_copy_f32(
                    cmd,
                    ab,
                    s.moe_shared_out,
                    ab,
                    s.proj_out,
                    seq_len * h,
                    self.stop_flag_gpu_addr,
                )?;
            } else {
                self.pipelines.encode_vec_add_f32(
                    cmd,
                    &self.arena,
                    s.proj_out,
                    out_bytes,
                    s.moe_shared_out,
                    out_bytes,
                    s.proj_out,
                    out_bytes,
                    seq_len * h,
                )?;
            }
        }
        Ok(())
    }

    fn encode_embed_lookup(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        seq_len: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let s = &self.scratch;
        let embed_dst = if self.act_is_f16() {
            s.proj_out
        } else {
            s.hidden
        };
        let embed_bytes = seq_len * cfg.hidden_size * 4;
        match self.embed_tokens.as_ref() {
            DirectWeight::F32 { buffer, .. } => self.pipelines.encode_embed_lookup(
                cmd,
                &self.arena,
                s.token_in,
                buffer,
                embed_dst,
                embed_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.vocab_size,
            )?,
            DirectWeight::F16 { buffer, .. } => self.quant_pipelines.encode_embed_lookup_16(
                cmd,
                &self.arena,
                s.token_in,
                buffer.as_metal_buffer(),
                false,
                embed_dst,
                embed_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.vocab_size,
            )?,
            DirectWeight::Bf16 { buffer, .. } => self.quant_pipelines.encode_embed_lookup_16(
                cmd,
                &self.arena,
                s.token_in,
                buffer.as_metal_buffer(),
                true,
                embed_dst,
                embed_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.vocab_size,
            )?,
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
                embed_dst,
                embed_bytes,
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
            )?,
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
                embed_dst,
                embed_bytes,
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
            )?,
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
                embed_dst,
                embed_bytes,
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
            )?,
            DirectWeight::Nvfp4 { .. } => {
                return Err(MetalError::UnsupportedDtype(
                    "NVFP4 embed_tokens is not supported; use F16/BF16/F32/AffineQuant/MXFP4"
                        .into(),
                ));
            }
            DirectWeight::Gguf(_) => {
                return Err(MetalError::UnsupportedDtype(
                    "GGUF embed_tokens must be uploaded as F32/F16/BF16".into(),
                ));
            }
        }
        let emb_scale = cfg.effective_embed_scale();
        if (emb_scale - 1.0).abs() > 1e-6 {
            self.v2_pipelines.encode_scale_f32_inplace(
                cmd,
                &self.arena,
                embed_dst,
                seq_len * cfg.hidden_size,
                emb_scale,
                self.stop_flag_gpu_addr,
            )?;
        }
        if self.act_is_f16() {
            self.quant_pipelines.encode_f32_to_f16(
                cmd,
                &self.arena,
                embed_dst,
                s.hidden,
                seq_len * cfg.hidden_size,
            )?;
        }
        Ok(())
    }

    fn encode_graph_into(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        seq_len: usize,
        pos_offset: usize,
        kv_len: usize,
        active_n_splits: usize,
        run_argmax: bool,
    ) -> Result<RecordedDecodeDispatches> {
        let cfg = &self.config;
        let s = &self.scratch;
        let act_f16 = self.act_is_f16();
        let hidden_elems = seq_len * cfg.hidden_size;
        let hidden_bytes = self.act_bytes(hidden_elems);
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale = cfg.effective_attn_scale();
        let rotary_dim = cfg.effective_rotary_dim();

        let cap = if seq_len == 1 {
            cfg.num_hidden_layers
        } else {
            0
        };
        let mut rope = Vec::with_capacity(cap);
        let mut attn_fused = Vec::with_capacity(if active_n_splits == 1 { cap } else { 0 });
        let mut attn_split = Vec::with_capacity(if active_n_splits > 1 { cap } else { 0 });
        let mut attn_reduce = Vec::with_capacity(if active_n_splits > 1 { cap } else { 0 });

        // 1. GPU token embedding lookup (plus optional Gemma embed_scale & F16 entry cast).
        self.encode_embed_lookup(cmd, seq_len)?;

        // Track a pending un-added `(residual_a, proj_b)` pair from the previous layer's
        // non-fused fallback `down_proj` so it fuses into this layer's `input_norm` via
        // `norm_fused_*` (`has_residual=1, write_residual=1`) with ZERO extra `vec_add`!
        let mut pending_hidden_res_add = false;

        for l in 0..cfg.num_hidden_layers {
            let lw = &self.layers[l];
            let lf16 = self.layers_f16.as_ref().map(|v| &v[l]);
            let k_cache = &self.k_caches[l];
            let v_cache = &self.v_caches[l];

            // --- Input RMSNorm + Q/K/V projections ---
            // Ultra-fused path: if no pending residual add, try `v2_multi3` with inline RMSNorm!
            let fused_qkv_inline = !pending_hidden_res_add
                && self.try_encode_qkv_multi3(cmd, lw, s.hidden, hidden_bytes, seq_len, true)?;

            if !fused_qkv_inline {
                if pending_hidden_res_add {
                    // Fuse `hidden = residual + proj_out` AND `normed = rmsnorm(hidden, input_norm)`!
                    self.encode_norm_maybe_res(
                        cmd,
                        s.residual,
                        hidden_bytes,
                        Some((s.proj_out, hidden_bytes)),
                        &lw.input_norm,
                        lf16.map(|f| &f.input_norm),
                        s.normed,
                        hidden_bytes,
                        Some((s.hidden, hidden_bytes)),
                        seq_len,
                    )?;
                    pending_hidden_res_add = false;
                } else {
                    self.encode_norm_maybe_res(
                        cmd,
                        s.hidden,
                        hidden_bytes,
                        None,
                        &lw.input_norm,
                        lf16.map(|f| &f.input_norm),
                        s.normed,
                        hidden_bytes,
                        None,
                        seq_len,
                    )?;
                }

                // Try `v2_multi3` without inline norm (`M <= 4`) before separate Q/K/V dispatches.
                if !self.try_encode_qkv_multi3(cmd, lw, s.normed, hidden_bytes, seq_len, false)? {
                    self.encode_linear(
                        cmd,
                        &lw.q_proj,
                        s.normed,
                        hidden_bytes,
                        s.q_raw,
                        seq_len * q_dim * 4,
                        seq_len,
                        false,
                    )?;
                    self.encode_linear(
                        cmd,
                        &lw.k_proj,
                        s.normed,
                        hidden_bytes,
                        s.k_raw,
                        seq_len * kv_dim * 4,
                        seq_len,
                        false,
                    )?;
                    self.encode_linear(
                        cmd,
                        &lw.v_proj,
                        s.normed,
                        hidden_bytes,
                        s.v_raw,
                        seq_len * kv_dim * 4,
                        seq_len,
                        false,
                    )?;
                }
            }

            // Optional QKV projection biases (Qwen2 / Qwen2.5 / Phi4).
            if let Some(qb) = &lw.q_bias {
                self.v2_pipelines.encode_add_bias_f32(
                    cmd,
                    &self.arena,
                    s.q_raw,
                    seq_len,
                    q_dim,
                    qb,
                    self.stop_flag_gpu_addr,
                )?;
            }
            if let Some(kb) = &lw.k_bias {
                self.v2_pipelines.encode_add_bias_f32(
                    cmd,
                    &self.arena,
                    s.k_raw,
                    seq_len,
                    kv_dim,
                    kb,
                    self.stop_flag_gpu_addr,
                )?;
            }
            if let Some(vb) = &lw.v_bias {
                self.v2_pipelines.encode_add_bias_f32(
                    cmd,
                    &self.arena,
                    s.v_raw,
                    seq_len,
                    kv_dim,
                    vb,
                    self.stop_flag_gpu_addr,
                )?;
            }

            // --- Fused QK-Norm + RoPE + KV cache write + FlashAttention ---
            let has_qk = u32::from(lw.q_norm.is_some() && lw.k_norm.is_some());
            let rope_p = RopeKvParams {
                seq_len: seq_len as u32,
                n_q_heads: cfg.num_attention_heads as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                pos_offset: pos_offset as u32,
                kv_capacity: cfg.max_seq_len as u32,
                rope_base: lw.rope_base_override.unwrap_or(cfg.rope_base),
                rope_scale: cfg.rope_scale,
                eps: cfg.rms_norm_eps,
                traditional: u32::from(cfg.rope_traditional),
                has_qk_norm: has_qk,
                rotary_dim: rotary_dim as u32,
            };
            let window_size = lw.sliding_window_override.unwrap_or(cfg.sliding_window);
            let attn_p = FlashAttnParams {
                q_len: seq_len as u32,
                kv_len: kv_len as u32,
                q_pos_offset: pos_offset as u32,
                kv_capacity: cfg.max_seq_len as u32,
                n_q_heads: cfg.num_attention_heads as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                n_splits: active_n_splits as u32,
                scale,
                softcap: cfg.attn_softcap,
                window_size: window_size as u32,
                causal: 1,
                kv_mode: cfg.kv_dtype as u32,
                has_sinks: 0,
            };
            let gqa_ratio = cfg.num_attention_heads / cfg.num_key_value_heads;
            let use_fused_rope_flash = seq_len == 1
                && active_n_splits == 1
                && self.turboquant.is_none()
                && cfg.head_dim == 128
                && (cfg.kv_dtype as u32) <= 1
                && gqa_ratio <= 7;

            if use_fused_rope_flash {
                let fused_idx = cmd.dispatch_count();
                self.v2_pipelines.encode_rope_kv_flash_decode_d128(
                    cmd,
                    &self.arena,
                    s.q_raw,
                    q_dim * 4,
                    s.k_raw,
                    kv_dim * 4,
                    s.v_raw,
                    kv_dim * 4,
                    lw.q_norm.as_ref(),
                    lw.k_norm.as_ref(),
                    k_cache,
                    v_cache,
                    s.attn_out,
                    q_dim * 4,
                    s.dummy,
                    rope_p,
                    attn_p,
                )?;
                rope.push((fused_idx, 8usize, rope_p));
                attn_fused.push((fused_idx, 9usize, attn_p));
            } else {
                let rope_idx = cmd.dispatch_count();
                let rope_param_binding = if let Some(tq) = &self.turboquant {
                    self.v2_pipelines.encode_rope_kv_turboquant(
                        cmd,
                        &self.arena,
                        s.q_raw,
                        seq_len * q_dim * 4,
                        s.k_raw,
                        seq_len * kv_dim * 4,
                        s.v_raw,
                        seq_len * kv_dim * 4,
                        lw.q_norm.as_ref(),
                        lw.k_norm.as_ref(),
                        s.q_rot,
                        seq_len * q_dim * 4,
                        k_cache,
                        v_cache,
                        &tq.table_buf,
                        s.dummy,
                        rope_p,
                    )?;
                    9usize
                } else {
                    self.pipelines.encode_rope_kv(
                        cmd,
                        &self.arena,
                        s.q_raw,
                        seq_len * q_dim * 4,
                        s.k_raw,
                        seq_len * kv_dim * 4,
                        s.v_raw,
                        seq_len * kv_dim * 4,
                        lw.q_norm.as_ref(),
                        lw.k_norm.as_ref(),
                        s.q_rot,
                        seq_len * q_dim * 4,
                        k_cache,
                        v_cache,
                        s.dummy,
                        rope_p,
                    )?;
                    8usize
                };
                if seq_len == 1 {
                    rope.push((rope_idx, rope_param_binding, rope_p));
                }

                if seq_len == 1 {
                    if active_n_splits == 1 {
                        let fused_idx = cmd.dispatch_count();
                        let param_binding = if let Some(tq) = &self.turboquant {
                            self.v2_pipelines.encode_flash_decode_fused_tq(
                                cmd,
                                &self.arena,
                                s.q_rot,
                                q_dim * 4,
                                k_cache,
                                v_cache,
                                &tq.table_buf,
                                s.dummy,
                                s.dummy_bytes,
                                s.attn_out,
                                q_dim * 4,
                                attn_p,
                            )?;
                            6usize
                        } else {
                            self.v2_pipelines.encode_flash_decode_fused(
                                cmd,
                                &self.arena,
                                s.q_rot,
                                q_dim * 4,
                                k_cache,
                                v_cache,
                                s.dummy,
                                s.dummy_bytes,
                                s.attn_out,
                                q_dim * 4,
                                attn_p,
                            )?;
                            5usize
                        };
                        attn_fused.push((fused_idx, param_binding, attn_p));
                    } else {
                        let split_idx = cmd.dispatch_count();
                        let (sp_bind, rd_bind) = if let Some(tq) = &self.turboquant {
                            self.v2_pipelines.encode_flash_decode_splitk_tq(
                                cmd,
                                &self.arena,
                                s.q_rot,
                                q_dim * 4,
                                k_cache,
                                v_cache,
                                &tq.table_buf,
                                s.dummy,
                                s.dummy_bytes,
                                s.partial_o,
                                s.partial_o_bytes,
                                s.partial_m,
                                s.partial_m_bytes,
                                s.partial_l,
                                s.partial_l_bytes,
                                s.attn_out,
                                q_dim * 4,
                                attn_p,
                            )?;
                            (8usize, 6usize)
                        } else {
                            self.pipelines.encode_flash_decode(
                                cmd,
                                &self.arena,
                                s.q_rot,
                                q_dim * 4,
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
                                q_dim * 4,
                                attn_p,
                            )?;
                            (7usize, 5usize)
                        };
                        attn_split.push((split_idx, sp_bind, attn_p));
                        attn_reduce.push((split_idx + 1, rd_bind, attn_p));
                    }
                } else if let Some(tq) = &self.turboquant {
                    self.v2_pipelines.encode_flash_prefill_tq(
                        cmd,
                        &self.arena,
                        s.q_rot,
                        seq_len * q_dim * 4,
                        k_cache,
                        v_cache,
                        &tq.table_buf,
                        s.dummy,
                        s.dummy_bytes,
                        s.attn_out,
                        seq_len * q_dim * 4,
                        attn_p,
                    )?;
                } else {
                    self.pipelines.encode_flash_prefill(
                        cmd,
                        &self.arena,
                        s.q_rot,
                        seq_len * q_dim * 4,
                        k_cache,
                        v_cache,
                        s.dummy,
                        s.dummy_bytes,
                        s.attn_out,
                        seq_len * q_dim * 4,
                        attn_p,
                    )?;
                }
            }

            // --- O projection + residual add + Post-attention RMSNorm + MLP ---
            let (o_in_off, o_in_bytes) = if act_f16 {
                self.quant_pipelines.encode_f32_to_f16(
                    cmd,
                    &self.arena,
                    s.attn_out,
                    s.f16_act,
                    seq_len * q_dim,
                )?;
                (s.f16_act, seq_len * q_dim * 2)
            } else {
                (s.attn_out, seq_len * q_dim * 4)
            };

            let sandwich = lw.has_sandwich_norms();
            let o_has_bias = lw.o_bias.is_some();

            if sandwich {
                // Gemma2/3 4-norm sandwich:
                //   o_proj -> [o_bias] -> post_attn_norm -> residual = hidden + o_normed
                //   normed = pre_feedforward_norm(residual)  [fused via norm_fused_*!]
                self.encode_linear(
                    cmd,
                    &lw.o_proj,
                    o_in_off,
                    o_in_bytes,
                    s.proj_out,
                    hidden_bytes,
                    seq_len,
                    act_f16 && !o_has_bias,
                )?;
                if let Some(ob) = &lw.o_bias {
                    self.v2_pipelines.encode_add_bias_f32(
                        cmd,
                        &self.arena,
                        s.proj_out,
                        seq_len,
                        cfg.hidden_size,
                        ob,
                        self.stop_flag_gpu_addr,
                    )?;
                    if act_f16 {
                        self.quant_pipelines.encode_f32_to_f16(
                            cmd,
                            &self.arena,
                            s.proj_out,
                            s.f16_act,
                            hidden_elems,
                        )?;
                        self.v2_pipelines.encode_copy_u8(
                            cmd,
                            self.arena.metal_buffer(),
                            s.f16_act,
                            self.arena.metal_buffer(),
                            s.proj_out,
                            hidden_elems * 2,
                            self.stop_flag_gpu_addr,
                        )?;
                    }
                }
                // Post-attention RMSNorm applied to O projection output.
                self.encode_norm_maybe_res(
                    cmd,
                    s.proj_out,
                    hidden_bytes,
                    None,
                    &lw.post_attn_norm,
                    lf16.map(|f| &f.post_attn_norm),
                    s.normed,
                    hidden_bytes,
                    None,
                    seq_len,
                )?;
                let pre_ffn_w = lw
                    .pre_feedforward_norm
                    .as_ref()
                    .unwrap_or(&lw.post_attn_norm);
                let pre_ffn_f16 = lf16.and_then(|f| f.pre_feedforward_norm.as_ref());
                // Fused `residual = hidden + normed` AND `normed = pre_ffn_norm(residual)`!
                self.encode_norm_maybe_res(
                    cmd,
                    s.hidden,
                    hidden_bytes,
                    Some((s.normed, hidden_bytes)),
                    pre_ffn_w,
                    pre_ffn_f16,
                    s.normed,
                    hidden_bytes,
                    Some((s.residual, hidden_bytes)),
                    seq_len,
                )?;
                // MLP (`normed -> proj_out`), then optional `post_feedforward_norm`, then pending residual!
                match &lw.mlp {
                    DirectMlpWeights::Dense(dense) => {
                        let _ = self.encode_dense_mlp(
                            cmd,
                            dense,
                            s.normed,
                            hidden_bytes,
                            s.proj_out,
                            hidden_bytes,
                            seq_len,
                            act_f16,
                            None,
                            None,
                        )?;
                    }
                    DirectMlpWeights::Moe(moe) => {
                        self.encode_moe_mlp(cmd, moe, s.normed, hidden_bytes, seq_len)?;
                        if act_f16 {
                            self.quant_pipelines.encode_f32_to_f16(
                                cmd,
                                &self.arena,
                                s.proj_out,
                                s.f16_act,
                                hidden_elems,
                            )?;
                            self.v2_pipelines.encode_copy_u8(
                                cmd,
                                self.arena.metal_buffer(),
                                s.f16_act,
                                self.arena.metal_buffer(),
                                s.proj_out,
                                hidden_elems * 2,
                                self.stop_flag_gpu_addr,
                            )?;
                        }
                    }
                }
                if let Some(post_ffn) = &lw.post_feedforward_norm {
                    self.encode_norm_maybe_res(
                        cmd,
                        s.proj_out,
                        hidden_bytes,
                        None,
                        post_ffn,
                        lf16.and_then(|f| f.post_feedforward_norm.as_ref()),
                        s.proj_out,
                        hidden_bytes,
                        None,
                        seq_len,
                    )?;
                }
                // Defer `hidden = residual + proj_out` into next layer's `input_norm` (or `final_norm`)!
                pending_hidden_res_add = true;
            } else {
                // Standard Llama / Qwen2 / Qwen3 / Qwen3-MoE / Mistral / Mixtral / Phi4 layer:
                // 1) Try fusing `o_proj + hidden -> residual` directly into O projection!
                let o_fused_res = !o_has_bias
                    && self.try_encode_linear_v2(
                        cmd,
                        &lw.o_proj,
                        o_in_off,
                        o_in_bytes,
                        s.residual,
                        hidden_bytes,
                        seq_len,
                        act_f16,
                        LinearAux::AddResidual {
                            off: s.hidden,
                            bytes: hidden_bytes,
                        },
                    )?;

                if !o_fused_res {
                    // O projection -> `s.proj_out` (+ optional o_bias)
                    self.encode_linear(
                        cmd,
                        &lw.o_proj,
                        o_in_off,
                        o_in_bytes,
                        s.proj_out,
                        hidden_bytes,
                        seq_len,
                        act_f16 && !o_has_bias,
                    )?;
                    if let Some(ob) = &lw.o_bias {
                        self.v2_pipelines.encode_add_bias_f32(
                            cmd,
                            &self.arena,
                            s.proj_out,
                            seq_len,
                            cfg.hidden_size,
                            ob,
                            self.stop_flag_gpu_addr,
                        )?;
                        if act_f16 {
                            self.quant_pipelines.encode_f32_to_f16(
                                cmd,
                                &self.arena,
                                s.proj_out,
                                s.f16_act,
                                hidden_elems,
                            )?;
                            self.v2_pipelines.encode_copy_u8(
                                cmd,
                                self.arena.metal_buffer(),
                                s.f16_act,
                                self.arena.metal_buffer(),
                                s.proj_out,
                                hidden_elems * 2,
                                self.stop_flag_gpu_addr,
                            )?;
                        }
                    }
                    // Fuse `residual = hidden + proj_out` AND `normed = post_attn_norm(residual)`!
                    self.encode_norm_maybe_res(
                        cmd,
                        s.hidden,
                        hidden_bytes,
                        Some((s.proj_out, hidden_bytes)),
                        &lw.post_attn_norm,
                        lf16.map(|f| &f.post_attn_norm),
                        s.normed,
                        hidden_bytes,
                        Some((s.residual, hidden_bytes)),
                        seq_len,
                    )?;
                }

                // 2) MLP sublayer (Dense or MoE)
                match &lw.mlp {
                    DirectMlpWeights::Dense(dense) => {
                        // Ultra-fused 2-dispatch MLP when `o_fused_res` wrote `s.residual` directly
                        // and `M <= 4`: `v2_swiglu_simt` with inline `post_attn_norm`, then
                        // `down_proj` with fused `add_residual = s.residual -> s.hidden`!
                        let can_inline_mlp_norm =
                            o_fused_res
                                && seq_len <= 4
                                && dense.gate_proj.supports_v2_simt_16()
                                && dense.up_proj.supports_v2_simt_16()
                                && dense.gate_proj.v2_meta().map(|m| {
                                    (m.fmt, m.group_size, m.is_bf16_scales, m.scale_is_ue8m0)
                                }) == dense.up_proj.v2_meta().map(|m| {
                                    (m.fmt, m.group_size, m.is_bf16_scales, m.scale_is_ue8m0)
                                });

                        let (mlp_in_off, inline_gamma) = if can_inline_mlp_norm {
                            (s.residual, Some(&lw.post_attn_norm))
                        } else {
                            if o_fused_res {
                                // Materialize `s.normed = post_attn_norm(s.residual)`.
                                self.encode_norm_maybe_res(
                                    cmd,
                                    s.residual,
                                    hidden_bytes,
                                    None,
                                    &lw.post_attn_norm,
                                    lf16.map(|f| &f.post_attn_norm),
                                    s.normed,
                                    hidden_bytes,
                                    None,
                                    seq_len,
                                )?;
                            }
                            (s.normed, None)
                        };

                        let down_fused_res = self.encode_dense_mlp(
                            cmd,
                            dense,
                            mlp_in_off,
                            hidden_bytes,
                            s.hidden,
                            hidden_bytes,
                            seq_len,
                            act_f16,
                            inline_gamma,
                            Some((s.residual, hidden_bytes)),
                        )?;
                        if !down_fused_res {
                            // Fallback `down_proj` wrote un-added output into `s.hidden`;
                            // copy to `s.proj_out` or just add `residual + hidden -> hidden`?
                            // Wait: `encode_norm_maybe_res` on next layer can read `(s.residual, s.proj_out)`
                            // if we wrote to `s.proj_out` — since we passed `s.hidden` as output,
                            // add `s.residual + s.hidden -> s.hidden` (or copy). Actually, if `!down_fused_res`,
                            // `s.hidden` holds `down_proj(swiglu_out)` and `s.residual` holds pre-MLP residual.
                            if act_f16 {
                                // Convert to F32? Simpler: write fallback to `s.proj_out`?
                                // Wait: let's just fuse `residual + hidden -> hidden` via `norm_fused_f16`?
                                // No, only if there's a next layer! For simplicity on this rare fallback,
                                // swap `proj_out` via in-encoder copy and set `pending_hidden_res_add = true`!
                                self.v2_pipelines.encode_copy_u8(
                                    cmd,
                                    self.arena.metal_buffer(),
                                    s.hidden,
                                    self.arena.metal_buffer(),
                                    s.proj_out,
                                    hidden_bytes,
                                    self.stop_flag_gpu_addr,
                                )?;
                                pending_hidden_res_add = true;
                            } else {
                                self.v2_pipelines.encode_copy_f32(
                                    cmd,
                                    self.arena.metal_buffer(),
                                    s.hidden,
                                    self.arena.metal_buffer(),
                                    s.proj_out,
                                    hidden_elems,
                                    self.stop_flag_gpu_addr,
                                )?;
                                pending_hidden_res_add = true;
                            }
                        }
                    }
                    DirectMlpWeights::Moe(moe) => {
                        if o_fused_res {
                            self.encode_norm_maybe_res(
                                cmd,
                                s.residual,
                                hidden_bytes,
                                None,
                                &lw.post_attn_norm,
                                lf16.map(|f| &f.post_attn_norm),
                                s.normed,
                                hidden_bytes,
                                None,
                                seq_len,
                            )?;
                        }
                        self.encode_moe_mlp(cmd, moe, s.normed, hidden_bytes, seq_len)?;
                        if act_f16 {
                            self.quant_pipelines.encode_f32_to_f16(
                                cmd,
                                &self.arena,
                                s.proj_out,
                                s.f16_act,
                                hidden_elems,
                            )?;
                            self.v2_pipelines.encode_copy_u8(
                                cmd,
                                self.arena.metal_buffer(),
                                s.f16_act,
                                self.arena.metal_buffer(),
                                s.proj_out,
                                hidden_elems * 2,
                                self.stop_flag_gpu_addr,
                            )?;
                        }
                        // Defer `hidden = residual + proj_out` into next layer's `input_norm` (or `final_norm`)!
                        pending_hidden_res_add = true;
                    }
                }
            }
        }

        // --- Final RMSNorm + LM Head (+ optional Gemma2 final_logit_softcap + optional GPU argmax) ---
        let logits_bytes = seq_len * cfg.vocab_size * 4;
        // Ultra-fused final norm into LM head when `M <= 4` and no pending residual add!
        let fused_final = !pending_hidden_res_add
            && seq_len <= 4
            && self.try_encode_linear_v2(
                cmd,
                &self.lm_head,
                s.hidden,
                hidden_bytes,
                s.logits,
                logits_bytes,
                seq_len,
                false, // logits are always F32
                LinearAux::InlineNorm {
                    gamma: &self.final_norm,
                    eps: cfg.rms_norm_eps,
                },
            )?;

        if !fused_final {
            if pending_hidden_res_add {
                self.encode_norm_maybe_res(
                    cmd,
                    s.residual,
                    hidden_bytes,
                    Some((s.proj_out, hidden_bytes)),
                    &self.final_norm,
                    self.final_norm_f16.as_ref(),
                    s.normed,
                    hidden_bytes,
                    None,
                    seq_len,
                )?;
            } else {
                self.encode_norm_maybe_res(
                    cmd,
                    s.hidden,
                    hidden_bytes,
                    None,
                    &self.final_norm,
                    self.final_norm_f16.as_ref(),
                    s.normed,
                    hidden_bytes,
                    None,
                    seq_len,
                )?;
            }
            self.encode_linear(
                cmd,
                &self.lm_head,
                s.normed,
                hidden_bytes,
                s.logits,
                logits_bytes,
                seq_len,
                false,
            )?;
        }

        if cfg.final_logit_softcap > 0.0 {
            self.v2_pipelines.encode_softcap_f32_inplace(
                cmd,
                &self.arena,
                s.logits,
                seq_len * cfg.vocab_size,
                cfg.final_logit_softcap,
                self.stop_flag_gpu_addr,
            )?;
        }

        if run_argmax {
            let last_logit_off = s.logits + (seq_len - 1) * cfg.vocab_size * 4;
            if cfg.vocab_size > 4096 && s.partial_o_bytes >= 512 {
                self.v2_pipelines.encode_gpu_argmax_parallel_f32(
                    cmd,
                    &self.arena,
                    last_logit_off,
                    s.partial_o,
                    s.token_out,
                    cfg.vocab_size,
                )?;
            } else {
                self.pipelines.encode_gpu_argmax_f32(
                    cmd,
                    &self.arena,
                    last_logit_off,
                    s.token_out,
                    cfg.vocab_size,
                )?;
            }
        }

        Ok(RecordedDecodeDispatches {
            rope,
            attn_fused,
            attn_split,
            attn_reduce,
        })
    }

    pub(super) fn execute_forward_live(&mut self, seq_len: usize, run_argmax: bool) -> Result<()> {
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
        let active_n_splits = if seq_len == 1 {
            self.v2_pipelines
                .tuning()
                .pick_flash_decode_plan(
                    self.config.kv_dtype,
                    self.config.num_attention_heads,
                    self.config.head_dim,
                    kv_len,
                    self.max_splits,
                )
                .n_splits
        } else {
            1
        };
        self.arena.reset();
        self.arena
            .record_active_bytes(self.scratch.live_bytes_for_step(
                &self.config,
                seq_len,
                active_n_splits,
            ));
        let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;
        let _ = self.encode_graph_into(
            &mut cmd,
            seq_len,
            pos_offset,
            kv_len,
            active_n_splits,
            run_argmax,
        )?;
        cmd.execute()?;
        let stopped: u32 = self.arena.read_scalar_at(self.scratch.stop_flag)?;
        if stopped == 0 {
            self.position = kv_len;
        }
        Ok(())
    }

    fn ensure_decode_plan(
        &mut self,
        pos_offset: usize,
        kv_len: usize,
        run_argmax: bool,
    ) -> Result<usize> {
        let want_splits = self
            .v2_pipelines
            .tuning()
            .pick_flash_decode_plan(
                self.config.kv_dtype,
                self.config.num_attention_heads,
                self.config.head_dim,
                kv_len,
                self.max_splits,
            )
            .n_splits;
        let needs_record = self
            .decode_plan
            .as_ref()
            .is_none_or(|p| p.run_argmax != run_argmax || p.active_n_splits != want_splits);
        if needs_record {
            let mut recorder = DirectMetalCommandBuffer::new_recorder(Arc::clone(&self.ctx));
            let rec = self.encode_graph_into(
                &mut recorder,
                1,
                pos_offset,
                kv_len,
                want_splits,
                run_argmax,
            )?;
            let table = recorder.into_dispatch_table()?;
            self.decode_plan = Some(DecodePlan {
                table,
                rope_dispatches: rec.rope,
                attn_fused_dispatches: rec.attn_fused,
                attn_split_dispatches: rec.attn_split,
                attn_reduce_dispatches: rec.attn_reduce,
                active_n_splits: want_splits,
                run_argmax,
            });
        }
        let plan = self.decode_plan.as_mut().expect("decode_plan populated");
        for (idx, bind_idx, params) in &mut plan.rope_dispatches {
            params.pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, *bind_idx, params.as_param_bytes())?;
        }
        for (idx, bind_idx, params) in &mut plan.attn_fused_dispatches {
            params.kv_len = kv_len as u32;
            params.q_pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, *bind_idx, params.as_param_bytes())?;
        }
        for (idx, bind_idx, params) in &mut plan.attn_split_dispatches {
            params.kv_len = kv_len as u32;
            params.q_pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, *bind_idx, params.as_param_bytes())?;
        }
        for (idx, bind_idx, params) in &mut plan.attn_reduce_dispatches {
            params.kv_len = kv_len as u32;
            params.q_pos_offset = pos_offset as u32;
            plan.table
                .update_inline_bytes(*idx, *bind_idx, params.as_param_bytes())?;
        }
        Ok(want_splits)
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
        let active_n_splits = self.ensure_decode_plan(pos_offset, kv_len, run_argmax)?;
        self.arena.reset();
        self.arena
            .record_active_bytes(self.scratch.live_bytes_for_step(
                &self.config,
                1,
                active_n_splits,
            ));
        let plan = self.decode_plan.as_ref().expect("decode_plan populated");
        let mut cmd = DirectMetalCommandBuffer::new_for_sync_replay(Arc::clone(&self.ctx))?;
        cmd.replay_dispatch_table(&plan.table)?;
        cmd.execute()?;
        self.decode_replays += 1;
        let stopped: u32 = self.arena.read_scalar_at(self.scratch.stop_flag)?;
        if stopped == 0 {
            self.position = kv_len;
        }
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

    /// Speculative-verification forward pass for `M` draft tokens (`1..=max_prefill_tokens`),
    /// returning all `M * vocab_size` logits in one GPU submission (uses `v2_q512` / `v2_swiglu_simt`
    /// for `M <= 4` and M1-M4 `simdgroup_half8x8` `16x64` / `64x64` for `M >= 5`).
    pub fn verify_tokens(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() || token_ids.len() > self.config.max_prefill_tokens {
            return Err(MetalError::InvalidConfig(format!(
                "verify_tokens length {} outside 1..={}",
                token_ids.len(),
                self.config.max_prefill_tokens
            )));
        }
        self.arena
            .write_slice_at(self.scratch.token_in, token_ids)?;
        self.execute_forward_live(token_ids.len(), false)?;
        self.arena.read_vec_at(
            self.scratch.logits,
            token_ids.len() * self.config.vocab_size,
        )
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

    /// Gate 6 test helper: poison all scratch regions (`[0..token_in]` and `token_out`)
    /// with a 32-bit sentinel pattern (preserving `stop_flag`).
    #[cfg(test)]
    pub(super) fn poison_scratch(&mut self, pattern: u32) -> Result<()> {
        self.arena.poison_range(0, self.scratch.token_in, pattern)?;
        self.arena
            .poison_range(self.scratch.token_out, 16, pattern)?;
        Ok(())
    }

    /// Gate 6 test helper: execute the pre-baked decode [`DispatchTable`] via a true
    /// `MTLDispatchTypeConcurrent` compute encoder relying strictly on [`HazardTracker`]
    /// `memoryBarrierWithScope:` barriers.
    #[cfg(test)]
    pub(super) fn decode_token_concurrent(&mut self, token_id: u32) -> Result<(Vec<f32>, u32)> {
        let pos_offset = self.position;
        let kv_len = pos_offset + 1;
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        let active_n_splits = self.ensure_decode_plan(pos_offset, kv_len, true)?;
        self.arena.reset();
        self.arena
            .record_active_bytes(self.scratch.live_bytes_for_step(
                &self.config,
                1,
                active_n_splits,
            ));
        let plan = self.decode_plan.as_ref().expect("decode_plan populated");
        let mut cmd = DirectMetalCommandBuffer::new_concurrent(Arc::clone(&self.ctx))?;
        cmd.replay_dispatch_table(&plan.table)?;
        cmd.execute()?;
        self.position = kv_len;
        let logits = self
            .arena
            .read_vec_at(self.scratch.logits, self.config.vocab_size)?;
        let tok: u32 = self.arena.read_scalar_at(self.scratch.token_out)?;
        Ok((logits, tok))
    }

    /// Gate 6 test helper: execute the exact pre-baked decode [`DispatchTable`] via
    /// per-dispatch synchronized command buffers (1 fresh CB + `waitUntilCompleted` per dispatch).
    #[cfg(test)]
    pub(super) fn decode_token_per_dispatch_sync(
        &mut self,
        token_id: u32,
    ) -> Result<(Vec<f32>, u32)> {
        let pos_offset = self.position;
        let kv_len = pos_offset + 1;
        if kv_len > self.config.max_seq_len {
            return Err(MetalError::InvalidConfig(format!(
                "sequence length {kv_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        let active_n_splits = self.ensure_decode_plan(pos_offset, kv_len, true)?;
        self.arena.reset();
        self.arena
            .record_active_bytes(self.scratch.live_bytes_for_step(
                &self.config,
                1,
                active_n_splits,
            ));
        let plan = self.decode_plan.as_ref().expect("decode_plan populated");
        DirectMetalCommandBuffer::execute_dispatch_table_per_dispatch_sync(
            Arc::clone(&self.ctx),
            &plan.table,
        )?;
        self.position = kv_len;
        let logits = self
            .arena
            .read_vec_at(self.scratch.logits, self.config.vocab_size)?;
        let tok: u32 = self.arena.read_scalar_at(self.scratch.token_out)?;
        Ok((logits, tok))
    }

    /// Test-only helper: force a specific `max_splits` (e.g. to exercise split-K > 1 crossover
    /// in unit tests with short prompts).
    #[cfg(test)]
    pub(super) fn force_splitk_for_test(&mut self, n_splits: usize) -> Result<Vec<f32>> {
        let pos_offset = self.position;
        let kv_len = pos_offset + 1;
        self.arena.reset();
        let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;
        let _ = self.encode_graph_into(&mut cmd, 1, pos_offset, kv_len, n_splits, true)?;
        cmd.execute()?;
        self.position = kv_len;
        self.arena
            .read_vec_at(self.scratch.logits, self.config.vocab_size)
    }

    /// Benchmark-only baseline: execute the pre-optimization DirectMetal v1 graph
    /// (15 dispatches/layer: separate RMSNorm, separate Q/K/V, split-K=4, separate vec_add,
    /// separate Gate/Up/SwiGLU, legacy `quant_gemv_f32`/`quant_gemm_f32`) for apples-to-apples
    /// speedup measurement on identical weights and hardware.
    #[cfg(test)]
    pub(super) fn encode_legacy_v1_graph_into(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        seq_len: usize,
        pos_offset: usize,
        kv_len: usize,
        run_argmax: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let s = &self.scratch;
        let hidden_elems = seq_len * cfg.hidden_size;
        let hidden_bytes = hidden_elems * 4;
        let q_bytes = seq_len * cfg.num_attention_heads * cfg.head_dim * 4;
        let kv_bytes = seq_len * cfg.num_key_value_heads * cfg.head_dim * 4;
        let ffn_elems = seq_len * cfg.intermediate_size;
        let ffn_bytes = ffn_elems * 4;
        let logits_bytes = seq_len * cfg.vocab_size * 4;
        let scale = cfg.effective_attn_scale();

        self.encode_embed_lookup(cmd, seq_len)?;

        for l in 0..cfg.num_hidden_layers {
            let lw = &self.layers[l];
            let k_cache = &self.k_caches[l];
            let v_cache = &self.v_caches[l];
            let DirectMlpWeights::Dense(dense) = &lw.mlp else {
                return Err(MetalError::InvalidConfig(
                    "v1 baseline is dense-only".into(),
                ));
            };

            self.pipelines.encode_rmsnorm_f32(
                cmd,
                &self.arena,
                s.hidden,
                hidden_bytes,
                &lw.input_norm,
                s.normed,
                hidden_bytes,
                s.dummy,
                s.dummy_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            self.encode_linear_fallback(
                cmd,
                &lw.q_proj,
                s.normed,
                hidden_bytes,
                s.q_raw,
                q_bytes,
                seq_len,
                false,
                false,
            )?;
            self.encode_linear_fallback(
                cmd,
                &lw.k_proj,
                s.normed,
                hidden_bytes,
                s.k_raw,
                kv_bytes,
                seq_len,
                false,
                false,
            )?;
            self.encode_linear_fallback(
                cmd,
                &lw.v_proj,
                s.normed,
                hidden_bytes,
                s.v_raw,
                kv_bytes,
                seq_len,
                false,
                false,
            )?;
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
            self.pipelines.encode_rope_kv(
                cmd,
                &self.arena,
                s.q_raw,
                q_bytes,
                s.k_raw,
                kv_bytes,
                s.v_raw,
                kv_bytes,
                lw.q_norm.as_ref(),
                lw.k_norm.as_ref(),
                s.q_rot,
                q_bytes,
                k_cache,
                v_cache,
                s.dummy,
                rope_p,
            )?;
            let attn_p = FlashAttnParams {
                q_len: seq_len as u32,
                kv_len: kv_len as u32,
                q_pos_offset: pos_offset as u32,
                kv_capacity: cfg.max_seq_len as u32,
                n_q_heads: cfg.num_attention_heads as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                n_splits: 4,
                scale,
                softcap: cfg.attn_softcap,
                window_size: cfg.sliding_window as u32,
                causal: 1,
                kv_mode: cfg.kv_dtype as u32,
                has_sinks: 0,
            };
            if seq_len == 1 {
                self.pipelines.encode_flash_decode(
                    cmd,
                    &self.arena,
                    s.q_rot,
                    q_bytes,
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
                    q_bytes,
                    attn_p,
                )?;
            } else {
                self.pipelines.encode_flash_prefill(
                    cmd,
                    &self.arena,
                    s.q_rot,
                    q_bytes,
                    k_cache,
                    v_cache,
                    s.dummy,
                    s.dummy_bytes,
                    s.attn_out,
                    q_bytes,
                    attn_p,
                )?;
            }
            self.encode_linear_fallback(
                cmd,
                &lw.o_proj,
                s.attn_out,
                q_bytes,
                s.proj_out,
                hidden_bytes,
                seq_len,
                false,
                false,
            )?;
            self.pipelines.encode_vec_add_f32(
                cmd,
                &self.arena,
                s.hidden,
                hidden_bytes,
                s.proj_out,
                hidden_bytes,
                s.residual,
                hidden_bytes,
                hidden_elems,
            )?;
            self.pipelines.encode_rmsnorm_f32(
                cmd,
                &self.arena,
                s.residual,
                hidden_bytes,
                &lw.post_attn_norm,
                s.normed,
                hidden_bytes,
                s.dummy,
                s.dummy_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            self.encode_linear_fallback(
                cmd,
                &dense.gate_proj,
                s.normed,
                hidden_bytes,
                s.gate,
                ffn_bytes,
                seq_len,
                false,
                false,
            )?;
            self.encode_linear_fallback(
                cmd,
                &dense.up_proj,
                s.normed,
                hidden_bytes,
                s.up,
                ffn_bytes,
                seq_len,
                false,
                false,
            )?;
            self.pipelines.encode_swiglu_f32(
                cmd,
                &self.arena,
                s.gate,
                ffn_bytes,
                s.up,
                ffn_bytes,
                s.swiglu_out,
                ffn_bytes,
                ffn_elems,
                cfg.swiglu_limit,
            )?;
            self.encode_linear_fallback(
                cmd,
                &dense.down_proj,
                s.swiglu_out,
                ffn_bytes,
                s.proj_out,
                hidden_bytes,
                seq_len,
                false,
                false,
            )?;
            self.pipelines.encode_vec_add_f32(
                cmd,
                &self.arena,
                s.residual,
                hidden_bytes,
                s.proj_out,
                hidden_bytes,
                s.hidden,
                hidden_bytes,
                hidden_elems,
            )?;
        }

        self.pipelines.encode_rmsnorm_f32(
            cmd,
            &self.arena,
            s.hidden,
            hidden_bytes,
            &self.final_norm,
            s.normed,
            hidden_bytes,
            s.dummy,
            s.dummy_bytes,
            seq_len,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        self.encode_linear_fallback(
            cmd,
            &self.lm_head,
            s.normed,
            hidden_bytes,
            s.logits,
            logits_bytes,
            seq_len,
            false,
            false,
        )?;
        if run_argmax {
            let last_logit_off = s.logits + (seq_len - 1) * cfg.vocab_size * 4;
            if cfg.vocab_size > 4096 && s.partial_o_bytes >= 512 {
                self.v2_pipelines.encode_gpu_argmax_parallel_f32(
                    cmd,
                    &self.arena,
                    last_logit_off,
                    s.partial_o,
                    s.token_out,
                    cfg.vocab_size,
                )?;
            } else {
                self.pipelines.encode_gpu_argmax_f32(
                    cmd,
                    &self.arena,
                    last_logit_off,
                    s.token_out,
                    cfg.vocab_size,
                )?;
            }
        }
        Ok(())
    }
}
