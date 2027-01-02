use super::*;
use crate::kernels::gguf_quant::{TENSOR_ALIGN_F32, tensor_is_aligned};

/// High-level dispatcher for direct-Metal fused transformer kernels.
pub struct DirectLlmKernels {
    ctx: Arc<MetalContext>,
    math_mode: MathMode,
}

impl DirectLlmKernels {
    /// Create a dispatcher bound to `ctx` using [`MathMode::Safe`] (bit-exact
    /// decode and verify).
    #[must_use]
    pub fn new(ctx: Arc<MetalContext>) -> Self {
        Self {
            ctx,
            math_mode: MathMode::Safe,
        }
    }

    /// Create a dispatcher preferring `math_mode` (`Fast` for prefill, `Safe`
    /// for decode/verify).
    #[must_use]
    pub fn with_math_mode(ctx: Arc<MetalContext>, math_mode: MathMode) -> Self {
        Self { ctx, math_mode }
    }

    pub(super) fn pso(
        &self,
        name: &str,
    ) -> Result<objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>> {
        self.ctx
            .pipeline_cache_mut()
            .get_or_create_pipeline_with_mode(self.ctx.device(), name, None, self.math_mode)
    }

    /// Execute fused Add + RMSNorm + optional Hadamard sign flip on `f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_fused_f32(
        &self,
        x: &MetalBuffer<f32>,
        residual: Option<&MetalBuffer<f32>>,
        weight: &MetalBuffer<f32>,
        had_sign: Option<&MetalBuffer<f32>>,
        out: &MetalBuffer<f32>,
        res_out: Option<&MetalBuffer<f32>>,
        params: NormFusedParams,
    ) -> Result<()> {
        let total = (params.rows as usize)
            .checked_mul(params.cols as usize)
            .ok_or_else(|| MetalError::InvalidConfig("norm_fused shape overflow".into()))?;
        if params.cols == 0
            || x.len() < total
            || out.len() < total
            || weight.len() < params.cols as usize
        {
            return Err(MetalError::InvalidConfig(
                "norm_fused_f32 invalid buffer lengths".into(),
            ));
        }
        let pso = self.pso("norm_fused_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        let res_buf = residual.unwrap_or(x);
        let had_buf = had_sign.unwrap_or(weight);
        let res_out_buf = res_out.unwrap_or(out);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(res_buf.as_metal_buffer()), 0, 1);
            enc.setBuffer_offset_atIndex(Some(weight.as_metal_buffer()), 0, 2);
            enc.setBuffer_offset_atIndex(Some(had_buf.as_metal_buffer()), 0, 3);
            enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 4);
            enc.setBuffer_offset_atIndex(Some(res_out_buf.as_metal_buffer()), 0, 5);
        }
        set_params(enc, &params, 6);
        let tg_w = (params.cols as usize).clamp(32, 256).div_ceil(32) * 32;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.rows as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute fused Add + RMSNorm + optional Hadamard sign flip on `f16`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_fused_f16(
        &self,
        x: &MetalBuffer<f16>,
        residual: Option<&MetalBuffer<f16>>,
        weight: &MetalBuffer<f16>,
        had_sign: Option<&MetalBuffer<f32>>,
        out: &MetalBuffer<f16>,
        res_out: Option<&MetalBuffer<f16>>,
        params: NormFusedParams,
    ) -> Result<()> {
        let total = (params.rows as usize)
            .checked_mul(params.cols as usize)
            .ok_or_else(|| MetalError::InvalidConfig("norm_fused_f16 shape overflow".into()))?;
        if params.cols == 0
            || x.len() < total
            || out.len() < total
            || weight.len() < params.cols as usize
        {
            return Err(MetalError::InvalidConfig(
                "norm_fused_f16 invalid buffer lengths".into(),
            ));
        }
        let dummy_sign = if had_sign.is_none() {
            Some(MetalBuffer::<f32>::zeros(
                &self.ctx,
                4,
                BufferUsage::Shared,
            )?)
        } else {
            None
        };
        let pso = self.pso("norm_fused_f16")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        let res_buf = residual.unwrap_or(x);
        let res_out_buf = res_out.unwrap_or(out);
        let had_buf = had_sign
            .or(dummy_sign.as_ref())
            .ok_or_else(|| MetalError::Internal("missing dummy had_sign".into()))?;
        unsafe {
            enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(res_buf.as_metal_buffer()), 0, 1);
            enc.setBuffer_offset_atIndex(Some(weight.as_metal_buffer()), 0, 2);
            enc.setBuffer_offset_atIndex(Some(had_buf.as_metal_buffer()), 0, 3);
            enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 4);
            enc.setBuffer_offset_atIndex(Some(res_out_buf.as_metal_buffer()), 0, 5);
        }
        set_params(enc, &params, 6);
        let tg_w = (params.cols as usize).clamp(32, 256).div_ceil(32) * 32;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.rows as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute fused QK-Norm + interleaved/NeoX RoPE + KV write.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv(
        &self,
        dtype: KvCacheDtype,
        q_in: &MetalBuffer<f32>,
        k_in: &MetalBuffer<f32>,
        v_in: &MetalBuffer<f32>,
        q_norm_w: Option<&MetalBuffer<f32>>,
        k_norm_w: Option<&MetalBuffer<f32>>,
        q_out: &MetalBuffer<f32>,
        k_cache: &ProtocolObject<dyn MTLBuffer>,
        v_cache: &ProtocolObject<dyn MTLBuffer>,
        params: RopeKvParams,
    ) -> Result<()> {
        if params.head_dim == 0 || params.head_dim > 256 {
            return Err(MetalError::InvalidConfig(format!(
                "rope_kv head_dim must be in 1..=256, got {}",
                params.head_dim
            )));
        }
        let row_bytes = dtype.row_bytes(params.head_dim as usize)?;
        let need_kv = (params.n_kv_heads as usize)
            .checked_mul(params.kv_capacity as usize)
            .and_then(|v| v.checked_mul(row_bytes))
            .ok_or_else(|| MetalError::InvalidConfig("rope_kv KV size overflow".into()))?;
        if k_cache.length() < need_kv || v_cache.length() < need_kv {
            return Err(MetalError::BufferSizeMismatch {
                expected: need_kv,
                actual: k_cache.length().min(v_cache.length()),
            });
        }
        let kernel_name = match dtype {
            KvCacheDtype::F32 => "rope_kv_f32",
            KvCacheDtype::F16 => "rope_kv_f16",
            KvCacheDtype::Q8_0 => "rope_kv_q8_0",
            KvCacheDtype::Q4_0 => "rope_kv_q4_0",
            KvCacheDtype::TurboQuant2 | KvCacheDtype::TurboQuant3 | KvCacheDtype::TurboQuant4 => {
                return Err(MetalError::InvalidConfig(
                    "TurboQuant KV cache requires DirectV2Pipelines::encode_rope_kv_turboquant with tq_table".into(),
                ));
            }
        };
        let pso = self.pso(kernel_name)?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        let qn = q_norm_w.unwrap_or(q_in);
        let kn = k_norm_w.unwrap_or(k_in);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(q_in.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(k_in.as_metal_buffer()), 0, 1);
            enc.setBuffer_offset_atIndex(Some(v_in.as_metal_buffer()), 0, 2);
            enc.setBuffer_offset_atIndex(Some(qn.as_metal_buffer()), 0, 3);
            enc.setBuffer_offset_atIndex(Some(kn.as_metal_buffer()), 0, 4);
            enc.setBuffer_offset_atIndex(Some(q_out.as_metal_buffer()), 0, 5);
            enc.setBuffer_offset_atIndex(Some(k_cache), 0, 6);
            enc.setBuffer_offset_atIndex(Some(v_cache), 0, 7);
        }
        set_params(enc, &params, 8);
        let total_heads = (params.n_q_heads + params.n_kv_heads) as usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: total_heads,
                height: params.seq_len as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute split-K Flash Decode attention + LSE reduction in one command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk(
        &self,
        q: &MetalBuffer<f32>,
        k_cache: &ProtocolObject<dyn MTLBuffer>,
        v_cache: &ProtocolObject<dyn MTLBuffer>,
        sinks: Option<&MetalBuffer<f32>>,
        out: &MetalBuffer<f32>,
        params: FlashAttnParams,
    ) -> Result<()> {
        if params.head_dim == 0
            || params.head_dim > 256
            || params.n_splits == 0
            || params.n_kv_heads == 0
        {
            return Err(MetalError::InvalidConfig(
                "flash_decode_splitk invalid params".into(),
            ));
        }
        if params.n_q_heads % params.n_kv_heads != 0 {
            return Err(MetalError::InvalidConfig(
                "n_q_heads must be a multiple of n_kv_heads".into(),
            ));
        }
        let ml_len = (params.n_q_heads as usize) * (params.n_splits as usize);
        let o_len = ml_len * (params.head_dim as usize);
        let partial_o = MetalBuffer::<f32>::new(&self.ctx, o_len, BufferUsage::Shared)?;
        let partial_m = MetalBuffer::<f32>::new(&self.ctx, ml_len, BufferUsage::Shared)?;
        let partial_l = MetalBuffer::<f32>::new(&self.ctx, ml_len, BufferUsage::Shared)?;
        let dummy_sinks = if sinks.is_none() {
            Some(MetalBuffer::<f32>::zeros(
                &self.ctx,
                params.n_q_heads as usize,
                BufferUsage::Shared,
            )?)
        } else {
            None
        };
        let sinks_buf = sinks
            .or(dummy_sinks.as_ref())
            .ok_or_else(|| MetalError::Internal("missing sinks buffer".into()))?;

        let split_pso = self.pso("flash_decode_splitk")?;
        let reduce_pso = self.pso("flash_decode_reduce_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        {
            let enc = batch.encoder_mut()?;
            enc.setComputePipelineState(&split_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(q.as_metal_buffer()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(k_cache), 0, 1);
                enc.setBuffer_offset_atIndex(Some(v_cache), 0, 2);
                enc.setBuffer_offset_atIndex(Some(sinks_buf.as_metal_buffer()), 0, 3);
                enc.setBuffer_offset_atIndex(Some(partial_o.as_metal_buffer()), 0, 4);
                enc.setBuffer_offset_atIndex(Some(partial_m.as_metal_buffer()), 0, 5);
                enc.setBuffer_offset_atIndex(Some(partial_l.as_metal_buffer()), 0, 6);
            }
            set_params(enc, &params, 7);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.n_q_heads as usize,
                    height: params.n_splits as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            // Buffer-scope barrier so partial_{o,m,l} writes are visible to reduce.
            enc.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
        }
        batch.add_dispatch();

        {
            let enc = batch.encoder_mut()?;
            enc.setComputePipelineState(&reduce_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(partial_o.as_metal_buffer()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(partial_m.as_metal_buffer()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(partial_l.as_metal_buffer()), 0, 2);
                enc.setBuffer_offset_atIndex(Some(sinks_buf.as_metal_buffer()), 0, 3);
                enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 4);
            }
            set_params(enc, &params, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.n_q_heads as usize,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute Flash Prefill SDPA (GQA, causal, sliding window, softcap, sinks).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_prefill_f32(
        &self,
        q: &MetalBuffer<f32>,
        k_cache: &ProtocolObject<dyn MTLBuffer>,
        v_cache: &ProtocolObject<dyn MTLBuffer>,
        sinks: Option<&MetalBuffer<f32>>,
        out: &MetalBuffer<f32>,
        params: FlashAttnParams,
    ) -> Result<()> {
        if params.head_dim == 0 || params.head_dim > 256 || params.n_kv_heads == 0 {
            return Err(MetalError::InvalidConfig(
                "flash_prefill_f32 invalid params".into(),
            ));
        }
        let dummy_sinks = if sinks.is_none() {
            Some(MetalBuffer::<f32>::zeros(
                &self.ctx,
                params.n_q_heads as usize,
                BufferUsage::Shared,
            )?)
        } else {
            None
        };
        let sinks_buf = sinks
            .or(dummy_sinks.as_ref())
            .ok_or_else(|| MetalError::Internal("missing sinks buffer".into()))?;
        let pso = self.pso("flash_prefill_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(q.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(k_cache), 0, 1);
            enc.setBuffer_offset_atIndex(Some(v_cache), 0, 2);
            enc.setBuffer_offset_atIndex(Some(sinks_buf.as_metal_buffer()), 0, 3);
            enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 4);
        }
        set_params(enc, &params, 5);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.n_q_heads as usize,
                height: params.q_len as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute fused SwiGLU (`f32`) with optional clamp/alpha.
    pub fn swiglu_fused_f32(
        &self,
        gate: &MetalBuffer<f32>,
        up: &MetalBuffer<f32>,
        out: &MetalBuffer<f32>,
        params: SwigluFusedParams,
    ) -> Result<()> {
        let count = params.count as usize;
        if gate.len() < count || up.len() < count || out.len() < count {
            return Err(MetalError::InvalidConfig(
                "swiglu_fused_f32 buffer too small".into(),
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let pso = self.pso("swiglu_fused_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(gate.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(up.as_metal_buffer()), 0, 1);
            enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 2);
        }
        set_params(enc, &params, 3);
        let tg = 256usize.min(count).max(1);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: count.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute quantized GEMV (`Q2/Q3/Q4/Q5/Q6/Q8` affine & symmetric,
    /// `MXFP4`, `NVFP4`, `FP8`, `M = 1..8`).
    #[allow(clippy::too_many_arguments)]
    pub fn direct_quant_gemv_f32(
        &self,
        x: &MetalBuffer<f32>,
        w_packed: &MetalBuffer<u8>,
        scales: Option<&MetalBuffer<f32>>,
        biases: Option<&MetalBuffer<f32>>,
        fp_scales: Option<&MetalBuffer<u8>>,
        y: &MetalBuffer<f32>,
        params: DirectQuantGemvParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 || params.group_size == 0 {
            return Err(MetalError::InvalidConfig(
                "direct_quant_gemv_f32 zero dimension".into(),
            ));
        }
        if params.mode <= 1 && !matches!(params.bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(MetalError::InvalidConfig(format!(
                "unsupported integer bit width {}",
                params.bits
            )));
        }
        let dummy_f32 = MetalBuffer::<f32>::zeros(&self.ctx, 4, BufferUsage::Shared)?;
        let dummy_u8 = MetalBuffer::<u8>::zeros(&self.ctx, 4, BufferUsage::Shared)?;
        // Verify row stride alignment before selecting any vectorized path.
        let _x_aligned = tensor_is_aligned(
            0,
            (params.k as usize) * std::mem::size_of::<f32>(),
            TENSOR_ALIGN_F32,
        );
        let pso = self.pso("direct_quant_gemv_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(w_packed.as_metal_buffer()), 0, 1);
            enc.setBuffer_offset_atIndex(
                Some(scales.unwrap_or(&dummy_f32).as_metal_buffer()),
                0,
                2,
            );
            enc.setBuffer_offset_atIndex(
                Some(biases.unwrap_or(&dummy_f32).as_metal_buffer()),
                0,
                3,
            );
            enc.setBuffer_offset_atIndex(
                Some(fp_scales.unwrap_or(&dummy_u8).as_metal_buffer()),
                0,
                4,
            );
            enc.setBuffer_offset_atIndex(Some(y.as_metal_buffer()), 0, 5);
        }
        set_params(enc, &params, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.n as usize).div_ceil(4),
                height: (params.m as usize).div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute full GPU-indirect MoE (Top-K routing -> paired GateUp/SwiGLU ->
    /// Down/Combine) in a single command buffer with zero CPU sync.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_indirect_forward_f32(
        &self,
        x: &MetalBuffer<f32>,
        router_logits: &MetalBuffer<f32>,
        gate_w: &MetalBuffer<f32>,
        up_w: &MetalBuffer<f32>,
        down_w: &MetalBuffer<f32>,
        out: &MetalBuffer<f32>,
        route_params: MoeRouteParams,
        moe_params: MoeIndirectParams,
    ) -> Result<()> {
        if route_params.top_k == 0
            || route_params.top_k > 16
            || route_params.top_k > route_params.num_experts
        {
            return Err(MetalError::InvalidConfig(
                "moe_indirect invalid top_k".into(),
            ));
        }
        let tk = (moe_params.num_tokens as usize) * (moe_params.top_k as usize);
        let ids = MetalBuffer::<u32>::new(&self.ctx, tk, BufferUsage::Shared)?;
        let wts = MetalBuffer::<f32>::new(&self.ctx, tk, BufferUsage::Shared)?;
        let mid = MetalBuffer::<f32>::new(
            &self.ctx,
            tk * (moe_params.inter_dim as usize),
            BufferUsage::Shared,
        )?;

        let pso_route = self.pso("moe_topk_route_f32")?;
        let pso_gu = self.pso("moe_indirect_gate_up_swiglu_f32")?;
        let pso_down = self.pso("moe_indirect_down_combine_f32")?;

        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        {
            let enc = batch.encoder_mut()?;
            enc.setComputePipelineState(&pso_route);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(router_logits.as_metal_buffer()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(ids.as_metal_buffer()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(wts.as_metal_buffer()), 0, 2);
            }
            set_params(enc, &route_params, 3);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: route_params.num_tokens as usize,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            enc.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
        }
        batch.add_dispatch();

        {
            let enc = batch.encoder_mut()?;
            enc.setComputePipelineState(&pso_gu);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(gate_w.as_metal_buffer()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(up_w.as_metal_buffer()), 0, 2);
                enc.setBuffer_offset_atIndex(Some(ids.as_metal_buffer()), 0, 3);
                enc.setBuffer_offset_atIndex(Some(mid.as_metal_buffer()), 0, 4);
            }
            set_params(enc, &moe_params, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: moe_params.inter_dim as usize,
                    height: tk,
                    depth: 1,
                },
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            );
            enc.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
        }
        batch.add_dispatch();

        {
            let enc = batch.encoder_mut()?;
            enc.setComputePipelineState(&pso_down);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(mid.as_metal_buffer()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(down_w.as_metal_buffer()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(ids.as_metal_buffer()), 0, 2);
                enc.setBuffer_offset_atIndex(Some(wts.as_metal_buffer()), 0, 3);
                enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 4);
            }
            set_params(enc, &moe_params, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: moe_params.hidden_dim as usize,
                    height: moe_params.num_tokens as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            );
        }
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute deterministic GPU argmax (lowest-index tie-break).
    pub fn gpu_argmax_f32(
        &self,
        logits: &MetalBuffer<f32>,
        tokens: &MetalBuffer<u32>,
        params: SampleParams,
    ) -> Result<()> {
        if params.batch == 0 || params.vocab_size == 0 {
            return Err(MetalError::InvalidConfig(
                "gpu_argmax_f32 zero dimension".into(),
            ));
        }
        let pso = self.pso("gpu_argmax_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(logits.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(tokens.as_metal_buffer()), 0, 1);
        }
        set_params(enc, &params, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.batch as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute GPU top-k + stateless Gumbel-max sampling.
    pub fn gpu_topk_gumbel_f32(
        &self,
        logits: &MetalBuffer<f32>,
        tokens: &MetalBuffer<u32>,
        params: SampleParams,
    ) -> Result<()> {
        if params.batch == 0 || params.vocab_size == 0 {
            return Err(MetalError::InvalidConfig(
                "gpu_topk_gumbel_f32 zero dimension".into(),
            ));
        }
        let pso = self.pso("gpu_topk_gumbel_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(logits.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(tokens.as_metal_buffer()), 0, 1);
        }
        set_params(enc, &params, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.batch as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        batch.execute()
    }
}
