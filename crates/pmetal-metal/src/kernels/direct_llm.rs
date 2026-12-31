#![allow(unsafe_code)]

//! Direct-Metal 3.1/3.2 fused transformer decode & prefill kernels
//! (`src/kernels/metal/direct_llm_ops.metal`).
//!
//! Provides validated, typed Rust dispatchers with layout-checked `#[repr(C)]`
//! parameter structs for:
//! - Fused Add + RMSNorm + optional Hadamard sign flip (`norm_fused`)
//! - Fused QK-Norm + interleaved/NeoX RoPE + FP32/FP16/Q8_0/Q4_0 KV write (`rope_kv`)
//! - Split-K Flash Decode & Flash Prefill SDPA (GQA, causal, sliding window,
//!   logit softcap, attention sinks, quantized KV)
//! - Fused SwiGLU with optional `swiglu_limit` clamp / `swiglu_alpha`
//! - Quantized decode GEMV (`Q2/Q3/Q4/Q5/Q6/Q8` affine & symmetric,
//!   `MXFP4`, `NVFP4`, `FP8 E4M3/E5M2`, `M = 1..8`)
//! - GPU-indirect MoE routing + paired GateUp/SwiGLU + Down/Combine
//! - GPU argmax & stateless top-k Gumbel-max sampling

use std::ptr::NonNull;
use std::sync::Arc;

use half::f16;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLSize};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::batched_command_buffer::BatchedCommandBuffer;
use crate::pipeline::MathMode;

/// KV cache storage format for fused RoPE+KV write and Flash Attention reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum KvCacheDtype {
    /// 32-bit floating point (`4 B/elem`).
    F32 = 0,
    /// 16-bit IEEE floating point (`2 B/elem`).
    F16 = 1,
    /// GGML Q8_0 quantized blocks (`34 B / 32 elems`).
    Q8_0 = 2,
    /// GGML Q4_0 quantized blocks (`18 B / 32 elems`).
    Q4_0 = 3,
}

impl KvCacheDtype {
    /// Row stride in bytes for a single KV head-token row of width `head_dim`.
    pub fn row_bytes(self, head_dim: usize) -> Result<usize> {
        match self {
            Self::F32 => Ok(head_dim * 4),
            Self::F16 => Ok(head_dim * 2),
            Self::Q8_0 => {
                if head_dim == 0 || head_dim % 32 != 0 {
                    return Err(MetalError::InvalidConfig(format!(
                        "Q8_0 KV cache requires head_dim > 0 and multiple of 32, got {head_dim}"
                    )));
                }
                Ok((head_dim / 32) * 34)
            }
            Self::Q4_0 => {
                if head_dim == 0 || head_dim % 32 != 0 {
                    return Err(MetalError::InvalidConfig(format!(
                        "Q4_0 KV cache requires head_dim > 0 and multiple of 32, got {head_dim}"
                    )));
                }
                Ok((head_dim / 32) * 18)
            }
        }
    }
}

/// Quantization mode for [`DirectQuantGemvParams`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DirectQuantMode {
    /// Unsigned integer affine quantization: `w = q * scale + bias`.
    Affine = 0,
    /// Symmetric integer quantization: `w = (q - 2^(bits-1)) * scale`.
    Symmetric = 1,
    /// OCP MXFP4 (E2M1 nibbles + per-32 UE8M0 exponent scale).
    MxFp4 = 2,
    /// NVFP4 (E2M1 nibbles + per-16 UE4M3 scale).
    NvFp4 = 3,
    /// FP8 E4M3 with group float scales.
    Fp8E4M3 = 4,
    /// FP8 E5M2 with group float scales.
    Fp8E5M2 = 5,
}

/// MSL-matched parameter struct for `norm_fused_{f32,f16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct NormFusedParams {
    /// Number of rows.
    pub rows: u32,
    /// Width of each row.
    pub cols: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Non-zero to add `residual` before normalizing.
    pub has_residual: u32,
    /// Non-zero to apply Hadamard sign flip `had_sign[c]`.
    pub has_hadamard: u32,
    /// Non-zero to write `x + residual` to `res_out`.
    pub write_residual: u32,
}

crate::msl_layout::msl_layout!(NormFusedParams, size = 24, {
    rows: 0,
    cols: 4,
    eps: 8,
    has_residual: 12,
    has_hadamard: 16,
    write_residual: 20,
});

/// MSL-matched parameter struct for `rope_kv_{f32,f16,q8_0,q4_0}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct RopeKvParams {
    /// Number of incoming sequence tokens.
    pub seq_len: u32,
    /// Number of query heads.
    pub n_q_heads: u32,
    /// Number of key/value heads.
    pub n_kv_heads: u32,
    /// Dimension per head (`<= 256`).
    pub head_dim: u32,
    /// Starting position index in the KV cache.
    pub pos_offset: u32,
    /// Capacity (max tokens) along the KV cache sequence axis.
    pub kv_capacity: u32,
    /// RoPE base frequency (e.g., `10000.0` or `500000.0`).
    pub rope_base: f32,
    /// Position scale multiplier (default `1.0`).
    pub rope_scale: f32,
    /// QK-Norm epsilon.
    pub eps: f32,
    /// `1` = interleaved `(2i, 2i+1)`, `0` = NeoX split-half `(i, i + d/2)`.
    pub traditional: u32,
    /// Non-zero to apply per-head RMSNorm to Q and K before RoPE.
    pub has_qk_norm: u32,
    /// Rotary dimension (`0` uses full `head_dim`).
    pub rotary_dim: u32,
}

crate::msl_layout::msl_layout!(RopeKvParams, size = 48, {
    seq_len: 0,
    n_q_heads: 4,
    n_kv_heads: 8,
    head_dim: 12,
    pos_offset: 16,
    kv_capacity: 20,
    rope_base: 24,
    rope_scale: 28,
    eps: 32,
    traditional: 36,
    has_qk_norm: 40,
    rotary_dim: 44,
});

/// MSL-matched parameter struct for Flash Decode split-K and Flash Prefill.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct FlashAttnParams {
    /// Number of query heads.
    pub n_q_heads: u32,
    /// Number of key/value heads.
    pub n_kv_heads: u32,
    /// Head dimension (`<= 256`).
    pub head_dim: u32,
    /// Query sequence length (`1` for decode).
    pub q_len: u32,
    /// Valid KV token count.
    pub kv_len: u32,
    /// KV cache capacity stride per head.
    pub kv_capacity: u32,
    /// Absolute query starting position (used for causal & sliding window).
    pub q_pos_offset: u32,
    /// Split-K partition count for decode.
    pub n_splits: u32,
    /// Sliding window width (`0` = full causal).
    pub window_size: u32,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Non-zero to include `sinks[qh]` in softmax denominator.
    pub has_sinks: u32,
    /// Non-zero to enforce causal masking (`k_pos <= q_pos`).
    pub causal: u32,
    /// [`KvCacheDtype`] discriminant (`0=F32, 1=F16, 2=Q8_0, 3=Q4_0`).
    pub kv_mode: u32,
}

crate::msl_layout::msl_layout!(FlashAttnParams, size = 56, {
    n_q_heads: 0,
    n_kv_heads: 4,
    head_dim: 8,
    q_len: 12,
    kv_len: 16,
    kv_capacity: 20,
    q_pos_offset: 24,
    n_splits: 28,
    window_size: 32,
    scale: 36,
    softcap: 40,
    has_sinks: 44,
    causal: 48,
    kv_mode: 52,
});

/// MSL-matched parameter struct for `swiglu_fused_{f32,f16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct SwigluFusedParams {
    /// Total element count.
    pub count: u32,
    /// Sigmoid steepness (`<= 0.0` defaults to `1.0`).
    pub alpha: f32,
    /// Clamp bound (`<= 0.0` disables clamping).
    pub limit: f32,
    /// Non-zero computes `glu * (up + 1.0)`.
    pub add_one_up: u32,
}

crate::msl_layout::msl_layout!(SwigluFusedParams, size = 16, {
    count: 0,
    alpha: 4,
    limit: 8,
    add_one_up: 12,
});

/// MSL-matched parameter struct for `direct_quant_gemv_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct DirectQuantGemvParams {
    /// Number of input rows (`M`).
    pub m: u32,
    /// Output rows (`N`).
    pub n: u32,
    /// Inner dimension (`K`).
    pub k: u32,
    /// Group size for integer / FP8 scales.
    pub group_size: u32,
    /// Bit width (`2, 3, 4, 5, 6, 8`) for integer modes.
    pub bits: u32,
    /// [`DirectQuantMode`] discriminant.
    pub mode: u32,
}

crate::msl_layout::msl_layout!(DirectQuantGemvParams, size = 24, {
    m: 0,
    n: 4,
    k: 8,
    group_size: 12,
    bits: 16,
    mode: 20,
});

/// MSL-matched parameter struct for `moe_topk_route_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct MoeRouteParams {
    /// Number of tokens.
    pub num_tokens: u32,
    /// Total experts.
    pub num_experts: u32,
    /// Selected experts per token (`<= 16`).
    pub top_k: u32,
    /// Non-zero renormalizes selected softmax weights to sum to 1.
    pub renorm: u32,
}

crate::msl_layout::msl_layout!(MoeRouteParams, size = 16, {
    num_tokens: 0,
    num_experts: 4,
    top_k: 8,
    renorm: 12,
});

/// MSL-matched parameter struct for indirect MoE GateUp/SwiGLU & Down/Combine.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct MoeIndirectParams {
    /// Number of tokens.
    pub num_tokens: u32,
    /// Experts per token.
    pub top_k: u32,
    /// Model hidden dimension.
    pub hidden_dim: u32,
    /// Expert intermediate dimension.
    pub inter_dim: u32,
    /// SwiGLU alpha (`<= 0` defaults to `1.0`).
    pub swiglu_alpha: f32,
    /// SwiGLU clamp limit (`<= 0` disabled).
    pub swiglu_limit: f32,
    /// Non-zero uses `(up + 1.0) * glu`.
    pub add_one_up: u32,
}

crate::msl_layout::msl_layout!(MoeIndirectParams, size = 28, {
    num_tokens: 0,
    top_k: 4,
    hidden_dim: 8,
    inter_dim: 12,
    swiglu_alpha: 16,
    swiglu_limit: 20,
    add_one_up: 24,
});

/// MSL-matched parameter struct for `gpu_argmax_f32` and `gpu_topk_gumbel_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct SampleParams {
    /// Batch rows.
    pub batch: u32,
    /// Vocabulary width.
    pub vocab_size: u32,
    /// Top-k cutoff (`0` uses up to 64).
    pub top_k: u32,
    /// Sampling temperature (`<= 0` reduces to greedy argmax).
    pub temperature: f32,
    /// Lower 32 bits of stateless RNG seed.
    pub seed_lo: u32,
    /// Upper 32 bits of stateless RNG seed.
    pub seed_hi: u32,
}

crate::msl_layout::msl_layout!(SampleParams, size = 24, {
    batch: 0,
    vocab_size: 4,
    top_k: 8,
    temperature: 12,
    seed_lo: 16,
    seed_hi: 20,
});

fn set_params<T: IntoBytes + Immutable>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    params: &T,
    index: usize,
) {
    let bytes = params.as_bytes();
    let ptr = NonNull::from(bytes).cast::<std::ffi::c_void>();
    // SAFETY: Metal copies `bytes` immediately during `setBytes:length:atIndex:`.
    unsafe {
        enc.setBytes_length_atIndex(ptr, bytes.len(), index);
    }
}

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

    fn pso(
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
                width: 1,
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
                    width: 1,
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
                    width: 1,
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
                width: 1,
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
