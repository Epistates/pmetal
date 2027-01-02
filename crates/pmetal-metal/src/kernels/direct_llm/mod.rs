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

mod kernels;
mod pipelines;
mod quant_pipelines;
mod sample;
pub mod tuning;
pub mod v2_pipelines;

pub use kernels::DirectLlmKernels;
pub use pipelines::{DirectTransformerPipelines, EmbedLookupParams, LinearF32Params, VecAddParams};
pub use quant_pipelines::{QuantDirectPipelines, QuantLinearParams};
pub use sample::{
    GREEDY_TILE_WIDTH, NONFINITE_LOGIT_KEY, OrderedSamplePipelines, SAMPLE_MAX_K,
    SAMPLE_PAD_TOKEN_ID, SAMPLE_TILE_WIDTH, cpu_merge_sample_tiles, cpu_reduce_greedy_tiles,
    is_nonfinite_bits, logit_key_u32,
};
pub use tuning::{
    DirectTuningTable, DirectWeightKind, FaDecodePlan, FaVecCfg, GemvKernelPlan, LinearDispatchPlan,
};
pub use v2_pipelines::{
    DirectActivationDtype, DirectCopyScaleParams, DirectMetalBuffer, DirectMoeQuantParams,
    DirectMulti3Params, DirectV2LinearParams, DirectV2Pipelines, FC_QUANT_M_TILE, FC_QUANT_X_F16,
    V2WeightFormat,
};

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
    /// TurboQuant 2-bit signed-FWHT rotated Lloyd-Max KV (`4 + ceil(2*d/32)*4 B`).
    TurboQuant2 = 4,
    /// TurboQuant 3-bit signed-FWHT rotated Lloyd-Max KV (`4 + ceil(3*d/32)*4 B`).
    TurboQuant3 = 5,
    /// TurboQuant 4-bit signed-FWHT rotated Lloyd-Max KV (`4 + ceil(4*d/32)*4 B`).
    TurboQuant4 = 6,
}

impl KvCacheDtype {
    /// Returns `Some(2 | 3 | 4)` when this dtype is a TurboQuant rotated KV format.
    #[inline]
    #[must_use]
    pub const fn turboquant_bits(self) -> Option<u8> {
        match self {
            Self::TurboQuant2 => Some(2),
            Self::TurboQuant3 => Some(3),
            Self::TurboQuant4 => Some(4),
            Self::F32 | Self::F16 | Self::Q8_0 | Self::Q4_0 => None,
        }
    }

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
            Self::TurboQuant2 | Self::TurboQuant3 | Self::TurboQuant4 => {
                let bits = usize::from(self.turboquant_bits().expect("turboquant bits"));
                if !(16..=256).contains(&head_dim) || !head_dim.is_power_of_two() {
                    return Err(MetalError::InvalidConfig(format!(
                        "TurboQuant{bits} KV cache requires power-of-two head_dim in 16..=256, got {head_dim}"
                    )));
                }
                let words = (head_dim * bits).div_ceil(32);
                Ok(4 + words * 4)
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

impl RopeKvParams {
    /// View the packed MSL parameter struct as raw little-endian bytes.
    #[inline]
    pub fn as_param_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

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

impl FlashAttnParams {
    /// View the packed MSL parameter struct as raw little-endian bytes.
    #[inline]
    pub fn as_param_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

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
