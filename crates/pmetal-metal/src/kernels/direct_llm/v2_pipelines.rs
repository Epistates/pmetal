#![allow(unsafe_code)]

//! DirectMetal 2.0 high-performance compute pipeline dispatchers:
//! - Function-constant specialized (`QUANT_M_TILE`, `QUANT_X_F16`) `quads512`
//!   4-row-per-SIMD 16-elem/lane warp-coalesced decode GEMV
//! - 4-SIMD-per-row parallel K-reduction GEMV (`k4`) for narrow-row projections
//! - Fused multi-projection SIMT GEMV (`multi3` for Q+K+V sharing `X` + inline RMSNorm)
//! - Fused Gate+Up+SwiGLU/GeGLU SIMT (`M = 1..4`) and `16x64` `simdgroup_half8x8` (`M = 5..16`)
//! - M1–M4 `simdgroup_half8x8` tiled GEMM (`16x64` 10 KB SRAM & `64x64` 16 KB SRAM)
//! - In-encoder device copies (`ops_copy_f32`, `ops_copy_u8`), scaling, and logit softcap
//! - SIMD-vectorized GPU-indirect MoE (F32/F16/BF16/AffineQuant/MXFP4/FP8/GGUF)
//! - TurboQuant 2/3/4-bit rotated KV cache pack & attention pipelines

use std::collections::HashMap;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLSize};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use super::tuning::{DirectTuningTable, DirectWeightKind, GemvKernelPlan, LinearDispatchPlan};
use super::{FlashAttnParams, KvCacheDtype, MoeRouteParams, RopeKvParams};
use crate::arena::{DirectMetalCommandBuffer, MetalWorkspaceArena};
use crate::buffer::{AsMetalBuffer, MetalBuffer};
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::gguf_quant::{GgufMatmulParams, GgufQuantType};
use crate::pipeline::{FunctionConstant, MathMode, PipelineCache};

/// Function constant index for `QUANT_M_TILE` (`uint`).
pub const FC_QUANT_M_TILE: u64 = 2;
/// Function constant index for `QUANT_X_F16` (`bool`).
pub const FC_QUANT_X_F16: u64 = 3;

/// Type-erased Metal buffer object accepted by DirectMetal 2.0 dispatchers.
pub type DirectMetalBuffer = ProtocolObject<dyn MTLBuffer>;

/// Activation precision flowing between layers in DirectMetal 2.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DirectActivationDtype {
    /// 32-bit floating-point activations (default, bit-exact parity with F32 references).
    #[default]
    F32,
    /// Native 16-bit floating-point activations (`QUANT_X_F16 = true`, zero cast churn).
    F16,
}

impl DirectActivationDtype {
    /// Element byte size (`4` for F32, `2` for F16).
    #[inline]
    #[must_use]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Whether activations are stored as IEEE `half`.
    #[inline]
    #[must_use]
    pub const fn is_f16(self) -> bool {
        matches!(self, Self::F16)
    }
}

/// MSL-matched parameter struct for DirectMetal 2.0 linear, `quads512`, `k4`,
/// `swiglu_simt`, and M1–M4 `simdgroup_half8x8` (`16x64` / `64x64`) kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct DirectV2LinearParams {
    /// Optional GPU virtual address of a `u32` early-exit stop flag (`0` = disabled).
    pub stop_addr: u64,
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Output rows `N`.
    pub n: u32,
    /// Input dimension `K`.
    pub k: u32,
    /// Quantization group or block size along `K`.
    pub group_size: u32,
    /// `0` = write `f32` outputs, `1` = write `f16` outputs.
    pub out_f16: u32,
    /// `AffineQuant`: `0 = F16` scales/biases, `1 = BF16`.
    pub is_bf16_scales: u32,
    /// `Fp8E4m3`: `1 = UE8M0` byte/block, `0 =` little-endian `f32`/block.
    pub scale_is_ue8m0: u32,
    /// Non-zero to add residual buffer (`buffer(5)`) to projection output in place.
    pub add_residual: u32,
    /// Non-zero to apply inline RMSNorm (`gamma` at `buffer(5)` or `buffer(8)`) via dot linearity.
    pub has_inline_norm: u32,
    /// RMSNorm epsilon when `has_inline_norm != 0`.
    pub norm_eps: f32,
    /// Primary tensor scale (used by NVFP4; `1.0` otherwise).
    pub tensor_scale: f32,
    /// Secondary tensor scale (NVFP4 `up_proj` in fused SwiGLU; `1.0` otherwise).
    pub tensor_scale_b: f32,
    /// SwiGLU/GeGLU activation clamp limit (`<= 0.0` disabled).
    pub act_limit: f32,
    /// Activation flags: bit 0 = GeGLU (tanh GELU), bit 1 = `(up + 1.0) * glu`.
    pub act_flags: u32,
}

crate::msl_layout::msl_layout!(DirectV2LinearParams, size = 64, {
    stop_addr: 0,
    m: 8,
    n: 12,
    k: 16,
    group_size: 20,
    out_f16: 24,
    is_bf16_scales: 28,
    scale_is_ue8m0: 32,
    add_residual: 36,
    has_inline_norm: 40,
    norm_eps: 44,
    tensor_scale: 48,
    tensor_scale_b: 52,
    act_limit: 56,
    act_flags: 60,
});

/// MSL-matched parameter struct for fused 3-target multi-projection GEMV (`Q+K+V`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct DirectMulti3Params {
    /// Optional GPU virtual address of a `u32` stop flag (`0` = disabled).
    pub stop_addr: u64,
    /// Batch / sequence rows `M` (`1..=8`).
    pub m: u32,
    /// Shared input width `K`.
    pub k: u32,
    /// Target 0 output rows (`N0`, e.g., `q_dim`).
    pub n0: u32,
    /// Target 1 output rows (`N1`, e.g., `kv_dim`).
    pub n1: u32,
    /// Target 2 output rows (`N2`, e.g., `kv_dim`).
    pub n2: u32,
    /// Byte offset of target 0 output relative to `Y` binding base.
    pub y0_byte_off: u32,
    /// Byte offset of target 1 output relative to `Y` binding base.
    pub y1_byte_off: u32,
    /// Byte offset of target 2 output relative to `Y` binding base.
    pub y2_byte_off: u32,
    /// Quantization group / block size.
    pub group_size: u32,
    /// `0` = write `f32`, `1` = write `f16`.
    pub out_f16: u32,
    /// `AffineQuant`: `0 = F16` scales/biases, `1 = BF16`.
    pub is_bf16_scales: u32,
    /// `Fp8E4m3`: `1 = UE8M0` scales, `0 = f32` scales.
    pub scale_is_ue8m0: u32,
    /// Non-zero to fuse inline RMSNorm via `gamma` (`buffer(11)`).
    pub has_inline_norm: u32,
    /// RMSNorm epsilon when `has_inline_norm != 0`.
    pub norm_eps: f32,
}

crate::msl_layout::msl_layout!(DirectMulti3Params, size = 64, {
    stop_addr: 0,
    m: 8,
    k: 12,
    n0: 16,
    n1: 20,
    n2: 24,
    y0_byte_off: 28,
    y1_byte_off: 32,
    y2_byte_off: 36,
    group_size: 40,
    out_f16: 44,
    is_bf16_scales: 48,
    scale_is_ue8m0: 52,
    has_inline_norm: 56,
    norm_eps: 60,
});

/// MSL-matched parameter struct for in-encoder device copies (`ops_copy_f32` / `ops_copy_u8`)
/// and elementwise scale/softcap helpers.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct DirectCopyScaleParams {
    /// Optional GPU virtual address of a `u32` stop flag (`0` = disabled).
    pub stop_addr: u64,
    /// Element or byte count.
    pub count: u32,
    /// Scale multiplier or softcap bound.
    pub value: f32,
}

crate::msl_layout::msl_layout!(DirectCopyScaleParams, size = 16, {
    stop_addr: 0,
    count: 8,
    value: 12,
});

/// MSL-matched parameter struct for SIMD-vectorized GPU-indirect MoE kernels
/// supporting F32, F16, BF16, AffineQuant, MXFP4, and FP8 E4M3 expert weights.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct DirectMoeQuantParams {
    /// Optional GPU virtual address of a `u32` stop flag (`0` = disabled).
    pub stop_addr: u64,
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Selected experts per token (`1..=16`).
    pub top_k: u32,
    /// Total expert count `E`.
    pub num_experts: u32,
    /// Model hidden dimension `H`.
    pub hidden_dim: u32,
    /// Expert intermediate dimension `I`.
    pub inter_dim: u32,
    /// Quantization group or block size.
    pub group_size: u32,
    /// Bit width (`2, 3, 4, 5, 6, 8`) for `AffineQuant`.
    pub bits: u32,
    /// Expert weight format: `0=F32, 1=F16, 2=BF16, 3=AffineQuant, 4=Mxfp4, 5=Fp8E4m3`.
    pub fmt: u32,
    /// Bit flags: `0=is_bf16_scales, 1=scale_is_ue8m0, 2=use_gelu, 3=add_one_up`.
    pub flags: u32,
    /// Optional SwiGLU/GeGLU clamp limit (`<= 0.0` disabled).
    pub swiglu_limit: f32,
}

crate::msl_layout::msl_layout!(DirectMoeQuantParams, size = 48, {
    stop_addr: 0,
    num_tokens: 8,
    top_k: 12,
    num_experts: 16,
    hidden_dim: 20,
    inter_dim: 24,
    group_size: 28,
    bits: 32,
    fmt: 36,
    flags: 40,
    swiglu_limit: 44,
});

/// Weight format tag for DirectMetal 2.0 specialized kernel lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum V2WeightFormat {
    /// Dense IEEE-754 32-bit floating-point weights.
    F32,
    /// Dense IEEE-754 16-bit floating-point weights.
    F16,
    /// Dense 16-bit bfloat16 weights.
    Bf16,
    /// MLX 4-bit affine integer quantized weights (`w = q * scale + bias`).
    Affine4,
    /// MLX 8-bit affine integer quantized weights (`w = q * scale + bias`).
    Affine8,
    /// OCP MXFP4 weights (`E2M1` nibbles + per-32 `UE8M0` scales).
    Mxfp4,
    /// NVFP4 weights (`E2M1` nibbles + per-16 `FP8 E4M3` scales + tensor scale).
    Nvfp4,
    /// Block-scaled FP8 E4M3 weights (`UE8M0` or `f32` block scales).
    Fp8E4m3,
}

impl V2WeightFormat {
    const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Affine4 => "affine4",
            Self::Affine8 => "affine8",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Fp8E4m3 => "fp8_e4m3",
        }
    }

    const ALL_M3_GEMM: [Self; 7] = [
        Self::F16,
        Self::Bf16,
        Self::Affine4,
        Self::Affine8,
        Self::Mxfp4,
        Self::Nvfp4,
        Self::Fp8E4m3,
    ];

    const ALL_SIMT: [Self; 8] = [
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::Affine4,
        Self::Affine8,
        Self::Mxfp4,
        Self::Nvfp4,
        Self::Fp8E4m3,
    ];
}

type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Pre-compiled DirectMetal 2.0 pipeline suite (specialized by `QUANT_M_TILE` and
/// `QUANT_X_F16` plus M1–M4 `simdgroup_half8x8`, in-encoder copy, MoE, and TurboQuant).
pub struct DirectV2Pipelines {
    tuning: DirectTuningTable,
    act_dtype: DirectActivationDtype,
    // Keyed by (format, m_tile) where m_tile in {1, 2, 4}
    quads512: HashMap<(V2WeightFormat, u32), Pso>,
    k4_parallel: HashMap<(V2WeightFormat, u32), Pso>,
    multi3: HashMap<(V2WeightFormat, u32), Pso>,
    swiglu_simt: HashMap<(V2WeightFormat, u32), Pso>,
    // M1–M4 simdgroup_half8x8 tiled MMA (fast math)
    m3_gemm_16x64: HashMap<V2WeightFormat, Pso>,
    m3_gemm_64x64: HashMap<V2WeightFormat, Pso>,
    m3_swiglu_16x64: HashMap<V2WeightFormat, Pso>,
    // Single-pass fused FlashDecode + fused RoPE+KV+FlashDecode + TurboQuant KV pipelines
    flash_decode_fused: Pso,
    flash_decode_fused_d128: Pso,
    rope_kv_flash_decode_d128: Pso,
    rope_kv_tq: Option<Pso>,
    flash_decode_fused_tq: Option<Pso>,
    flash_decode_splitk_tq: Option<Pso>,
    flash_decode_reduce_tq: Option<Pso>,
    flash_prefill_tq: Option<Pso>,
    // In-encoder copy / scale / softcap / bias / GeGLU / norm_f16
    copy_f32: Pso,
    copy_u8: Pso,
    scale_f32: Pso,
    softcap_f32: Pso,
    add_bias_f32: Pso,
    norm_f16: Pso,
    geglu_f32: Pso,
    // GPU-indirect MoE pipelines
    moe_route: Pso,
    moe_gate_up_v2: Pso,
    moe_down_combine_v2: Pso,
    moe_gguf_mv_id: Pso,
    moe_weighted_combine: Pso,
    // Parallel 2-stage GPU argmax for large vocabularies (> 4096)
    argmax_part: Pso,
    argmax_final: Pso,
}

fn compile_specialized(
    cache: &mut PipelineCache,
    ctx: &MetalContext,
    name: &str,
    m_tile: u32,
    x_f16: bool,
) -> Result<Pso> {
    let mut constants = HashMap::with_capacity(2);
    constants.insert(FC_QUANT_M_TILE, FunctionConstant::UInt(m_tile));
    constants.insert(FC_QUANT_X_F16, FunctionConstant::Bool(x_f16));
    cache.get_or_create_specialized_pipeline_typed_with_mode(
        ctx.device(),
        name,
        &constants,
        MathMode::Fast,
    )
}

impl DirectV2Pipelines {
    /// Compile or fetch cached DirectMetal 2.0 pipelines for `(kv_dtype, act_dtype)`.
    pub fn compile(
        ctx: &MetalContext,
        kv_dtype: KvCacheDtype,
        act_dtype: DirectActivationDtype,
    ) -> Result<Self> {
        let tuning = DirectTuningTable::from_properties(ctx.properties());
        let x_f16 = act_dtype.is_f16();
        let mut cache = ctx.pipeline_cache_mut();
        let get = |cache: &mut PipelineCache, name: &str, mode: MathMode| {
            cache.get_or_create_pipeline_with_mode(ctx.device(), name, None, mode)
        };

        let mut quads512 = HashMap::new();
        let mut k4_parallel = HashMap::new();
        let mut multi3 = HashMap::new();
        let mut swiglu_simt = HashMap::new();
        let mut m3_gemm_16x64 = HashMap::new();
        let mut m3_gemm_64x64 = HashMap::new();
        let mut m3_swiglu_16x64 = HashMap::new();

        for fmt in V2WeightFormat::ALL_M3_GEMM {
            let suf = fmt.suffix();
            m3_gemm_16x64.insert(
                fmt,
                compile_specialized(&mut cache, ctx, &format!("v2_m3_16x64_{suf}"), 1, x_f16)?,
            );
            m3_gemm_64x64.insert(
                fmt,
                compile_specialized(&mut cache, ctx, &format!("v2_m3_64x64_{suf}"), 1, x_f16)?,
            );
            m3_swiglu_16x64.insert(
                fmt,
                compile_specialized(
                    &mut cache,
                    ctx,
                    &format!("v2_m3_swiglu_16x64_{suf}"),
                    1,
                    x_f16,
                )?,
            );
        }

        for fmt in V2WeightFormat::ALL_SIMT {
            let suf = fmt.suffix();
            for m_tile in [1u32, 2, 4] {
                quads512.insert(
                    (fmt, m_tile),
                    compile_specialized(&mut cache, ctx, &format!("v2_q512_{suf}"), m_tile, x_f16)?,
                );
                k4_parallel.insert(
                    (fmt, m_tile),
                    compile_specialized(&mut cache, ctx, &format!("v2_k4_{suf}"), m_tile, x_f16)?,
                );
                multi3.insert(
                    (fmt, m_tile),
                    compile_specialized(
                        &mut cache,
                        ctx,
                        &format!("v2_multi3_{suf}"),
                        m_tile,
                        x_f16,
                    )?,
                );
                swiglu_simt.insert(
                    (fmt, m_tile),
                    compile_specialized(
                        &mut cache,
                        ctx,
                        &format!("v2_swiglu_simt_{suf}"),
                        m_tile,
                        x_f16,
                    )?,
                );
            }
        }

        let (
            rope_kv_tq,
            flash_decode_fused_tq,
            flash_decode_splitk_tq,
            flash_decode_reduce_tq,
            flash_prefill_tq,
        ) = if let Some(bits) = kv_dtype.turboquant_bits() {
            (
                Some(get(
                    &mut cache,
                    &format!("rope_kv_tq{bits}"),
                    MathMode::Safe,
                )?),
                Some(get(&mut cache, "flash_decode_fused_tq", MathMode::Safe)?),
                Some(get(&mut cache, "flash_decode_splitk_tq", MathMode::Safe)?),
                Some(get(&mut cache, "flash_decode_reduce_tq", MathMode::Safe)?),
                Some(get(&mut cache, "flash_prefill_tq", MathMode::Safe)?),
            )
        } else {
            (None, None, None, None, None)
        };

        Ok(Self {
            tuning,
            act_dtype,
            quads512,
            k4_parallel,
            multi3,
            swiglu_simt,
            m3_gemm_16x64,
            m3_gemm_64x64,
            m3_swiglu_16x64,
            flash_decode_fused: get(&mut cache, "flash_decode_fused", MathMode::Safe)?,
            flash_decode_fused_d128: get(&mut cache, "flash_decode_fused_d128", MathMode::Safe)?,
            rope_kv_flash_decode_d128: get(
                &mut cache,
                "rope_kv_flash_decode_d128",
                MathMode::Fast,
            )?,
            rope_kv_tq,
            flash_decode_fused_tq,
            flash_decode_splitk_tq,
            flash_decode_reduce_tq,
            flash_prefill_tq,
            copy_f32: get(&mut cache, "ops_copy_f32", MathMode::Safe)?,
            copy_u8: get(&mut cache, "ops_copy_u8", MathMode::Safe)?,
            scale_f32: get(&mut cache, "ops_scale_f32", MathMode::Safe)?,
            softcap_f32: get(&mut cache, "ops_softcap_f32", MathMode::Safe)?,
            add_bias_f32: get(&mut cache, "ops_add_bias_f32", MathMode::Safe)?,
            norm_f16: get(&mut cache, "norm_fused_f16", MathMode::Safe)?,
            geglu_f32: get(&mut cache, "geglu_fused_f32", MathMode::Safe)?,
            moe_route: get(&mut cache, "moe_topk_route_f32", MathMode::Safe)?,
            moe_gate_up_v2: get(&mut cache, "moe_indirect_gate_up_swiglu_v2", MathMode::Safe)?,
            moe_down_combine_v2: get(&mut cache, "moe_indirect_down_combine_v2", MathMode::Safe)?,
            moe_gguf_mv_id: get(&mut cache, "gguf_mul_mv_id_f32", MathMode::Safe)?,
            moe_weighted_combine: get(&mut cache, "moe_weighted_combine_f32", MathMode::Safe)?,
            argmax_part: get(&mut cache, "gpu_argmax_part_f32", MathMode::Safe)?,
            argmax_final: get(&mut cache, "gpu_argmax_final_f32", MathMode::Safe)?,
        })
    }

    /// Borrow the active per-`AppleGPUFamily` dispatch tuning table.
    #[inline]
    #[must_use]
    pub fn tuning(&self) -> &DirectTuningTable {
        &self.tuning
    }

    /// Configured activation precision for these pipelines.
    #[inline]
    #[must_use]
    pub fn act_dtype(&self) -> DirectActivationDtype {
        self.act_dtype
    }

    /// Encode in-encoder coalesced `f32` copy (`src -> dst`) without breaking the compute encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_copy_f32(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        count: usize,
        stop_addr: u64,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let bytes = count * 4;
        let p = DirectCopyScaleParams {
            stop_addr,
            count: count as u32,
            value: 0.0,
        };
        let n_vec = count.div_ceil(4);
        let tg = 256usize.min(n_vec).max(1);
        cmd.encode_dispatch(
            &self.copy_f32,
            &[
                (0, src, src_off, bytes, false),
                (1, dst, dst_off, bytes, true),
            ],
            &[(2, p.as_bytes())],
            MTLSize {
                width: n_vec.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode in-encoder byte copy (`src -> dst`) without breaking the compute encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_copy_u8(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        count: usize,
        stop_addr: u64,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let p = DirectCopyScaleParams {
            stop_addr,
            count: count as u32,
            value: 0.0,
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.copy_u8,
            &[
                (0, src, src_off, count, false),
                (1, dst, dst_off, count, true),
            ],
            &[(2, p.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode in-place `x[i] *= scale` inside the compute encoder (e.g., Gemma embedding scale).
    pub fn encode_scale_f32_inplace(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        off: usize,
        count: usize,
        scale: f32,
        stop_addr: u64,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let ab = arena.metal_buffer();
        let p = DirectCopyScaleParams {
            stop_addr,
            count: count as u32,
            value: scale,
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.scale_f32,
            &[(0, ab, off, count * 4, true)],
            &[(1, p.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode in-place `x[i] = cap * tanh(x[i] / cap)` (Gemma2 final logit softcap).
    pub fn encode_softcap_f32_inplace(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        off: usize,
        count: usize,
        cap: f32,
        stop_addr: u64,
    ) -> Result<()> {
        if count == 0 || cap <= 0.0 {
            return Ok(());
        }
        let ab = arena.metal_buffer();
        let p = DirectCopyScaleParams {
            stop_addr,
            count: count as u32,
            value: cap,
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.softcap_f32,
            &[(0, ab, off, count * 4, true)],
            &[(1, p.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode in-place row-broadcast bias add `y[m, n] += bias[n]` (unlocks Qwen2/2.5/Phi4).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_add_bias_f32(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        y_off: usize,
        m: usize,
        n: usize,
        bias: &MetalBuffer<f32>,
        stop_addr: u64,
    ) -> Result<()> {
        let count = m * n;
        if count == 0 {
            return Ok(());
        }
        let ab = arena.metal_buffer();
        let p = DirectCopyScaleParams {
            stop_addr,
            count: count as u32,
            value: f32::from_bits(n as u32),
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.add_bias_f32,
            &[
                (0, ab, y_off, count * 4, true),
                (1, bias.as_metal_buffer(), 0, n * 4, false),
            ],
            &[(2, p.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode fused GeGLU (`gelu_tanh(gate) * up`) for Gemma / Gemma2 / Gemma3 layers.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_geglu_f32(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        gate_off: usize,
        gate_bytes: usize,
        up_off: usize,
        up_bytes: usize,
        out_off: usize,
        out_bytes: usize,
        count: usize,
        stop_addr: u64,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let ab = arena.metal_buffer();
        let p = DirectCopyScaleParams {
            stop_addr,
            count: count as u32,
            value: 0.0,
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.geglu_f32,
            &[
                (0, ab, gate_off, gate_bytes, false),
                (1, ab, up_off, up_bytes, false),
                (2, ab, out_off, out_bytes, true),
            ],
            &[(3, p.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode fused F16 Add + RMSNorm (`norm_fused_f16`) for native F16 activation pipelines.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_norm_fused_f16(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        x_off: usize,
        x_bytes: usize,
        res_off: usize,
        res_bytes: usize,
        weight: &ProtocolObject<dyn MTLBuffer>,
        out_off: usize,
        out_bytes: usize,
        res_out_off: usize,
        res_out_bytes: usize,
        dummy_off: usize,
        dummy_bytes: usize,
        params: super::NormFusedParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let tg = (params.cols as usize).clamp(32, 256).div_ceil(32) * 32;
        let write_res = params.has_residual != 0 && params.write_residual != 0;
        cmd.encode_dispatch(
            &self.norm_f16,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, ab, res_off, res_bytes, false),
                (2, weight, 0, (params.cols as usize) * 2, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, out_off, out_bytes, true),
                (5, ab, res_out_off, res_out_bytes, write_res),
            ],
            &[(6, params.as_bytes())],
            MTLSize {
                width: params.rows as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode a DirectMetal 2.0 single linear projection routed automatically by
    /// [`DirectTuningTable::pick_linear_plan`]:
    /// - `M = 1..4`: `v2_q512_*` (4 rows/SIMD, 16 elems/lane coalesced) or `v2_k4_*` (narrow N)
    /// - `M = 5..16`: `v2_m3_16x64_*` (`simdgroup_half8x8`, 10 KB SRAM)
    /// - `M > 16`: `v2_m3_64x64_*` (`simdgroup_half8x8`, 16 KB SRAM)
    ///
    /// Returns `Ok(true)` if handled by a V2 fast path, or `Ok(false)` when the caller
    /// should fall back to legacy `DirectTransformerPipelines` / `QuantDirectPipelines`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_linear(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        fmt: V2WeightFormat,
        weight_kind: DirectWeightKind,
        w: &ProtocolObject<dyn MTLBuffer>,
        s: &ProtocolObject<dyn MTLBuffer>,
        b: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        aux_buf: &ProtocolObject<dyn MTLBuffer>,
        aux_off: usize,
        aux_bytes: usize,
        params: DirectV2LinearParams,
        has_mxfp4_nax: bool,
    ) -> Result<bool> {
        let m = params.m as usize;
        let n = params.n as usize;
        let k = params.k as usize;
        let plan = self
            .tuning
            .pick_linear_plan(weight_kind, m, n, k, has_mxfp4_nax);
        let ab = arena.metal_buffer();
        let bindings = [
            (0, ab, x_off, x_bytes, false),
            (1, w, 0, w.length(), false),
            (2, s, 0, s.length(), false),
            (3, b, 0, b.length(), false),
            (4, ab, y_off, y_bytes, true),
            (5, aux_buf, aux_off, aux_bytes, false),
        ];

        match plan {
            LinearDispatchPlan::Simt(GemvKernelPlan::Quads512 {
                m_tile,
                simdgroups_per_tg,
            }) => {
                let Some(pso) = self.quads512.get(&(fmt, m_tile)) else {
                    return Ok(false);
                };
                let rows_per_tg = simdgroups_per_tg * 4;
                cmd.encode_dispatch(
                    pso,
                    &bindings,
                    &[(6, params.as_bytes())],
                    MTLSize {
                        width: n.div_ceil(rows_per_tg),
                        height: m.div_ceil(m_tile as usize),
                        depth: 1,
                    },
                    MTLSize {
                        width: simdgroups_per_tg * 32,
                        height: 1,
                        depth: 1,
                    },
                )?;
                Ok(true)
            }
            LinearDispatchPlan::Simt(GemvKernelPlan::K4Parallel { m_tile }) => {
                let Some(pso) = self.k4_parallel.get(&(fmt, m_tile)) else {
                    return Ok(false);
                };
                cmd.encode_dispatch(
                    pso,
                    &bindings,
                    &[(6, params.as_bytes())],
                    MTLSize {
                        width: n,
                        height: m.div_ceil(m_tile as usize),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                )?;
                Ok(true)
            }
            LinearDispatchPlan::SimdgroupHalf16x64 => {
                if params.has_inline_norm != 0 {
                    return Ok(false);
                }
                let Some(pso) = self.m3_gemm_16x64.get(&fmt) else {
                    return Ok(false);
                };
                cmd.encode_dispatch(
                    pso,
                    &bindings,
                    &[(6, params.as_bytes())],
                    MTLSize {
                        width: n.div_ceil(64),
                        height: m.div_ceil(16),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                )?;
                Ok(true)
            }
            LinearDispatchPlan::SimdgroupHalf64x64 => {
                if params.has_inline_norm != 0 {
                    return Ok(false);
                }
                let Some(pso) = self.m3_gemm_64x64.get(&fmt) else {
                    return Ok(false);
                };
                cmd.encode_dispatch(
                    pso,
                    &bindings,
                    &[(6, params.as_bytes())],
                    MTLSize {
                        width: n.div_ceil(64),
                        height: m.div_ceil(64),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                )?;
                Ok(true)
            }
            LinearDispatchPlan::Metal4Nax
            | LinearDispatchPlan::FallbackGemm
            | LinearDispatchPlan::Simt(GemvKernelPlan::FallbackSimt { .. }) => Ok(false),
        }
    }

    /// Encode fused 3-target Q+K+V projection sharing `X` loads (and optional inline RMSNorm)
    /// in ONE single GPU dispatch (`M = 1..8`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_multi3(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        fmt: V2WeightFormat,
        w0: &ProtocolObject<dyn MTLBuffer>,
        s0: &ProtocolObject<dyn MTLBuffer>,
        b0: &ProtocolObject<dyn MTLBuffer>,
        w1: &ProtocolObject<dyn MTLBuffer>,
        s1: &ProtocolObject<dyn MTLBuffer>,
        b1: &ProtocolObject<dyn MTLBuffer>,
        w2: &ProtocolObject<dyn MTLBuffer>,
        s2: &ProtocolObject<dyn MTLBuffer>,
        b2: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        x_bytes: usize,
        y_base_off: usize,
        y_span_bytes: usize,
        gamma_buf: &ProtocolObject<dyn MTLBuffer>,
        gamma_off: usize,
        gamma_bytes: usize,
        params: DirectMulti3Params,
    ) -> Result<()> {
        let m = params.m as usize;
        let m_tile = DirectTuningTable::pick_m_tile(m);
        let pso = self
            .multi3
            .get(&(fmt, m_tile))
            .ok_or_else(|| MetalError::FunctionNotFound(format!("v2_multi3_{}", fmt.suffix())))?;
        let n0_p = (params.n0 as usize).next_multiple_of(4);
        let n1_p = (params.n1 as usize).next_multiple_of(4);
        let n2_p = (params.n2 as usize).next_multiple_of(4);
        let total_padded = n0_p + n1_p + n2_p;
        let nsgs = self.tuning.pick_gemv_simdgroups(total_padded);
        let ab = arena.metal_buffer();
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, w0, 0, w0.length(), false),
                (2, s0, 0, s0.length(), false),
                (3, b0, 0, b0.length(), false),
                (4, w1, 0, w1.length(), false),
                (5, s1, 0, s1.length(), false),
                (6, b1, 0, b1.length(), false),
                (7, w2, 0, w2.length(), false),
                (8, s2, 0, s2.length(), false),
                (9, b2, 0, b2.length(), false),
                (10, ab, y_base_off, y_span_bytes, true),
                (11, gamma_buf, gamma_off, gamma_bytes, false),
            ],
            &[(12, params.as_bytes())],
            MTLSize {
                width: (total_padded / 4).div_ceil(nsgs),
                height: m.div_ceil(m_tile as usize),
                depth: 1,
            },
            MTLSize {
                width: nsgs * 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode fused Gate+Up+SwiGLU (or GeGLU) in ONE dispatch:
    /// - `M = 1..4`: `v2_swiglu_simt_*` (supports inline RMSNorm!)
    /// - `M = 5..16` (and `K % 64 == 0`, no inline norm): `v2_m3_swiglu_16x64_*` (`simdgroup_half8x8`, 10 KB SRAM!)
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_fused_swiglu(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        fmt: V2WeightFormat,
        wg: &ProtocolObject<dyn MTLBuffer>,
        sg: &ProtocolObject<dyn MTLBuffer>,
        bg: &ProtocolObject<dyn MTLBuffer>,
        wu: &ProtocolObject<dyn MTLBuffer>,
        su: &ProtocolObject<dyn MTLBuffer>,
        bu: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        gamma_buf: &ProtocolObject<dyn MTLBuffer>,
        gamma_off: usize,
        gamma_bytes: usize,
        params: DirectV2LinearParams,
    ) -> Result<bool> {
        let m = params.m as usize;
        let n = params.n as usize;
        let k = params.k as usize;
        let ab = arena.metal_buffer();
        let bindings = [
            (0, ab, x_off, x_bytes, false),
            (1, wg, 0, wg.length(), false),
            (2, sg, 0, sg.length(), false),
            (3, bg, 0, bg.length(), false),
            (4, wu, 0, wu.length(), false),
            (5, su, 0, su.length(), false),
            (6, bu, 0, bu.length(), false),
            (7, ab, y_off, y_bytes, true),
            (8, gamma_buf, gamma_off, gamma_bytes, false),
        ];

        if m <= 4 {
            let m_tile = DirectTuningTable::pick_m_tile(m);
            let Some(pso) = self.swiglu_simt.get(&(fmt, m_tile)) else {
                return Ok(false);
            };
            let nsgs = self.tuning.pick_gemv_simdgroups(n);
            cmd.encode_dispatch(
                pso,
                &bindings,
                &[(9, params.as_bytes())],
                MTLSize {
                    width: n.div_ceil(nsgs * 2),
                    height: m.div_ceil(m_tile as usize),
                    depth: 1,
                },
                MTLSize {
                    width: nsgs * 32,
                    height: 1,
                    depth: 1,
                },
            )?;
            return Ok(true);
        }

        let k_ok_m3 = match fmt {
            V2WeightFormat::F16 | V2WeightFormat::Bf16 => k >= 128 && k.is_multiple_of(64),
            _ => k.is_multiple_of(64),
        };
        if m <= 16
            && params.has_inline_norm == 0
            && k_ok_m3
            && let Some(pso) = self.m3_swiglu_16x64.get(&fmt)
        {
            cmd.encode_dispatch(
                pso,
                &bindings,
                &[(9, params.as_bytes())],
                MTLSize {
                    width: n.div_ceil(64),
                    height: m.div_ceil(16),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            )?;
            return Ok(true);
        }

        Ok(false)
    }

    /// Encode single-pass fused FlashDecode attention (`n_splits == 1`) with 1 simdgroup
    /// (32 threads) per query head — zero partial scratch buffers and zero reduce dispatch!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_flash_decode_fused(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        dummy_off: usize,
        dummy_bytes: usize,
        attn_out_off: usize,
        attn_out_bytes: usize,
        params: FlashAttnParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let kv_bytes = k_cache.len();
        let pso = if params.head_dim == 128 && params.kv_mode <= 1 {
            &self.flash_decode_fused_d128
        } else {
            &self.flash_decode_fused
        };
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, q_rot_off, q_rot_bytes, false),
                (1, k_cache.as_metal_buffer(), 0, kv_bytes, false),
                (2, v_cache.as_metal_buffer(), 0, kv_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, attn_out_off, attn_out_bytes, true),
            ],
            &[(5, params.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode single-dispatch fused QK-Norm + RoPE + F32/F16 KV write + FlashDecode
    /// (`M = 1`, `head_dim == 128`, `kv_mode <= 1`, `n_splits == 1`, `gqa_ratio <= 8`).
    /// Eliminates both the `rope_kv` dispatch and the global `q_rot` round-trip.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_kv_flash_decode_d128(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        q_raw_off: usize,
        q_raw_bytes: usize,
        k_raw_off: usize,
        k_raw_bytes: usize,
        v_raw_off: usize,
        v_raw_bytes: usize,
        q_norm_w: Option<&MetalBuffer<f32>>,
        k_norm_w: Option<&MetalBuffer<f32>>,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        attn_out_off: usize,
        attn_out_bytes: usize,
        dummy_off: usize,
        rope_params: RopeKvParams,
        attn_params: FlashAttnParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let (qn_buf, qn_off, qn_bytes) = match q_norm_w {
            Some(w) => (w.as_metal_buffer(), 0, w.len() * 4),
            None => (ab, dummy_off, 16),
        };
        let (kn_buf, kn_off, kn_bytes) = match k_norm_w {
            Some(w) => (w.as_metal_buffer(), 0, w.len() * 4),
            None => (ab, dummy_off, 16),
        };
        let kv_bytes = k_cache.len();
        let gqa = (rope_params.n_q_heads / rope_params.n_kv_heads).max(1) as usize;
        cmd.encode_dispatch(
            &self.rope_kv_flash_decode_d128,
            &[
                (0, ab, q_raw_off, q_raw_bytes, false),
                (1, ab, k_raw_off, k_raw_bytes, false),
                (2, ab, v_raw_off, v_raw_bytes, false),
                (3, qn_buf, qn_off, qn_bytes, false),
                (4, kn_buf, kn_off, kn_bytes, false),
                (5, k_cache.as_metal_buffer(), 0, kv_bytes, true),
                (6, v_cache.as_metal_buffer(), 0, kv_bytes, true),
                (7, ab, attn_out_off, attn_out_bytes, true),
            ],
            &[(8, rope_params.as_bytes()), (9, attn_params.as_bytes())],
            MTLSize {
                width: rope_params.n_kv_heads as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: (gqa + 1) * 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode TurboQuant rotated RoPE + KV quantize/pack write (`KvCacheDtype::TurboQuant{2,3,4}`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_kv_turboquant(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        q_raw_off: usize,
        q_raw_bytes: usize,
        k_raw_off: usize,
        k_raw_bytes: usize,
        v_raw_off: usize,
        v_raw_bytes: usize,
        q_norm: Option<&MetalBuffer<f32>>,
        k_norm: Option<&MetalBuffer<f32>>,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        tq_table: &MetalBuffer<f32>,
        dummy_off: usize,
        params: RopeKvParams,
    ) -> Result<()> {
        let pso = self.rope_kv_tq.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("TurboQuant RoPE+KV pipeline not compiled".into())
        })?;
        let ab = arena.metal_buffer();
        let has_qk = params.has_qk_norm != 0;
        let qn_buf = q_norm.map_or(ab, |b| b.as_metal_buffer());
        let qn_off = if has_qk { 0 } else { dummy_off };
        let kn_buf = k_norm.map_or(ab, |b| b.as_metal_buffer());
        let kn_off = if has_qk { 0 } else { dummy_off };
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, q_raw_off, q_raw_bytes, false),
                (1, ab, k_raw_off, k_raw_bytes, false),
                (2, ab, v_raw_off, v_raw_bytes, false),
                (3, qn_buf, qn_off, (params.head_dim as usize) * 4, false),
                (4, kn_buf, kn_off, (params.head_dim as usize) * 4, false),
                (5, ab, q_rot_off, q_rot_bytes, true),
                (6, k_cache.as_metal_buffer(), 0, kv_bytes, true),
                (7, v_cache.as_metal_buffer(), 0, kv_bytes, true),
                (8, tq_table.as_metal_buffer(), 0, tq_table.len() * 4, false),
            ],
            &[(9, params.as_bytes())],
            MTLSize {
                width: (params.n_q_heads + params.n_kv_heads) as usize,
                height: params.seq_len as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode TurboQuant single-pass fused FlashDecode (`n_splits == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_flash_decode_fused_tq(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        tq_table: &MetalBuffer<f32>,
        dummy_off: usize,
        dummy_bytes: usize,
        attn_out_off: usize,
        attn_out_bytes: usize,
        params: FlashAttnParams,
    ) -> Result<()> {
        let pso = self.flash_decode_fused_tq.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("TurboQuant FlashDecode fused pipeline not compiled".into())
        })?;
        let ab = arena.metal_buffer();
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, q_rot_off, q_rot_bytes, false),
                (1, k_cache.as_metal_buffer(), 0, kv_bytes, false),
                (2, v_cache.as_metal_buffer(), 0, kv_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, attn_out_off, attn_out_bytes, true),
                (5, tq_table.as_metal_buffer(), 0, tq_table.len() * 4, false),
            ],
            &[(6, params.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode TurboQuant split-K FlashDecode + rotated LSE reduction + inverse FWHT.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_flash_decode_splitk_tq(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        tq_table: &MetalBuffer<f32>,
        dummy_off: usize,
        dummy_bytes: usize,
        partial_o_off: usize,
        partial_o_bytes: usize,
        partial_m_off: usize,
        partial_m_bytes: usize,
        partial_l_off: usize,
        partial_l_bytes: usize,
        attn_out_off: usize,
        attn_out_bytes: usize,
        params: FlashAttnParams,
    ) -> Result<()> {
        let split_pso = self.flash_decode_splitk_tq.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("TurboQuant FlashDecode splitk pipeline not compiled".into())
        })?;
        let reduce_pso = self.flash_decode_reduce_tq.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("TurboQuant FlashDecode reduce pipeline not compiled".into())
        })?;
        let ab = arena.metal_buffer();
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            split_pso,
            &[
                (0, ab, q_rot_off, q_rot_bytes, false),
                (1, k_cache.as_metal_buffer(), 0, kv_bytes, false),
                (2, v_cache.as_metal_buffer(), 0, kv_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, partial_o_off, partial_o_bytes, true),
                (5, ab, partial_m_off, partial_m_bytes, true),
                (6, ab, partial_l_off, partial_l_bytes, true),
                (7, tq_table.as_metal_buffer(), 0, tq_table.len() * 4, false),
            ],
            &[(8, params.as_bytes())],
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
        )?;
        cmd.encode_dispatch(
            reduce_pso,
            &[
                (0, ab, partial_o_off, partial_o_bytes, false),
                (1, ab, partial_m_off, partial_m_bytes, false),
                (2, ab, partial_l_off, partial_l_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, attn_out_off, attn_out_bytes, true),
                (5, tq_table.as_metal_buffer(), 0, tq_table.len() * 4, false),
            ],
            &[(6, params.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode TurboQuant FlashPrefill SDPA (forward FWHT on Q, attend packed KV, inverse FWHT).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_flash_prefill_tq(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        tq_table: &MetalBuffer<f32>,
        dummy_off: usize,
        dummy_bytes: usize,
        attn_out_off: usize,
        attn_out_bytes: usize,
        params: FlashAttnParams,
    ) -> Result<()> {
        let pso = self.flash_prefill_tq.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("TurboQuant FlashPrefill pipeline not compiled".into())
        })?;
        let ab = arena.metal_buffer();
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, q_rot_off, q_rot_bytes, false),
                (1, k_cache.as_metal_buffer(), 0, kv_bytes, false),
                (2, v_cache.as_metal_buffer(), 0, kv_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, attn_out_off, attn_out_bytes, true),
                (5, tq_table.as_metal_buffer(), 0, tq_table.len() * 4, false),
            ],
            &[(6, params.as_bytes())],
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
        )?;
        Ok(())
    }

    /// Encode GPU-side MoE Top-K softmax routing (`router_logits -> expert_ids, expert_wts`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_route(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        logits_off: usize,
        logits_bytes: usize,
        ids_off: usize,
        ids_bytes: usize,
        wts_off: usize,
        wts_bytes: usize,
        params: MoeRouteParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        cmd.encode_dispatch(
            &self.moe_route,
            &[
                (0, ab, logits_off, logits_bytes, false),
                (1, ab, ids_off, ids_bytes, true),
                (2, ab, wts_off, wts_bytes, true),
            ],
            &[(3, params.as_bytes())],
            MTLSize {
                width: params.num_tokens as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode SIMD-vectorized GPU-indirect MoE Gate+Up+SwiGLU/GeGLU (`F32/F16/BF16/AffineQuant/MXFP4/FP8`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gate_up_swiglu_v2(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        x_off: usize,
        x_bytes: usize,
        gw: &ProtocolObject<dyn MTLBuffer>,
        gs: &ProtocolObject<dyn MTLBuffer>,
        gb: &ProtocolObject<dyn MTLBuffer>,
        uw: &ProtocolObject<dyn MTLBuffer>,
        us: &ProtocolObject<dyn MTLBuffer>,
        ub: &ProtocolObject<dyn MTLBuffer>,
        ids_off: usize,
        ids_bytes: usize,
        mid_off: usize,
        mid_bytes: usize,
        params: DirectMoeQuantParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let tk = (params.num_tokens as usize) * (params.top_k as usize);
        cmd.encode_dispatch(
            &self.moe_gate_up_v2,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, gw, 0, gw.length(), false),
                (2, gs, 0, gs.length(), false),
                (3, gb, 0, gb.length(), false),
                (4, uw, 0, uw.length(), false),
                (5, us, 0, us.length(), false),
                (6, ub, 0, ub.length(), false),
                (7, ab, ids_off, ids_bytes, false),
                (8, ab, mid_off, mid_bytes, true),
            ],
            &[(9, params.as_bytes())],
            MTLSize {
                width: (params.inter_dim as usize).div_ceil(4),
                height: tk,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode SIMD-vectorized GPU-indirect MoE Down + Weighted Combine (`F32/F16/BF16/AffineQuant/MXFP4/FP8`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_down_combine_v2(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        mid_off: usize,
        mid_bytes: usize,
        dw: &ProtocolObject<dyn MTLBuffer>,
        ds: &ProtocolObject<dyn MTLBuffer>,
        db: &ProtocolObject<dyn MTLBuffer>,
        ids_off: usize,
        ids_bytes: usize,
        wts_off: usize,
        wts_bytes: usize,
        out_off: usize,
        out_bytes: usize,
        params: DirectMoeQuantParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        cmd.encode_dispatch(
            &self.moe_down_combine_v2,
            &[
                (0, ab, mid_off, mid_bytes, false),
                (1, dw, 0, dw.length(), false),
                (2, ds, 0, ds.length(), false),
                (3, db, 0, db.length(), false),
                (4, ab, ids_off, ids_bytes, false),
                (5, ab, wts_off, wts_bytes, false),
                (6, ab, out_off, out_bytes, true),
            ],
            &[(7, params.as_bytes())],
            MTLSize {
                width: (params.hidden_dim as usize).div_ceil(4),
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode zero-dequant GGML GPU-indirect expert matmul (`gguf_mul_mv_id_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gguf_mv_id(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        quant_type: GgufQuantType,
        w_buf: &MetalBuffer<u8>,
        x_off: usize,
        x_bytes: usize,
        ids_off: usize,
        ids_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        n: usize,
        k: usize,
        shared_x: bool,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = GgufMatmulParams {
            m: num_tokens as u32,
            n: n as u32,
            k: k as u32,
            quant_type: quant_type as u32,
            top_k: top_k as u32,
            num_experts: num_experts as u32,
            shared_x: u32::from(shared_x),
            reserved: 0,
        };
        cmd.encode_dispatch(
            &self.moe_gguf_mv_id,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, w_buf.as_metal_buffer(), 0, w_buf.len(), false),
                (2, ab, ids_off, ids_bytes, false),
                (3, ab, y_off, y_bytes, true),
            ],
            &[(4, p.as_bytes())],
            MTLSize {
                width: n.div_ceil(4),
                height: num_tokens * top_k,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode 2-stage parallel GPU argmax across 64 threadgroups (saturates all GPU cores
    /// for large vocabularies like Qwen3's 151,936 tokens while preserving lowest-index tie-break).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gpu_argmax_parallel_f32(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        logits_off: usize,
        scratch_off: usize,
        token_out_off: usize,
        vocab_size: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        const NUM_PARTS: usize = 64;
        let part_val_off = scratch_off;
        let part_idx_off = scratch_off + 256;
        let p = super::SampleParams {
            batch: 1,
            vocab_size: vocab_size as u32,
            top_k: NUM_PARTS as u32,
            seed_lo: 0,
            temperature: 0.0,
            seed_hi: 0,
        };
        cmd.encode_dispatch(
            &self.argmax_part,
            &[
                (0, ab, logits_off, vocab_size * 4, false),
                (1, ab, part_val_off, NUM_PARTS * 4, true),
                (2, ab, part_idx_off, NUM_PARTS * 4, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: NUM_PARTS,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )?;
        cmd.encode_dispatch(
            &self.argmax_final,
            &[
                (0, ab, part_val_off, NUM_PARTS * 4, false),
                (1, ab, part_idx_off, NUM_PARTS * 4, false),
                (2, ab, token_out_off, 4, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: NUM_PARTS,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode weighted reduction over `[T, top_k, H]` expert outputs -> `[T, H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_weighted_combine(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        expert_out_off: usize,
        expert_out_bytes: usize,
        wts_off: usize,
        wts_bytes: usize,
        out_off: usize,
        out_bytes: usize,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        stop_addr: u64,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = DirectMoeQuantParams {
            stop_addr,
            num_tokens: num_tokens as u32,
            top_k: top_k as u32,
            num_experts: 0,
            hidden_dim: hidden_dim as u32,
            inter_dim: 0,
            group_size: 0,
            bits: 0,
            fmt: 0,
            flags: 0,
            swiglu_limit: 0.0,
        };
        let total = num_tokens * hidden_dim;
        let tg = 256usize.min(total).max(1);
        cmd.encode_dispatch(
            &self.moe_weighted_combine,
            &[
                (0, ab, expert_out_off, expert_out_bytes, false),
                (1, ab, wts_off, wts_bytes, false),
                (2, ab, out_off, out_bytes, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: total.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }
}
