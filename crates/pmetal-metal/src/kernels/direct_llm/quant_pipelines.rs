#![allow(unsafe_code)]

//! Quantized linear & embedding pipelines for `DirectWeight::{AffineQuant, Mxfp4, Fp8E4m3}`.
//!
//! Dispatches:
//! - `M <= 8`: `quant_gemv_f32` (strict F32 accumulator; `quant_gemv_f16` also compiled).
//! - `M > 8`: Metal 4 MPP NAX `quant_matmul_mxfp4_f16_metal4` when the device
//!   supports NAX + Metal 4.1 MPP and MXFP4 alignment/stride rules hold; otherwise
//!   tiled `quant_gemm_f32` (strict F32 accumulator).

use std::collections::HashMap;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLSize};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use super::EmbedLookupParams;
use crate::arena::{DirectMetalCommandBuffer, MetalWorkspaceArena};
use crate::context::MetalContext;
use crate::error::Result;
use crate::pipeline::MathMode;

/// MSL-matched parameter struct for `quant_gemv_{f32,f16}`, `quant_gemm_f32`,
/// and `embed_lookup_quant_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct QuantLinearParams {
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Output rows `N`.
    pub n: u32,
    /// Inner dimension `K`.
    pub k: u32,
    /// Group or block size along `K`.
    pub group_size: u32,
    /// Bit width (`2, 3, 4, 5, 6, 8`) for `AffineQuant`.
    pub bits: u32,
    /// `0 = AffineQuant`, `1 = Mxfp4`, `2 = Fp8E4m3`.
    pub mode: u32,
    /// `AffineQuant`: `0 = F16` scales/biases, `1 = BF16`.
    pub is_bf16_scales: u32,
    /// `Fp8E4m3`: `1 = UE8M0` scale byte per block, `0 =` LE `f32` per block.
    pub scale_is_ue8m0: u32,
}

crate::msl_layout::msl_layout!(QuantLinearParams, size = 32, {
    m: 0,
    n: 4,
    k: 8,
    group_size: 12,
    bits: 16,
    mode: 20,
    is_bf16_scales: 24,
    scale_is_ue8m0: 28,
});

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
struct Mxfp4NaxParams {
    m: u32,
    n: u32,
    k: u32,
    b_stride_elems: u32,
    alpha: f32,
    beta: f32,
}

/// Precompiled pipelines for quantized `DirectWeight` projections and embeddings.
pub struct QuantDirectPipelines {
    quant_gemv_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    quant_gemv_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    quant_gemm_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    embed_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    embed_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    embed_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    f32_to_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    f16_to_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mxfp4_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

impl QuantDirectPipelines {
    /// Compile or fetch cached pipelines from `ctx`.
    pub fn compile(ctx: &MetalContext) -> Result<Self> {
        let mut cache = ctx.pipeline_cache_mut();
        let get = |cache: &mut crate::pipeline::PipelineCache, name: &str, mode: MathMode| {
            cache.get_or_create_pipeline_with_mode(ctx.device(), name, None, mode)
        };
        let mxfp4_nax =
            if cfg!(has_metal4_1) && ctx.properties().has_nax && cache.has_metal4_library() {
                cache
                    .get_or_create_metal4_pipeline(
                        ctx.device(),
                        "quant_matmul_mxfp4_f16_metal4",
                        &HashMap::new(),
                    )
                    .ok()
            } else {
                None
            };
        Ok(Self {
            quant_gemv_f32: get(&mut cache, "quant_gemv_f32", MathMode::Safe)?,
            quant_gemv_f16: get(&mut cache, "quant_gemv_f16", MathMode::Safe)?,
            quant_gemm_f32: get(&mut cache, "quant_gemm_f32", MathMode::Fast)?,
            embed_f16: get(&mut cache, "embed_lookup_f16w", MathMode::Safe)?,
            embed_bf16: get(&mut cache, "embed_lookup_bf16w", MathMode::Safe)?,
            embed_quant: get(&mut cache, "embed_lookup_quant_f32", MathMode::Safe)?,
            f32_to_f16: get(&mut cache, "f32_to_f16_vec", MathMode::Safe)?,
            f16_to_f32: get(&mut cache, "f16_to_f32_vec", MathMode::Safe)?,
            mxfp4_nax,
        })
    }

    /// Whether the Metal 4.1 MPP NAX MXFP4 prefill pipeline is available.
    #[inline]
    #[must_use]
    pub fn has_mxfp4_nax(&self) -> bool {
        self.mxfp4_nax.is_some()
    }

    /// Access compiled `quant_gemv_f16` pipeline state (for half-activation paths).
    #[inline]
    pub fn quant_gemv_f16_pipeline(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.quant_gemv_f16
    }

    /// Encode `F16` or `BF16` token embedding lookup into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed_lookup_16(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        token_in_off: usize,
        table: &ProtocolObject<dyn MTLBuffer>,
        is_bf16: bool,
        out_off: usize,
        out_bytes: usize,
        seq_len: usize,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = EmbedLookupParams {
            seq_len: seq_len as u32,
            hidden_dim: hidden_size as u32,
            vocab_size: vocab_size as u32,
            reserved: 0,
        };
        let pso = if is_bf16 {
            &self.embed_bf16
        } else {
            &self.embed_f16
        };
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, token_in_off, seq_len * 4, false),
                (1, table, 0, vocab_size * hidden_size * 2, false),
                (2, ab, out_off, out_bytes, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: hidden_size.div_ceil(16),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode quantized token embedding lookup (`AffineQuant`, `Mxfp4`, `Fp8E4m3`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed_lookup_quant(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        token_in_off: usize,
        w: &ProtocolObject<dyn MTLBuffer>,
        scales: &ProtocolObject<dyn MTLBuffer>,
        biases: &ProtocolObject<dyn MTLBuffer>,
        out_off: usize,
        out_bytes: usize,
        params: QuantLinearParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let seq_len = params.m as usize;
        let hidden_size = params.k as usize;
        cmd.encode_dispatch(
            &self.embed_quant,
            &[
                (0, ab, token_in_off, seq_len * 4, false),
                (1, w, 0, w.length(), false),
                (2, scales, 0, scales.length(), false),
                (3, biases, 0, biases.length(), false),
                (4, ab, out_off, out_bytes, true),
            ],
            &[(5, params.as_bytes())],
            MTLSize {
                width: hidden_size.div_ceil(16),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode elementwise `f32 -> f16` conversion inside the single compute encoder.
    pub fn encode_f32_to_f16(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        src_off: usize,
        dst_off: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let ab = arena.metal_buffer();
        let c = count as u32;
        cmd.encode_dispatch(
            &self.f32_to_f16,
            &[
                (0, ab, src_off, count * 4, false),
                (1, ab, dst_off, count * 2, true),
            ],
            &[(2, c.as_bytes())],
            MTLSize {
                width: count.div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode elementwise `f16 -> f32` conversion inside the single compute encoder.
    pub fn encode_f16_to_f32(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        src_off: usize,
        dst_off: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let ab = arena.metal_buffer();
        let c = count as u32;
        cmd.encode_dispatch(
            &self.f16_to_f32,
            &[
                (0, ab, src_off, count * 2, false),
                (1, ab, dst_off, count * 4, true),
            ],
            &[(2, c.as_bytes())],
            MTLSize {
                width: count.div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode zero-cast native-F16 MXFP4 Metal 4.1 MPP NAX prefill (`X` and `Y`
    /// already in `F16` inside `arena`, zero `f32_to_f16`/`f16_to_f32` dispatches).
    /// Returns `Ok(true)` if encoded on NAX, or `Ok(false)` when unavailable/unaligned.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_mxfp4_nax_native_f16(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        w: &ProtocolObject<dyn MTLBuffer>,
        scales: &ProtocolObject<dyn MTLBuffer>,
        x_f16_off: usize,
        y_f16_off: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        let mxfp4_nax_ok = m > 8 && k.is_multiple_of(32) && (k / 2).is_multiple_of(128);
        if !mxfp4_nax_ok {
            return Ok(false);
        }
        let Some(ref nax_pso) = self.mxfp4_nax else {
            return Ok(false);
        };
        let ab = arena.metal_buffer();
        let np = Mxfp4NaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: k as u32,
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.encode_dispatch(
            nax_pso,
            &[
                (0, ab, x_f16_off, m * k * 2, false),
                (1, w, 0, w.length(), false),
                (2, scales, 0, scales.length(), false),
                (3, ab, y_f16_off, m * n * 2, true),
            ],
            &[(4, np.as_bytes())],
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

    /// Encode quantized linear projection (`Y[m, n] = X[m, k] @ dequant(W[n, k])^T`).
    ///
    /// Routes `M <= 8` to `quant_gemv_f32`, `M > 8` MXFP4 on NAX+Metal 4.1
    /// devices (when stride/alignment & scratch allow) to
    /// `quant_matmul_mxfp4_f16_metal4`, and all other `M > 8` cases to
    /// `quant_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_quant_linear_f32(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        w: &ProtocolObject<dyn MTLBuffer>,
        scales: &ProtocolObject<dyn MTLBuffer>,
        biases: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        f16_act_off: usize,
        f16_act_bytes: usize,
        f16_out_off: usize,
        f16_out_bytes: usize,
        params: QuantLinearParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let m = params.m as usize;
        let n = params.n as usize;
        let k = params.k as usize;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m <= 8 {
            cmd.encode_dispatch(
                &self.quant_gemv_f32,
                &[
                    (0, ab, x_off, x_bytes, false),
                    (1, w, 0, w.length(), false),
                    (2, scales, 0, scales.length(), false),
                    (3, biases, 0, biases.length(), false),
                    (4, ab, y_off, y_bytes, true),
                ],
                &[(5, params.as_bytes())],
                MTLSize {
                    width: n.div_ceil(4),
                    height: m.div_ceil(8),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            )?;
            return Ok(());
        }

        // Metal 4.1 MPP NAX fast path for MXFP4 prefill when hardware & stride rules match.
        let mxfp4_nax_ok = params.mode == 1
            && k.is_multiple_of(32)
            && (k / 2).is_multiple_of(128)
            && f16_act_bytes >= m * k * 2
            && f16_out_bytes >= m * n * 2;
        if mxfp4_nax_ok && let Some(ref nax_pso) = self.mxfp4_nax {
            let x_count = (m * k) as u32;
            cmd.encode_dispatch(
                &self.f32_to_f16,
                &[
                    (0, ab, x_off, x_bytes, false),
                    (1, ab, f16_act_off, m * k * 2, true),
                ],
                &[(2, x_count.as_bytes())],
                MTLSize {
                    width: (m * k).div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            )?;
            let np = Mxfp4NaxParams {
                m: params.m,
                n: params.n,
                k: params.k,
                b_stride_elems: params.k,
                alpha: 1.0,
                beta: 0.0,
            };
            cmd.encode_dispatch(
                nax_pso,
                &[
                    (0, ab, f16_act_off, m * k * 2, false),
                    (1, w, 0, w.length(), false),
                    (2, scales, 0, scales.length(), false),
                    (3, ab, f16_out_off, m * n * 2, true),
                ],
                &[(4, np.as_bytes())],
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
            let y_count = (m * n) as u32;
            cmd.encode_dispatch(
                &self.f16_to_f32,
                &[
                    (0, ab, f16_out_off, m * n * 2, false),
                    (1, ab, y_off, y_bytes, true),
                ],
                &[(2, y_count.as_bytes())],
                MTLSize {
                    width: (m * n).div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            )?;
            return Ok(());
        }

        cmd.encode_dispatch(
            &self.quant_gemm_f32,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, w, 0, w.length(), false),
                (2, scales, 0, scales.length(), false),
                (3, biases, 0, biases.length(), false),
                (4, ab, y_off, y_bytes, true),
            ],
            &[(5, params.as_bytes())],
            MTLSize {
                width: n.div_ceil(16),
                height: m.div_ceil(16),
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            },
        )?;
        Ok(())
    }
}
