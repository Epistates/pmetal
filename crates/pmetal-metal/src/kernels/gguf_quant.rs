#![allow(unsafe_code)]

//! Zero-dequant GGML block GPU kernels (`src/kernels/metal/gguf_quant.metal`).
//!
//! Executes GEMV (`gguf_mul_mv_f32`), tiled GEMM (`gguf_mul_mm_f32`), and MoE
//! indexed GEMV (`gguf_mul_mv_id_f32`) directly on raw mmap'd GGML block bytes
//! wrapped via `newBufferWithBytesNoCopy` — zero CPU F32 dequantization and
//! zero BF16 re-quantization.
//!
//! Exact block layouts and lookup tables are extracted verbatim from
//! `llama.cpp/ggml/src/ggml-common.h` and `ggml-metal/kernels/dequantize.h`.

use std::ptr::NonNull;
use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLSize};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::buffer::{APPLE_PAGE_SIZE, AsMetalBuffer, MetalBuffer};
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::batched_command_buffer::BatchedCommandBuffer;
use crate::pipeline::MathMode;

/// Required alignment (bytes) for vectorized `float4`/MMA `F32` tensor views.
pub const TENSOR_ALIGN_F32: usize = 16;
/// Required alignment (bytes) for vectorized `half4`/MMA `F16` tensor views.
pub const TENSOR_ALIGN_F16: usize = 8;
/// Required alignment (bytes) for vectorized `ushort4`/MMA `BF16` tensor views.
pub const TENSOR_ALIGN_BF16: usize = 8;

/// Check whether a tensor view's starting byte offset and row stride satisfy
/// `elem_align`-byte alignment for vectorized Metal loads.
#[inline]
#[must_use]
pub const fn tensor_is_aligned(
    byte_offset: usize,
    row_stride_bytes: usize,
    elem_align: usize,
) -> bool {
    if elem_align <= 1 {
        return true;
    }
    byte_offset.is_multiple_of(elem_align) && row_stride_bytes.is_multiple_of(elem_align)
}

/// All 23 GGML quantization formats supported by `gguf_quant.metal`.
/// Discriminants match `switch (qt)` in `src/kernels/metal/gguf_quant.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgufQuantType {
    /// Q4_0 (`qk=32`, 18 bytes/block).
    Q4_0 = 0,
    /// Q4_1 (`qk=32`, 20 bytes/block).
    Q4_1 = 1,
    /// Q5_0 (`qk=32`, 22 bytes/block).
    Q5_0 = 2,
    /// Q5_1 (`qk=32`, 24 bytes/block).
    Q5_1 = 3,
    /// Q8_0 (`qk=32`, 34 bytes/block).
    Q8_0 = 4,
    /// Q2_K (`qk=256`, 84 bytes/block).
    Q2K = 5,
    /// Q3_K (`qk=256`, 110 bytes/block).
    Q3K = 6,
    /// Q4_K (`qk=256`, 144 bytes/block).
    Q4K = 7,
    /// Q5_K (`qk=256`, 176 bytes/block).
    Q5K = 8,
    /// Q6_K (`qk=256`, 210 bytes/block).
    Q6K = 9,
    /// IQ4_XS (`qk=256`, 136 bytes/block).
    Iq4Xs = 10,
    /// IQ4_NL (`qk=32`, 18 bytes/block).
    Iq4Nl = 11,
    /// IQ3_XXS (`qk=256`, 98 bytes/block).
    Iq3Xxs = 12,
    /// IQ3_S (`qk=256`, 110 bytes/block).
    Iq3S = 13,
    /// IQ2_XXS (`qk=256`, 66 bytes/block).
    Iq2Xxs = 14,
    /// IQ2_XS (`qk=256`, 74 bytes/block).
    Iq2Xs = 15,
    /// IQ2_S (`qk=256`, 82 bytes/block).
    Iq2S = 16,
    /// IQ1_S (`qk=256`, 50 bytes/block).
    Iq1S = 17,
    /// IQ1_M (`qk=256`, 56 bytes/block).
    Iq1M = 18,
    /// MXFP4 (`qk=32`, 17 bytes/block).
    MxFp4 = 19,
    /// NVFP4 (`qk=64`, 36 bytes/block).
    NvFp4 = 20,
    /// TQ1_0 (`qk=256`, 54 bytes/block).
    Tq1_0 = 21,
    /// TQ2_0 (`qk=256`, 66 bytes/block).
    Tq2_0 = 22,
}

impl GgufQuantType {
    /// Complete ordered list of all 23 supported GGML block formats.
    pub const ALL: [Self; 23] = [
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq4Xs,
        Self::Iq4Nl,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq2S,
        Self::Iq1S,
        Self::Iq1M,
        Self::MxFp4,
        Self::NvFp4,
        Self::Tq1_0,
        Self::Tq2_0,
    ];

    /// Number of scalar weights encoded per GGML block.
    #[inline]
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Iq4Nl
            | Self::MxFp4 => 32,
            Self::NvFp4 => 64,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq4Xs
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq1S
            | Self::Iq1M
            | Self::Tq1_0
            | Self::Tq2_0 => 256,
        }
    }

    /// Exact packed byte size per GGML block (`static_assert`-checked in Metal).
    #[inline]
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
            Self::Iq4Nl => 18,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::MxFp4 => 17,
            Self::NvFp4 => 36,
            Self::Tq1_0 => 54,
            Self::Tq2_0 => 66,
        }
    }

    /// Exact byte size of one row of `k` weights (errors if `k % block_elems != 0`).
    pub fn row_bytes(self, k: usize) -> Result<usize> {
        let qk = self.block_elems();
        if k == 0 || k % qk != 0 {
            return Err(MetalError::InvalidConfig(format!(
                "{self:?} requires K > 0 and multiple of {qk}, got {k}"
            )));
        }
        (k / qk)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| MetalError::InvalidConfig(format!("{self:?} row_bytes overflow")))
    }

    /// Resolve a GGML type name (case-insensitive) into [`GgufQuantType`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().as_str() {
            "Q4_0" => Some(Self::Q4_0),
            "Q4_1" => Some(Self::Q4_1),
            "Q5_0" => Some(Self::Q5_0),
            "Q5_1" => Some(Self::Q5_1),
            "Q8_0" => Some(Self::Q8_0),
            "Q2_K" => Some(Self::Q2K),
            "Q3_K" => Some(Self::Q3K),
            "Q4_K" => Some(Self::Q4K),
            "Q5_K" => Some(Self::Q5K),
            "Q6_K" => Some(Self::Q6K),
            "IQ4_XS" => Some(Self::Iq4Xs),
            "IQ4_NL" => Some(Self::Iq4Nl),
            "IQ3_XXS" => Some(Self::Iq3Xxs),
            "IQ3_S" => Some(Self::Iq3S),
            "IQ2_XXS" => Some(Self::Iq2Xxs),
            "IQ2_XS" => Some(Self::Iq2Xs),
            "IQ2_S" => Some(Self::Iq2S),
            "IQ1_S" => Some(Self::Iq1S),
            "IQ1_M" => Some(Self::Iq1M),
            "MXFP4" => Some(Self::MxFp4),
            "NVFP4" => Some(Self::NvFp4),
            "TQ1_0" => Some(Self::Tq1_0),
            "TQ2_0" => Some(Self::Tq2_0),
            _ => None,
        }
    }
}

/// MSL-matched parameter struct for `gguf_mul_{mv,mm,mv_id}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct GgufMatmulParams {
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Output rows `N`.
    pub n: u32,
    /// Inner dimension `K` (multiple of `quant_type.block_elems()`).
    pub k: u32,
    /// [`GgufQuantType`] discriminant.
    pub quant_type: u32,
    /// Selected experts per token (`mul_mv_id` only).
    pub top_k: u32,
    /// Total experts (`mul_mv_id` only).
    pub num_experts: u32,
    /// `1` if `X` is `[M, K]`, `0` if `X` is `[M, top_k, K]` (`mul_mv_id` only).
    pub shared_x: u32,
    /// Reserved padding (must be `0`).
    pub reserved: u32,
}

crate::msl_layout::msl_layout!(GgufMatmulParams, size = 32, {
    m: 0,
    n: 4,
    k: 8,
    quant_type: 12,
    top_k: 16,
    num_experts: 20,
    shared_x: 24,
    reserved: 28,
});

/// Wrap a page-aligned read-only mmap'd byte slice (backed by `backing`) as a
/// zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy`, 0 bytes copied).
///
/// Metal retains `backing` until the final GPU reference drops.
///
/// # Safety
/// Caller must guarantee `bytes` remains valid and immutable for the lifetime
/// of `backing`, and that `bytes.as_ptr()` and `bytes.len()` are multiples of
/// [`APPLE_PAGE_SIZE`] (16 KiB).
pub unsafe fn wrap_mmap_readonly_no_copy<B: Send + Sync + 'static>(
    ctx: &MetalContext,
    bytes: &[u8],
    backing: Arc<B>,
) -> Result<MetalBuffer<u8>> {
    if bytes.is_empty() {
        return Err(MetalError::InvalidConfig(
            "cannot wrap empty mmap slice as zero-copy MTLBuffer".into(),
        ));
    }
    let ptr = NonNull::new(bytes.as_ptr().cast_mut())
        .ok_or_else(|| MetalError::InvalidConfig("mmap base pointer is null".into()))?;
    if !(ptr.as_ptr() as usize).is_multiple_of(APPLE_PAGE_SIZE) {
        return Err(MetalError::InvalidConfig(format!(
            "mmap base pointer {:p} must be {APPLE_PAGE_SIZE}-byte page aligned",
            ptr.as_ptr()
        )));
    }
    // SAFETY: caller upholds mapping lifetime, immutability, and page alignment.
    unsafe { MetalBuffer::<u8>::from_ptr_no_copy(ctx, ptr, bytes.len(), backing, true) }
}

fn set_gguf_params(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    params: &GgufMatmulParams,
    index: usize,
) {
    let bytes = params.as_bytes();
    let ptr = NonNull::from(bytes).cast::<std::ffi::c_void>();
    // SAFETY: Metal copies `bytes` immediately during `setBytes:length:atIndex:`.
    unsafe {
        enc.setBytes_length_atIndex(ptr, bytes.len(), index);
    }
}

/// Dispatcher for zero-dequant GGML block Metal kernels.
pub struct GgufQuantKernel {
    ctx: Arc<MetalContext>,
    math_mode: MathMode,
}

impl GgufQuantKernel {
    /// Create a dispatcher bound to `ctx` using [`MathMode::Safe`].
    #[must_use]
    pub fn new(ctx: Arc<MetalContext>) -> Self {
        Self {
            ctx,
            math_mode: MathMode::Safe,
        }
    }

    /// Create a dispatcher preferring `math_mode` (`Fast` for prefill GEMM,
    /// `Safe` for decode GEMV).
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

    /// Execute zero-dequant GEMV: `Y[M, N] = X[M, K] @ dequant(W[N, K])^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_mv_f32(
        &self,
        quant_type: GgufQuantType,
        x: &MetalBuffer<f32>,
        w_raw: &ProtocolObject<dyn MTLBuffer>,
        w_byte_offset: usize,
        y: &MetalBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let row_bytes = quant_type.row_bytes(k)?;
        let need_w = w_byte_offset
            .checked_add(n.checked_mul(row_bytes).ok_or_else(|| {
                MetalError::InvalidConfig("gguf mul_mv weight size overflow".into())
            })?)
            .ok_or_else(|| {
                MetalError::InvalidConfig("gguf mul_mv weight offset overflow".into())
            })?;
        if w_raw.length() < need_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: need_w,
                actual: w_raw.length(),
            });
        }
        if m == 0 || n == 0 || x.len() < m * k || y.len() < m * n {
            return Err(MetalError::InvalidConfig(
                "gguf mul_mv invalid dimensions".into(),
            ));
        }
        let params = GgufMatmulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            quant_type: quant_type as u32,
            top_k: 0,
            num_experts: 0,
            shared_x: 0,
            reserved: 0,
        };
        let pso = self.pso("gguf_mul_mv_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(w_raw), w_byte_offset, 1);
            enc.setBuffer_offset_atIndex(Some(y.as_metal_buffer()), 0, 2);
        }
        set_gguf_params(enc, &params, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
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
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute zero-dequant tiled GEMM for prefill: `Y[M, N] = X[M, K] @ dequant(W[N, K])^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_mm_f32(
        &self,
        quant_type: GgufQuantType,
        x: &MetalBuffer<f32>,
        w_raw: &ProtocolObject<dyn MTLBuffer>,
        w_byte_offset: usize,
        y: &MetalBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let row_bytes = quant_type.row_bytes(k)?;
        let need_w = w_byte_offset
            .checked_add(n.checked_mul(row_bytes).ok_or_else(|| {
                MetalError::InvalidConfig("gguf mul_mm weight size overflow".into())
            })?)
            .ok_or_else(|| {
                MetalError::InvalidConfig("gguf mul_mm weight offset overflow".into())
            })?;
        if w_raw.length() < need_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: need_w,
                actual: w_raw.length(),
            });
        }
        if m == 0 || n == 0 || x.len() < m * k || y.len() < m * n {
            return Err(MetalError::InvalidConfig(
                "gguf mul_mm invalid dimensions".into(),
            ));
        }
        // Guard misaligned views before dispatching tiled GEMM.
        if !tensor_is_aligned(w_byte_offset, row_bytes, TENSOR_ALIGN_F32)
            || !tensor_is_aligned(0, k * std::mem::size_of::<f32>(), TENSOR_ALIGN_F32)
        {
            return self.mul_mv_f32(quant_type, x, w_raw, w_byte_offset, y, m, n, k);
        }
        let params = GgufMatmulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            quant_type: quant_type as u32,
            top_k: 0,
            num_experts: 0,
            shared_x: 0,
            reserved: 0,
        };
        let pso = self.pso("gguf_mul_mm_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(w_raw), w_byte_offset, 1);
            enc.setBuffer_offset_atIndex(Some(y.as_metal_buffer()), 0, 2);
        }
        set_gguf_params(enc, &params, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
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
        );
        batch.add_dispatch();
        batch.execute()
    }

    /// Execute zero-dequant MoE indexed GEMV (`mul_mv_id`):
    /// `Y[m, slot, n] = X[shared ? m : (m*top_k + slot), :] @ dequant(W[ids[m,slot], n, :])^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_mv_id_f32(
        &self,
        quant_type: GgufQuantType,
        x: &MetalBuffer<f32>,
        w_raw: &ProtocolObject<dyn MTLBuffer>,
        w_byte_offset: usize,
        expert_ids: &MetalBuffer<u32>,
        y: &MetalBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        top_k: usize,
        num_experts: usize,
        shared_x: bool,
    ) -> Result<()> {
        let row_bytes = quant_type.row_bytes(k)?;
        let need_w = w_byte_offset
            .checked_add(
                num_experts
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(row_bytes))
                    .ok_or_else(|| {
                        MetalError::InvalidConfig("gguf mul_mv_id weight size overflow".into())
                    })?,
            )
            .ok_or_else(|| MetalError::InvalidConfig("gguf mul_mv_id offset overflow".into()))?;
        if w_raw.length() < need_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: need_w,
                actual: w_raw.length(),
            });
        }
        let mk = m * top_k;
        if m == 0
            || n == 0
            || top_k == 0
            || num_experts == 0
            || expert_ids.len() < mk
            || y.len() < mk * n
        {
            return Err(MetalError::InvalidConfig(
                "gguf mul_mv_id invalid dimensions".into(),
            ));
        }
        let params = GgufMatmulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            quant_type: quant_type as u32,
            top_k: top_k as u32,
            num_experts: num_experts as u32,
            shared_x: u32::from(shared_x),
            reserved: 0,
        };
        let pso = self.pso("gguf_mul_mv_id_f32")?;
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx))?;
        let enc = batch.encoder_mut()?;
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(x.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(w_raw), w_byte_offset, 1);
            enc.setBuffer_offset_atIndex(Some(expert_ids.as_metal_buffer()), 0, 2);
            enc.setBuffer_offset_atIndex(Some(y.as_metal_buffer()), 0, 3);
        }
        set_gguf_params(enc, &params, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(4),
                height: mk,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_is_aligned_checks_offset_and_row_stride() {
        assert!(tensor_is_aligned(0, 64, TENSOR_ALIGN_F32));
        assert!(tensor_is_aligned(16, 128, TENSOR_ALIGN_F32));
        assert!(!tensor_is_aligned(4, 128, TENSOR_ALIGN_F32));
        assert!(!tensor_is_aligned(0, 12, TENSOR_ALIGN_F32));
        assert!(tensor_is_aligned(8, 24, TENSOR_ALIGN_F16));
        assert!(!tensor_is_aligned(2, 24, TENSOR_ALIGN_F16));
        assert!(tensor_is_aligned(8, 16, TENSOR_ALIGN_BF16));
        assert!(!tensor_is_aligned(0, 6, TENSOR_ALIGN_BF16));
        assert!(tensor_is_aligned(3, 5, 1));
    }
}
