#![allow(unsafe_code)]

//! Metal 4.0 / MPP NAX-accelerated matmul and quantized decode GEMV dispatchers.
//!
//! Wraps the compiled shaders under `src/kernels/metal4/`:
//!
//! - [`Metal4Matmul`] (`matmul_f16_metal4.metal`):
//!   `matmul_f16_metal4` and `matmul_bf16_metal4` compute
//!   `C = alpha * A @ B^T + beta * C` using cooperative
//!   `mpp::tensor_ops::matmul2d` over `64 × 64` output tiles (4 simdgroups,
//!   128 threads). When `beta == 0.0`, `C` is never read (safe even if `C`
//!   holds NaN or uninitialized bytes).
//! - [`Metal4QuantGemv`] (`quant_gemv_metal4.metal`):
//!   `quant_gemv_q4_metal4` and `quant_gemv_q8_metal4` compute
//!   `Y = X @ dequant(W)^T` with `dequant(w_q) = float(w_q) * float(scale) + float(bias)`
//!   for decode batches (`M = 1..8` per tile), 4 output rows per threadgroup,
//!   128 threads, cooperative `simd_sum` reduction, and zero threadgroup
//!   shared memory.
//!
//! All constructors return a clean [`Err`] when [`MetalContext::supports_mpp`]
//! is `false` (non-M5+ GPU, macOS < 26.2, or build without `cfg(has_metal4)`).

use std::collections::HashMap;
use std::mem;
use std::ptr::NonNull;
use std::sync::Arc;

use half::{bf16, f16};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::BatchedCommandBuffer;

/// Output tile height (rows of `C`) for `matmul_{f16,bf16}_metal4`.
pub const MATMUL_METAL4_BM: usize = 64;
/// Output tile width (columns of `C`) for `matmul_{f16,bf16}_metal4`.
pub const MATMUL_METAL4_BN: usize = 64;
/// Threads per threadgroup (4 simdgroups) for `matmul_{f16,bf16}_metal4`.
pub const MATMUL_METAL4_THREADS_PER_GROUP: usize = 128;

/// Output rows (`N` dimension, 1 per simdgroup) per threadgroup for `quant_gemv_q{4,8}_metal4`.
pub const QGEMV_METAL4_SIMDGROUPS: usize = 4;
/// Maximum decode rows (`M` dimension) sharing each streamed weight word in registers.
pub const QGEMV_METAL4_MAX_M_TILE: usize = 8;
/// Threads per threadgroup (4 × 32) for `quant_gemv_q{4,8}_metal4`.
pub const QGEMV_METAL4_THREADS_PER_GROUP: usize = 128;

// Must match `struct MatmulMetal4Params` in `metal4/matmul_f16_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct MatmulMetal4Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

crate::msl_layout::msl_layout!(MatmulMetal4Params, size = 20, {
    m: 0,
    n: 4,
    k: 8,
    alpha: 12,
    beta: 16,
});

// Must match `struct QuantGemvMetal4Params` in `metal4/quant_gemv_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct QuantGemvMetal4Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) group_size: u32,
}

crate::msl_layout::msl_layout!(QuantGemvMetal4Params, size = 16, {
    m: 0,
    n: 4,
    k: 8,
    group_size: 12,
});

/// Element type supported by [`Metal4Matmul`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4MatmulDtype {
    /// IEEE 754 binary16 (`half` in MSL, `half::f16` in Rust).
    F16,
    /// Brain floating-point 16 (`bfloat` in MSL, `half::bf16` in Rust).
    Bf16,
}

impl Metal4MatmulDtype {
    /// Metal 4 shader function name for this element type.
    #[inline]
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::F16 => "matmul_f16_metal4",
            Self::Bf16 => "matmul_bf16_metal4",
        }
    }

    /// Size in bytes of a single element.
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => mem::size_of::<f16>(),
            Self::Bf16 => mem::size_of::<bf16>(),
        }
    }
}

/// Quantization element type supported by [`Metal4QuantGemv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4QuantDtype {
    /// IEEE 754 binary16 (`half` in MSL, `half::f16` in Rust).
    F16,
    /// Brain floating-point 16 (`bfloat` in MSL, `half::bf16` in Rust).
    Bf16,
}

impl Metal4QuantDtype {
    /// Size in bytes of a single activation/scale/bias/output element.
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => mem::size_of::<f16>(),
            Self::Bf16 => mem::size_of::<bf16>(),
        }
    }

    /// Metal 4 shader function name for `(bits, self)`.
    #[inline]
    pub const fn kernel_name(self, bits: Metal4QuantBits) -> &'static str {
        match (bits, self) {
            (Metal4QuantBits::Q4, Self::F16) => "quant_gemv_q4_metal4",
            (Metal4QuantBits::Q8, Self::F16) => "quant_gemv_q8_metal4",
            (Metal4QuantBits::Q4, Self::Bf16) => "quant_gemv_q4_bf16_metal4",
            (Metal4QuantBits::Q8, Self::Bf16) => "quant_gemv_q8_bf16_metal4",
        }
    }
}

/// Quantization bit width supported by [`Metal4QuantGemv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4QuantBits {
    /// Affine 4-bit unsigned nibbles packed 8 per `u32` (LSB first).
    Q4,
    /// Affine 8-bit unsigned bytes packed 4 per `u32` (LSB first).
    Q8,
}

impl Metal4QuantBits {
    /// Metal 4 shader function name for the default FP16 variant of this width.
    #[inline]
    pub const fn kernel_name(self) -> &'static str {
        Metal4QuantDtype::F16.kernel_name(self)
    }

    /// Metal 4 shader function name for this quantization width and dtype.
    #[inline]
    pub const fn kernel_name_for_dtype(self, dtype: Metal4QuantDtype) -> &'static str {
        dtype.kernel_name(self)
    }

    /// Bit width of each quantized weight.
    #[inline]
    pub const fn bits(self) -> usize {
        match self {
            Self::Q4 => 4,
            Self::Q8 => 8,
        }
    }

    /// Number of quantized weights packed into each `u32` word.
    #[inline]
    pub const fn weights_per_word(self) -> usize {
        match self {
            Self::Q4 => 8,
            Self::Q8 => 4,
        }
    }

    /// Packed `u32` words per weight row for inner dimension `k`.
    #[inline]
    pub const fn packed_k(self, k: usize) -> usize {
        if k == 0 {
            0
        } else {
            k.div_ceil(self.weights_per_word())
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MatmulDispatchSpec {
    pub(crate) params: MatmulMetal4Params,
    pub(crate) grid: MTLSize,
    pub(crate) threadgroup: MTLSize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct QuantGemvDispatchSpec {
    pub(crate) params: QuantGemvMetal4Params,
    pub(crate) grid: MTLSize,
    pub(crate) threadgroup: MTLSize,
}

fn checked_mul_elems_and_bytes(
    label: &str,
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> Result<(usize, usize)> {
    let elems = rows.checked_mul(cols).ok_or_else(|| {
        MetalError::InvalidConfig(format!("{label} element count overflow: {rows} * {cols}"))
    })?;
    let bytes = elems.checked_mul(elem_bytes).ok_or_else(|| {
        MetalError::InvalidConfig(format!(
            "{label} byte length overflow: {elems} * {elem_bytes}"
        ))
    })?;
    Ok((elems, bytes))
}

fn check_buffer_range(
    label: &str,
    actual_elems: usize,
    buf_len_bytes: usize,
    byte_offset: usize,
    required_elems: usize,
    required_bytes: usize,
    elem_bytes: usize,
) -> Result<()> {
    if !byte_offset.is_multiple_of(elem_bytes) {
        return Err(MetalError::InvalidConfig(format!(
            "{label} byte_offset {byte_offset} is not aligned to {elem_bytes}-byte elements"
        )));
    }
    if actual_elems < required_elems {
        return Err(MetalError::BufferSizeMismatch {
            expected: required_bytes,
            actual: actual_elems.saturating_mul(elem_bytes),
        });
    }
    let end_bytes = byte_offset.checked_add(required_bytes).ok_or_else(|| {
        MetalError::InvalidConfig(format!(
            "{label} byte range overflow: offset={byte_offset} + required={required_bytes}"
        ))
    })?;
    if end_bytes > buf_len_bytes {
        return Err(MetalError::BufferSizeMismatch {
            expected: required_bytes,
            actual: buf_len_bytes.saturating_sub(byte_offset),
        });
    }
    Ok(())
}

/// Validate dimensions, buffer byte offsets and capacities, and compute the
/// dispatch geometry for `matmul_{f16,bf16}_metal4`.
///
/// Returns `Ok(None)` when `m == 0 || n == 0` (no output elements exist).
/// When `k == 0` with `m > 0 && n > 0`, returns a valid dispatch spec because
/// `matmul_f16_metal4.metal` explicitly handles `K == 0` (writing `0` when
/// `beta == 0.0`, or `beta * C` when `beta != 0.0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_matmul_dispatch_offsets(
    dtype: Metal4MatmulDtype,
    a_elems: usize,
    a_bytes: usize,
    a_offset: usize,
    b_elems: usize,
    b_bytes: usize,
    b_offset: usize,
    c_elems: usize,
    c_bytes: usize,
    c_offset: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) -> Result<Option<MatmulDispatchSpec>> {
    // `matmul_f16_metal4.metal` uses `metal::dextents<int32_t, 2>` and
    // `static_cast<int>(params.*)` for extents and strides.
    if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4Matmul dimensions exceed i32::MAX: m={m}, n={n}, k={k}"
        )));
    }
    if m == 0 || n == 0 {
        return Ok(None);
    }

    let elem_bytes = dtype.elem_bytes();
    let (mk, mk_bytes) = checked_mul_elems_and_bytes("Metal4Matmul A", m, k, elem_bytes)?;
    let (nk, nk_bytes) = checked_mul_elems_and_bytes("Metal4Matmul B", n, k, elem_bytes)?;
    let (mn, mn_bytes) = checked_mul_elems_and_bytes("Metal4Matmul C", m, n, elem_bytes)?;

    check_buffer_range(
        "Metal4Matmul A",
        a_elems,
        a_bytes,
        a_offset,
        mk,
        mk_bytes,
        elem_bytes,
    )?;
    check_buffer_range(
        "Metal4Matmul B",
        b_elems,
        b_bytes,
        b_offset,
        nk,
        nk_bytes,
        elem_bytes,
    )?;
    check_buffer_range(
        "Metal4Matmul C",
        c_elems,
        c_bytes,
        c_offset,
        mn,
        mn_bytes,
        elem_bytes,
    )?;

    let params = MatmulMetal4Params {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        alpha,
        beta,
    };
    // Grid: width = ceil(N / BN) -> tg_id.x (tile_col), height = ceil(M / BM) -> tg_id.y (tile_row)
    let grid = MTLSize {
        width: n.div_ceil(MATMUL_METAL4_BN),
        height: m.div_ceil(MATMUL_METAL4_BM),
        depth: 1,
    };
    let threadgroup = MTLSize {
        width: MATMUL_METAL4_THREADS_PER_GROUP,
        height: 1,
        depth: 1,
    };

    Ok(Some(MatmulDispatchSpec {
        params,
        grid,
        threadgroup,
    }))
}

/// Validate dimensions, buffer capacities (at offset 0), and compute the
/// dispatch geometry for `matmul_{f16,bf16}_metal4`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_matmul_dispatch(
    dtype: Metal4MatmulDtype,
    a_elems: usize,
    a_bytes: usize,
    b_elems: usize,
    b_bytes: usize,
    c_elems: usize,
    c_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) -> Result<Option<MatmulDispatchSpec>> {
    validate_matmul_dispatch_offsets(
        dtype, a_elems, a_bytes, 0, b_elems, b_bytes, 0, c_elems, c_bytes, 0, m, n, k, alpha, beta,
    )
}

/// Validate dimensions, buffer byte offsets and capacities, and compute the
/// dispatch geometry for `quant_gemv_q{4,8}_metal4`.
///
/// Rejects `group_size == 0`. Returns `Ok(None)` when `m == 0 || n == 0`.
/// When `k == 0` with `m > 0 && n > 0`, returns a valid dispatch spec because
/// `quant_gemv_metal4.metal` zeroes `Y` without reading `X`, `W`, `scales`, or `biases`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_quant_gemv_dispatch_offsets(
    bits: Metal4QuantBits,
    x_elems: usize,
    x_bytes: usize,
    x_offset: usize,
    w_elems: usize,
    w_bytes: usize,
    w_offset: usize,
    scales_elems: usize,
    scales_bytes: usize,
    scales_offset: usize,
    biases_elems: usize,
    biases_bytes: usize,
    biases_offset: usize,
    y_elems: usize,
    y_bytes: usize,
    y_offset: usize,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Option<QuantGemvDispatchSpec>> {
    if group_size == 0 {
        return Err(MetalError::InvalidConfig(
            "Metal4QuantGemv group_size must be non-zero".to_string(),
        ));
    }
    if m > u32::MAX as usize
        || n > u32::MAX as usize
        || k > u32::MAX as usize
        || group_size > u32::MAX as usize
    {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantGemv dimensions exceed u32::MAX: m={m}, n={n}, k={k}, group_size={group_size}"
        )));
    }
    if m == 0 || n == 0 {
        return Ok(None);
    }

    let half_bytes = mem::size_of::<f16>();
    let word_bytes = mem::size_of::<u32>();

    let packed_k = bits.packed_k(k);
    let num_groups = if k == 0 { 0 } else { k.div_ceil(group_size) };

    let (req_x, req_x_bytes) = checked_mul_elems_and_bytes("Metal4QuantGemv X", m, k, half_bytes)?;
    let (req_w, req_w_bytes) =
        checked_mul_elems_and_bytes("Metal4QuantGemv W", n, packed_k, word_bytes)?;
    let (req_sb, req_sb_bytes) =
        checked_mul_elems_and_bytes("Metal4QuantGemv scales/biases", n, num_groups, half_bytes)?;
    let (req_y, req_y_bytes) = checked_mul_elems_and_bytes("Metal4QuantGemv Y", m, n, half_bytes)?;

    // `quant_gemv_metal4.metal` enables vectorized `half4` loads on X whenever `K % 4 == 0`.
    if k > 0 && k.is_multiple_of(4) && !x_offset.is_multiple_of(half_bytes * 4) {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantGemv X byte_offset {x_offset} must be 8-byte aligned when k={k} is a multiple of 4"
        )));
    }

    check_buffer_range(
        "Metal4QuantGemv X",
        x_elems,
        x_bytes,
        x_offset,
        req_x,
        req_x_bytes,
        half_bytes,
    )?;
    check_buffer_range(
        "Metal4QuantGemv W",
        w_elems,
        w_bytes,
        w_offset,
        req_w,
        req_w_bytes,
        word_bytes,
    )?;
    check_buffer_range(
        "Metal4QuantGemv scales",
        scales_elems,
        scales_bytes,
        scales_offset,
        req_sb,
        req_sb_bytes,
        half_bytes,
    )?;
    check_buffer_range(
        "Metal4QuantGemv biases",
        biases_elems,
        biases_bytes,
        biases_offset,
        req_sb,
        req_sb_bytes,
        half_bytes,
    )?;
    check_buffer_range(
        "Metal4QuantGemv Y",
        y_elems,
        y_bytes,
        y_offset,
        req_y,
        req_y_bytes,
        half_bytes,
    )?;

    let params = QuantGemvMetal4Params {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        group_size: group_size as u32,
    };
    // Grid: width = ceil(N / 4) -> tg_id.x (row tile), height = ceil(M / 8) -> tg_id.y (m tile)
    let grid = MTLSize {
        width: n.div_ceil(QGEMV_METAL4_SIMDGROUPS),
        height: m.div_ceil(QGEMV_METAL4_MAX_M_TILE),
        depth: 1,
    };
    let threadgroup = MTLSize {
        width: QGEMV_METAL4_THREADS_PER_GROUP,
        height: 1,
        depth: 1,
    };

    Ok(Some(QuantGemvDispatchSpec {
        params,
        grid,
        threadgroup,
    }))
}

/// Validate dimensions, buffer capacities (at offset 0), and compute the
/// dispatch geometry for `quant_gemv_q{4,8}_metal4`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_quant_gemv_dispatch(
    bits: Metal4QuantBits,
    x_elems: usize,
    x_bytes: usize,
    w_elems: usize,
    w_bytes: usize,
    scales_elems: usize,
    scales_bytes: usize,
    biases_elems: usize,
    biases_bytes: usize,
    y_elems: usize,
    y_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Option<QuantGemvDispatchSpec>> {
    validate_quant_gemv_dispatch_offsets(
        bits,
        x_elems,
        x_bytes,
        0,
        w_elems,
        w_bytes,
        0,
        scales_elems,
        scales_bytes,
        0,
        biases_elems,
        biases_bytes,
        0,
        y_elems,
        y_bytes,
        0,
        m,
        n,
        k,
        group_size,
    )
}

fn require_mpp(ctx: &MetalContext, kernel_name: &str) -> Result<()> {
    if !ctx.supports_mpp() {
        return Err(MetalError::InvalidConfig(format!(
            "Metal 4 / MPP kernel '{kernel_name}' is unavailable on device '{}' \
             (requires Apple M5+ / NAX, macOS 26.2+, and a Metal 4 build)",
            ctx.properties().name,
        )));
    }
    Ok(())
}

/// Metal 4.0 / MPP NAX-accelerated FP16 or BF16 matmul dispatcher.
///
/// Computes `C = alpha * A @ B^T + beta * C` where:
/// - `A`: `[M, K]` row-major
/// - `B`: `[N, K]` row-major (transposed on read)
/// - `C`: `[M, N]` row-major (never read when `beta == 0.0`)
///
/// Holds the compiled compute pipeline directly so dispatches perform zero
/// mutex locks or cache lookups.
pub struct Metal4Matmul {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dtype: Metal4MatmulDtype,
}

impl Metal4Matmul {
    /// Create a dispatcher for `dtype`, eagerly compiling the Metal 4 pipeline.
    ///
    /// Returns an error if [`MetalContext::supports_mpp`] is `false`.
    pub fn new(ctx: Arc<MetalContext>, dtype: Metal4MatmulDtype) -> Result<Self> {
        let kernel_name = dtype.kernel_name();
        require_mpp(&ctx, kernel_name)?;
        let pipeline = {
            let mut cache = ctx.pipeline_cache_mut();
            cache.get_or_create_metal4_pipeline(ctx.device(), kernel_name, &HashMap::new())?
        };
        Ok(Self { pipeline, dtype })
    }

    /// Element type this dispatcher was compiled for.
    #[inline]
    pub const fn dtype(&self) -> Metal4MatmulDtype {
        self.dtype
    }

    /// Encode `C = alpha * A @ B^T + beta * C` for `f16` buffers into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_f16(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &MetalBuffer<f16>,
        b: &MetalBuffer<f16>,
        c: &MetalBuffer<f16>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if self.dtype != Metal4MatmulDtype::F16 {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4Matmul configured for {:?}, cannot dispatch F16 buffers",
                self.dtype
            )));
        }
        self.encode_buffers(
            batch,
            a.metal_buffer(),
            0,
            a.len(),
            b.metal_buffer(),
            0,
            b.len(),
            c.metal_buffer(),
            0,
            c.len(),
            m,
            n,
            k,
            alpha,
            beta,
        )
    }

    /// Encode `C = alpha * A @ B^T + beta * C` for `bf16` buffers into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_bf16(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &MetalBuffer<bf16>,
        b: &MetalBuffer<bf16>,
        c: &MetalBuffer<bf16>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if self.dtype != Metal4MatmulDtype::Bf16 {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4Matmul configured for {:?}, cannot dispatch Bf16 buffers",
                self.dtype
            )));
        }
        self.encode_buffers(
            batch,
            a.metal_buffer(),
            0,
            a.len(),
            b.metal_buffer(),
            0,
            b.len(),
            c.metal_buffer(),
            0,
            c.len(),
            m,
            n,
            k,
            alpha,
            beta,
        )
    }

    /// Encode `C = alpha * A @ B^T + beta * C` using raw Metal buffers and
    /// explicit byte offsets into `batch`.
    ///
    /// Each `*_byte_offset` is validated with checked arithmetic against
    /// `buf.length()`, element alignment, and `*_elems`.
    ///
    /// # Safety
    /// - Buffers must hold valid elements matching `dtype` (uninitialized/NaN
    ///   `c` is allowed only when `beta == 0.0`).
    /// - `a`/`b` must not alias `c` in a way that violates shader read/write
    ///   semantics (disjoint ranges inside one buffer are valid).
    /// - Callers must keep the backing buffers valid and synchronized until the
    ///   command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn queue_raw_buffers(
        &self,
        batch: &mut BatchedCommandBuffer,
        dtype: Metal4MatmulDtype,
        a: &ProtocolObject<dyn MTLBuffer>,
        a_byte_offset: usize,
        a_elems: usize,
        b: &ProtocolObject<dyn MTLBuffer>,
        b_byte_offset: usize,
        b_elems: usize,
        c: &ProtocolObject<dyn MTLBuffer>,
        c_byte_offset: usize,
        c_elems: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if dtype != self.dtype {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4Matmul configured for {:?}, cannot dispatch {dtype:?} raw buffers",
                self.dtype
            )));
        }
        self.encode_buffers(
            batch,
            a,
            a_byte_offset,
            a_elems,
            b,
            b_byte_offset,
            b_elems,
            c,
            c_byte_offset,
            c_elems,
            m,
            n,
            k,
            alpha,
            beta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_raw_buffers_on_encoder(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        dtype: Metal4MatmulDtype,
        a: &ProtocolObject<dyn MTLBuffer>,
        a_byte_offset: usize,
        a_elems: usize,
        b: &ProtocolObject<dyn MTLBuffer>,
        b_byte_offset: usize,
        b_elems: usize,
        c: &ProtocolObject<dyn MTLBuffer>,
        c_byte_offset: usize,
        c_elems: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<bool> {
        if dtype != self.dtype {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4Matmul configured for {:?}, cannot dispatch {dtype:?} raw buffers",
                self.dtype
            )));
        }
        let Some(spec) = validate_matmul_dispatch_offsets(
            self.dtype,
            a_elems,
            a.length(),
            a_byte_offset,
            b_elems,
            b.length(),
            b_byte_offset,
            c_elems,
            c.length(),
            c_byte_offset,
            m,
            n,
            k,
            alpha,
            beta,
        )?
        else {
            return Ok(false);
        };

        encoder.setComputePipelineState(&self.pipeline);

        // SAFETY:
        // - Buffer indices 0..=3 match `matmul_{f16,bf16}_metal4` in `metal4/matmul_f16_metal4.metal`.
        // - Buffer byte offsets, alignments, and capacities were verified by `validate_matmul_dispatch_offsets`.
        // - `spec.params` is `#[repr(C)]` and layout-checked via `msl_layout!`; Metal copies its bytes.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), a_byte_offset, 0);
            encoder.setBuffer_offset_atIndex(Some(b), b_byte_offset, 1);
            encoder.setBuffer_offset_atIndex(Some(c), c_byte_offset, 2);
            let params_ptr = NonNull::from(&spec.params).cast();
            encoder.setBytes_length_atIndex(params_ptr, mem::size_of::<MatmulMetal4Params>(), 3);
        }

        encoder.dispatchThreadgroups_threadsPerThreadgroup(spec.grid, spec.threadgroup);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_buffers(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        a_byte_offset: usize,
        a_elems: usize,
        b: &ProtocolObject<dyn MTLBuffer>,
        b_byte_offset: usize,
        b_elems: usize,
        c: &ProtocolObject<dyn MTLBuffer>,
        c_byte_offset: usize,
        c_elems: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let encoder = batch.encoder_mut()?;
        // SAFETY: `encode_buffers` is only called from typed wrappers or `unsafe fn queue_raw_buffers`.
        let dispatched = unsafe {
            self.encode_raw_buffers_on_encoder(
                encoder,
                self.dtype,
                a,
                a_byte_offset,
                a_elems,
                b,
                b_byte_offset,
                b_elems,
                c,
                c_byte_offset,
                c_elems,
                m,
                n,
                k,
                alpha,
                beta,
            )?
        };
        if dispatched {
            batch.add_dispatch();
        }
        Ok(())
    }
}

fn require_metal4_lib(ctx: &MetalContext, kernel_name: &str) -> Result<()> {
    if !ctx.supports_metal4() {
        return Err(MetalError::InvalidConfig(format!(
            "Metal 4 kernel '{kernel_name}' is unavailable on device '{}' \
             (requires MTLGPUFamily::Metal4 and a Metal 4 build)",
            ctx.properties().name,
        )));
    }
    if ctx.pipeline_cache().metal4_library().is_none() {
        return Err(MetalError::InvalidConfig(format!(
            "Metal 4 kernel '{kernel_name}' is unavailable on device '{}' \
             (Metal 4 library not loaded)",
            ctx.properties().name,
        )));
    }
    Ok(())
}

// Must match `struct QuantMatmulMetal4Params` in `metal4/quant_matmul_nax_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct QuantMatmulMetal4Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) b_stride_elems: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

crate::msl_layout::msl_layout!(QuantMatmulMetal4Params, size = 24, {
    m: 0,
    n: 4,
    k: 8,
    b_stride_elems: 12,
    alpha: 16,
    beta: 20,
});

/// Weight format supported by [`Metal4QuantMatmul`] (`quant_matmul_nax_metal4.metal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4QuantMatmulFormat {
    /// Unsigned 4-bit integers (`uint4b_format`, MSL 4.0+).
    U4,
    /// Signed 4-bit integers (`int4b_format`, MSL 4.0+).
    I4,
    /// Unsigned 2-bit integers (`uint2b_format`, MSL 4.1+).
    U2,
    /// Signed 2-bit integers (`int2b_format`, MSL 4.1+).
    I2,
    /// MXFP4 E2M1 with blockwise UE8M0 scale plane (`K % 32 == 0`, 128B row stride, MSL 4.1+).
    MxFp4,
    /// FP8 E4M3 (`metal_fp8_e4m3_format`, left=`half` only, MSL 4.1+).
    Fp8E4M3,
    /// FP8 E5M2 (`metal_fp8_e5m2_format`, left=`half` only, MSL 4.1+).
    Fp8E5M2,
}

impl Metal4QuantMatmulFormat {
    /// Bits per packed weight element.
    #[inline]
    pub const fn bits_per_elem(self) -> usize {
        match self {
            Self::U4 | Self::I4 | Self::MxFp4 => 4,
            Self::U2 | Self::I2 => 2,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 8,
        }
    }

    /// Whether this format requires MSL 4.1 (`air64-apple-macos27.0`).
    #[inline]
    pub const fn requires_metal4_1(self) -> bool {
        !matches!(self, Self::U4 | Self::I4)
    }

    /// Whether this format carries a separate UE8M0 blockwise scale plane.
    #[inline]
    pub const fn has_scale_plane(self) -> bool {
        matches!(self, Self::MxFp4)
    }

    /// Whether `dtype` is supported as the left operand / output type per
    /// Apple's `MPPTensorOpsMatMul2d` type rules.
    #[inline]
    pub const fn supports_dtype(self, dtype: Metal4MatmulDtype) -> bool {
        match self {
            Self::MxFp4 | Self::Fp8E4M3 | Self::Fp8E5M2 => {
                matches!(dtype, Metal4MatmulDtype::F16)
            }
            Self::U4 | Self::I4 | Self::U2 | Self::I2 => true,
        }
    }

    /// Metal 4 shader entry-point name for `(self, dtype)`, or `None` if the
    /// combination is unsupported by MPP `matmul2d`.
    #[inline]
    pub const fn kernel_name(self, dtype: Metal4MatmulDtype) -> Option<&'static str> {
        match (self, dtype) {
            (Self::U4, Metal4MatmulDtype::F16) => Some("quant_matmul_u4_f16_metal4"),
            (Self::I4, Metal4MatmulDtype::F16) => Some("quant_matmul_i4_f16_metal4"),
            (Self::U4, Metal4MatmulDtype::Bf16) => Some("quant_matmul_u4_bf16_metal4"),
            (Self::I4, Metal4MatmulDtype::Bf16) => Some("quant_matmul_i4_bf16_metal4"),
            (Self::U2, Metal4MatmulDtype::F16) => Some("quant_matmul_u2_f16_metal4"),
            (Self::I2, Metal4MatmulDtype::F16) => Some("quant_matmul_i2_f16_metal4"),
            (Self::U2, Metal4MatmulDtype::Bf16) => Some("quant_matmul_u2_bf16_metal4"),
            (Self::I2, Metal4MatmulDtype::Bf16) => Some("quant_matmul_i2_bf16_metal4"),
            (Self::MxFp4, Metal4MatmulDtype::F16) => Some("quant_matmul_mxfp4_f16_metal4"),
            (Self::Fp8E4M3, Metal4MatmulDtype::F16) => Some("quant_matmul_fp8_e4m3_f16_metal4"),
            (Self::Fp8E5M2, Metal4MatmulDtype::F16) => Some("quant_matmul_fp8_e5m2_f16_metal4"),
            (Self::MxFp4 | Self::Fp8E4M3 | Self::Fp8E5M2, Metal4MatmulDtype::Bf16) => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct QuantMatmulDispatchSpec {
    pub(crate) params: QuantMatmulMetal4Params,
    pub(crate) grid: MTLSize,
    pub(crate) threadgroup: MTLSize,
}

/// Validate dimensions, MPP alignment invariants, and buffer capacities for
/// `quant_matmul_*_metal4`.
///
/// Enforces:
/// - `format.supports_dtype(dtype)` (FP4/FP8 require `F16`, NOT `Bf16`)
/// - `k > 0 && k % 32 == 0` for sub-byte / MXFP4 formats
/// - `b_stride_elems >= k`, `(b_stride_elems * bits) % 8 == 0`
/// - `(b_stride_elems * bits / 8) % 128 == 0` for MXFP4 multiplane scales
/// - Buffer byte capacities cover `A`, `B`, optional `B_scales`, and `C`
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_quant_matmul_dispatch(
    format: Metal4QuantMatmulFormat,
    dtype: Metal4MatmulDtype,
    a_bytes: usize,
    b_bytes: usize,
    b_scales_bytes: Option<usize>,
    c_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    b_stride_elems: usize,
    alpha: f32,
    beta: f32,
) -> Result<Option<QuantMatmulDispatchSpec>> {
    if !format.supports_dtype(dtype) {
        return Err(MetalError::UnsupportedDtype(format!(
            "Metal4QuantMatmul format {format:?} does not support left/output dtype {dtype:?}"
        )));
    }
    if m > i32::MAX as usize
        || n > i32::MAX as usize
        || k > i32::MAX as usize
        || b_stride_elems > i32::MAX as usize
    {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantMatmul dimensions exceed i32::MAX: m={m}, n={n}, k={k}, b_stride_elems={b_stride_elems}"
        )));
    }
    if m == 0 || n == 0 {
        return Ok(None);
    }
    if k == 0 {
        return Err(MetalError::InvalidConfig(
            "Metal4QuantMatmul requires k > 0".to_string(),
        ));
    }
    let bits = format.bits_per_elem();
    if bits < 8 && !k.is_multiple_of(32) {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantMatmul sub-byte format {format:?} requires k % 32 == 0 (got k={k})"
        )));
    }
    if b_stride_elems < k {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantMatmul b_stride_elems ({b_stride_elems}) must be >= k ({k})"
        )));
    }
    if !(b_stride_elems * bits).is_multiple_of(8) {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantMatmul b_stride_elems ({b_stride_elems}) is not byte-aligned for {bits}-bit elements"
        )));
    }
    let b_row_bytes = (b_stride_elems * bits) / 8;
    if format.has_scale_plane() && !b_row_bytes.is_multiple_of(128) {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantMatmul MXFP4 requires 128-byte aligned row stride (got {b_row_bytes} bytes for b_stride_elems={b_stride_elems})"
        )));
    }
    if format.has_scale_plane() && !b_stride_elems.is_multiple_of(32) {
        return Err(MetalError::InvalidConfig(format!(
            "Metal4QuantMatmul MXFP4 requires b_stride_elems % 32 == 0 (got {b_stride_elems})"
        )));
    }

    let elem_bytes = dtype.elem_bytes();
    let (_, req_a_bytes) = checked_mul_elems_and_bytes("Metal4QuantMatmul A", m, k, elem_bytes)?;
    let (_, req_b_bytes) = checked_mul_elems_and_bytes("Metal4QuantMatmul B", n, 1, b_row_bytes)?;
    let (_, req_c_bytes) = checked_mul_elems_and_bytes("Metal4QuantMatmul C", m, n, elem_bytes)?;

    if a_bytes < req_a_bytes {
        return Err(MetalError::BufferSizeMismatch {
            expected: req_a_bytes,
            actual: a_bytes,
        });
    }
    if b_bytes < req_b_bytes {
        return Err(MetalError::BufferSizeMismatch {
            expected: req_b_bytes,
            actual: b_bytes,
        });
    }
    if c_bytes < req_c_bytes {
        return Err(MetalError::BufferSizeMismatch {
            expected: req_c_bytes,
            actual: c_bytes,
        });
    }
    if format.has_scale_plane() {
        let scale_row_bytes = b_stride_elems / 32;
        let (_, req_s_bytes) =
            checked_mul_elems_and_bytes("Metal4QuantMatmul B_scales", n, 1, scale_row_bytes)?;
        let actual_s = b_scales_bytes.ok_or_else(|| {
            MetalError::InvalidConfig(format!(
                "Metal4QuantMatmul format {format:?} requires a UE8M0 scale plane buffer"
            ))
        })?;
        if actual_s < req_s_bytes {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_s_bytes,
                actual: actual_s,
            });
        }
    }

    let params = QuantMatmulMetal4Params {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        b_stride_elems: b_stride_elems as u32,
        alpha,
        beta,
    };
    let grid = MTLSize {
        width: n.div_ceil(MATMUL_METAL4_BN),
        height: m.div_ceil(MATMUL_METAL4_BM),
        depth: 1,
    };
    let threadgroup = MTLSize {
        width: MATMUL_METAL4_THREADS_PER_GROUP,
        height: 1,
        depth: 1,
    };
    Ok(Some(QuantMatmulDispatchSpec {
        params,
        grid,
        threadgroup,
    }))
}

/// Metal 4.0 / 4.1 MPP NAX-accelerated quantized prefill matmul dispatcher.
///
/// Computes `C = alpha * A @ B^T + beta * C` using native
/// `mpp::tensor_ops::matmul2d` over `64 × 64` tiles (4 simdgroups, 128 threads):
/// - MSL 4.0+: `U4`, `I4` (`F16` and `Bf16`)
/// - MSL 4.1+: `U2`, `I2` (`F16` and `Bf16`), `MxFp4` (`F16` + UE8M0 plane),
///   `Fp8E4M3` (`F16`), `Fp8E5M2` (`F16`)
pub struct Metal4QuantMatmul {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    format: Metal4QuantMatmulFormat,
    dtype: Metal4MatmulDtype,
}

impl Metal4QuantMatmul {
    /// Create a dispatcher for `(format, dtype)`, eagerly compiling the Metal 4
    /// cooperative-tensor pipeline.
    pub fn new(
        ctx: Arc<MetalContext>,
        format: Metal4QuantMatmulFormat,
        dtype: Metal4MatmulDtype,
    ) -> Result<Self> {
        let kernel_name = format.kernel_name(dtype).ok_or_else(|| {
            MetalError::UnsupportedDtype(format!(
                "Metal4QuantMatmul format {format:?} does not support dtype {dtype:?}"
            ))
        })?;
        if format.requires_metal4_1() && !cfg!(has_metal4_1) {
            return Err(MetalError::InvalidConfig(format!(
                "Metal 4.1 kernel '{kernel_name}' requires a build with cfg(has_metal4_1) (macOS 27.0+ / -std=metal4.1)"
            )));
        }
        require_metal4_lib(&ctx, kernel_name)?;
        let pipeline = {
            let mut cache = ctx.pipeline_cache_mut();
            cache.get_or_create_metal4_pipeline(ctx.device(), kernel_name, &HashMap::new())?
        };
        Ok(Self {
            pipeline,
            format,
            dtype,
        })
    }

    /// Packed weight format this dispatcher was compiled for.
    #[inline]
    pub const fn format(&self) -> Metal4QuantMatmulFormat {
        self.format
    }

    /// Activation/output dtype this dispatcher was compiled for.
    #[inline]
    pub const fn dtype(&self) -> Metal4MatmulDtype {
        self.dtype
    }

    /// Encode a single-plane quantized matmul (`U4`, `I4`, `U2`, `I2`, `Fp8E4M3`,
    /// `Fp8E5M2`) into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_singleplane(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        b: &ProtocolObject<dyn MTLBuffer>,
        c: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if self.format.has_scale_plane() {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4QuantMatmul format {:?} requires queue_mxfp4 with a scale plane",
                self.format
            )));
        }
        let Some(spec) = validate_quant_matmul_dispatch(
            self.format,
            self.dtype,
            a.length(),
            b.length(),
            None,
            c.length(),
            m,
            n,
            k,
            b_stride_elems,
            alpha,
            beta,
        )?
        else {
            return Ok(());
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: buffer indices 0..=3 match `quant_matmul_singleplane_impl` kernels.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(b), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(c), 0, 2);
            let params_ptr = NonNull::from(&spec.params).cast();
            encoder.setBytes_length_atIndex(
                params_ptr,
                mem::size_of::<QuantMatmulMetal4Params>(),
                3,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(spec.grid, spec.threadgroup);
        batch.add_dispatch();
        Ok(())
    }

    /// Encode a multiplane MXFP4 (`E2M1` + `UE8M0` scale plane) matmul over
    /// untyped `&ProtocolObject<dyn MTLBuffer>` handles with byte offsets.
    ///
    /// # Safety
    /// - `a` and `c` must contain valid `half` elements (`c` may be
    ///   uninitialized only when `beta == 0.0`).
    /// - `b_data` must hold packed E2M1 nibbles (`[N, b_stride_elems / 2]`) and
    ///   `b_scales` must hold UE8M0 scale bytes aligned to 32-element blocks.
    /// - Buffers must not alias destructively and must stay alive until the
    ///   command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn queue_mxfp4_raw_buffers(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        a_byte_offset: usize,
        b_data: &ProtocolObject<dyn MTLBuffer>,
        b_data_byte_offset: usize,
        b_scales: &ProtocolObject<dyn MTLBuffer>,
        b_scales_byte_offset: usize,
        c: &ProtocolObject<dyn MTLBuffer>,
        c_byte_offset: usize,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if self.format != Metal4QuantMatmulFormat::MxFp4 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4QuantMatmul configured for {:?}, cannot call queue_mxfp4_raw_buffers",
                self.format
            )));
        }
        let a_avail = a.length().checked_sub(a_byte_offset).ok_or_else(|| {
            MetalError::InvalidConfig("MXFP4 raw A byte offset exceeds buffer length".into())
        })?;
        let b_data_avail = b_data
            .length()
            .checked_sub(b_data_byte_offset)
            .ok_or_else(|| {
                MetalError::InvalidConfig(
                    "MXFP4 raw B data byte offset exceeds buffer length".into(),
                )
            })?;
        let b_scales_avail = b_scales
            .length()
            .checked_sub(b_scales_byte_offset)
            .ok_or_else(|| {
                MetalError::InvalidConfig(
                    "MXFP4 raw B scales byte offset exceeds buffer length".into(),
                )
            })?;
        let c_avail = c.length().checked_sub(c_byte_offset).ok_or_else(|| {
            MetalError::InvalidConfig("MXFP4 raw C byte offset exceeds buffer length".into())
        })?;
        let Some(spec) = validate_quant_matmul_dispatch(
            self.format,
            self.dtype,
            a_avail,
            b_data_avail,
            Some(b_scales_avail),
            c_avail,
            m,
            n,
            k,
            b_stride_elems,
            alpha,
            beta,
        )?
        else {
            return Ok(());
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: buffer indices 0..=4 match `quant_matmul_mxfp4_f16_metal4`, and
        // offsets/lengths were validated above.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), a_byte_offset, 0);
            encoder.setBuffer_offset_atIndex(Some(b_data), b_data_byte_offset, 1);
            encoder.setBuffer_offset_atIndex(Some(b_scales), b_scales_byte_offset, 2);
            encoder.setBuffer_offset_atIndex(Some(c), c_byte_offset, 3);
            let params_ptr = NonNull::from(&spec.params).cast();
            encoder.setBytes_length_atIndex(
                params_ptr,
                mem::size_of::<QuantMatmulMetal4Params>(),
                4,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(spec.grid, spec.threadgroup);
        batch.add_dispatch();
        Ok(())
    }

    /// Encode a multiplane MXFP4 (`E2M1` + `UE8M0` scale plane) matmul into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_mxfp4(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &MetalBuffer<f16>,
        b_data: &MetalBuffer<u8>,
        b_scales: &MetalBuffer<u8>,
        c: &MetalBuffer<f16>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if self.format != Metal4QuantMatmulFormat::MxFp4 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4QuantMatmul configured for {:?}, cannot call queue_mxfp4",
                self.format
            )));
        }
        let Some(spec) = validate_quant_matmul_dispatch(
            self.format,
            self.dtype,
            a.metal_buffer().length(),
            b_data.metal_buffer().length(),
            Some(b_scales.metal_buffer().length()),
            c.metal_buffer().length(),
            m,
            n,
            k,
            b_stride_elems,
            alpha,
            beta,
        )?
        else {
            return Ok(());
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: buffer indices 0..=4 match `quant_matmul_mxfp4_f16_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a.metal_buffer()), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(b_data.metal_buffer()), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(b_scales.metal_buffer()), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(c.metal_buffer()), 0, 3);
            let params_ptr = NonNull::from(&spec.params).cast();
            encoder.setBytes_length_atIndex(
                params_ptr,
                mem::size_of::<QuantMatmulMetal4Params>(),
                4,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(spec.grid, spec.threadgroup);
        batch.add_dispatch();
        Ok(())
    }
}

/// Metal 4.0+ affine 4-bit or 8-bit quantized decode GEMV dispatcher (`F16` or `Bf16`).
///
/// Computes `Y = X @ dequant(W)^T` with `dequant(w_q) = float(w_q) * float(scale) + float(bias)`:
/// - `X`:      `[M, K]` row-major `T`
/// - `W`:      `[N, ceil(K / weights_per_word)]` row-major packed `u32`
/// - `scales`: `[N, ceil(K / group_size)]` row-major `T`
/// - `biases`: `[N, ceil(K / group_size)]` row-major `T`
/// - `Y`:      `[M, N]` row-major `T`
///
/// Uses zero threadgroup shared memory and holds the compiled compute pipeline
/// directly for lock-free encoding.
pub struct Metal4QuantGemv {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bits: Metal4QuantBits,
    dtype: Metal4QuantDtype,
}

impl Metal4QuantGemv {
    /// Create an `F16` dispatcher for `bits`, eagerly compiling the Metal 4 pipeline.
    ///
    /// Returns an error if [`MetalContext::supports_mpp`] is `false`.
    pub fn new(ctx: Arc<MetalContext>, bits: Metal4QuantBits) -> Result<Self> {
        Self::new_with_dtype(ctx, bits, Metal4QuantDtype::F16)
    }

    /// Create a dispatcher for `(bits, dtype)`, eagerly compiling the Metal 4 pipeline.
    ///
    /// Returns an error if [`MetalContext::supports_mpp`] is `false`.
    pub fn new_with_dtype(
        ctx: Arc<MetalContext>,
        bits: Metal4QuantBits,
        dtype: Metal4QuantDtype,
    ) -> Result<Self> {
        let kernel_name = dtype.kernel_name(bits);
        require_mpp(&ctx, kernel_name)?;
        let pipeline = {
            let mut cache = ctx.pipeline_cache_mut();
            cache.get_or_create_metal4_pipeline(ctx.device(), kernel_name, &HashMap::new())?
        };
        Ok(Self {
            pipeline,
            bits,
            dtype,
        })
    }

    /// Quantization width this dispatcher was compiled for.
    #[inline]
    pub const fn quant_bits(&self) -> Metal4QuantBits {
        self.bits
    }

    /// Activation/scale/bias/output element type this dispatcher was compiled for.
    #[inline]
    pub const fn dtype(&self) -> Metal4QuantDtype {
        self.dtype
    }

    /// Encode `Y = X @ dequant(W)^T` for `f16` buffers into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_gemv(
        &self,
        batch: &mut BatchedCommandBuffer,
        x: &MetalBuffer<f16>,
        w: &MetalBuffer<u32>,
        scales: &MetalBuffer<f16>,
        biases: &MetalBuffer<f16>,
        y: &MetalBuffer<f16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        if self.dtype != Metal4QuantDtype::F16 {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4QuantGemv configured for {:?}, cannot dispatch F16 buffers",
                self.dtype
            )));
        }
        self.encode_gemv_buffers(
            batch,
            x.metal_buffer(),
            0,
            x.len(),
            w.metal_buffer(),
            0,
            w.len(),
            scales.metal_buffer(),
            0,
            scales.len(),
            biases.metal_buffer(),
            0,
            biases.len(),
            y.metal_buffer(),
            0,
            y.len(),
            m,
            n,
            k,
            group_size,
        )
    }

    /// Encode `Y = X @ dequant(W)^T` for `bf16` buffers into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_gemv_bf16(
        &self,
        batch: &mut BatchedCommandBuffer,
        x: &MetalBuffer<bf16>,
        w: &MetalBuffer<u32>,
        scales: &MetalBuffer<bf16>,
        biases: &MetalBuffer<bf16>,
        y: &MetalBuffer<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        if self.dtype != Metal4QuantDtype::Bf16 {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4QuantGemv configured for {:?}, cannot dispatch Bf16 buffers",
                self.dtype
            )));
        }
        self.encode_gemv_buffers(
            batch,
            x.metal_buffer(),
            0,
            x.len(),
            w.metal_buffer(),
            0,
            w.len(),
            scales.metal_buffer(),
            0,
            scales.len(),
            biases.metal_buffer(),
            0,
            biases.len(),
            y.metal_buffer(),
            0,
            y.len(),
            m,
            n,
            k,
            group_size,
        )
    }

    /// Encode `Y = X @ dequant(W)^T` using raw Metal buffers and explicit byte
    /// offsets into `batch`.
    ///
    /// Each `*_byte_offset` is validated with checked arithmetic against
    /// `buf.length()`, element alignment (including 8-byte `half4` alignment
    /// on `x` when `k > 0 && k % 4 == 0`), and `*_elems`.
    ///
    /// # Safety
    /// - `x`, `scales`, `biases`, and `y` must hold valid `f16` elements and
    ///   `w` must hold valid packed `u32` weights matching `bits`.
    /// - Output range in `y` must not overlap input ranges.
    /// - Callers must keep the backing buffers valid and synchronized until the
    ///   command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn queue_gemv_raw_buffers(
        &self,
        batch: &mut BatchedCommandBuffer,
        bits: Metal4QuantBits,
        x: &ProtocolObject<dyn MTLBuffer>,
        x_byte_offset: usize,
        x_elems: usize,
        w: &ProtocolObject<dyn MTLBuffer>,
        w_byte_offset: usize,
        w_elems: usize,
        scales: &ProtocolObject<dyn MTLBuffer>,
        scales_byte_offset: usize,
        scales_elems: usize,
        biases: &ProtocolObject<dyn MTLBuffer>,
        biases_byte_offset: usize,
        biases_elems: usize,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_byte_offset: usize,
        y_elems: usize,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        if bits != self.bits {
            return Err(MetalError::UnsupportedDtype(format!(
                "Metal4QuantGemv configured for {:?}, cannot dispatch {bits:?} raw buffers",
                self.bits
            )));
        }
        self.encode_gemv_buffers(
            batch,
            x,
            x_byte_offset,
            x_elems,
            w,
            w_byte_offset,
            w_elems,
            scales,
            scales_byte_offset,
            scales_elems,
            biases,
            biases_byte_offset,
            biases_elems,
            y,
            y_byte_offset,
            y_elems,
            m,
            n,
            k,
            group_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_buffers(
        &self,
        batch: &mut BatchedCommandBuffer,
        x: &ProtocolObject<dyn MTLBuffer>,
        x_byte_offset: usize,
        x_elems: usize,
        w: &ProtocolObject<dyn MTLBuffer>,
        w_byte_offset: usize,
        w_elems: usize,
        scales: &ProtocolObject<dyn MTLBuffer>,
        scales_byte_offset: usize,
        scales_elems: usize,
        biases: &ProtocolObject<dyn MTLBuffer>,
        biases_byte_offset: usize,
        biases_elems: usize,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_byte_offset: usize,
        y_elems: usize,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let Some(spec) = validate_quant_gemv_dispatch_offsets(
            self.bits,
            x_elems,
            x.length(),
            x_byte_offset,
            w_elems,
            w.length(),
            w_byte_offset,
            scales_elems,
            scales.length(),
            scales_byte_offset,
            biases_elems,
            biases.length(),
            biases_byte_offset,
            y_elems,
            y.length(),
            y_byte_offset,
            m,
            n,
            k,
            group_size,
        )?
        else {
            return Ok(());
        };

        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.pipeline);

        // SAFETY:
        // - Buffer indices 0..=5 match `quant_gemv_q{4,8}_metal4` in `metal4/quant_gemv_metal4.metal`.
        // - Buffer byte offsets, alignments, and capacities were verified by `validate_quant_gemv_dispatch_offsets`.
        // - `spec.params` is `#[repr(C)]` and layout-checked via `msl_layout!`; Metal copies its bytes.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x), x_byte_offset, 0);
            encoder.setBuffer_offset_atIndex(Some(w), w_byte_offset, 1);
            encoder.setBuffer_offset_atIndex(Some(scales), scales_byte_offset, 2);
            encoder.setBuffer_offset_atIndex(Some(biases), biases_byte_offset, 3);
            encoder.setBuffer_offset_atIndex(Some(y), y_byte_offset, 4);
            let params_ptr = NonNull::from(&spec.params).cast();
            encoder.setBytes_length_atIndex(params_ptr, mem::size_of::<QuantGemvMetal4Params>(), 5);
        }

        encoder.dispatchThreadgroups_threadsPerThreadgroup(spec.grid, spec.threadgroup);
        batch.add_dispatch();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(has_metal4)]
    use crate::buffer::BufferUsage;

    // ---------------------------------------------------------------------
    // Pure CPU validation tests (always run, no GPU required)
    // ---------------------------------------------------------------------

    #[test]
    fn param_struct_layouts_match_msl() {
        assert_eq!(mem::size_of::<MatmulMetal4Params>(), 20);
        assert_eq!(mem::offset_of!(MatmulMetal4Params, m), 0);
        assert_eq!(mem::offset_of!(MatmulMetal4Params, n), 4);
        assert_eq!(mem::offset_of!(MatmulMetal4Params, k), 8);
        assert_eq!(mem::offset_of!(MatmulMetal4Params, alpha), 12);
        assert_eq!(mem::offset_of!(MatmulMetal4Params, beta), 16);

        assert_eq!(mem::size_of::<QuantGemvMetal4Params>(), 16);
        assert_eq!(mem::offset_of!(QuantGemvMetal4Params, m), 0);
        assert_eq!(mem::offset_of!(QuantGemvMetal4Params, n), 4);
        assert_eq!(mem::offset_of!(QuantGemvMetal4Params, k), 8);
        assert_eq!(mem::offset_of!(QuantGemvMetal4Params, group_size), 12);
    }

    #[test]
    fn enum_mappings_match_shaders() {
        assert_eq!(Metal4MatmulDtype::F16.kernel_name(), "matmul_f16_metal4");
        assert_eq!(Metal4MatmulDtype::Bf16.kernel_name(), "matmul_bf16_metal4");
        assert_eq!(Metal4MatmulDtype::F16.elem_bytes(), 2);
        assert_eq!(Metal4MatmulDtype::Bf16.elem_bytes(), 2);

        assert_eq!(Metal4QuantBits::Q4.kernel_name(), "quant_gemv_q4_metal4");
        assert_eq!(Metal4QuantBits::Q8.kernel_name(), "quant_gemv_q8_metal4");
        assert_eq!(
            Metal4QuantDtype::Bf16.kernel_name(Metal4QuantBits::Q4),
            "quant_gemv_q4_bf16_metal4"
        );
        assert_eq!(
            Metal4QuantDtype::Bf16.kernel_name(Metal4QuantBits::Q8),
            "quant_gemv_q8_bf16_metal4"
        );
        assert_eq!(Metal4QuantDtype::F16.elem_bytes(), 2);
        assert_eq!(Metal4QuantDtype::Bf16.elem_bytes(), 2);
        assert_eq!(Metal4QuantBits::Q4.bits(), 4);
        assert_eq!(Metal4QuantBits::Q8.bits(), 8);
        assert_eq!(Metal4QuantBits::Q4.weights_per_word(), 8);
        assert_eq!(Metal4QuantBits::Q8.weights_per_word(), 4);

        assert_eq!(Metal4QuantBits::Q4.packed_k(0), 0);
        assert_eq!(Metal4QuantBits::Q4.packed_k(1), 1);
        assert_eq!(Metal4QuantBits::Q4.packed_k(8), 1);
        assert_eq!(Metal4QuantBits::Q4.packed_k(9), 2);
        assert_eq!(Metal4QuantBits::Q4.packed_k(19), 3);

        assert_eq!(Metal4QuantBits::Q8.packed_k(0), 0);
        assert_eq!(Metal4QuantBits::Q8.packed_k(1), 1);
        assert_eq!(Metal4QuantBits::Q8.packed_k(4), 1);
        assert_eq!(Metal4QuantBits::Q8.packed_k(5), 2);
        assert_eq!(Metal4QuantBits::Q8.packed_k(19), 5);
    }

    #[test]
    fn matmul_validation_and_grid_math() {
        // Zero M or N skips dispatch cleanly.
        assert!(
            validate_matmul_dispatch(
                Metal4MatmulDtype::F16,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                64,
                32,
                1.0,
                0.0
            )
            .unwrap()
            .is_none()
        );
        assert!(
            validate_matmul_dispatch(
                Metal4MatmulDtype::Bf16,
                0,
                0,
                0,
                0,
                0,
                0,
                64,
                0,
                32,
                1.0,
                0.0
            )
            .unwrap()
            .is_none()
        );

        // K == 0 with M, N > 0 still dispatches so shader applies beta*C / zeroes C.
        let k0 = validate_matmul_dispatch(
            Metal4MatmulDtype::F16,
            0,
            16,
            0,
            16,
            65 * 65,
            65 * 65 * 2,
            65,
            65,
            0,
            1.0,
            0.0,
        )
        .unwrap()
        .expect("k == 0 with non-zero M,N must produce a dispatch spec");
        assert_eq!(k0.grid.width, 2);
        assert_eq!(k0.grid.height, 2);
        assert_eq!(k0.grid.depth, 1);
        assert_eq!(k0.threadgroup.width, 128);
        assert_eq!(k0.threadgroup.height, 1);
        assert_eq!(k0.threadgroup.depth, 1);
        assert_eq!(k0.params.k, 0);

        // Non-aligned grid math: width=ceil(N/64), height=ceil(M/64).
        let spec = validate_matmul_dispatch(
            Metal4MatmulDtype::Bf16,
            65 * 19,
            65 * 19 * 2,
            129 * 19,
            129 * 19 * 2,
            65 * 129,
            65 * 129 * 2,
            65,
            129,
            19,
            2.0,
            0.5,
        )
        .unwrap()
        .expect("valid dispatch");
        assert_eq!(spec.grid.width, 3);
        assert_eq!(spec.grid.height, 2);
        assert_eq!(spec.grid.depth, 1);
        assert_eq!(spec.params.m, 65);
        assert_eq!(spec.params.n, 129);
        assert_eq!(spec.params.k, 19);
        assert_eq!(spec.params.alpha, 2.0);
        assert_eq!(spec.params.beta, 0.5);

        // Exceeding i32::MAX (shader uses dextents<int32_t, 2>) is rejected.
        let over = (i32::MAX as usize) + 1;
        assert!(
            validate_matmul_dispatch(
                Metal4MatmulDtype::F16,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                over,
                1,
                1,
                1.0,
                0.0
            )
            .is_err()
        );
        assert!(
            validate_matmul_dispatch(
                Metal4MatmulDtype::F16,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                1,
                over,
                1,
                1.0,
                0.0
            )
            .is_err()
        );
        assert!(
            validate_matmul_dispatch(
                Metal4MatmulDtype::F16,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                1,
                1,
                over,
                1.0,
                0.0
            )
            .is_err()
        );

        // Overflowing m*n even within i32::MAX (on 32-bit or huge values on 64-bit).
        let big = i32::MAX as usize;
        assert!(
            validate_matmul_dispatch(
                Metal4MatmulDtype::F16,
                0,
                0,
                0,
                0,
                0,
                0,
                big,
                big,
                1,
                1.0,
                0.0
            )
            .is_err()
        );

        // Undersized element count or byte length is rejected with exact byte counts.
        let err = validate_matmul_dispatch(
            Metal4MatmulDtype::F16,
            10,
            20,
            100,
            200,
            100,
            200,
            4,
            4,
            4,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            MetalError::BufferSizeMismatch {
                expected: 32,
                actual: 20
            }
        ));
        let byte_err = validate_matmul_dispatch(
            Metal4MatmulDtype::F16,
            16,
            30,
            16,
            32,
            16,
            32,
            4,
            4,
            4,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert!(matches!(
            byte_err,
            MetalError::BufferSizeMismatch {
                expected: 32,
                actual: 30
            }
        ));
    }

    #[test]
    fn quant_gemv_validation_and_grid_math() {
        // group_size == 0 is rejected even if other dims are zero.
        assert!(
            validate_quant_gemv_dispatch(
                Metal4QuantBits::Q4,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0
            )
            .is_err()
        );

        // Zero M or N skips dispatch cleanly.
        assert!(
            validate_quant_gemv_dispatch(
                Metal4QuantBits::Q4,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                16,
                32,
                32
            )
            .unwrap()
            .is_none()
        );
        assert!(
            validate_quant_gemv_dispatch(
                Metal4QuantBits::Q8,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                4,
                0,
                32,
                32
            )
            .unwrap()
            .is_none()
        );

        // Exceeding u32::MAX is rejected.
        let over = (u32::MAX as usize) + 1;
        assert!(
            validate_quant_gemv_dispatch(
                Metal4QuantBits::Q4,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                over
            )
            .is_err()
        );
        assert!(
            validate_quant_gemv_dispatch(
                Metal4QuantBits::Q8,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                over,
                1,
                1,
                32
            )
            .is_err()
        );

        // Q4 grid: width=ceil(N/4), height=ceil(M/8), 128 threads.
        let m = 9;
        let n = 5;
        let k = 19;
        let gs = 6;
        let packed_k = 3; // ceil(19 / 8)
        let num_groups = 4; // ceil(19 / 6)
        let spec = validate_quant_gemv_dispatch(
            Metal4QuantBits::Q4,
            m * k,
            m * k * 2,
            n * packed_k,
            n * packed_k * 4,
            n * num_groups,
            n * num_groups * 2,
            n * num_groups,
            n * num_groups * 2,
            m * n,
            m * n * 2,
            m,
            n,
            k,
            gs,
        )
        .unwrap()
        .expect("valid Q4 dispatch");
        assert_eq!(spec.grid.width, 2); // ceil(5 / 4)
        assert_eq!(spec.grid.height, 2); // ceil(9 / 8)
        assert_eq!(spec.grid.depth, 1);
        assert_eq!(spec.threadgroup.width, 128);
        assert_eq!(spec.threadgroup.height, 1);
        assert_eq!(spec.threadgroup.depth, 1);
        assert_eq!(
            spec.params,
            QuantGemvMetal4Params {
                m: 9,
                n: 5,
                k: 19,
                group_size: 6,
            }
        );

        // Q8 packed_k = ceil(19 / 4) = 5; rejecting Q4-sized W buffer catches layout mismatch.
        let err = validate_quant_gemv_dispatch(
            Metal4QuantBits::Q8,
            m * k,
            m * k * 2,
            n * 3,
            n * 3 * 4,
            n * num_groups,
            n * num_groups * 2,
            n * num_groups,
            n * num_groups * 2,
            m * n,
            m * n * 2,
            m,
            n,
            k,
            gs,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            MetalError::BufferSizeMismatch {
                expected: 100, // 5 * 5 * 4
                actual: 60     // 5 * 3 * 4
            }
        ));

        // K == 0 with M, N > 0 dispatches so shader zeroes Y.
        let k0 = validate_quant_gemv_dispatch(
            Metal4QuantBits::Q8,
            0,
            16,
            0,
            16,
            0,
            16,
            0,
            16,
            8 * 7,
            8 * 7 * 2,
            8,
            7,
            0,
            32,
        )
        .unwrap()
        .expect("k == 0 with non-zero M,N must produce a dispatch spec");
        assert_eq!(k0.grid.width, 2); // ceil(7 / 4)
        assert_eq!(k0.grid.height, 1); // ceil(8 / 8)
        assert_eq!(k0.params.k, 0);

        // Byte-length overflow on huge valid u32 dimensions is rejected cleanly.
        assert!(
            validate_quant_gemv_dispatch(
                Metal4QuantBits::Q4,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                u32::MAX as usize,
                u32::MAX as usize,
                1,
                32
            )
            .is_err()
        );

        // Missing bias element is rejected.
        let bias_err = validate_quant_gemv_dispatch(
            Metal4QuantBits::Q4,
            m * k,
            m * k * 2,
            n * packed_k,
            n * packed_k * 4,
            n * num_groups,
            n * num_groups * 2,
            n * num_groups - 1,
            (n * num_groups - 1) * 2,
            m * n,
            m * n * 2,
            m,
            n,
            k,
            gs,
        )
        .unwrap_err();
        assert!(matches!(
            bias_err,
            MetalError::BufferSizeMismatch {
                expected: 40,
                actual: 38
            }
        ));
    }

    #[test]
    fn matmul_checked_byte_offset_validation() {
        // Valid non-zero offsets fitting exactly in the physical buffers.
        let spec = validate_matmul_dispatch_offsets(
            Metal4MatmulDtype::F16,
            16,
            64 + 32,
            64,
            16,
            128 + 32,
            128,
            16,
            256 + 32,
            256,
            4,
            4,
            4,
            1.0,
            0.0,
        )
        .unwrap()
        .expect("valid non-zero offsets must succeed");
        assert_eq!(spec.params.m, 4);
        assert_eq!(spec.params.n, 4);
        assert_eq!(spec.params.k, 4);

        // Out-of-bounds offset: buffer fits 32 bytes alone, but offset 16 leaves only 24.
        let oob = validate_matmul_dispatch_offsets(
            Metal4MatmulDtype::F16,
            16,
            40,
            16,
            16,
            32,
            0,
            16,
            32,
            0,
            4,
            4,
            4,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert!(matches!(
            oob,
            MetalError::BufferSizeMismatch {
                expected: 32,
                actual: 24
            }
        ));

        // Overflowing offset + required bytes is rejected cleanly.
        let ovf = validate_matmul_dispatch_offsets(
            Metal4MatmulDtype::Bf16,
            16,
            usize::MAX,
            usize::MAX - 16,
            16,
            32,
            0,
            16,
            32,
            0,
            4,
            4,
            4,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert!(matches!(ovf, MetalError::InvalidConfig(_)));

        // Unaligned byte offset for f16/bf16 is rejected.
        let unaligned = validate_matmul_dispatch_offsets(
            Metal4MatmulDtype::F16,
            16,
            64,
            1,
            16,
            32,
            0,
            16,
            32,
            0,
            4,
            4,
            4,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert!(matches!(unaligned, MetalError::InvalidConfig(_)));
    }

    #[test]
    fn quant_gemv_checked_byte_offset_validation() {
        let m = 4;
        let n = 4;
        let k = 16;
        let gs = 8;
        let packed_k = 2; // Q4: ceil(16 / 8)
        let num_groups = 2; // ceil(16 / 8)
        let req_x = m * k; // 64 f16 = 128 B
        let req_w = n * packed_k; // 8 u32 = 32 B
        let req_sb = n * num_groups; // 8 f16 = 16 B
        let req_y = m * n; // 16 f16 = 32 B

        // Valid non-zero aligned offsets.
        let spec = validate_quant_gemv_dispatch_offsets(
            Metal4QuantBits::Q4,
            req_x,
            16 + req_x * 2,
            16,
            req_w,
            16 + req_w * 4,
            16,
            req_sb,
            8 + req_sb * 2,
            8,
            req_sb,
            8 + req_sb * 2,
            8,
            req_y,
            16 + req_y * 2,
            16,
            m,
            n,
            k,
            gs,
        )
        .unwrap()
        .expect("valid non-zero offsets must succeed");
        assert_eq!(spec.params.k, 16);

        // Out-of-bounds offset on Y.
        let oob = validate_quant_gemv_dispatch_offsets(
            Metal4QuantBits::Q4,
            req_x,
            req_x * 2,
            0,
            req_w,
            req_w * 4,
            0,
            req_sb,
            req_sb * 2,
            0,
            req_sb,
            req_sb * 2,
            0,
            req_y,
            16 + req_y * 2 - 2,
            16,
            m,
            n,
            k,
            gs,
        )
        .unwrap_err();
        assert!(matches!(
            oob,
            MetalError::BufferSizeMismatch {
                expected: 32,
                actual: 30
            }
        ));

        // Overflowing offset + required bytes on W.
        let ovf = validate_quant_gemv_dispatch_offsets(
            Metal4QuantBits::Q4,
            req_x,
            req_x * 2,
            0,
            req_w,
            usize::MAX,
            usize::MAX - 15,
            req_sb,
            req_sb * 2,
            0,
            req_sb,
            req_sb * 2,
            0,
            req_y,
            req_y * 2,
            0,
            m,
            n,
            k,
            gs,
        )
        .unwrap_err();
        assert!(matches!(ovf, MetalError::InvalidConfig(_)));

        // Unaligned X offset when k is a multiple of 4 (shader uses half4 loads).
        let unaligned_x = validate_quant_gemv_dispatch_offsets(
            Metal4QuantBits::Q4,
            req_x,
            4 + req_x * 2,
            4,
            req_w,
            req_w * 4,
            0,
            req_sb,
            req_sb * 2,
            0,
            req_sb,
            req_sb * 2,
            0,
            req_y,
            req_y * 2,
            0,
            m,
            n,
            k,
            gs,
        )
        .unwrap_err();
        assert!(matches!(unaligned_x, MetalError::InvalidConfig(_)));

        // Unaligned W offset (not a multiple of 4 bytes).
        let unaligned_w = validate_quant_gemv_dispatch_offsets(
            Metal4QuantBits::Q4,
            req_x,
            req_x * 2,
            0,
            req_w,
            2 + req_w * 4,
            2,
            req_sb,
            req_sb * 2,
            0,
            req_sb,
            req_sb * 2,
            0,
            req_y,
            req_y * 2,
            0,
            m,
            n,
            k,
            gs,
        )
        .unwrap_err();
        assert!(matches!(unaligned_w, MetalError::InvalidConfig(_)));
    }

    #[test]
    fn constructors_return_err_when_mpp_unavailable() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let ctx = Arc::new(ctx);
        if ctx.supports_mpp() {
            assert!(Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::F16).is_ok());
            assert!(Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::Bf16).is_ok());
            assert!(Metal4QuantGemv::new(Arc::clone(&ctx), Metal4QuantBits::Q4).is_ok());
            assert!(Metal4QuantGemv::new(ctx, Metal4QuantBits::Q8).is_ok());
        } else {
            assert!(Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::F16).is_err());
            assert!(Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::Bf16).is_err());
            assert!(Metal4QuantGemv::new(Arc::clone(&ctx), Metal4QuantBits::Q4).is_err());
            assert!(Metal4QuantGemv::new(ctx, Metal4QuantBits::Q8).is_err());
        }
    }

    // ---------------------------------------------------------------------
    // MPP-gated GPU parity tests (skip cleanly when !ctx.supports_mpp())
    // ---------------------------------------------------------------------

    #[cfg(has_metal4)]
    fn pack_quantized_rows(
        bits: Metal4QuantBits,
        n: usize,
        k: usize,
        q_at: impl Fn(usize, usize) -> u32,
    ) -> Vec<u32> {
        let w_per_word = bits.weights_per_word();
        let bit_width = bits.bits();
        let mask = (1u32 << bit_width) - 1;
        let packed_k = bits.packed_k(k);
        let mut out = vec![0u32; n * packed_k];
        for row in 0..n {
            for col in 0..k {
                let word = col / w_per_word;
                let shift = (col % w_per_word) * bit_width;
                out[row * packed_k + word] |= (q_at(row, col) & mask) << shift;
            }
        }
        out
    }

    #[cfg(has_metal4)]
    #[test]
    fn matmul_f16_metal4_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        if !ctx.supports_mpp() {
            eprintln!(
                "Skipping matmul_f16_metal4_parity on non-MPP device ({})",
                ctx.properties().name
            );
            return;
        }
        let op = Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::F16)
            .expect("Metal4Matmul F16 pipeline creation failed");

        for &(m, n, k, alpha, beta) in &[
            (128usize, 64usize, 32usize, 1.0f32, 1.0f32),
            (70, 50, 19, 2.0, 0.0),
            (8, 64, 33, 1.0, 0.0),
            (4, 37, 13, 0.75, 0.5),
            (1, 17, 11, 1.5, 0.0),
            (4, 32, 0, 1.0, 0.0),
            (4, 32, 0, 1.0, 0.5),
        ] {
            let a_data: Vec<f16> = (0..m * k)
                .map(|i| f16::from_f32((((i * 7 + 3) % 41) as f32 - 20.0) * 0.02))
                .collect();
            let b_data: Vec<f16> = (0..n * k)
                .map(|i| f16::from_f32((((i * 11 + 5) % 37) as f32 - 18.0) * 0.02))
                .collect();
            let c_init: Vec<f16> = (0..m * n)
                .map(|i| {
                    if beta == 0.0 {
                        f16::from_f32(f32::NAN)
                    } else {
                        f16::from_f32((((i * 13 + 7) % 29) as f32 - 14.0) * 0.01)
                    }
                })
                .collect();

            let mut c_ref = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut dot = 0.0f64;
                    for kk in 0..k {
                        dot += f64::from(a_data[row * k + kk].to_f32())
                            * f64::from(b_data[col * k + kk].to_f32());
                    }
                    let prev = if beta == 0.0 {
                        0.0
                    } else {
                        f64::from(c_init[row * n + col].to_f32())
                    };
                    c_ref[row * n + col] = (f64::from(alpha) * dot + f64::from(beta) * prev) as f32;
                }
            }

            let a_buf = MetalBuffer::from_slice(&ctx, &a_data, BufferUsage::Shared).unwrap();
            let b_buf = MetalBuffer::from_slice(&ctx, &b_data, BufferUsage::Shared).unwrap();
            let c_buf = MetalBuffer::from_slice(&ctx, &c_init, BufferUsage::Shared).unwrap();

            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            op.queue_f16(&mut batch, &a_buf, &b_buf, &c_buf, m, n, k, alpha, beta)
                .unwrap();
            batch.execute().unwrap();

            let c_gpu = c_buf.as_slice();
            for i in 0..m * n {
                let got = c_gpu[i].to_f32();
                let expected = c_ref[i];
                assert!(
                    got.is_finite(),
                    "matmul_f16_metal4 non-finite at {i} for ({m},{n},{k}) beta={beta}: {got}"
                );
                let tol = 1e-2f32.max(expected.abs() * 1e-2);
                assert!(
                    (got - expected).abs() <= tol,
                    "matmul_f16_metal4 mismatch at {i} for ({m},{n},{k}) beta={beta}: got={got}, ref={expected}, tol={tol}"
                );
            }
        }
    }

    #[cfg(has_metal4)]
    #[test]
    fn matmul_bf16_metal4_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        if !ctx.supports_mpp() {
            eprintln!(
                "Skipping matmul_bf16_metal4_parity on non-MPP device ({})",
                ctx.properties().name
            );
            return;
        }
        let op = Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::Bf16)
            .expect("Metal4Matmul Bf16 pipeline creation failed");

        for &(m, n, k, alpha, beta) in &[
            (128usize, 64usize, 32usize, 1.0f32, 1.0f32),
            (70, 50, 19, 2.0, 0.0),
            (8, 64, 33, 1.0, 0.0),
            (4, 37, 13, 0.75, 0.5),
            (1, 17, 11, 1.5, 0.0),
            (4, 32, 0, 1.0, 0.0),
            (4, 32, 0, 1.0, 0.5),
        ] {
            let a_data: Vec<bf16> = (0..m * k)
                .map(|i| bf16::from_f32((((i * 7 + 3) % 41) as f32 - 20.0) * 0.02))
                .collect();
            let b_data: Vec<bf16> = (0..n * k)
                .map(|i| bf16::from_f32((((i * 11 + 5) % 37) as f32 - 18.0) * 0.02))
                .collect();
            let c_init: Vec<bf16> = (0..m * n)
                .map(|i| {
                    if beta == 0.0 {
                        bf16::from_f32(f32::NAN)
                    } else {
                        bf16::from_f32((((i * 13 + 7) % 29) as f32 - 14.0) * 0.01)
                    }
                })
                .collect();

            let mut c_ref = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut dot = 0.0f64;
                    for kk in 0..k {
                        dot += f64::from(a_data[row * k + kk].to_f32())
                            * f64::from(b_data[col * k + kk].to_f32());
                    }
                    let prev = if beta == 0.0 {
                        0.0
                    } else {
                        f64::from(c_init[row * n + col].to_f32())
                    };
                    c_ref[row * n + col] = (f64::from(alpha) * dot + f64::from(beta) * prev) as f32;
                }
            }

            let a_buf = MetalBuffer::from_slice(&ctx, &a_data, BufferUsage::Shared).unwrap();
            let b_buf = MetalBuffer::from_slice(&ctx, &b_data, BufferUsage::Shared).unwrap();
            let c_buf = MetalBuffer::from_slice(&ctx, &c_init, BufferUsage::Shared).unwrap();

            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            op.queue_bf16(&mut batch, &a_buf, &b_buf, &c_buf, m, n, k, alpha, beta)
                .unwrap();
            batch.execute().unwrap();

            let c_gpu = c_buf.as_slice();
            for i in 0..m * n {
                let got = c_gpu[i].to_f32();
                let expected = c_ref[i];
                assert!(
                    got.is_finite(),
                    "matmul_bf16_metal4 non-finite at {i} for ({m},{n},{k}) beta={beta}: {got}"
                );
                let tol = 5e-2f32.max(expected.abs() * 3e-2);
                assert!(
                    (got - expected).abs() <= tol,
                    "matmul_bf16_metal4 mismatch at {i} for ({m},{n},{k}) beta={beta}: got={got}, ref={expected}, tol={tol}"
                );
            }
        }
    }

    #[cfg(has_metal4)]
    fn run_quant_gemv_parity(bits: Metal4QuantBits) {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        if !ctx.supports_mpp() {
            eprintln!(
                "Skipping quant_gemv_{bits:?}_metal4 parity on non-MPP device ({})",
                ctx.properties().name
            );
            return;
        }
        let op = Metal4QuantGemv::new(Arc::clone(&ctx), bits)
            .expect("Metal4QuantGemv pipeline creation failed");
        let q_mod = 1u32 << bits.bits();
        let scale_step = match bits {
            Metal4QuantBits::Q4 => 0.02f32,
            Metal4QuantBits::Q8 => 0.005f32,
        };

        for &(m, n, k, group_size) in &[
            (1usize, 7usize, 64usize, 32usize),
            (4, 12, 64, 32),
            (8, 7, 19, 16),
            (8, 11, 33, 6), // odd K + group straddling within a packed word
            (9, 5, 19, 5),  // multi-M tile (height = 2) + odd K + group straddling
            (4, 7, 0, 32),  // K == 0 zeroes Y
        ] {
            let num_groups = if k == 0 { 0 } else { k.div_ceil(group_size) };
            let x_data: Vec<f16> = (0..m * k)
                .map(|i| f16::from_f32((((i * 5 + 1) % 31) as f32 - 15.0) * 0.03))
                .collect();
            let q_at = |row: usize, col: usize| ((row * 17 + col * 13 + 3) as u32) % q_mod;
            let w_data = pack_quantized_rows(bits, n, k, q_at);
            let scales_data: Vec<f16> = (0..n * num_groups)
                .map(|i| f16::from_f32(((i * 3 + 1) % 7 + 1) as f32 * scale_step))
                .collect();
            let biases_data: Vec<f16> = (0..n * num_groups)
                .map(|i| f16::from_f32((((i * 7 + 2) % 11) as f32 - 5.0) * 0.02))
                .collect();
            let y_init = vec![f16::from_f32(f32::NAN); m * n];

            let mut y_ref = vec![0.0f32; m * n];
            for mi in 0..m {
                for row in 0..n {
                    let mut sum = 0.0f64;
                    for col in 0..k {
                        let g = col / group_size;
                        let s = f64::from(scales_data[row * num_groups + g].to_f32());
                        let b = f64::from(biases_data[row * num_groups + g].to_f32());
                        let w = f64::from(q_at(row, col)) * s + b;
                        let x = f64::from(x_data[mi * k + col].to_f32());
                        sum += x * w;
                    }
                    y_ref[mi * n + row] = sum as f32;
                }
            }

            let x_buf = MetalBuffer::from_slice(&ctx, &x_data, BufferUsage::Shared).unwrap();
            let w_buf = MetalBuffer::from_slice(&ctx, &w_data, BufferUsage::Shared).unwrap();
            let s_buf = MetalBuffer::from_slice(&ctx, &scales_data, BufferUsage::Shared).unwrap();
            let b_buf = MetalBuffer::from_slice(&ctx, &biases_data, BufferUsage::Shared).unwrap();
            let y_buf = MetalBuffer::from_slice(&ctx, &y_init, BufferUsage::Shared).unwrap();

            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            op.queue_gemv(
                &mut batch, &x_buf, &w_buf, &s_buf, &b_buf, &y_buf, m, n, k, group_size,
            )
            .unwrap();
            batch.execute().unwrap();

            let y_gpu = y_buf.as_slice();
            for i in 0..m * n {
                let got = y_gpu[i].to_f32();
                let expected = y_ref[i];
                assert!(
                    got.is_finite(),
                    "quant_gemv_{bits:?} non-finite at {i} for ({m},{n},{k},gs={group_size}): {got}"
                );
                let tol = 2e-2f32.max(expected.abs() * 2e-2);
                assert!(
                    (got - expected).abs() <= tol,
                    "quant_gemv_{bits:?} mismatch at {i} for ({m},{n},{k},gs={group_size}): got={got}, ref={expected}, tol={tol}"
                );
            }
        }
    }

    #[cfg(has_metal4)]
    #[test]
    fn quant_gemv_q4_metal4_parity() {
        run_quant_gemv_parity(Metal4QuantBits::Q4);
    }

    #[cfg(has_metal4)]
    #[test]
    fn quant_gemv_q8_metal4_parity() {
        run_quant_gemv_parity(Metal4QuantBits::Q8);
    }

    #[test]
    fn quant_matmul_validation_and_layout_invariants() {
        assert_eq!(mem::size_of::<QuantMatmulMetal4Params>(), 24);
        assert_eq!(mem::offset_of!(QuantMatmulMetal4Params, b_stride_elems), 12);

        // FP4/FP8 require F16 (NOT Bf16) per MPP type rules.
        for fmt in [
            Metal4QuantMatmulFormat::MxFp4,
            Metal4QuantMatmulFormat::Fp8E4M3,
            Metal4QuantMatmulFormat::Fp8E5M2,
        ] {
            assert!(fmt.supports_dtype(Metal4MatmulDtype::F16));
            assert!(!fmt.supports_dtype(Metal4MatmulDtype::Bf16));
            assert!(fmt.kernel_name(Metal4MatmulDtype::Bf16).is_none());
            assert!(
                validate_quant_matmul_dispatch(
                    fmt,
                    Metal4MatmulDtype::Bf16,
                    1024 * 1024,
                    1024 * 1024,
                    Some(1024 * 1024),
                    1024 * 1024,
                    64,
                    64,
                    256,
                    256,
                    1.0,
                    0.0,
                )
                .is_err()
            );
        }

        // Sub-byte formats require k % 32 == 0.
        assert!(
            validate_quant_matmul_dispatch(
                Metal4QuantMatmulFormat::U4,
                Metal4MatmulDtype::F16,
                64 * 16 * 2,
                64 * 8,
                None,
                64 * 64 * 2,
                64,
                64,
                16,
                16,
                1.0,
                0.0,
            )
            .is_err()
        );

        // MXFP4 requires 128-byte aligned row stride (b_stride_elems=128 -> 64B must fail, 256 -> 128B passes).
        assert!(
            validate_quant_matmul_dispatch(
                Metal4QuantMatmulFormat::MxFp4,
                Metal4MatmulDtype::F16,
                64 * 128 * 2,
                64 * 64,
                Some(64 * 4),
                64 * 64 * 2,
                64,
                64,
                128,
                128,
                1.0,
                0.0,
            )
            .is_err()
        );
        let ok = validate_quant_matmul_dispatch(
            Metal4QuantMatmulFormat::MxFp4,
            Metal4MatmulDtype::F16,
            64 * 128 * 2,
            64 * 128,
            Some(64 * 8),
            64 * 64 * 2,
            64,
            64,
            128,
            256,
            1.0,
            0.0,
        )
        .unwrap()
        .expect("padded 128B stride MXFP4 must pass");
        assert_eq!(ok.grid.width, 1);
        assert_eq!(ok.grid.height, 1);
        assert_eq!(ok.threadgroup.width, 128);
        assert_eq!(ok.params.b_stride_elems, 256);

        // Missing scale plane rejected for MXFP4.
        assert!(
            validate_quant_matmul_dispatch(
                Metal4QuantMatmulFormat::MxFp4,
                Metal4MatmulDtype::F16,
                64 * 256 * 2,
                64 * 128,
                None,
                64 * 64 * 2,
                64,
                64,
                256,
                256,
                1.0,
                0.0,
            )
            .is_err()
        );

        // Zero M/N skips dispatch cleanly.
        assert!(
            validate_quant_matmul_dispatch(
                Metal4QuantMatmulFormat::I4,
                Metal4MatmulDtype::Bf16,
                0,
                0,
                None,
                0,
                0,
                64,
                64,
                64,
                1.0,
                0.0,
            )
            .unwrap()
            .is_none()
        );
    }

    #[cfg(has_metal4)]
    #[test]
    fn quant_gemv_oob_tail_regression_k28_q4_and_k14_q8() {
        // Regression test for P0 OOB GPU read bug where `(packed_k & 3u) == 0u`
        // triggered the vectorized uint4 fast path when `K % 32 in 25..31` (Q4)
        // or `K % 16 in 13..15` (Q8).
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if !ctx.supports_mpp() {
            return;
        }
        let ctx = Arc::new(ctx);

        for &(bits, k, group_size) in &[
            (Metal4QuantBits::Q4, 28usize, 32usize),
            (Metal4QuantBits::Q8, 14usize, 16usize),
        ] {
            let m = 4usize;
            let n = 8usize;
            let num_groups = k.div_ceil(group_size);
            let q_mod = 1u32 << bits.bits();
            let q_at = |row: usize, col: usize| ((row * 11 + col * 7 + 5) as u32) % q_mod;
            let w_data = pack_quantized_rows(bits, n, k, q_at);

            // F16 path
            {
                let op = Metal4QuantGemv::new(Arc::clone(&ctx), bits).unwrap();
                let x_data: Vec<f16> = (0..m * k)
                    .map(|i| f16::from_f32((((i * 3 + 2) % 17) as f32 - 8.0) * 0.05))
                    .collect();
                let s_data: Vec<f16> = vec![f16::from_f32(0.05); n * num_groups];
                let b_data: Vec<f16> = vec![f16::from_f32(-0.1); n * num_groups];
                let y_init = vec![f16::from_f32(f32::NAN); m * n];
                let x_buf = MetalBuffer::from_slice(&ctx, &x_data, BufferUsage::Shared).unwrap();
                let w_buf = MetalBuffer::from_slice(&ctx, &w_data, BufferUsage::Shared).unwrap();
                let s_buf = MetalBuffer::from_slice(&ctx, &s_data, BufferUsage::Shared).unwrap();
                let b_buf = MetalBuffer::from_slice(&ctx, &b_data, BufferUsage::Shared).unwrap();
                let y_buf = MetalBuffer::from_slice(&ctx, &y_init, BufferUsage::Shared).unwrap();
                let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
                op.queue_gemv(
                    &mut batch, &x_buf, &w_buf, &s_buf, &b_buf, &y_buf, m, n, k, group_size,
                )
                .unwrap();
                batch.execute().unwrap();
                let y_gpu = y_buf.as_slice();
                for mi in 0..m {
                    for row in 0..n {
                        let mut expected = 0.0f64;
                        for col in 0..k {
                            let w = f64::from(q_at(row, col)) * 0.05 - 0.1;
                            expected += f64::from(x_data[mi * k + col].to_f32()) * w;
                        }
                        let got = y_gpu[mi * n + row].to_f32();
                        let tol = 2e-2f32.max((expected.abs() as f32) * 2e-2);
                        assert!(
                            got.is_finite() && (got - expected as f32).abs() <= tol,
                            "OOB regression F16 {bits:?} K={k} at ({mi},{row}): got={got}, ref={expected}"
                        );
                    }
                }
            }

            // BF16 path
            {
                let op =
                    Metal4QuantGemv::new_with_dtype(Arc::clone(&ctx), bits, Metal4QuantDtype::Bf16)
                        .unwrap();
                let x_data: Vec<bf16> = (0..m * k)
                    .map(|i| bf16::from_f32((((i * 3 + 2) % 17) as f32 - 8.0) * 0.05))
                    .collect();
                let s_data: Vec<bf16> = vec![bf16::from_f32(0.05); n * num_groups];
                let b_data: Vec<bf16> = vec![bf16::from_f32(-0.1); n * num_groups];
                let y_init = vec![bf16::from_f32(f32::NAN); m * n];
                let x_buf = MetalBuffer::from_slice(&ctx, &x_data, BufferUsage::Shared).unwrap();
                let w_buf = MetalBuffer::from_slice(&ctx, &w_data, BufferUsage::Shared).unwrap();
                let s_buf = MetalBuffer::from_slice(&ctx, &s_data, BufferUsage::Shared).unwrap();
                let b_buf = MetalBuffer::from_slice(&ctx, &b_data, BufferUsage::Shared).unwrap();
                let y_buf = MetalBuffer::from_slice(&ctx, &y_init, BufferUsage::Shared).unwrap();
                let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
                op.queue_gemv_bf16(
                    &mut batch, &x_buf, &w_buf, &s_buf, &b_buf, &y_buf, m, n, k, group_size,
                )
                .unwrap();
                batch.execute().unwrap();
                let y_gpu = y_buf.as_slice();
                for mi in 0..m {
                    for row in 0..n {
                        let mut expected = 0.0f64;
                        for col in 0..k {
                            let g = col / group_size;
                            let s = f64::from(s_data[row * num_groups + g].to_f32());
                            let b = f64::from(b_data[row * num_groups + g].to_f32());
                            let w = f64::from(q_at(row, col)) * s + b;
                            expected += f64::from(x_data[mi * k + col].to_f32()) * w;
                        }
                        let got = y_gpu[mi * n + row].to_f32();
                        let tol = 5e-2f32.max((expected.abs() as f32) * 3e-2);
                        assert!(
                            got.is_finite() && (got - expected as f32).abs() <= tol,
                            "OOB regression BF16 {bits:?} K={k} at ({mi},{row}): got={got}, ref={expected}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(has_metal4)]
    #[test]
    fn quant_matmul_nax_u4_live_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if !ctx.supports_metal4() {
            eprintln!(
                "Skipping quant_matmul_nax_u4_live_parity on non-Metal4 device ({})",
                ctx.properties().name
            );
            return;
        }
        let ctx = Arc::new(ctx);
        let op = Metal4QuantMatmul::new(
            Arc::clone(&ctx),
            Metal4QuantMatmulFormat::U4,
            Metal4MatmulDtype::F16,
        )
        .expect("quant_matmul_u4_f16_metal4 pipeline");
        let (m, n, k) = (64usize, 64usize, 256usize);
        let a_data: Vec<f16> = (0..m * k)
            .map(|i| f16::from_f32((((i * 5 + 1) % 13) as f32 - 6.0) * 0.05))
            .collect();
        // Pack unsigned 4-bit weights (2 per byte, LSB first).
        let q_at = |r: usize, c: usize| ((r * 3 + c * 5 + 1) % 16) as u8;
        let mut b_bytes = vec![0u8; n * (k / 2)];
        for r in 0..n {
            for c in (0..k).step_by(2) {
                b_bytes[r * (k / 2) + c / 2] = q_at(r, c) | (q_at(r, c + 1) << 4);
            }
        }
        let c_init = vec![f16::from_f32(0.0); m * n];
        let a_buf = MetalBuffer::from_slice(&ctx, &a_data, BufferUsage::Shared).unwrap();
        let b_buf = MetalBuffer::from_slice(&ctx, &b_bytes, BufferUsage::Shared).unwrap();
        let c_buf = MetalBuffer::from_slice(&ctx, &c_init, BufferUsage::Shared).unwrap();

        let mut batch = BatchedCommandBuffer::new(ctx).unwrap();
        op.queue_singleplane(
            &mut batch,
            a_buf.metal_buffer(),
            b_buf.metal_buffer(),
            c_buf.metal_buffer(),
            m,
            n,
            k,
            k,
            1.0,
            0.0,
        )
        .unwrap();
        batch.execute().unwrap();

        let c_gpu = c_buf.as_slice();
        for r in 0..m {
            for col in 0..n {
                let mut ref_sum = 0.0f64;
                for kk in 0..k {
                    ref_sum += f64::from(a_data[r * k + kk].to_f32()) * f64::from(q_at(col, kk));
                }
                let got = c_gpu[r * n + col].to_f32();
                let expected = ref_sum as f32;
                let tol = 0.1f32.max(expected.abs() * 2e-2);
                assert!(
                    got.is_finite() && (got - expected).abs() <= tol,
                    "quant_matmul_u4_f16_metal4 mismatch at ({r},{col}): got={got}, ref={expected}"
                );
            }
        }
    }

    #[cfg(has_metal4)]
    #[test]
    fn matmul_f16_metal4_large_k_precision() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if !ctx.supports_mpp() {
            return;
        }
        let ctx = Arc::new(ctx);
        let op = Metal4Matmul::new(Arc::clone(&ctx), Metal4MatmulDtype::F16).unwrap();
        let (m, n, k) = (64usize, 64usize, 2048usize);
        // Alternating signs around 1.0 with slight drift expose FP16 accumulator loss.
        let a_data: Vec<f16> = (0..m * k)
            .map(|i| {
                let r = i / k;
                let c = i % k;
                let v = if c % 2 == 0 {
                    1.0f32
                } else {
                    -1.0f32 + ((r + c) % 7) as f32 * 0.001
                };
                f16::from_f32(v)
            })
            .collect();
        let b_data: Vec<f16> = (0..n * k)
            .map(|i| {
                let r = i / k;
                let c = i % k;
                let v = 0.5f32 + ((r * 3 + c) % 5) as f32 * 0.01;
                f16::from_f32(v)
            })
            .collect();
        let c_init = vec![f16::from_f32(0.0); m * n];
        let a_buf = MetalBuffer::from_slice(&ctx, &a_data, BufferUsage::Shared).unwrap();
        let b_buf = MetalBuffer::from_slice(&ctx, &b_data, BufferUsage::Shared).unwrap();
        let c_buf = MetalBuffer::from_slice(&ctx, &c_init, BufferUsage::Shared).unwrap();

        let mut batch = BatchedCommandBuffer::new(ctx).unwrap();
        op.queue_f16(&mut batch, &a_buf, &b_buf, &c_buf, m, n, k, 1.0, 0.0)
            .unwrap();
        batch.execute().unwrap();

        let c_gpu = c_buf.as_slice();
        for row in 0..m {
            for col in 0..n {
                let mut ref_sum = 0.0f64;
                for kk in 0..k {
                    ref_sum += f64::from(a_data[row * k + kk].to_f32())
                        * f64::from(b_data[col * k + kk].to_f32());
                }
                let got = c_gpu[row * n + col].to_f32();
                let expected = ref_sum as f32;
                let tol = 0.05f32.max(expected.abs() * 1e-2);
                assert!(
                    (got - expected).abs() <= tol,
                    "large-K matmul_f16_metal4 mismatch at ({row},{col}): got={got}, ref={expected}, tol={tol}"
                );
            }
        }
    }
}
