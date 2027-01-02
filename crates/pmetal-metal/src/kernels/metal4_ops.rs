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
/// Small-M output tile height for decode / speculative verification NAX GEMMs.
pub const MATMUL_METAL4_SMALL_BM: usize = 16;
/// Output tile width (columns of `C`) for `matmul_{f16,bf16}_metal4`.
pub const MATMUL_METAL4_BN: usize = 64;
/// Threads per threadgroup (4 simdgroups) for `matmul_{f16,bf16}_metal4`.
pub const MATMUL_METAL4_THREADS_PER_GROUP: usize = 128;
/// Default SmoothQuant channel migration exponent (`alpha = 0.45`).
pub const SMOOTHQUANT_DEFAULT_ALPHA: f32 = 0.45;

/// True when `pmetal-metal` compiled Metal 4.1 (`-std=metal4.1`, Apple10/M5 NAX)
/// shaders into the embedded Metal 4 library.
#[inline]
#[must_use]
pub const fn has_metal4_1_shaders() -> bool {
    cfg!(has_metal4_1)
}

/// Choose a Split-K partition count (`1..=8`) for Metal 4.1 NAX GEMMs so
/// small-`M` / narrow-`N` projections saturate all GPU cores while leaving
/// large prefill grids at `splits = 1`.
#[inline]
#[must_use]
pub fn recommended_nax_split_k(
    gpu_cores: u32,
    m: usize,
    n: usize,
    k: usize,
    tile_m: usize,
    tile_n: usize,
    k_align: usize,
) -> usize {
    crate::chip::recommended_nax_split_k(gpu_cores, m, n, k, tile_m, tile_n, k_align)
}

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

// ============================================================================
// Metal 4.1 NAX Powerhouse Bindings:
//   - Dynamic activation quantization + online SmoothQuant (`alpha = 0.45`)
//   - 120-TOPS W8A8 (`int8 x int8 -> int32`) + Split-K (`tgid.z`)
//   - 90-TOPS W4A8 (`int8 x int4 -> int32`) + Split-K (`tgid.z`)
//   - 120-TOPS SmoothQuant W4I8 (affine U4 + channel folding) + Split-K
//   - W8A8 FP8 x FP8 & Native MXFP4 x MXFP4 (dual UE8M0) + Split-K
//   - Fused NAX SwiGLU (zero global-memory intermediate round-trip)
//   - Split-K partial-sum reductions & per-row signed I4/I8 decode GEMV
// ============================================================================

// Must match `struct MatmulSplitKMetal4Params` in `metal4/matmul_f16_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct MatmulSplitKMetal4Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) splits: u32,
}

crate::msl_layout::msl_layout!(MatmulSplitKMetal4Params, size = 16, {
    m: 0,
    n: 4,
    k: 8,
    splits: 12,
});

/// Dense FP16 / BF16 Split-K (`16x64`, `tgid.z`) Metal 4.1 NAX matmul producer.
///
/// Writes FP32 partials `Part[splits, M, N]` for [`Metal4SplitKReduce::queue_reduce`]
/// (`has_sa = false, has_sw = false`) so narrow small-`M` projections saturate
/// all GPU cores.
pub struct Metal4MatmulSplitK {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    dtype: Metal4MatmulDtype,
}

impl Metal4MatmulSplitK {
    /// Compile the `16x64` Split-K dense matmul pipeline for `dtype`.
    pub fn new(ctx: Arc<MetalContext>, dtype: Metal4MatmulDtype) -> Result<Self> {
        let kernel_name = match dtype {
            Metal4MatmulDtype::F16 => "matmul_f16_splitk_16x64_metal4",
            Metal4MatmulDtype::Bf16 => "matmul_bf16_splitk_16x64_metal4",
        };
        require_metal4_lib(&ctx, kernel_name)?;
        let pipeline = {
            let mut cache = ctx.pipeline_cache_mut();
            cache.get_or_create_metal4_pipeline(ctx.device(), kernel_name, &HashMap::new())?
        };
        Ok(Self { pipeline, dtype })
    }

    /// Element type this Split-K matmul dispatcher targets.
    #[inline]
    #[must_use]
    pub const fn dtype(&self) -> Metal4MatmulDtype {
        self.dtype
    }

    /// Encode `Part[splits, M, N] = split_k(A @ B^T)` into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_splitk(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        b: &ProtocolObject<dyn MTLBuffer>,
        part: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        splits: usize,
    ) -> Result<()> {
        if !validate_nax_common("Metal4MatmulSplitK::queue_splitk", m, n, k, k, splits, 16)? {
            return Ok(());
        }
        let elem_bytes = self.dtype.elem_bytes();
        let (_, req_a) = checked_mul_elems_and_bytes("Metal4MatmulSplitK A", m, k, elem_bytes)?;
        let (_, req_b) = checked_mul_elems_and_bytes("Metal4MatmulSplitK B", n, k, elem_bytes)?;
        let req_part = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MetalError::InvalidConfig("Metal4MatmulSplitK Part overflow".into()))?;
        if a.length() < req_a {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_a,
                actual: a.length(),
            });
        }
        if b.length() < req_b {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_b,
                actual: b.length(),
            });
        }
        if part.length() < req_part {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_part,
                actual: part.length(),
            });
        }
        let params = MatmulSplitKMetal4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            splits: splits as u32,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: buffer indices 0..=3 match `matmul_{f16,bf16}_splitk_16x64_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(b), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(part), 0, 2);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<MatmulSplitKMetal4Params>(), 3);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(MATMUL_METAL4_BN),
                height: m.div_ceil(MATMUL_METAL4_SMALL_BM),
                depth: splits,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }
}

// Must match `struct QuantRowGemvMetal4Params` in `metal4/quant_gemv_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct QuantRowGemvMetal4Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) out_f16: u32,
}

crate::msl_layout::msl_layout!(QuantRowGemvMetal4Params, size = 16, {
    m: 0,
    n: 4,
    k: 8,
    out_f16: 12,
});

// Must match `struct QuantActMetal4Params` in `metal4/quant_matmul_nax_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct QuantActMetal4Params {
    pub(crate) m: u32,
    pub(crate) k: u32,
    pub(crate) x_f16: u32,
    pub(crate) use_smooth: u32,
    pub(crate) group_size: u32,
    pub(crate) smooth_alpha: f32,
}

crate::msl_layout::msl_layout!(QuantActMetal4Params, size = 24, {
    m: 0,
    k: 4,
    x_f16: 8,
    use_smooth: 12,
    group_size: 16,
    smooth_alpha: 20,
});

// Must match `struct QuantMatmulNaxParams` in `metal4/quant_matmul_nax_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct QuantMatmulNaxParams {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) b_stride_elems: u32,
    pub(crate) splits: u32,
    pub(crate) out_f16: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

crate::msl_layout::msl_layout!(QuantMatmulNaxParams, size = 32, {
    m: 0,
    n: 4,
    k: 8,
    b_stride_elems: 12,
    splits: 16,
    out_f16: 20,
    alpha: 24,
    beta: 28,
});

// Must match `struct SmoothW4I8Params` in `metal4/quant_matmul_nax_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct SmoothW4I8Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) group_size: u32,
    pub(crate) splits: u32,
    pub(crate) out_f16: u32,
    pub(crate) scales_bf16: u32,
    pub(crate) alpha: f32,
}

crate::msl_layout::msl_layout!(SmoothW4I8Params, size = 32, {
    m: 0,
    n: 4,
    k: 8,
    group_size: 12,
    splits: 16,
    out_f16: 20,
    scales_bf16: 24,
    alpha: 28,
});

// Must match `struct SplitKReduceParams` in `metal4/quant_matmul_nax_metal4.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub(crate) struct SplitKReduceParams {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) splits: u32,
    pub(crate) out_f16: u32,
    pub(crate) has_sa: u32,
    pub(crate) has_sw: u32,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
}

crate::msl_layout::msl_layout!(SplitKReduceParams, size = 32, {
    m: 0,
    n: 4,
    splits: 8,
    out_f16: 12,
    has_sa: 16,
    has_sw: 20,
    alpha: 24,
    beta: 28,
});

/// Tile geometry for Metal 4.1 NAX GEMM and fused SwiGLU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4NaxTile {
    /// Full prefill tile (`BM = 64, BN = 64`).
    Tile64x64,
    /// Small-batch decode / speculative verification tile (`BM = 16, BN = 64`).
    Tile16x64,
}

impl Metal4NaxTile {
    /// Select optimal tile height for batch/sequence length `m`.
    #[inline]
    #[must_use]
    pub const fn for_m(m: usize) -> Self {
        if m <= MATMUL_METAL4_SMALL_BM {
            Self::Tile16x64
        } else {
            Self::Tile64x64
        }
    }

    /// Output tile height `BM`.
    #[inline]
    #[must_use]
    pub const fn bm(self) -> usize {
        match self {
            Self::Tile64x64 => MATMUL_METAL4_BM,
            Self::Tile16x64 => MATMUL_METAL4_SMALL_BM,
        }
    }

    /// Output tile width `BN`.
    #[inline]
    #[must_use]
    pub const fn bn(self) -> usize {
        MATMUL_METAL4_BN
    }
}

/// High-throughput Metal 4.1 NAX quantized GEMM format (with Split-K support).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4NaxQuantFormat {
    /// 120-TOPS `int8 x int8 -> int32` with per-row activation & weight scales.
    W8A8Int8,
    /// 90-TOPS `int8 x int4 -> int32` (`int4b_format`) with per-row scales.
    W4A8Int8Int4,
    /// 120-TOPS SmoothQuant `W4I8` (affine U4 + channel scale folding -> `int8 x int8 -> int32`).
    SmoothW4I8,
    /// W8A8 `FP8 E4M3 x FP8 E4M3 -> FP32` with per-row scales.
    W8A8Fp8E4M3,
    /// Native MSL 4.1 `MXFP4 x MXFP4` (dual UE8M0 block-32 scale planes).
    W4A4MxFp4,
    /// Native `half x MXFP4` Split-K partial producer (`tgid.z`).
    MxFp4W4A16SplitK,
}

impl Metal4NaxQuantFormat {
    /// Required K-chunk alignment (elements) for each Split-K slice.
    #[inline]
    #[must_use]
    pub const fn k_align(self) -> usize {
        match self {
            Self::W8A8Int8 | Self::W8A8Fp8E4M3 => 16,
            Self::W4A8Int8Int4 | Self::W4A4MxFp4 | Self::MxFp4W4A16SplitK => 32,
            Self::SmoothW4I8 => 64,
        }
    }

    /// Metal 4.1 shader function name for `(self, tile)`.
    #[inline]
    #[must_use]
    pub const fn kernel_name(self, tile: Metal4NaxTile) -> &'static str {
        match (self, tile) {
            (Self::W8A8Int8, Metal4NaxTile::Tile64x64) => "quant_matmul_w8a8_i8_64x64_metal4",
            (Self::W8A8Int8, Metal4NaxTile::Tile16x64) => "quant_matmul_w8a8_i8_16x64_metal4",
            (Self::W4A8Int8Int4, Metal4NaxTile::Tile64x64) => {
                "quant_matmul_w4a8_i8_i4_64x64_metal4"
            }
            (Self::W4A8Int8Int4, Metal4NaxTile::Tile16x64) => {
                "quant_matmul_w4a8_i8_i4_16x64_metal4"
            }
            (Self::SmoothW4I8, Metal4NaxTile::Tile64x64) => "quant_matmul_smooth_w4i8_64x64_metal4",
            (Self::SmoothW4I8, Metal4NaxTile::Tile16x64) => "quant_matmul_smooth_w4i8_16x64_metal4",
            (Self::W8A8Fp8E4M3, Metal4NaxTile::Tile64x64) => "quant_matmul_fp8_fp8_64x64_metal4",
            (Self::W8A8Fp8E4M3, Metal4NaxTile::Tile16x64) => "quant_matmul_fp8_fp8_16x64_metal4",
            (Self::W4A4MxFp4, Metal4NaxTile::Tile64x64) => "quant_matmul_mxfp4_mxfp4_64x64_metal4",
            (Self::W4A4MxFp4, Metal4NaxTile::Tile16x64) => "quant_matmul_mxfp4_mxfp4_16x64_metal4",
            (Self::MxFp4W4A16SplitK, Metal4NaxTile::Tile64x64) => {
                "quant_matmul_mxfp4_w4a16_sk_64x64_metal4"
            }
            (Self::MxFp4W4A16SplitK, Metal4NaxTile::Tile16x64) => {
                "quant_matmul_mxfp4_w4a16_sk_16x64_metal4"
            }
        }
    }
}

/// Format supported by [`Metal4NaxSwiGlu`] (fused Gate + Up + SwiGLU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4NaxSwiGluFormat {
    /// Dense FP16 (`half`).
    F16,
    /// Dense BF16 (`bfloat`).
    Bf16,
    /// Native `half x MXFP4` (E2M1 + UE8M0 scale planes).
    MxFp4,
    /// Native `FP8 E4M3 x FP8 E4M3` with per-row scales.
    Fp8E4M3,
    /// 120-TOPS `int8 x int8 -> int32` with per-row scales.
    W8A8Int8,
    /// 90-TOPS `int8 x int4 -> int32` with per-row scales.
    W4A8Int8Int4,
}

impl Metal4NaxSwiGluFormat {
    /// Shader entry point for fused single-pass Gate+Up+SwiGLU.
    #[inline]
    #[must_use]
    pub const fn kernel_name(self, tile: Metal4NaxTile) -> &'static str {
        match (self, tile) {
            (Self::F16, Metal4NaxTile::Tile64x64) => "quant_matmul_nax_swiglu_f16_64x64_metal4",
            (Self::F16, Metal4NaxTile::Tile16x64) => "quant_matmul_nax_swiglu_f16_16x64_metal4",
            (Self::Bf16, Metal4NaxTile::Tile64x64) => "quant_matmul_nax_swiglu_bf16_64x64_metal4",
            (Self::Bf16, Metal4NaxTile::Tile16x64) => "quant_matmul_nax_swiglu_bf16_16x64_metal4",
            (Self::MxFp4, Metal4NaxTile::Tile64x64) => "quant_matmul_nax_swiglu_mxfp4_64x64_metal4",
            (Self::MxFp4, Metal4NaxTile::Tile16x64) => "quant_matmul_nax_swiglu_mxfp4_16x64_metal4",
            (Self::Fp8E4M3, Metal4NaxTile::Tile64x64) => {
                "quant_matmul_nax_swiglu_fp8_e4m3_64x64_metal4"
            }
            (Self::Fp8E4M3, Metal4NaxTile::Tile16x64) => {
                "quant_matmul_nax_swiglu_fp8_e4m3_16x64_metal4"
            }
            (Self::W8A8Int8, Metal4NaxTile::Tile64x64) => {
                "quant_matmul_nax_swiglu_w8a8_i8_64x64_metal4"
            }
            (Self::W8A8Int8, Metal4NaxTile::Tile16x64) => {
                "quant_matmul_nax_swiglu_w8a8_i8_16x64_metal4"
            }
            (Self::W4A8Int8Int4, Metal4NaxTile::Tile64x64) => {
                "quant_matmul_nax_swiglu_w4a8_i8_i4_64x64_metal4"
            }
            (Self::W4A8Int8Int4, Metal4NaxTile::Tile16x64) => {
                "quant_matmul_nax_swiglu_w4a8_i8_i4_16x64_metal4"
            }
        }
    }

    /// Optional Split-K parallel Gate+Up (`tgid.z in 0..2*splits`) kernel name.
    #[inline]
    #[must_use]
    pub const fn splitk_kernel_name(self) -> Option<&'static str> {
        match self {
            Self::MxFp4 => Some("quant_matmul_nax_swiglu_mxfp4_sk_16x64_metal4"),
            Self::W8A8Int8 => Some("quant_matmul_nax_swiglu_w8a8_sk_16x64_metal4"),
            _ => None,
        }
    }
}

fn require_metal4_1_lib(ctx: &MetalContext, kernel_name: &str) -> Result<()> {
    if !cfg!(has_metal4_1) {
        return Err(MetalError::InvalidConfig(format!(
            "Metal 4.1 NAX kernel '{kernel_name}' requires cfg(has_metal4_1) (macOS 27.0+ / -std=metal4.1)"
        )));
    }
    require_metal4_lib(ctx, kernel_name)
}

fn validate_nax_common(
    label: &str,
    m: usize,
    n: usize,
    k: usize,
    b_stride_elems: usize,
    splits: usize,
    k_align: usize,
) -> Result<bool> {
    if m > i32::MAX as usize
        || n > i32::MAX as usize
        || k > i32::MAX as usize
        || b_stride_elems > i32::MAX as usize
    {
        return Err(MetalError::InvalidConfig(format!(
            "{label} dimensions exceed i32::MAX: m={m}, n={n}, k={k}, b_stride={b_stride_elems}"
        )));
    }
    if m == 0 || n == 0 {
        return Ok(false);
    }
    if k == 0 || splits == 0 {
        return Err(MetalError::InvalidConfig(format!(
            "{label} requires k > 0 and splits >= 1 (got k={k}, splits={splits})"
        )));
    }
    if b_stride_elems < k {
        return Err(MetalError::InvalidConfig(format!(
            "{label} b_stride_elems ({b_stride_elems}) must be >= k ({k})"
        )));
    }
    let chunk_align = splits
        .checked_mul(k_align)
        .ok_or_else(|| MetalError::InvalidConfig(format!("{label} splits*k_align overflow")))?;
    if !k.is_multiple_of(chunk_align) {
        return Err(MetalError::InvalidConfig(format!(
            "{label} requires k ({k}) divisible by splits * k_align ({splits} * {k_align})"
        )));
    }
    if !b_stride_elems.is_multiple_of(k_align) {
        return Err(MetalError::InvalidConfig(format!(
            "{label} requires b_stride_elems ({b_stride_elems}) divisible by k_align ({k_align})"
        )));
    }
    Ok(true)
}

/// Dynamic activation quantization & online SmoothQuant (`alpha = 0.45`)
/// pipeline bundle for Metal 4.1 NAX `W8A8`, `W4A8`, `SmoothW4I8`, `FP8xFP8`,
/// and `MXFP4xMXFP4` paths.
pub struct Metal4QuantAct {
    i8_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    smooth_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fp8_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    mxfp4_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Metal4QuantAct {
    /// Compile all four dynamic activation quantization pipelines.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self> {
        require_metal4_lib(&ctx, "quant_act_i8_metal4")?;
        let mut cache = ctx.pipeline_cache_mut();
        let empty = HashMap::new();
        let i8_pipeline =
            cache.get_or_create_metal4_pipeline(ctx.device(), "quant_act_i8_metal4", &empty)?;
        let smooth_pipeline = cache.get_or_create_metal4_pipeline(
            ctx.device(),
            "quant_act_smooth_scales_metal4",
            &empty,
        )?;
        let fp8_pipeline = cache.get_or_create_metal4_pipeline(
            ctx.device(),
            "quant_act_fp8_e4m3_metal4",
            &empty,
        )?;
        let mxfp4_pipeline =
            cache.get_or_create_metal4_pipeline(ctx.device(), "quant_act_mxfp4_metal4", &empty)?;
        Ok(Self {
            i8_pipeline,
            smooth_pipeline,
            fp8_pipeline,
            mxfp4_pipeline,
        })
    }

    /// Encode dynamic per-row INT8 activation quantization (`X -> AQ, AS`),
    /// optionally applying SmoothQuant inverse channel scales `inv_col_s`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_quant_act_i8(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        inv_col_s: &ProtocolObject<dyn MTLBuffer>,
        aq: &ProtocolObject<dyn MTLBuffer>,
        as_out: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        x_f16: bool,
        use_smooth: bool,
    ) -> Result<()> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let elem_bytes = if x_f16 { 2 } else { 4 };
        let (_, req_a) = checked_mul_elems_and_bytes("quant_act_i8 A", m, k, elem_bytes)?;
        let (_, req_aq) = checked_mul_elems_and_bytes("quant_act_i8 AQ", m, k, 1)?;
        let (_, req_as) = checked_mul_elems_and_bytes("quant_act_i8 AS", m, 1, 4)?;
        if a.length() < req_a || aq.length() < req_aq || as_out.length() < req_as {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_a,
                actual: a.length(),
            });
        }
        if use_smooth && inv_col_s.length() < k.saturating_mul(2) {
            return Err(MetalError::BufferSizeMismatch {
                expected: k.saturating_mul(2),
                actual: inv_col_s.length(),
            });
        }
        let params = QuantActMetal4Params {
            m: m as u32,
            k: k as u32,
            x_f16: u32::from(x_f16),
            use_smooth: u32::from(use_smooth),
            group_size: 64,
            smooth_alpha: SMOOTHQUANT_DEFAULT_ALPHA,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.i8_pipeline);
        // SAFETY: buffer indices 0..=4 match `quant_act_i8_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(inv_col_s), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(aq), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(as_out), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantActMetal4Params>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: m,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode online SmoothQuant per-channel scale calibration (`col_s`,
    /// `inv_col_s`, and per-group `col_gmax`, default `smooth_alpha = 0.45`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_smooth_scales(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        col_s: &ProtocolObject<dyn MTLBuffer>,
        inv_col_s: &ProtocolObject<dyn MTLBuffer>,
        col_gmax: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        x_f16: bool,
        group_size: usize,
        smooth_alpha: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if group_size == 0 {
            return Err(MetalError::InvalidConfig(
                "quant_act_smooth_scales requires group_size > 0".into(),
            ));
        }
        let groups = k.div_ceil(group_size);
        let elem_bytes = if x_f16 { 2 } else { 4 };
        let (_, req_a) = checked_mul_elems_and_bytes("smooth_scales A", m, k, elem_bytes)?;
        if a.length() < req_a
            || col_s.length() < k * 2
            || inv_col_s.length() < k * 2
            || col_gmax.length() < groups * 4
        {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_a,
                actual: a.length(),
            });
        }
        let params = QuantActMetal4Params {
            m: m as u32,
            k: k as u32,
            x_f16: u32::from(x_f16),
            use_smooth: 1,
            group_size: group_size as u32,
            smooth_alpha,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.smooth_pipeline);
        // SAFETY: buffer indices 0..=4 match `quant_act_smooth_scales_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(col_s), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(inv_col_s), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(col_gmax), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantActMetal4Params>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode dynamic per-row OCP FP8 E4M3FN activation quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_quant_act_fp8_e4m3(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        aq: &ProtocolObject<dyn MTLBuffer>,
        as_out: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        x_f16: bool,
    ) -> Result<()> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let elem_bytes = if x_f16 { 2 } else { 4 };
        let (_, req_a) = checked_mul_elems_and_bytes("quant_act_fp8 A", m, k, elem_bytes)?;
        let (_, req_aq) = checked_mul_elems_and_bytes("quant_act_fp8 AQ", m, k, 1)?;
        let (_, req_as) = checked_mul_elems_and_bytes("quant_act_fp8 AS", m, 1, 4)?;
        if a.length() < req_a || aq.length() < req_aq || as_out.length() < req_as {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_a,
                actual: a.length(),
            });
        }
        let params = QuantActMetal4Params {
            m: m as u32,
            k: k as u32,
            x_f16: u32::from(x_f16),
            use_smooth: 0,
            group_size: 32,
            smooth_alpha: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.fp8_pipeline);
        // SAFETY: buffer indices 0..=3 match `quant_act_fp8_e4m3_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(aq), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(as_out), 0, 2);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantActMetal4Params>(), 3);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: m,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode dynamic OCP MXFP4 (group-32 UE8M0 + E2M1) activation quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_quant_act_mxfp4(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        aq: &ProtocolObject<dyn MTLBuffer>,
        as_out: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        x_f16: bool,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if k == 0 || !k.is_multiple_of(32) {
            return Err(MetalError::InvalidConfig(format!(
                "quant_act_mxfp4 requires k > 0 and k % 32 == 0 (got k={k})"
            )));
        }
        let elem_bytes = if x_f16 { 2 } else { 4 };
        let (_, req_a) = checked_mul_elems_and_bytes("quant_act_mxfp4 A", m, k, elem_bytes)?;
        let (_, req_aq) = checked_mul_elems_and_bytes("quant_act_mxfp4 AQ", m, k / 2, 1)?;
        let (_, req_as) = checked_mul_elems_and_bytes("quant_act_mxfp4 AS", m, k / 32, 1)?;
        if a.length() < req_a || aq.length() < req_aq || as_out.length() < req_as {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_a,
                actual: a.length(),
            });
        }
        let params = QuantActMetal4Params {
            m: m as u32,
            k: k as u32,
            x_f16: u32::from(x_f16),
            use_smooth: 0,
            group_size: 32,
            smooth_alpha: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.mxfp4_pipeline);
        // SAFETY: buffer indices 0..=3 match `quant_act_mxfp4_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(aq), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(as_out), 0, 2);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantActMetal4Params>(), 3);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: k / 32,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }
}

/// Split-K partial-sum reducer for Metal 4.1 NAX GEMMs and Parallel Gate+Up SwiGLU.
pub struct Metal4SplitKReduce {
    gemm_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    swiglu_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Metal4SplitKReduce {
    /// Compile Split-K GEMM and SwiGLU reduction pipelines.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self> {
        require_metal4_lib(&ctx, "quant_reduce_splitk_metal4")?;
        let mut cache = ctx.pipeline_cache_mut();
        let empty = HashMap::new();
        let gemm_reduce = cache.get_or_create_metal4_pipeline(
            ctx.device(),
            "quant_reduce_splitk_metal4",
            &empty,
        )?;
        let swiglu_reduce = cache.get_or_create_metal4_pipeline(
            ctx.device(),
            "quant_reduce_splitk_swiglu_metal4",
            &empty,
        )?;
        Ok(Self {
            gemm_reduce,
            swiglu_reduce,
        })
    }

    /// Reduce `Part[splits, M, N]` FP32 partials into `C[M, N]` (`float` or `half`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_reduce(
        &self,
        batch: &mut BatchedCommandBuffer,
        part: &ProtocolObject<dyn MTLBuffer>,
        s_a: &ProtocolObject<dyn MTLBuffer>,
        s_w: &ProtocolObject<dyn MTLBuffer>,
        c: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        splits: usize,
        out_f16: bool,
        has_sa: bool,
        has_sw: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if splits == 0 {
            return Err(MetalError::InvalidConfig(
                "quant_reduce_splitk requires splits >= 1".into(),
            ));
        }
        let total = m.checked_mul(n).ok_or_else(|| {
            MetalError::InvalidConfig(format!("quant_reduce_splitk overflow: {m} * {n}"))
        })?;
        let req_part = total
            .checked_mul(splits)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                MetalError::InvalidConfig("quant_reduce_splitk part buffer size overflow".into())
            })?;
        let req_c = total
            .checked_mul(if out_f16 { 2 } else { 4 })
            .ok_or_else(|| {
                MetalError::InvalidConfig("quant_reduce_splitk output size overflow".into())
            })?;
        if part.length() < req_part || c.length() < req_c {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_part,
                actual: part.length(),
            });
        }
        let params = SplitKReduceParams {
            m: m as u32,
            n: n as u32,
            splits: splits as u32,
            out_f16: u32::from(out_f16),
            has_sa: u32::from(has_sa),
            has_sw: u32::from(has_sw),
            alpha,
            beta,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.gemm_reduce);
        // SAFETY: buffer indices 0..=4 match `quant_reduce_splitk_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(part), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(s_a), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(s_w), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(c), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<SplitKReduceParams>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: total.div_ceil(256),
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
        Ok(())
    }

    /// Reduce `Part[2 * splits, M, N]` parallel Gate+Up FP32 partials directly
    /// into `Y[M, N] = silu(gate) * up * alpha`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_reduce_swiglu(
        &self,
        batch: &mut BatchedCommandBuffer,
        part: &ProtocolObject<dyn MTLBuffer>,
        s_a: &ProtocolObject<dyn MTLBuffer>,
        s_g: &ProtocolObject<dyn MTLBuffer>,
        s_u: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        splits: usize,
        out_f16: bool,
        has_sa: bool,
        has_sw: bool,
        alpha: f32,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if splits == 0 {
            return Err(MetalError::InvalidConfig(
                "quant_reduce_splitk_swiglu requires splits >= 1".into(),
            ));
        }
        let total = m.checked_mul(n).ok_or_else(|| {
            MetalError::InvalidConfig(format!("quant_reduce_splitk_swiglu overflow: {m} * {n}"))
        })?;
        let req_part = total
            .checked_mul(splits * 2)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                MetalError::InvalidConfig("quant_reduce_splitk_swiglu part overflow".into())
            })?;
        let req_y = total
            .checked_mul(if out_f16 { 2 } else { 4 })
            .ok_or_else(|| {
                MetalError::InvalidConfig("quant_reduce_splitk_swiglu output overflow".into())
            })?;
        if part.length() < req_part || y.length() < req_y {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_part,
                actual: part.length(),
            });
        }
        let params = SplitKReduceParams {
            m: m as u32,
            n: n as u32,
            splits: splits as u32,
            out_f16: u32::from(out_f16),
            has_sa: u32::from(has_sa),
            has_sw: u32::from(has_sw),
            alpha,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.swiglu_reduce);
        // SAFETY: buffer indices 0..=5 match `quant_reduce_splitk_swiglu_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(part), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(s_a), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(s_g), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(s_u), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(y), 0, 4);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<SplitKReduceParams>(), 5);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: total.div_ceil(256),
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
        Ok(())
    }
}

/// Metal 4.1 NAX powerhouse GEMM dispatcher supporting W8A8 (`int8 x int8`),
/// W4A8 (`int8 x int4`), SmoothQuant W4I8, FP8xFP8, MXFP4xMXFP4, and Split-K
/// via `tgid.z` across both `64x64` prefill and `16x64` small-M tiles.
pub struct Metal4NaxMatmul {
    pipeline_64x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipeline_16x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    format: Metal4NaxQuantFormat,
}

impl Metal4NaxMatmul {
    /// Compile both `64x64` and `16x64` NAX pipelines for `format`.
    pub fn new(ctx: Arc<MetalContext>, format: Metal4NaxQuantFormat) -> Result<Self> {
        let name_64 = format.kernel_name(Metal4NaxTile::Tile64x64);
        let name_16 = format.kernel_name(Metal4NaxTile::Tile16x64);
        require_metal4_1_lib(&ctx, name_64)?;
        let mut cache = ctx.pipeline_cache_mut();
        let empty = HashMap::new();
        let pipeline_64x64 = cache.get_or_create_metal4_pipeline(ctx.device(), name_64, &empty)?;
        let pipeline_16x64 = cache.get_or_create_metal4_pipeline(ctx.device(), name_16, &empty)?;
        Ok(Self {
            pipeline_64x64,
            pipeline_16x64,
            format,
        })
    }

    /// NAX quantization format this dispatcher was compiled for.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> Metal4NaxQuantFormat {
        self.format
    }

    fn select_pipeline(&self, tile: Metal4NaxTile) -> &ProtocolObject<dyn MTLComputePipelineState> {
        match tile {
            Metal4NaxTile::Tile64x64 => &self.pipeline_64x64,
            Metal4NaxTile::Tile16x64 => &self.pipeline_16x64,
        }
    }

    /// Encode 120-TOPS W8A8 (`int8 x int8 -> int32`), 90-TOPS W4A8 (`int8 x int4 -> int32`),
    /// or W8A8 `FP8 x FP8` matmul with optional Split-K (`splits > 1` writes FP32
    /// partials `[splits, M, N]` to `c` for [`Metal4SplitKReduce::queue_reduce`]).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_scaled_nax(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        s_a: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        s_w: &ProtocolObject<dyn MTLBuffer>,
        c: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        splits: usize,
        out_f16: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if !matches!(
            self.format,
            Metal4NaxQuantFormat::W8A8Int8
                | Metal4NaxQuantFormat::W4A8Int8Int4
                | Metal4NaxQuantFormat::W8A8Fp8E4M3
        ) {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxMatmul::{:?} does not use queue_scaled_nax",
                self.format
            )));
        }
        if !validate_nax_common(
            "Metal4NaxMatmul::queue_scaled_nax",
            m,
            n,
            k,
            b_stride_elems,
            splits,
            self.format.k_align(),
        )? {
            return Ok(());
        }
        let (_, req_a) = checked_mul_elems_and_bytes("queue_scaled_nax A", m, k, 1)?;
        let w_row_bytes = match self.format {
            Metal4NaxQuantFormat::W4A8Int8Int4 => b_stride_elems / 2,
            _ => b_stride_elems,
        };
        let (_, req_w) = checked_mul_elems_and_bytes("queue_scaled_nax W", n, w_row_bytes, 1)?;
        let (_, req_sa) = checked_mul_elems_and_bytes("queue_scaled_nax S_a", m, 1, 4)?;
        let (_, req_sw) = checked_mul_elems_and_bytes("queue_scaled_nax S_w", n, 1, 4)?;
        let c_elem_bytes = if splits > 1 || !out_f16 { 4 } else { 2 };
        let req_c = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(splits))
            .and_then(|v| v.checked_mul(c_elem_bytes))
            .ok_or_else(|| MetalError::InvalidConfig("queue_scaled_nax C overflow".into()))?;
        if a.length() < req_a {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_a,
                actual: a.length(),
            });
        }
        if w.length() < req_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_w,
                actual: w.length(),
            });
        }
        if splits == 1 && s_a.length() < req_sa {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_sa,
                actual: s_a.length(),
            });
        }
        if splits == 1 && s_w.length() < req_sw {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_sw,
                actual: s_w.length(),
            });
        }
        if c.length() < req_c {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_c,
                actual: c.length(),
            });
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: splits as u32,
            out_f16: u32::from(out_f16),
            alpha,
            beta,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=5 match `quant_matmul_{w8a8_i8,w4a8_i8_i4,fp8_fp8}_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(s_a), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(w), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(s_w), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(c), 0, 4);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 5);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: splits,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode 120-TOPS SmoothQuant `W4I8` (affine U4 + channel scale folding ->
    /// double-buffered `int8 x int8 -> int32` NAX) with optional Split-K (`tgid.z`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_smooth_w4i8(
        &self,
        batch: &mut BatchedCommandBuffer,
        x_i8: &ProtocolObject<dyn MTLBuffer>,
        x_sa: &ProtocolObject<dyn MTLBuffer>,
        col_s: &ProtocolObject<dyn MTLBuffer>,
        col_gmax: &ProtocolObject<dyn MTLBuffer>,
        w_u4: &ProtocolObject<dyn MTLBuffer>,
        scales: &ProtocolObject<dyn MTLBuffer>,
        biases: &ProtocolObject<dyn MTLBuffer>,
        c: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
        splits: usize,
        out_f16: bool,
        scales_bf16: bool,
        alpha: f32,
    ) -> Result<()> {
        if self.format != Metal4NaxQuantFormat::SmoothW4I8 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxMatmul::{:?} cannot call queue_smooth_w4i8",
                self.format
            )));
        }
        if !group_size.is_power_of_two() || group_size < 32 {
            return Err(MetalError::InvalidConfig(format!(
                "SmoothW4I8 requires power-of-two group_size >= 32 (got {group_size})"
            )));
        }
        let k_align = group_size.max(64);
        if !validate_nax_common(
            "Metal4NaxMatmul::queue_smooth_w4i8",
            m,
            n,
            k,
            k,
            splits,
            k_align,
        )? {
            return Ok(());
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = SmoothW4I8Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            group_size: group_size as u32,
            splits: splits as u32,
            out_f16: u32::from(out_f16),
            scales_bf16: u32::from(scales_bf16),
            alpha,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=8 match `quant_matmul_smooth_w4i8_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x_i8), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(x_sa), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(col_s), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(col_gmax), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(w_u4), 0, 4);
            encoder.setBuffer_offset_atIndex(Some(scales), 0, 5);
            encoder.setBuffer_offset_atIndex(Some(biases), 0, 6);
            encoder.setBuffer_offset_atIndex(Some(c), 0, 7);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<SmoothW4I8Params>(), 8);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: splits,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode native MSL 4.1 `MXFP4 x MXFP4` (dual UE8M0 blockwise scale planes)
    /// matmul with optional Split-K (`tgid.z`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_mxfp4_mxfp4(
        &self,
        batch: &mut BatchedCommandBuffer,
        a_data: &ProtocolObject<dyn MTLBuffer>,
        a_scales: &ProtocolObject<dyn MTLBuffer>,
        b_data: &ProtocolObject<dyn MTLBuffer>,
        b_scales: &ProtocolObject<dyn MTLBuffer>,
        c: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        splits: usize,
        out_f16: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if self.format != Metal4NaxQuantFormat::W4A4MxFp4 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxMatmul::{:?} cannot call queue_mxfp4_mxfp4",
                self.format
            )));
        }
        if !validate_nax_common(
            "Metal4NaxMatmul::queue_mxfp4_mxfp4",
            m,
            n,
            k,
            b_stride_elems,
            splits,
            32,
        )? {
            return Ok(());
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: splits as u32,
            out_f16: u32::from(out_f16),
            alpha,
            beta,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=5 match `quant_matmul_mxfp4_mxfp4_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a_data), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(a_scales), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(b_data), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(b_scales), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(c), 0, 4);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 5);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: splits,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode Split-K `half x MXFP4` partial producer (`Part[splits, M, N]`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_mxfp4_w4a16_splitk(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        b_data: &ProtocolObject<dyn MTLBuffer>,
        b_scales: &ProtocolObject<dyn MTLBuffer>,
        part: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        splits: usize,
    ) -> Result<()> {
        if self.format != Metal4NaxQuantFormat::MxFp4W4A16SplitK {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxMatmul::{:?} cannot call queue_mxfp4_w4a16_splitk",
                self.format
            )));
        }
        if !validate_nax_common(
            "Metal4NaxMatmul::queue_mxfp4_w4a16_splitk",
            m,
            n,
            k,
            b_stride_elems,
            splits,
            32,
        )? {
            return Ok(());
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: splits as u32,
            out_f16: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=4 match `quant_matmul_mxfp4_w4a16_sk_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(b_data), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(b_scales), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(part), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: splits,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }
}

/// Metal 4.1 Fused NAX SwiGLU dispatcher computing `silu(A @ WG^T) * (A @ WU^T)`
/// in a single on-chip pass with zero intermediate global-memory round-trip,
/// plus optional Split-K parallel Gate+Up dispatch (`tgid.z in 0..2*splits`).
pub struct Metal4NaxSwiGlu {
    pipeline_64x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipeline_16x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pipeline_sk_16x64: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    format: Metal4NaxSwiGluFormat,
}

impl Metal4NaxSwiGlu {
    /// Compile fused SwiGLU pipelines (`64x64`, `16x64`, and Split-K when available).
    pub fn new(ctx: Arc<MetalContext>, format: Metal4NaxSwiGluFormat) -> Result<Self> {
        let name_64 = format.kernel_name(Metal4NaxTile::Tile64x64);
        let name_16 = format.kernel_name(Metal4NaxTile::Tile16x64);
        require_metal4_1_lib(&ctx, name_64)?;
        let mut cache = ctx.pipeline_cache_mut();
        let empty = HashMap::new();
        let pipeline_64x64 = cache.get_or_create_metal4_pipeline(ctx.device(), name_64, &empty)?;
        let pipeline_16x64 = cache.get_or_create_metal4_pipeline(ctx.device(), name_16, &empty)?;
        let pipeline_sk_16x64 = match format.splitk_kernel_name() {
            Some(sk_name) => {
                Some(cache.get_or_create_metal4_pipeline(ctx.device(), sk_name, &empty)?)
            }
            None => None,
        };
        Ok(Self {
            pipeline_64x64,
            pipeline_16x64,
            pipeline_sk_16x64,
            format,
        })
    }

    /// Format this fused SwiGLU dispatcher targets.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> Metal4NaxSwiGluFormat {
        self.format
    }

    fn select_pipeline(&self, tile: Metal4NaxTile) -> &ProtocolObject<dyn MTLComputePipelineState> {
        match tile {
            Metal4NaxTile::Tile64x64 => &self.pipeline_64x64,
            Metal4NaxTile::Tile16x64 => &self.pipeline_16x64,
        }
    }

    /// Encode dense FP16 or BF16 fused NAX SwiGLU (`silu(A @ WG^T) * (A @ WU^T)`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_dense(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        w_gate: &ProtocolObject<dyn MTLBuffer>,
        w_up: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        out_f16: bool,
        alpha: f32,
    ) -> Result<()> {
        if !matches!(
            self.format,
            Metal4NaxSwiGluFormat::F16 | Metal4NaxSwiGluFormat::Bf16
        ) {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxSwiGlu::{:?} cannot call queue_dense",
                self.format
            )));
        }
        if !validate_nax_common("Metal4NaxSwiGlu::queue_dense", m, n, k, k, 1, 1)? {
            return Ok(());
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: k as u32,
            splits: 1,
            out_f16: u32::from(out_f16),
            alpha,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=4 match `quant_matmul_nax_swiglu_{f16,bf16}_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(w_gate), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(w_up), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(y), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: 1,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode fused MXFP4 (`half` A x multiplane E2M1+UE8M0 Gate & Up) SwiGLU.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_mxfp4(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        w_gate: &ProtocolObject<dyn MTLBuffer>,
        s_gate: &ProtocolObject<dyn MTLBuffer>,
        w_up: &ProtocolObject<dyn MTLBuffer>,
        s_up: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        out_f16: bool,
        alpha: f32,
    ) -> Result<()> {
        if self.format != Metal4NaxSwiGluFormat::MxFp4 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxSwiGlu::{:?} cannot call queue_mxfp4",
                self.format
            )));
        }
        if !validate_nax_common(
            "Metal4NaxSwiGlu::queue_mxfp4",
            m,
            n,
            k,
            b_stride_elems,
            1,
            32,
        )? {
            return Ok(());
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: 1,
            out_f16: u32::from(out_f16),
            alpha,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=6 match `quant_matmul_nax_swiglu_mxfp4_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(w_gate), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(s_gate), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(w_up), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(s_up), 0, 4);
            encoder.setBuffer_offset_atIndex(Some(y), 0, 5);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 6);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: 1,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode fused scaled NAX SwiGLU for `Fp8E4M3`, `W8A8Int8`, or `W4A8Int8Int4`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_scaled(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        s_a: &ProtocolObject<dyn MTLBuffer>,
        w_gate: &ProtocolObject<dyn MTLBuffer>,
        s_gate: &ProtocolObject<dyn MTLBuffer>,
        w_up: &ProtocolObject<dyn MTLBuffer>,
        s_up: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        out_f16: bool,
        alpha: f32,
    ) -> Result<()> {
        let k_align = match self.format {
            Metal4NaxSwiGluFormat::Fp8E4M3 | Metal4NaxSwiGluFormat::W8A8Int8 => 16,
            Metal4NaxSwiGluFormat::W4A8Int8Int4 => 32,
            _ => {
                return Err(MetalError::InvalidConfig(format!(
                    "Metal4NaxSwiGlu::{:?} cannot call queue_scaled",
                    self.format
                )));
            }
        };
        if !validate_nax_common(
            "Metal4NaxSwiGlu::queue_scaled",
            m,
            n,
            k,
            b_stride_elems,
            1,
            k_align,
        )? {
            return Ok(());
        }
        let tile = Metal4NaxTile::for_m(m);
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: 1,
            out_f16: u32::from(out_f16),
            alpha,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(self.select_pipeline(tile));
        // SAFETY: buffer indices 0..=7 match `quant_matmul_nax_swiglu_{fp8_e4m3,w8a8_i8,w4a8_i8_i4}_*_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(s_a), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(w_gate), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(s_gate), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(w_up), 0, 4);
            encoder.setBuffer_offset_atIndex(Some(s_up), 0, 5);
            encoder.setBuffer_offset_atIndex(Some(y), 0, 6);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 7);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(tile.bn()),
                height: m.div_ceil(tile.bm()),
                depth: 1,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode Split-K parallel Gate+Up `W8A8` partials (`Part[2 * splits, M, N]`),
    /// to be reduced in one pass by [`Metal4SplitKReduce::queue_reduce_swiglu`].
    #[allow(clippy::too_many_arguments)]
    pub fn queue_w8a8_splitk(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        w_gate: &ProtocolObject<dyn MTLBuffer>,
        w_up: &ProtocolObject<dyn MTLBuffer>,
        part: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        splits: usize,
    ) -> Result<()> {
        if self.format != Metal4NaxSwiGluFormat::W8A8Int8 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxSwiGlu::{:?} cannot call queue_w8a8_splitk",
                self.format
            )));
        }
        let pipeline = self.pipeline_sk_16x64.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("W8A8 Split-K SwiGLU pipeline unavailable".into())
        })?;
        if !validate_nax_common(
            "Metal4NaxSwiGlu::queue_w8a8_splitk",
            m,
            n,
            k,
            b_stride_elems,
            splits,
            16,
        )? {
            return Ok(());
        }
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: splits as u32,
            out_f16: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: buffer indices 0..=4 match `quant_matmul_nax_swiglu_w8a8_sk_16x64_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(w_gate), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(w_up), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(part), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(MATMUL_METAL4_BN),
                height: m.div_ceil(MATMUL_METAL4_SMALL_BM),
                depth: splits * 2,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }

    /// Encode Split-K parallel Gate+Up `MXFP4` partials (`Part[2 * splits, M, N]`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_mxfp4_splitk(
        &self,
        batch: &mut BatchedCommandBuffer,
        a: &ProtocolObject<dyn MTLBuffer>,
        w_gate: &ProtocolObject<dyn MTLBuffer>,
        s_gate: &ProtocolObject<dyn MTLBuffer>,
        w_up: &ProtocolObject<dyn MTLBuffer>,
        s_up: &ProtocolObject<dyn MTLBuffer>,
        part: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
        splits: usize,
    ) -> Result<()> {
        if self.format != Metal4NaxSwiGluFormat::MxFp4 {
            return Err(MetalError::InvalidConfig(format!(
                "Metal4NaxSwiGlu::{:?} cannot call queue_mxfp4_splitk",
                self.format
            )));
        }
        let pipeline = self.pipeline_sk_16x64.as_ref().ok_or_else(|| {
            MetalError::InvalidConfig("MXFP4 Split-K SwiGLU pipeline unavailable".into())
        })?;
        if !validate_nax_common(
            "Metal4NaxSwiGlu::queue_mxfp4_splitk",
            m,
            n,
            k,
            b_stride_elems,
            splits,
            32,
        )? {
            return Ok(());
        }
        let params = QuantMatmulNaxParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b_stride_elems: b_stride_elems as u32,
            splits: splits as u32,
            out_f16: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: buffer indices 0..=6 match `quant_matmul_nax_swiglu_mxfp4_sk_16x64_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(w_gate), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(s_gate), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(w_up), 0, 3);
            encoder.setBuffer_offset_atIndex(Some(s_up), 0, 4);
            encoder.setBuffer_offset_atIndex(Some(part), 0, 5);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantMatmulNaxParams>(), 6);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(MATMUL_METAL4_BN),
                height: m.div_ceil(MATMUL_METAL4_SMALL_BM),
                depth: splits * 2,
            },
            MTLSize {
                width: MATMUL_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
        batch.add_dispatch();
        Ok(())
    }
}

/// Per-row signed decode GEMV (`M = 1..8`) sharing the exact packed weight
/// layout of M5 NAX `W4A8` (`int4b_format`) and `W8A8` (`int8_t`) weights.
pub struct Metal4RowQuantGemv {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bits: Metal4QuantBits,
}

impl Metal4RowQuantGemv {
    /// Compile the per-row signed `Q4` (`int4b_format`) or `Q8` (`int8_t`) decode GEMV pipeline.
    pub fn new(ctx: Arc<MetalContext>, bits: Metal4QuantBits) -> Result<Self> {
        let kernel_name = match bits {
            Metal4QuantBits::Q4 => "quant_gemv_i4_row_metal4",
            Metal4QuantBits::Q8 => "quant_gemv_i8_row_metal4",
        };
        require_metal4_lib(&ctx, kernel_name)?;
        let pipeline = {
            let mut cache = ctx.pipeline_cache_mut();
            cache.get_or_create_metal4_pipeline(ctx.device(), kernel_name, &HashMap::new())?
        };
        Ok(Self { pipeline, bits })
    }

    /// Encode per-row signed `I4` or `I8` decode GEMV (`Y = (X @ W^T) * S_w`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_gemv(
        &self,
        batch: &mut BatchedCommandBuffer,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        scales: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        n: usize,
        k: usize,
        out_f16: bool,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if self.bits == Metal4QuantBits::Q4 && !k.is_multiple_of(2) {
            return Err(MetalError::InvalidConfig(format!(
                "quant_gemv_i4_row_metal4 requires even k (got {k})"
            )));
        }
        let (_, req_x) = checked_mul_elems_and_bytes("row_quant_gemv X", m, k, 2)?;
        let w_row_bytes = if self.bits == Metal4QuantBits::Q4 {
            k / 2
        } else {
            k
        };
        let (_, req_w) = checked_mul_elems_and_bytes("row_quant_gemv W", n, w_row_bytes, 1)?;
        let (_, req_s) = checked_mul_elems_and_bytes("row_quant_gemv scales", n, 1, 4)?;
        let (_, req_y) =
            checked_mul_elems_and_bytes("row_quant_gemv Y", m, n, if out_f16 { 2 } else { 4 })?;
        if x.length() < req_x {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_x,
                actual: x.length(),
            });
        }
        if w.length() < req_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_w,
                actual: w.length(),
            });
        }
        if scales.length() < req_s {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_s,
                actual: scales.length(),
            });
        }
        if y.length() < req_y {
            return Err(MetalError::BufferSizeMismatch {
                expected: req_y,
                actual: y.length(),
            });
        }
        let params = QuantRowGemvMetal4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            out_f16: u32::from(out_f16),
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: buffer indices 0..=4 match `quant_gemv_i{4,8}_row_metal4`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(w), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(scales), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(y), 0, 3);
            let ptr = NonNull::from(&params).cast();
            encoder.setBytes_length_atIndex(ptr, mem::size_of::<QuantRowGemvMetal4Params>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n.div_ceil(QGEMV_METAL4_SIMDGROUPS),
                height: m.div_ceil(QGEMV_METAL4_MAX_M_TILE),
                depth: 1,
            },
            MTLSize {
                width: QGEMV_METAL4_THREADS_PER_GROUP,
                height: 1,
                depth: 1,
            },
        );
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

    // ---------------------------------------------------------------------
    // Metal 4.1 NAX Powerhouse CPU validation & live GPU numerical parity
    // ---------------------------------------------------------------------

    #[test]
    fn nax_powerhouse_param_layouts_and_enums() {
        assert_eq!(mem::size_of::<MatmulSplitKMetal4Params>(), 16);
        assert_eq!(mem::size_of::<QuantRowGemvMetal4Params>(), 16);
        assert_eq!(mem::size_of::<QuantActMetal4Params>(), 24);
        assert_eq!(mem::size_of::<QuantMatmulNaxParams>(), 32);
        assert_eq!(mem::size_of::<SmoothW4I8Params>(), 32);
        assert_eq!(mem::size_of::<SplitKReduceParams>(), 32);

        assert_eq!(Metal4NaxTile::for_m(1), Metal4NaxTile::Tile16x64);
        assert_eq!(Metal4NaxTile::for_m(16), Metal4NaxTile::Tile16x64);
        assert_eq!(Metal4NaxTile::for_m(17), Metal4NaxTile::Tile64x64);
        assert_eq!(Metal4NaxTile::Tile16x64.bm(), 16);
        assert_eq!(Metal4NaxTile::Tile64x64.bm(), 64);
        assert_eq!(Metal4NaxTile::Tile64x64.bn(), 64);

        assert_eq!(
            Metal4NaxQuantFormat::W8A8Int8.kernel_name(Metal4NaxTile::Tile64x64),
            "quant_matmul_w8a8_i8_64x64_metal4"
        );
        assert_eq!(
            Metal4NaxQuantFormat::W4A8Int8Int4.kernel_name(Metal4NaxTile::Tile16x64),
            "quant_matmul_w4a8_i8_i4_16x64_metal4"
        );
        assert_eq!(
            Metal4NaxQuantFormat::SmoothW4I8.kernel_name(Metal4NaxTile::Tile64x64),
            "quant_matmul_smooth_w4i8_64x64_metal4"
        );
        assert_eq!(
            Metal4NaxQuantFormat::W8A8Fp8E4M3.kernel_name(Metal4NaxTile::Tile64x64),
            "quant_matmul_fp8_fp8_64x64_metal4"
        );
        assert_eq!(
            Metal4NaxQuantFormat::W4A4MxFp4.kernel_name(Metal4NaxTile::Tile16x64),
            "quant_matmul_mxfp4_mxfp4_16x64_metal4"
        );
        assert_eq!(
            Metal4NaxQuantFormat::MxFp4W4A16SplitK.kernel_name(Metal4NaxTile::Tile16x64),
            "quant_matmul_mxfp4_w4a16_sk_16x64_metal4"
        );
        assert_eq!(
            Metal4NaxSwiGluFormat::W8A8Int8.splitk_kernel_name(),
            Some("quant_matmul_nax_swiglu_w8a8_sk_16x64_metal4")
        );
        assert_eq!(
            Metal4NaxSwiGluFormat::MxFp4.splitk_kernel_name(),
            Some("quant_matmul_nax_swiglu_mxfp4_sk_16x64_metal4")
        );
        assert_eq!(Metal4NaxSwiGluFormat::F16.splitk_kernel_name(), None);

        // Split-K heuristic saturates 40-core M5 Max on narrow small-M decode and
        // stays at 1 on large prefill.
        assert!(recommended_nax_split_k(40, 8, 512, 4096, 16, 64, 32) >= 2);
        assert_eq!(recommended_nax_split_k(40, 512, 4096, 4096, 64, 64, 32), 1);

        // Validation guards reject misaligned K and zero splits.
        assert!(validate_nax_common("test", 16, 64, 24, 24, 1, 16).is_err());
        assert!(validate_nax_common("test", 16, 64, 64, 64, 0, 16).is_err());
        assert!(validate_nax_common("test", 16, 64, 64, 32, 1, 16).is_err());
        assert!(!validate_nax_common("test", 0, 64, 64, 64, 1, 16).unwrap());
    }

    #[cfg(has_metal4_1)]
    fn encode_fp8_e4m3_cpu(v: f32) -> u8 {
        if v == 0.0 || v.is_nan() {
            return 0;
        }
        let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
        let a = v.abs().min(448.0);
        if a < 1.953_125e-3 {
            let m = (a * 512.0).round().clamp(0.0, 7.0) as u8;
            return sign | m;
        }
        let bits = a.to_bits();
        let e32 = ((bits >> 23) & 0xFF) as i32 - 127;
        let e = e32 + 7;
        if e <= 0 {
            let m = (a * 512.0).round().clamp(0.0, 7.0) as u8;
            return sign | m;
        }
        let frac = (bits & 0x007F_FFFF) as f32 / 8_388_608.0;
        let mut m = (frac * 8.0).round() as i32;
        let mut exp = e;
        if m == 8 {
            m = 0;
            exp += 1;
        }
        if exp > 15 || (exp == 15 && m > 6) {
            return sign | 0x7Eu8;
        }
        sign | ((exp as u8) << 3) | (m as u8)
    }

    #[cfg(has_metal4_1)]
    fn decode_fp8_e4m3_cpu(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as f32;
        if exp == 0 {
            sign * (mant / 512.0)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    #[cfg(has_metal4_1)]
    fn encode_mxfp4_matrix_cpu(vals: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let groups = k / 32;
        let mut data = vec![0u8; rows * (k / 2)];
        let mut scales = vec![0u8; rows * groups];
        for r in 0..rows {
            for g in 0..groups {
                let mut amax = 0.0f32;
                for i in 0..32 {
                    amax = amax.max(vals[r * k + g * 32 + i].abs());
                }
                let e_byte = if amax <= 0.0 {
                    0u8
                } else {
                    let s = amax / 6.0;
                    let bits = s.to_bits();
                    let mut exp = ((bits >> 23) & 0xFF) as i32;
                    if (bits & 0x007F_FFFF) != 0 {
                        exp += 1;
                    }
                    exp.clamp(1, 254) as u8
                };
                scales[r * groups + g] = e_byte;
                let scale = if e_byte == 0 {
                    0.0
                } else {
                    f32::from_bits((e_byte as u32) << 23)
                };
                let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for pair in 0..16 {
                    let mut enc = [0u8; 2];
                    for (j, slot) in enc.iter_mut().enumerate() {
                        let v = vals[r * k + g * 32 + pair * 2 + j] * inv_s;
                        let sign = if v < 0.0 { 8u8 } else { 0u8 };
                        let av = v.abs();
                        let mut best = 0u8;
                        let mut best_d = f32::INFINITY;
                        for (idx, &cand) in LUT.iter().enumerate() {
                            let d = (av - cand).abs();
                            if d < best_d {
                                best_d = d;
                                best = idx as u8;
                            }
                        }
                        *slot = sign | best;
                    }
                    data[r * (k / 2) + g * 16 + pair] = enc[0] | (enc[1] << 4);
                }
            }
        }
        (data, scales)
    }

    #[cfg(has_metal4_1)]
    fn silu_f64(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    #[cfg(has_metal4_1)]
    #[test]
    fn nax_w8a8_and_w4a8_splitk_live_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if !ctx.supports_metal4() {
            return;
        }
        let ctx = Arc::new(ctx);
        let qact = Metal4QuantAct::new(Arc::clone(&ctx)).expect("Metal4QuantAct");
        let reducer = Metal4SplitKReduce::new(Arc::clone(&ctx)).expect("Metal4SplitKReduce");
        let w8a8 = Metal4NaxMatmul::new(Arc::clone(&ctx), Metal4NaxQuantFormat::W8A8Int8)
            .expect("W8A8Int8");
        let w4a8 = Metal4NaxMatmul::new(Arc::clone(&ctx), Metal4NaxQuantFormat::W4A8Int8Int4)
            .expect("W4A8Int8Int4");

        // Test both 64x64 prefill (splits=1) and 16x64 Split-K (splits=4 for W8A8, splits=2 for W4A8).
        for &(m, n, k, splits) in &[(64usize, 64usize, 256usize, 1usize), (12, 64, 256, 4)] {
            let a_f16: Vec<f16> = (0..m * k)
                .map(|i| f16::from_f32((((i * 7 + 3) % 19) as f32 - 9.0) * 0.08))
                .collect();
            let w_i8: Vec<i8> = (0..n * k)
                .map(|i| (((i * 11 + 5) % 21) as i32 - 10) as i8)
                .collect();
            let s_w: Vec<f32> = (0..n).map(|r| 0.015 + (r % 7) as f32 * 0.002).collect();

            let a_buf = MetalBuffer::from_slice(&ctx, &a_f16, BufferUsage::Shared).unwrap();
            let dummy_smooth =
                MetalBuffer::from_slice(&ctx, &vec![f16::from_f32(1.0); k], BufferUsage::Shared)
                    .unwrap();
            let aq_buf = MetalBuffer::<i8>::zeros(&ctx, m * k, BufferUsage::Shared).unwrap();
            let sa_buf = MetalBuffer::<f32>::zeros(&ctx, m, BufferUsage::Shared).unwrap();
            let w_buf = MetalBuffer::from_slice(&ctx, &w_i8, BufferUsage::Shared).unwrap();
            let sw_buf = MetalBuffer::from_slice(&ctx, &s_w, BufferUsage::Shared).unwrap();
            let part_buf =
                MetalBuffer::<f32>::zeros(&ctx, splits * m * n, BufferUsage::Shared).unwrap();
            let c_buf = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();

            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            qact.queue_quant_act_i8(
                &mut batch,
                a_buf.metal_buffer(),
                dummy_smooth.metal_buffer(),
                aq_buf.metal_buffer(),
                sa_buf.metal_buffer(),
                m,
                k,
                true,
                false,
            )
            .unwrap();
            if splits == 1 {
                w8a8.queue_scaled_nax(
                    &mut batch,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    w_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    c_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    k,
                    1,
                    false,
                    1.0,
                    0.0,
                )
                .unwrap();
            } else {
                w8a8.queue_scaled_nax(
                    &mut batch,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    w_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    part_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    k,
                    splits,
                    false,
                    1.0,
                    0.0,
                )
                .unwrap();
                reducer
                    .queue_reduce(
                        &mut batch,
                        part_buf.metal_buffer(),
                        sa_buf.metal_buffer(),
                        sw_buf.metal_buffer(),
                        c_buf.metal_buffer(),
                        m,
                        n,
                        splits,
                        false,
                        true,
                        true,
                        1.0,
                        0.0,
                    )
                    .unwrap();
            }
            batch.execute().unwrap();

            let aq = aq_buf.as_slice();
            let sa = sa_buf.as_slice();
            let c_gpu = c_buf.as_slice();
            for r in 0..m {
                for col in 0..n {
                    let mut exact_i32 = 0i64;
                    for kk in 0..k {
                        exact_i32 += i64::from(aq[r * k + kk]) * i64::from(w_i8[col * k + kk]);
                    }
                    let expected = (exact_i32 as f64) * f64::from(sa[r]) * f64::from(s_w[col]);
                    let got = c_gpu[r * n + col];
                    let tol = 1e-3f32.max(expected.abs() as f32 * 1e-3);
                    assert!(
                        (got - expected as f32).abs() <= tol,
                        "W8A8 splits={splits} mismatch at ({r},{col}): got={got}, ref={expected}"
                    );
                }
            }

            // Now test 90-TOPS W4A8 (`int8 x int4b_format -> int32`) on the exact same quantized activations.
            let w4_splits = splits.min(2);
            let q4_at = |row: usize, col: usize| -> i8 {
                let v = ((row * 5 + col * 3 + 2) % 15) as i8 - 7; // [-7..7]
                v
            };
            let mut w4_packed = vec![0u8; n * (k / 2)];
            for r in 0..n {
                for col in (0..k).step_by(2) {
                    let lo = (q4_at(r, col) & 0x0F) as u8;
                    let hi = (q4_at(r, col + 1) & 0x0F) as u8;
                    w4_packed[r * (k / 2) + col / 2] = lo | (hi << 4);
                }
            }
            let w4_buf = MetalBuffer::from_slice(&ctx, &w4_packed, BufferUsage::Shared).unwrap();
            let c4_buf = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
            let mut batch4 = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            if w4_splits == 1 {
                w4a8.queue_scaled_nax(
                    &mut batch4,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    w4_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    c4_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    k,
                    1,
                    false,
                    1.0,
                    0.0,
                )
                .unwrap();
            } else {
                w4a8.queue_scaled_nax(
                    &mut batch4,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    w4_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    part_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    k,
                    w4_splits,
                    false,
                    1.0,
                    0.0,
                )
                .unwrap();
                reducer
                    .queue_reduce(
                        &mut batch4,
                        part_buf.metal_buffer(),
                        sa_buf.metal_buffer(),
                        sw_buf.metal_buffer(),
                        c4_buf.metal_buffer(),
                        m,
                        n,
                        w4_splits,
                        false,
                        true,
                        true,
                        1.0,
                        0.0,
                    )
                    .unwrap();
            }
            batch4.execute().unwrap();

            let c4_gpu = c4_buf.as_slice();
            for r in 0..m {
                for col in 0..n {
                    let mut exact_i32 = 0i64;
                    for kk in 0..k {
                        exact_i32 += i64::from(aq[r * k + kk]) * i64::from(q4_at(col, kk));
                    }
                    let expected = (exact_i32 as f64) * f64::from(sa[r]) * f64::from(s_w[col]);
                    let got = c4_gpu[r * n + col];
                    let tol = 1e-3f32.max(expected.abs() as f32 * 1e-3);
                    assert!(
                        (got - expected as f32).abs() <= tol,
                        "W4A8 splits={w4_splits} mismatch at ({r},{col}): got={got}, ref={expected}"
                    );
                }
            }
        }
    }

    #[cfg(has_metal4_1)]
    #[test]
    fn nax_smooth_w4i8_fp8_mxfp4_and_dense_splitk_live_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if !ctx.supports_metal4() {
            return;
        }
        let ctx = Arc::new(ctx);
        let qact = Metal4QuantAct::new(Arc::clone(&ctx)).expect("Metal4QuantAct");
        let reducer = Metal4SplitKReduce::new(Arc::clone(&ctx)).expect("Metal4SplitKReduce");

        // 1) Online SmoothQuant (alpha=0.45) + 120-TOPS SmoothW4I8 (splits=1 and splits=2)
        let smooth_op = Metal4NaxMatmul::new(Arc::clone(&ctx), Metal4NaxQuantFormat::SmoothW4I8)
            .expect("SmoothW4I8");
        for &(m, n, k, gs, splits) in &[
            (64usize, 64usize, 256usize, 64usize, 1usize),
            (10, 64, 256, 64, 2),
        ] {
            // Deliberately add outlier channels to exercise SmoothQuant alpha=0.45 migration!
            let a_f16: Vec<f16> = (0..m * k)
                .map(|i| {
                    let col = i % k;
                    let base = (((i * 5 + 1) % 13) as f32 - 6.0) * 0.08;
                    let scale = if col % 31 == 0 { 8.0 } else { 1.0 };
                    f16::from_f32(base * scale)
                })
                .collect();
            let groups = k / gs;
            let q_at = |r: usize, c: usize| ((r * 3 + c * 5 + 2) % 16) as u8;
            let mut w_u4 = vec![0u8; n * (k / 2)];
            for r in 0..n {
                for c in (0..k).step_by(2) {
                    w_u4[r * (k / 2) + c / 2] = q_at(r, c) | (q_at(r, c + 1) << 4);
                }
            }
            let scales: Vec<f16> = (0..n * groups)
                .map(|i| f16::from_f32(0.02 + (i % 5) as f32 * 0.005))
                .collect();
            let biases: Vec<f16> = (0..n * groups)
                .map(|i| f16::from_f32(-0.15 + (i % 7) as f32 * 0.02))
                .collect();

            let a_buf = MetalBuffer::from_slice(&ctx, &a_f16, BufferUsage::Shared).unwrap();
            let col_s = MetalBuffer::<f16>::zeros(&ctx, k, BufferUsage::Shared).unwrap();
            let inv_col_s = MetalBuffer::<f16>::zeros(&ctx, k, BufferUsage::Shared).unwrap();
            let col_gmax = MetalBuffer::<f32>::zeros(&ctx, groups, BufferUsage::Shared).unwrap();
            let aq = MetalBuffer::<i8>::zeros(&ctx, m * k, BufferUsage::Shared).unwrap();
            let sa = MetalBuffer::<f32>::zeros(&ctx, m, BufferUsage::Shared).unwrap();
            let w_buf = MetalBuffer::from_slice(&ctx, &w_u4, BufferUsage::Shared).unwrap();
            let s_buf = MetalBuffer::from_slice(&ctx, &scales, BufferUsage::Shared).unwrap();
            let b_buf = MetalBuffer::from_slice(&ctx, &biases, BufferUsage::Shared).unwrap();
            let part =
                MetalBuffer::<f32>::zeros(&ctx, splits * m * n, BufferUsage::Shared).unwrap();
            let out = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();

            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            qact.queue_smooth_scales(
                &mut batch,
                a_buf.metal_buffer(),
                col_s.metal_buffer(),
                inv_col_s.metal_buffer(),
                col_gmax.metal_buffer(),
                m,
                k,
                true,
                gs,
                SMOOTHQUANT_DEFAULT_ALPHA,
            )
            .unwrap();
            qact.queue_quant_act_i8(
                &mut batch,
                a_buf.metal_buffer(),
                inv_col_s.metal_buffer(),
                aq.metal_buffer(),
                sa.metal_buffer(),
                m,
                k,
                true,
                true,
            )
            .unwrap();
            if splits == 1 {
                smooth_op
                    .queue_smooth_w4i8(
                        &mut batch,
                        aq.metal_buffer(),
                        sa.metal_buffer(),
                        col_s.metal_buffer(),
                        col_gmax.metal_buffer(),
                        w_buf.metal_buffer(),
                        s_buf.metal_buffer(),
                        b_buf.metal_buffer(),
                        out.metal_buffer(),
                        m,
                        n,
                        k,
                        gs,
                        1,
                        false,
                        false,
                        1.0,
                    )
                    .unwrap();
            } else {
                smooth_op
                    .queue_smooth_w4i8(
                        &mut batch,
                        aq.metal_buffer(),
                        sa.metal_buffer(),
                        col_s.metal_buffer(),
                        col_gmax.metal_buffer(),
                        w_buf.metal_buffer(),
                        s_buf.metal_buffer(),
                        b_buf.metal_buffer(),
                        part.metal_buffer(),
                        m,
                        n,
                        k,
                        gs,
                        splits,
                        false,
                        false,
                        1.0,
                    )
                    .unwrap();
                reducer
                    .queue_reduce(
                        &mut batch,
                        part.metal_buffer(),
                        sa.metal_buffer(),
                        sa.metal_buffer(),
                        out.metal_buffer(),
                        m,
                        n,
                        splits,
                        false,
                        false,
                        false,
                        1.0,
                        0.0,
                    )
                    .unwrap();
            }
            batch.execute().unwrap();

            let gpu = out.as_slice();
            let mut sum_sq_err = 0.0f64;
            let mut sum_sq_ref = 0.0f64;
            for r in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        let g = kk / gs;
                        let w = f64::from(q_at(col, kk))
                            * f64::from(scales[col * groups + g].to_f32())
                            + f64::from(biases[col * groups + g].to_f32());
                        acc += f64::from(a_f16[r * k + kk].to_f32()) * w;
                    }
                    let got = f64::from(gpu[r * n + col]);
                    assert!(got.is_finite(), "SmoothW4I8 NaN/Inf at ({r},{col})");
                    sum_sq_err += (got - acc).powi(2);
                    sum_sq_ref += acc.powi(2);
                }
            }
            let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_l2 < 0.05,
                "SmoothW4I8 splits={splits} relative L2 error too high: {rel_l2:.4}"
            );
        }

        // 2) W8A8 FP8 x FP8 (splits=2 + reduce)
        let fp8_op = Metal4NaxMatmul::new(Arc::clone(&ctx), Metal4NaxQuantFormat::W8A8Fp8E4M3)
            .expect("W8A8Fp8E4M3");
        let (m, n, k, splits) = (12usize, 64usize, 128usize, 2usize);
        let a_f16: Vec<f16> = (0..m * k)
            .map(|i| f16::from_f32((((i * 3 + 1) % 15) as f32 - 7.0) * 0.1))
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.15)
            .collect();
        let w_fp8: Vec<u8> = w_f32.iter().map(|&v| encode_fp8_e4m3_cpu(v)).collect();
        let sw_fp8: Vec<f32> = (0..n).map(|r| 0.5 + (r % 5) as f32 * 0.1).collect();
        let a_buf = MetalBuffer::from_slice(&ctx, &a_f16, BufferUsage::Shared).unwrap();
        let aq_fp8 = MetalBuffer::<u8>::zeros(&ctx, m * k, BufferUsage::Shared).unwrap();
        let sa_fp8 = MetalBuffer::<f32>::zeros(&ctx, m, BufferUsage::Shared).unwrap();
        let w_buf = MetalBuffer::from_slice(&ctx, &w_fp8, BufferUsage::Shared).unwrap();
        let sw_buf = MetalBuffer::from_slice(&ctx, &sw_fp8, BufferUsage::Shared).unwrap();
        let part = MetalBuffer::<f32>::zeros(&ctx, splits * m * n, BufferUsage::Shared).unwrap();
        let out = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
        qact.queue_quant_act_fp8_e4m3(
            &mut batch,
            a_buf.metal_buffer(),
            aq_fp8.metal_buffer(),
            sa_fp8.metal_buffer(),
            m,
            k,
            true,
        )
        .unwrap();
        fp8_op
            .queue_scaled_nax(
                &mut batch,
                aq_fp8.metal_buffer(),
                sa_fp8.metal_buffer(),
                w_buf.metal_buffer(),
                sw_buf.metal_buffer(),
                part.metal_buffer(),
                m,
                n,
                k,
                k,
                splits,
                false,
                1.0,
                0.0,
            )
            .unwrap();
        reducer
            .queue_reduce(
                &mut batch,
                part.metal_buffer(),
                sa_fp8.metal_buffer(),
                sw_buf.metal_buffer(),
                out.metal_buffer(),
                m,
                n,
                splits,
                false,
                true,
                true,
                1.0,
                0.0,
            )
            .unwrap();
        batch.execute().unwrap();
        let aq_s = aq_fp8.as_slice();
        let sa_s = sa_fp8.as_slice();
        let out_s = out.as_slice();
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += f64::from(decode_fp8_e4m3_cpu(aq_s[r * k + kk]))
                        * f64::from(decode_fp8_e4m3_cpu(w_fp8[col * k + kk]));
                }
                let expected = acc * f64::from(sa_s[r]) * f64::from(sw_fp8[col]);
                let got = out_s[r * n + col];
                let tol = 2e-2f32.max(expected.abs() as f32 * 2e-2);
                assert!(
                    (got - expected as f32).abs() <= tol,
                    "FP8xFP8 Split-K mismatch at ({r},{col}): got={got}, ref={expected}"
                );
            }
        }

        // 3) Native MXFP4 x MXFP4 (dual UE8M0) + MXFP4 W4A16 Split-K
        let mx_w4a4 = Metal4NaxMatmul::new(Arc::clone(&ctx), Metal4NaxQuantFormat::W4A4MxFp4)
            .expect("W4A4MxFp4");
        let mx_w4a16 =
            Metal4NaxMatmul::new(Arc::clone(&ctx), Metal4NaxQuantFormat::MxFp4W4A16SplitK)
                .expect("MxFp4W4A16SplitK");
        let (b_mx_data, b_mx_scales) = encode_mxfp4_matrix_cpu(&w_f32, n, k);
        let a_mx_data = MetalBuffer::<u8>::zeros(&ctx, m * (k / 2), BufferUsage::Shared).unwrap();
        let a_mx_scales =
            MetalBuffer::<u8>::zeros(&ctx, m * (k / 32), BufferUsage::Shared).unwrap();
        let b_mx_dbuf = MetalBuffer::from_slice(&ctx, &b_mx_data, BufferUsage::Shared).unwrap();
        let b_mx_sbuf = MetalBuffer::from_slice(&ctx, &b_mx_scales, BufferUsage::Shared).unwrap();
        let out_mx44 = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        let out_mx16 = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        let mut batch_mx = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
        qact.queue_quant_act_mxfp4(
            &mut batch_mx,
            a_buf.metal_buffer(),
            a_mx_data.metal_buffer(),
            a_mx_scales.metal_buffer(),
            m,
            k,
            true,
        )
        .unwrap();
        mx_w4a4
            .queue_mxfp4_mxfp4(
                &mut batch_mx,
                a_mx_data.metal_buffer(),
                a_mx_scales.metal_buffer(),
                b_mx_dbuf.metal_buffer(),
                b_mx_sbuf.metal_buffer(),
                out_mx44.metal_buffer(),
                m,
                n,
                k,
                k,
                1,
                false,
                1.0,
                0.0,
            )
            .unwrap();
        mx_w4a16
            .queue_mxfp4_w4a16_splitk(
                &mut batch_mx,
                a_buf.metal_buffer(),
                b_mx_dbuf.metal_buffer(),
                b_mx_sbuf.metal_buffer(),
                part.metal_buffer(),
                m,
                n,
                k,
                k,
                splits,
            )
            .unwrap();
        reducer
            .queue_reduce(
                &mut batch_mx,
                part.metal_buffer(),
                sa_fp8.metal_buffer(),
                sw_buf.metal_buffer(),
                out_mx16.metal_buffer(),
                m,
                n,
                splits,
                false,
                false,
                false,
                1.0,
                0.0,
            )
            .unwrap();
        batch_mx.execute().unwrap();

        let mut err44 = 0.0f64;
        let mut err16 = 0.0f64;
        let mut norm = 0.0f64;
        for r in 0..m {
            for col in 0..n {
                let mut ref_v = 0.0f64;
                for kk in 0..k {
                    ref_v += f64::from(a_f16[r * k + kk].to_f32()) * f64::from(w_f32[col * k + kk]);
                }
                let g44 = f64::from(out_mx44.as_slice()[r * n + col]);
                let g16 = f64::from(out_mx16.as_slice()[r * n + col]);
                assert!(g44.is_finite() && g16.is_finite());
                err44 += (g44 - ref_v).powi(2);
                err16 += (g16 - ref_v).powi(2);
                norm += ref_v.powi(2);
            }
        }
        assert!(
            (err16 / norm.max(1e-12)).sqrt() < 0.16,
            "MXFP4 W4A16 Split-K rel L2 too high: {:.4}",
            (err16 / norm).sqrt()
        );
        assert!(
            (err44 / norm.max(1e-12)).sqrt() < 0.22,
            "MXFP4xMXFP4 W4A4 rel L2 too high: {:.4}",
            (err44 / norm).sqrt()
        );

        // 4) Dense FP16 Split-K (16x64, splits=2) + Reduce
        let dense_sk =
            Metal4MatmulSplitK::new(Arc::clone(&ctx), Metal4MatmulDtype::F16).expect("DenseSplitK");
        let w_f16: Vec<f16> = w_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let w_f16_buf = MetalBuffer::from_slice(&ctx, &w_f16, BufferUsage::Shared).unwrap();
        let out_sk = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        let mut batch_sk = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
        dense_sk
            .queue_splitk(
                &mut batch_sk,
                a_buf.metal_buffer(),
                w_f16_buf.metal_buffer(),
                part.metal_buffer(),
                m,
                n,
                k,
                splits,
            )
            .unwrap();
        reducer
            .queue_reduce(
                &mut batch_sk,
                part.metal_buffer(),
                sa_fp8.metal_buffer(),
                sw_buf.metal_buffer(),
                out_sk.metal_buffer(),
                m,
                n,
                splits,
                false,
                false,
                false,
                1.0,
                0.0,
            )
            .unwrap();
        batch_sk.execute().unwrap();
        for r in 0..m {
            for col in 0..n {
                let mut ref_v = 0.0f64;
                for kk in 0..k {
                    ref_v += f64::from(a_f16[r * k + kk].to_f32())
                        * f64::from(w_f16[col * k + kk].to_f32());
                }
                let got = out_sk.as_slice()[r * n + col];
                let tol = 1e-2f32.max(ref_v.abs() as f32 * 5e-3);
                assert!(
                    (got - ref_v as f32).abs() <= tol,
                    "Dense Split-K F16 mismatch at ({r},{col}): got={got}, ref={ref_v}"
                );
            }
        }
    }

    #[cfg(has_metal4_1)]
    #[test]
    fn nax_fused_swiglu_and_row_gemv_live_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if !ctx.supports_metal4() {
            return;
        }
        let ctx = Arc::new(ctx);
        let swiglu_f16 =
            Metal4NaxSwiGlu::new(Arc::clone(&ctx), Metal4NaxSwiGluFormat::F16).expect("SwiGLU F16");
        let swiglu_w8a8 = Metal4NaxSwiGlu::new(Arc::clone(&ctx), Metal4NaxSwiGluFormat::W8A8Int8)
            .expect("SwiGLU W8A8");
        let reducer = Metal4SplitKReduce::new(Arc::clone(&ctx)).expect("Metal4SplitKReduce");

        // 1) Fused dense FP16 SwiGLU (both 16x64 and 64x64 tiles)
        for &(m, n, k) in &[(10usize, 64usize, 128usize), (64, 64, 128)] {
            let a_f16: Vec<f16> = (0..m * k)
                .map(|i| f16::from_f32((((i * 5 + 1) % 11) as f32 - 5.0) * 0.08))
                .collect();
            let wg_f16: Vec<f16> = (0..n * k)
                .map(|i| f16::from_f32((((i * 3 + 2) % 13) as f32 - 6.0) * 0.07))
                .collect();
            let wu_f16: Vec<f16> = (0..n * k)
                .map(|i| f16::from_f32((((i * 7 + 4) % 9) as f32 - 4.0) * 0.09))
                .collect();
            let a_buf = MetalBuffer::from_slice(&ctx, &a_f16, BufferUsage::Shared).unwrap();
            let wg_buf = MetalBuffer::from_slice(&ctx, &wg_f16, BufferUsage::Shared).unwrap();
            let wu_buf = MetalBuffer::from_slice(&ctx, &wu_f16, BufferUsage::Shared).unwrap();
            let y_buf = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();

            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            swiglu_f16
                .queue_dense(
                    &mut batch,
                    a_buf.metal_buffer(),
                    wg_buf.metal_buffer(),
                    wu_buf.metal_buffer(),
                    y_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    false,
                    1.0,
                )
                .unwrap();
            batch.execute().unwrap();

            let y_gpu = y_buf.as_slice();
            for r in 0..m {
                for col in 0..n {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for kk in 0..k {
                        let av = f64::from(a_f16[r * k + kk].to_f32());
                        g += av * f64::from(wg_f16[col * k + kk].to_f32());
                        u += av * f64::from(wu_f16[col * k + kk].to_f32());
                    }
                    let expected = silu_f64(g) * u;
                    let got = y_gpu[r * n + col];
                    let tol = 2e-2f32.max(expected.abs() as f32 * 2e-2);
                    assert!(
                        (got - expected as f32).abs() <= tol,
                        "Fused SwiGLU F16 (m={m}) mismatch at ({r},{col}): got={got}, ref={expected}"
                    );
                }
            }
        }

        // 2) Fused W8A8 SwiGLU: single-pass AND Split-K parallel Gate+Up (2*splits)
        let (m, n, k, splits) = (12usize, 64usize, 128usize, 2usize);
        let a_i8: Vec<i8> = (0..m * k)
            .map(|i| (((i * 5 + 3) % 17) as i32 - 8) as i8)
            .collect();
        let wg_i8: Vec<i8> = (0..n * k)
            .map(|i| (((i * 3 + 1) % 15) as i32 - 7) as i8)
            .collect();
        let wu_i8: Vec<i8> = (0..n * k)
            .map(|i| (((i * 7 + 2) % 13) as i32 - 6) as i8)
            .collect();
        let sa: Vec<f32> = (0..m).map(|r| 0.02 + r as f32 * 0.001).collect();
        let sg: Vec<f32> = (0..n).map(|r| 0.03 + (r % 5) as f32 * 0.002).collect();
        let su: Vec<f32> = (0..n).map(|r| 0.025 + (r % 7) as f32 * 0.002).collect();

        let a_buf = MetalBuffer::from_slice(&ctx, &a_i8, BufferUsage::Shared).unwrap();
        let wg_buf = MetalBuffer::from_slice(&ctx, &wg_i8, BufferUsage::Shared).unwrap();
        let wu_buf = MetalBuffer::from_slice(&ctx, &wu_i8, BufferUsage::Shared).unwrap();
        let sa_buf = MetalBuffer::from_slice(&ctx, &sa, BufferUsage::Shared).unwrap();
        let sg_buf = MetalBuffer::from_slice(&ctx, &sg, BufferUsage::Shared).unwrap();
        let su_buf = MetalBuffer::from_slice(&ctx, &su, BufferUsage::Shared).unwrap();
        let y_single = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        let y_splitk = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
        let part =
            MetalBuffer::<f32>::zeros(&ctx, 2 * splits * m * n, BufferUsage::Shared).unwrap();

        let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
        swiglu_w8a8
            .queue_scaled(
                &mut batch,
                a_buf.metal_buffer(),
                sa_buf.metal_buffer(),
                wg_buf.metal_buffer(),
                sg_buf.metal_buffer(),
                wu_buf.metal_buffer(),
                su_buf.metal_buffer(),
                y_single.metal_buffer(),
                m,
                n,
                k,
                k,
                false,
                1.0,
            )
            .unwrap();
        swiglu_w8a8
            .queue_w8a8_splitk(
                &mut batch,
                a_buf.metal_buffer(),
                wg_buf.metal_buffer(),
                wu_buf.metal_buffer(),
                part.metal_buffer(),
                m,
                n,
                k,
                k,
                splits,
            )
            .unwrap();
        reducer
            .queue_reduce_swiglu(
                &mut batch,
                part.metal_buffer(),
                sa_buf.metal_buffer(),
                sg_buf.metal_buffer(),
                su_buf.metal_buffer(),
                y_splitk.metal_buffer(),
                m,
                n,
                splits,
                false,
                true,
                true,
                1.0,
            )
            .unwrap();
        batch.execute().unwrap();

        for r in 0..m {
            for col in 0..n {
                let mut gi = 0i64;
                let mut ui = 0i64;
                for kk in 0..k {
                    let av = i64::from(a_i8[r * k + kk]);
                    gi += av * i64::from(wg_i8[col * k + kk]);
                    ui += av * i64::from(wu_i8[col * k + kk]);
                }
                let g = (gi as f64) * f64::from(sa[r]) * f64::from(sg[col]);
                let u = (ui as f64) * f64::from(sa[r]) * f64::from(su[col]);
                let expected = silu_f64(g) * u;
                let g1 = y_single.as_slice()[r * n + col];
                let g2 = y_splitk.as_slice()[r * n + col];
                let tol = 2e-3f32.max(expected.abs() as f32 * 2e-3);
                assert!(
                    (g1 - expected as f32).abs() <= tol,
                    "Fused W8A8 SwiGLU single-pass mismatch at ({r},{col}): got={g1}, ref={expected}"
                );
                assert!(
                    (g2 - expected as f32).abs() <= tol,
                    "Fused W8A8 SwiGLU Split-K mismatch at ({r},{col}): got={g2}, ref={expected}"
                );
            }
        }

        // 3) Per-row signed I4 & I8 decode GEMV (M = 6, K = 128)
        let row_gemv_i4 =
            Metal4RowQuantGemv::new(Arc::clone(&ctx), Metal4QuantBits::Q4).expect("RowGemv I4");
        let row_gemv_i8 =
            Metal4RowQuantGemv::new(Arc::clone(&ctx), Metal4QuantBits::Q8).expect("RowGemv I8");
        let (gm, gn, gk) = (6usize, 32usize, 128usize);
        let gx: Vec<f16> = (0..gm * gk)
            .map(|i| f16::from_f32((((i * 5 + 1) % 13) as f32 - 6.0) * 0.1))
            .collect();
        let gscales: Vec<f32> = (0..gn).map(|r| 0.04 + (r % 5) as f32 * 0.01).collect();
        let gw_i8: Vec<i8> = (0..gn * gk)
            .map(|i| (((i * 7 + 3) % 19) as i32 - 9) as i8)
            .collect();
        let gq4 = |r: usize, c: usize| -> i8 { (((r * 3 + c * 5 + 1) % 15) as i8) - 7 };
        let mut gw_i4 = vec![0u8; gn * (gk / 2)];
        for r in 0..gn {
            for c in (0..gk).step_by(2) {
                gw_i4[r * (gk / 2) + c / 2] =
                    ((gq4(r, c) & 0x0F) as u8) | (((gq4(r, c + 1) & 0x0F) as u8) << 4);
            }
        }
        let gx_buf = MetalBuffer::from_slice(&ctx, &gx, BufferUsage::Shared).unwrap();
        let gs_buf = MetalBuffer::from_slice(&ctx, &gscales, BufferUsage::Shared).unwrap();
        let gwi4_buf = MetalBuffer::from_slice(&ctx, &gw_i4, BufferUsage::Shared).unwrap();
        let gwi8_buf = MetalBuffer::from_slice(&ctx, &gw_i8, BufferUsage::Shared).unwrap();
        let gy_i4 = MetalBuffer::<f32>::zeros(&ctx, gm * gn, BufferUsage::Shared).unwrap();
        let gy_i8 = MetalBuffer::<f32>::zeros(&ctx, gm * gn, BufferUsage::Shared).unwrap();

        let mut gbatch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
        row_gemv_i4
            .queue_gemv(
                &mut gbatch,
                gx_buf.metal_buffer(),
                gwi4_buf.metal_buffer(),
                gs_buf.metal_buffer(),
                gy_i4.metal_buffer(),
                gm,
                gn,
                gk,
                false,
            )
            .unwrap();
        row_gemv_i8
            .queue_gemv(
                &mut gbatch,
                gx_buf.metal_buffer(),
                gwi8_buf.metal_buffer(),
                gs_buf.metal_buffer(),
                gy_i8.metal_buffer(),
                gm,
                gn,
                gk,
                false,
            )
            .unwrap();
        gbatch.execute().unwrap();

        for r in 0..gm {
            for col in 0..gn {
                let mut ref_i4 = 0.0f64;
                let mut ref_i8 = 0.0f64;
                for kk in 0..gk {
                    let xv = f64::from(gx[r * gk + kk].to_f32());
                    ref_i4 += xv * f64::from(gq4(col, kk));
                    ref_i8 += xv * f64::from(gw_i8[col * gk + kk]);
                }
                ref_i4 *= f64::from(gscales[col]);
                ref_i8 *= f64::from(gscales[col]);
                let got4 = gy_i4.as_slice()[r * gn + col];
                let got8 = gy_i8.as_slice()[r * gn + col];
                let tol4 = 1e-2f32.max(ref_i4.abs() as f32 * 5e-3);
                let tol8 = 1e-2f32.max(ref_i8.abs() as f32 * 5e-3);
                assert!(
                    (got4 - ref_i4 as f32).abs() <= tol4,
                    "RowGemv I4 mismatch at ({r},{col}): got={got4}, ref={ref_i4}"
                );
                assert!(
                    (got8 - ref_i8 as f32).abs() <= tol8,
                    "RowGemv I8 mismatch at ({r},{col}): got={got8}, ref={ref_i8}"
                );
            }
        }
    }
}
