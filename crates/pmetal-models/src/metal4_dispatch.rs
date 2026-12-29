//! Optional Metal 4 / MPP linear acceleration hook for `pmetal-runtime`.
//!
//! Wraps [`Metal4Matmul::queue_raw_buffers`] (F16/BF16) and
//! [`Metal4QuantGemv::queue_gemv_raw_buffers`] (affine 4-bit/8-bit decode GEMV)
//! behind [`ExternalLinearAccelerator`].
//!
//! To avoid introducing per-layer GPU sync stalls, dispatch happens **only**
//! when every input array already holds an evaluated, row-contiguous
//! [`pmetal_runtime::inline_array::ExternalBufferView`] backed by a 16-KiB page-aligned unified-memory Metal
//! buffer. Lazy or non-contiguous inputs return `None` so
//! `Linear::forward_local` falls back cleanly to MLX.

use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use pmetal_metal::buffer::MetalBuffer;
use pmetal_metal::context::MetalContext;
use pmetal_metal::kernels::BatchedCommandBuffer;
use pmetal_metal::kernels::metal4_ops::{
    Metal4Matmul, Metal4MatmulDtype, Metal4QuantBits, Metal4QuantGemv, QGEMV_METAL4_MAX_M_TILE,
};
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::external_linear::{
    ExternalLinearAccelerator, register_external_linear_accelerator,
};

/// Apple Silicon / macOS unified-memory page size required by both
/// `MetalBuffer::from_ptr_no_copy` and MLX zero-copy `InlineArray::from_external`.
const PAGE_SIZE_BYTES: usize = 16 * 1024;

/// 16-KiB page-aligned unified-memory output allocation kept alive by an `Arc`
/// shared between Metal's no-copy buffer release block and MLX's
/// `InlineArray::from_external` release callback.
struct PageAlignedBytes {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

// SAFETY: Access to `ptr` is synchronized: Metal writes while the command buffer
// executes, and MLX receives exclusive read access only after `batch.execute()`
// completes. Neither side frees `ptr` until the final `Arc` ref drops.
#[allow(unsafe_code)]
unsafe impl Send for PageAlignedBytes {}
#[allow(unsafe_code)]
unsafe impl Sync for PageAlignedBytes {}

impl PageAlignedBytes {
    fn allocate(min_bytes: usize) -> Option<(Arc<Self>, usize)> {
        let aligned_bytes = min_bytes.max(1).next_multiple_of(PAGE_SIZE_BYTES);
        let layout = std::alloc::Layout::from_size_align(aligned_bytes, PAGE_SIZE_BYTES).ok()?;
        // SAFETY: `aligned_bytes` is non-zero and a multiple of `PAGE_SIZE_BYTES`.
        #[allow(unsafe_code)]
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return None;
        }
        Some((Arc::new(Self { ptr, layout }), aligned_bytes))
    }

    fn as_non_null(&self) -> Option<NonNull<u8>> {
        NonNull::new(self.ptr)
    }
}

impl Drop for PageAlignedBytes {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `allocate`.
        #[allow(unsafe_code)]
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

/// [`ExternalLinearAccelerator`] backed by Metal 4 / MPP cooperative shaders.
pub struct Metal4LinearAccelerator {
    ctx: Arc<MetalContext>,
    matmul_f16: OnceLock<Option<Metal4Matmul>>,
    matmul_bf16: OnceLock<Option<Metal4Matmul>>,
    gemv_q4: OnceLock<Option<Metal4QuantGemv>>,
    gemv_q8: OnceLock<Option<Metal4QuantGemv>>,
}

impl Metal4LinearAccelerator {
    /// Construct a new accelerator bound to `ctx`. Returns `None` if `ctx` does
    /// not support Metal 4 / MPP shaders.
    pub fn new(ctx: Arc<MetalContext>) -> Option<Self> {
        if !ctx.supports_mpp() {
            return None;
        }
        Some(Self {
            ctx,
            matmul_f16: OnceLock::new(),
            matmul_bf16: OnceLock::new(),
            gemv_q4: OnceLock::new(),
            gemv_q8: OnceLock::new(),
        })
    }

    fn matmul_kernel(&self, dtype: Metal4MatmulDtype) -> Option<&Metal4Matmul> {
        let cell = match dtype {
            Metal4MatmulDtype::F16 => &self.matmul_f16,
            Metal4MatmulDtype::Bf16 => &self.matmul_bf16,
        };
        cell.get_or_init(|| Metal4Matmul::new(Arc::clone(&self.ctx), dtype).ok())
            .as_ref()
    }

    fn gemv_kernel(&self, bits: Metal4QuantBits) -> Option<&Metal4QuantGemv> {
        let cell = match bits {
            Metal4QuantBits::Q4 => &self.gemv_q4,
            Metal4QuantBits::Q8 => &self.gemv_q8,
        };
        cell.get_or_init(|| Metal4QuantGemv::new(Arc::clone(&self.ctx), bits).ok())
            .as_ref()
    }
}

/// Wrap an evaluated, row-contiguous array's backing unified-memory pages as a
/// read-only zero-copy [`MetalBuffer<u8>`] without retaining/copying bytes.
///
/// # Safety
/// Caller must keep `arr` alive and unmutated until the GPU command buffer
/// using the returned `MetalBuffer` completes.
#[allow(unsafe_code)]
unsafe fn wrap_input_buffer(
    ctx: &MetalContext,
    arr: &InlineArray,
) -> Option<(MetalBuffer<u8>, usize)> {
    let view = arr.external_buffer_view()?;
    if view.mtl_buffer.is_null() || view.data_ptr.is_null() {
        return None;
    }
    let addr = view.data_ptr as usize;
    if !addr.is_multiple_of(PAGE_SIZE_BYTES) {
        return None;
    }
    let end = view.byte_offset.checked_add(view.nbytes)?;
    let aligned_len = end.max(1).next_multiple_of(PAGE_SIZE_BYTES);
    let ptr = NonNull::new(view.data_ptr.cast_mut().cast::<u8>())?;
    // SAFETY: Caller guarantees `arr` (and its backing pages) outlives GPU use;
    // `addr` and `aligned_len` are both 16-KiB page aligned.
    let buf = unsafe {
        MetalBuffer::<u8>::from_ptr_no_copy(ctx, ptr, aligned_len, Arc::new(()), true).ok()?
    };
    Some((buf, view.byte_offset))
}

impl ExternalLinearAccelerator for Metal4LinearAccelerator {
    fn try_matmul(&self, x: &InlineArray, w: &InlineArray) -> Option<InlineArray> {
        if !self.ctx.supports_mpp() || x.ndim() < 2 || w.ndim() != 2 {
            return None;
        }
        let dtype = x.dtype();
        if dtype != w.dtype() {
            return None;
        }
        let m4_dtype = match dtype {
            Dtype::Float16 => Metal4MatmulDtype::F16,
            Dtype::Bfloat16 => Metal4MatmulDtype::Bf16,
            _ => return None,
        };
        let x_shape = x.shape();
        let w_shape = w.shape();
        let k = *x_shape.last()? as usize;
        let n = w_shape[0] as usize;
        if w_shape[1] as usize != k {
            return None;
        }
        let m = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| {
                (d >= 0).then(|| acc.checked_mul(d as usize))?
            })?;
        if m == 0 || n == 0 {
            return None;
        }
        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);

        // Only dispatch when both operands are already evaluated and contiguous
        // to avoid per-op GPU sync stalls.
        // SAFETY: `x` and `w` live through synchronous `batch.execute()` below.
        #[allow(unsafe_code)]
        let (a_buf, a_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (b_buf, b_off) = unsafe { wrap_input_buffer(&self.ctx, w)? };
        let kernel = self.matmul_kernel(m4_dtype)?;

        let out_elems = m.checked_mul(n)?;
        let out_bytes = out_elems.checked_mul(m4_dtype.elem_bytes())?;
        let (out_arc, aligned_bytes) = PageAlignedBytes::allocate(out_bytes)?;
        let out_ptr = out_arc.as_non_null()?;
        // SAFETY: `out_arc` is exclusively owned here before passing to Metal;
        // Metal holds its own `Arc` clone inside the release block.
        #[allow(unsafe_code)]
        let c_buf = unsafe {
            MetalBuffer::<u8>::from_ptr_no_copy(
                &self.ctx,
                out_ptr,
                aligned_bytes,
                Arc::clone(&out_arc),
                false,
            )
            .ok()?
        };

        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx)).ok()?;
        // SAFETY: buffer bounds and offsets are validated by `queue_raw_buffers`;
        // all backing buffers live through `batch.execute()`.
        #[allow(unsafe_code)]
        unsafe {
            kernel
                .queue_raw_buffers(
                    &mut batch,
                    m4_dtype,
                    a_buf.metal_buffer(),
                    a_off,
                    m.checked_mul(k)?,
                    b_buf.metal_buffer(),
                    b_off,
                    n.checked_mul(k)?,
                    c_buf.metal_buffer(),
                    0,
                    out_elems,
                    m,
                    n,
                    k,
                    1.0,
                    0.0,
                )
                .ok()?;
        }
        batch.execute().ok()?;
        drop(c_buf);
        let raw_ptr = out_arc.ptr;
        // SAFETY: `out_arc` keeps the page-aligned memory alive until MLX drops
        // the returned `InlineArray`, and the GPU command buffer has completed.
        #[allow(unsafe_code)]
        Some(unsafe { InlineArray::from_external(raw_ptr, &out_shape, dtype, out_arc) })
    }

    fn try_quant_gemv(
        &self,
        x: &InlineArray,
        w: &InlineArray,
        scales: &InlineArray,
        biases: &InlineArray,
        bits: i32,
        group_size: i32,
    ) -> Option<InlineArray> {
        if !self.ctx.supports_mpp() || x.ndim() < 2 || w.ndim() != 2 {
            return None;
        }
        // Metal4QuantGemv strictly requires F16 X/scales/biases, affine mode,
        // bits in {4, 8}, and 1 <= m <= QGEMV_METAL4_MAX_M_TILE (8).
        if x.dtype() != Dtype::Float16
            || scales.dtype() != Dtype::Float16
            || biases.dtype() != Dtype::Float16
        {
            return None;
        }
        let qbits = match bits {
            4 => Metal4QuantBits::Q4,
            8 => Metal4QuantBits::Q8,
            _ => return None,
        };
        if group_size <= 0 {
            return None;
        }
        let group_size_u = group_size as usize;

        let x_shape = x.shape();
        let w_shape = w.shape();
        let k = *x_shape.last()? as usize;
        let n = w_shape[0] as usize;
        let packed_k = w_shape[1] as usize;
        if k == 0 || n == 0 || packed_k != qbits.packed_k(k) || !k.is_multiple_of(group_size_u) {
            return None;
        }
        let m = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| {
                (d >= 0).then(|| acc.checked_mul(d as usize))?
            })?;
        if m == 0 || m > QGEMV_METAL4_MAX_M_TILE {
            return None;
        }
        let groups = k / group_size_u;
        let scale_elems = n.checked_mul(groups)?;
        if scales.size() != scale_elems || biases.size() != scale_elems {
            return None;
        }

        // Only dispatch when all inputs already have evaluated contiguous buffers.
        // SAFETY: inputs remain alive throughout synchronous `batch.execute()`.
        #[allow(unsafe_code)]
        let (x_buf, x_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (w_buf, w_off) = unsafe { wrap_input_buffer(&self.ctx, w)? };
        #[allow(unsafe_code)]
        let (s_buf, s_off) = unsafe { wrap_input_buffer(&self.ctx, scales)? };
        #[allow(unsafe_code)]
        let (b_buf, b_off) = unsafe { wrap_input_buffer(&self.ctx, biases)? };
        let kernel = self.gemv_kernel(qbits)?;

        let out_elems = m.checked_mul(n)?;
        let out_bytes = out_elems.checked_mul(std::mem::size_of::<u16>())?;
        let (out_arc, aligned_bytes) = PageAlignedBytes::allocate(out_bytes)?;
        let out_ptr = out_arc.as_non_null()?;
        // SAFETY: `out_arc` is exclusively owned here before passing to Metal.
        #[allow(unsafe_code)]
        let y_buf = unsafe {
            MetalBuffer::<u8>::from_ptr_no_copy(
                &self.ctx,
                out_ptr,
                aligned_bytes,
                Arc::clone(&out_arc),
                false,
            )
            .ok()?
        };

        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx)).ok()?;
        // SAFETY: buffer bounds and offsets are validated by `queue_gemv_raw_buffers`;
        // all input buffers and `out_arc` live through `batch.execute()`.
        #[allow(unsafe_code)]
        unsafe {
            kernel
                .queue_gemv_raw_buffers(
                    &mut batch,
                    qbits,
                    x_buf.metal_buffer(),
                    x_off,
                    m.checked_mul(k)?,
                    w_buf.metal_buffer(),
                    w_off,
                    n.checked_mul(packed_k)?,
                    s_buf.metal_buffer(),
                    s_off,
                    scale_elems,
                    b_buf.metal_buffer(),
                    b_off,
                    scale_elems,
                    y_buf.metal_buffer(),
                    0,
                    out_elems,
                    m,
                    n,
                    k,
                    group_size_u,
                )
                .ok()?;
        }
        batch.execute().ok()?;
        drop(y_buf);

        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let raw_ptr = out_arc.ptr;
        // SAFETY: `out_arc` keeps the page-aligned memory alive until MLX drops
        // the returned `InlineArray`, and the GPU command buffer has completed.
        #[allow(unsafe_code)]
        Some(unsafe { InlineArray::from_external(raw_ptr, &out_shape, Dtype::Float16, out_arc) })
    }
}

/// Register [`Metal4LinearAccelerator`] globally if `PMETAL_METAL4_OPS=1` and
/// the current Metal device supports MPP shaders.
///
/// Returns `true` when the accelerator was registered.
pub fn register_metal4_linear_accelerator_if_enabled() -> bool {
    if std::env::var("PMETAL_METAL4_OPS").ok().as_deref() != Some("1") {
        return false;
    }
    let Ok(ctx) = MetalContext::global() else {
        return false;
    };
    let Some(accel) = Metal4LinearAccelerator::new(ctx) else {
        return false;
    };
    register_external_linear_accelerator(Arc::new(accel));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::external_linear::clear_external_linear_accelerator;

    #[test]
    fn falls_back_cleanly_when_disabled_or_unsupported() {
        clear_external_linear_accelerator();
        if std::env::var("PMETAL_METAL4_OPS").ok().as_deref() != Some("1") {
            assert!(!register_metal4_linear_accelerator_if_enabled());
        }

        let Ok(ctx) = MetalContext::global() else {
            return;
        };
        if !ctx.supports_mpp() {
            assert!(Metal4LinearAccelerator::new(ctx).is_none());
            return;
        }

        let accel = Metal4LinearAccelerator::new(ctx).expect("MPP device should construct");
        // Unevaluated (lazy) inputs must return `None` to avoid sync stalls.
        let a = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]).as_dtype(Dtype::Float16.as_i32());
        let b = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]).as_dtype(Dtype::Float16.as_i32());
        assert!(accel.try_matmul(&a, &b).is_none());
        // Unsupported dtype (Float32) must also return `None` even when evaluated.
        let a_f32 = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]);
        let b_f32 = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]);
        a_f32.eval();
        b_f32.eval();
        assert!(accel.try_matmul(&a_f32, &b_f32).is_none());
    }
}
