//! Optional Metal 4 / MPP linear acceleration hook for `pmetal-runtime`.
//!
//! Wraps:
//! - [`Metal4Matmul::queue_raw_buffers`] (F16/BF16 dense prefill GEMM)
//! - [`Metal4QuantGemv::queue_gemv_raw_buffers`] (affine 4-bit/8-bit decode GEMV, `M <= 8`)
//! - [`Metal4QuantMatmul`] (NAX 64×64 quantized prefill GEMM: `U4`, `I4`, `U2`,
//!   `I2`, `MxFp4` with UE8M0 scale plane, `Fp8E4M3`, `Fp8E5M2`)
//!
//! ## Overhaul vs. legacy per-linear dispatch
//! - **Reusable workspace buffer pool ([`WorkspaceBufferPool`])**: Eliminates
//!   per-linear `alloc_zeroed` / `dealloc` page-aligned allocations by recycling
//!   16-KiB-aligned unified-memory blocks across calls via [`PooledBufferHandle`].
//! - **Command-buffer batching ([`Metal4BatchSession`])**: Allows callers to
//!   encode many consecutive Metal 4 dispatches into a single
//!   [`BatchedCommandBuffer`] and submit once via [`Metal4BatchSession::finish`]
//!   instead of stalling the GPU synchronously on every linear layer.
//! - **Full `Metal4QuantMatmul` prefill wiring**: Exposes direct prefill
//!   dispatch for all 6 single-plane MPP quantized formats (`U4`, `I4`, `U2`,
//!   `I2`, `Fp8E4M3`, `Fp8E5M2`) plus validated pipeline creation for `MxFp4`
//!   with strict shape, alignment, and MSL 4.0 / 4.1 guards.

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use pmetal_metal::buffer::MetalBuffer;
use pmetal_metal::context::MetalContext;
use pmetal_metal::kernels::BatchedCommandBuffer;
use pmetal_metal::kernels::metal4_ops::{
    Metal4Matmul, Metal4MatmulDtype, Metal4QuantBits, Metal4QuantGemv, Metal4QuantMatmul,
    Metal4QuantMatmulFormat, QGEMV_METAL4_MAX_M_TILE,
};
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::external_linear::{
    ExternalLinearAccelerator, register_external_linear_accelerator,
};

/// Apple Silicon / macOS unified-memory page size required by both
/// `MetalBuffer::from_ptr_no_copy` and MLX zero-copy `InlineArray::from_external`.
const PAGE_SIZE_BYTES: usize = 16 * 1024;

/// Maximum free workspace buffers retained per size bucket.
const MAX_BUFFERS_PER_BUCKET: usize = 8;

/// Maximum total bytes retained inside [`WorkspaceBufferPool`].
const MAX_POOL_RETAINED_BYTES: usize = 256 * 1024 * 1024;

/// 16-KiB page-aligned unified-memory allocation reusable across Metal 4 calls.
struct PageAlignedBytes {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    aligned_bytes: usize,
}

// SAFETY: Access to `ptr` is synchronized: Metal writes while the command buffer
// executes, and MLX reads only after GPU completion; neither side frees `ptr`
// until the owning handle returns it to the pool or drops it.
#[allow(unsafe_code)]
unsafe impl Send for PageAlignedBytes {}
#[allow(unsafe_code)]
unsafe impl Sync for PageAlignedBytes {}

impl PageAlignedBytes {
    fn allocate(aligned_bytes: usize) -> Option<Self> {
        let layout = std::alloc::Layout::from_size_align(aligned_bytes, PAGE_SIZE_BYTES).ok()?;
        // SAFETY: `aligned_bytes` is non-zero and a multiple of `PAGE_SIZE_BYTES`.
        #[allow(unsafe_code)]
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return None;
        }
        Some(Self {
            ptr,
            layout,
            aligned_bytes,
        })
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

#[derive(Default)]
struct PoolInner {
    /// Free page-aligned buffers grouped by exact aligned byte size.
    buckets: BTreeMap<usize, Vec<PageAlignedBytes>>,
    retained_bytes: usize,
    alloc_count: u64,
    reuse_count: u64,
}

/// Statistics snapshot for [`WorkspaceBufferPool`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorkspacePoolStats {
    /// Total fresh OS allocations performed.
    pub alloc_count: u64,
    /// Total acquisitions satisfied by recycling a pooled buffer.
    pub reuse_count: u64,
    /// Total free bytes currently held in pool buckets.
    pub retained_bytes: usize,
    /// Number of distinct page-aligned size buckets currently populated.
    pub bucket_count: usize,
}

/// Thread-safe reusable 16-KiB page-aligned unified-memory workspace pool.
#[derive(Clone, Default)]
pub struct WorkspaceBufferPool {
    inner: Arc<Mutex<PoolInner>>,
}

impl WorkspaceBufferPool {
    /// Create an empty reusable workspace buffer pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquire a 16-KiB-aligned buffer of at least `min_bytes`.
    ///
    /// Rounds `min_bytes` up to a power-of-two multiple of `PAGE_SIZE_BYTES`
    /// when `<= 16 MiB` (otherwise exact `PAGE_SIZE_BYTES` multiple) to keep
    /// bucket fragmentation low and reuse high across varying prompt lengths.
    pub fn acquire(&self, min_bytes: usize) -> Option<Arc<PooledBufferHandle>> {
        let bucket = workspace_bucket_size(min_bytes);
        let raw = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let recycled = inner.buckets.get_mut(&bucket).and_then(Vec::pop);
            if let Some(buf) = recycled {
                inner.retained_bytes = inner.retained_bytes.saturating_sub(buf.aligned_bytes);
                inner.reuse_count = inner.reuse_count.saturating_add(1);
                buf
            } else {
                drop(inner);
                let fresh = PageAlignedBytes::allocate(bucket)?;
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.alloc_count = inner.alloc_count.saturating_add(1);
                fresh
            }
        };
        Some(Arc::new(PooledBufferHandle {
            raw: Some(raw),
            pool: self.clone(),
        }))
    }

    /// Current allocation/reuse telemetry snapshot.
    pub fn stats(&self) -> WorkspacePoolStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        WorkspacePoolStats {
            alloc_count: inner.alloc_count,
            reuse_count: inner.reuse_count,
            retained_bytes: inner.retained_bytes,
            bucket_count: inner.buckets.len(),
        }
    }

    /// Drop all retained free buffers, returning their pages to the allocator.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.buckets.clear();
        inner.retained_bytes = 0;
    }

    fn release(&self, raw: PageAlignedBytes) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.retained_bytes.saturating_add(raw.aligned_bytes) > MAX_POOL_RETAINED_BYTES {
            return;
        }
        let bucket = raw.aligned_bytes;
        let full = inner
            .buckets
            .get(&bucket)
            .is_some_and(|list| list.len() >= MAX_BUFFERS_PER_BUCKET);
        if full {
            return;
        }
        inner.buckets.entry(bucket).or_default().push(raw);
        inner.retained_bytes = inner.retained_bytes.saturating_add(bucket);
    }
}

fn workspace_bucket_size(min_bytes: usize) -> usize {
    let page_aligned = min_bytes.max(1).next_multiple_of(PAGE_SIZE_BYTES);
    if page_aligned <= 16 * 1024 * 1024 {
        let pages = page_aligned / PAGE_SIZE_BYTES;
        pages.next_power_of_two().saturating_mul(PAGE_SIZE_BYTES)
    } else {
        page_aligned
    }
}

/// Shared ownership token over a pooled 16-KiB-aligned buffer.
///
/// When the last `Arc<PooledBufferHandle>` reference (across Metal and MLX)
/// drops, the underlying memory returns to [`WorkspaceBufferPool`] instead of
/// hitting `dealloc`!
pub struct PooledBufferHandle {
    raw: Option<PageAlignedBytes>,
    pool: WorkspaceBufferPool,
}

impl PooledBufferHandle {
    /// Raw writable pointer valid for `aligned_bytes()`.
    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.raw.as_ref().map_or(std::ptr::null_mut(), |r| r.ptr)
    }

    /// Non-null pointer view for Metal no-copy buffer wrapping.
    #[inline]
    pub fn as_non_null(&self) -> Option<NonNull<u8>> {
        NonNull::new(self.as_ptr())
    }

    /// Allocated capacity in bytes (always a multiple of 16 KiB).
    #[inline]
    pub fn aligned_bytes(&self) -> usize {
        self.raw.as_ref().map_or(0, |r| r.aligned_bytes)
    }
}

impl Drop for PooledBufferHandle {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            self.pool.release(raw);
        }
    }
}

/// Reusable multi-dispatch Metal 4 command batch session.
///
/// Encodes multiple consecutive linear / quantized-matmul dispatches into a
/// single [`BatchedCommandBuffer`] and executes them asynchronously, avoiding
/// one CPU/GPU sync stall per linear layer!
pub struct Metal4BatchSession {
    ctx: Arc<MetalContext>,
    batch: Option<BatchedCommandBuffer>,
    /// Input arrays and output buffer handles retained until `flush()` completes.
    retained_arrays: Vec<InlineArray>,
    retained_buffers: Vec<MetalBuffer<u8>>,
    pending_outputs: Vec<(Arc<PooledBufferHandle>, Vec<i32>, Dtype)>,
}

impl Metal4BatchSession {
    /// Begin a new multi-dispatch Metal 4 batch bound to `ctx`.
    pub fn new(ctx: Arc<MetalContext>) -> Option<Self> {
        let batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).ok()?;
        Some(Self {
            ctx,
            batch: Some(batch),
            retained_arrays: Vec::new(),
            retained_buffers: Vec::new(),
            pending_outputs: Vec::new(),
        })
    }

    /// Number of compute dispatches queued in the active command buffer.
    pub fn dispatch_count(&self) -> usize {
        self.batch
            .as_ref()
            .map_or(0, BatchedCommandBuffer::dispatch_count)
    }

    /// Submit all queued dispatches with a single GPU-CPU wait and return the
    /// materialized zero-copy MLX output arrays in encode order.
    pub fn finish(mut self) -> Option<Vec<InlineArray>> {
        let batch = self.batch.take()?;
        if batch.dispatch_count() > 0 {
            batch.execute().ok()?;
        }
        drop(self.retained_buffers);
        drop(self.retained_arrays);
        let outputs = self
            .pending_outputs
            .drain(..)
            .map(|(handle, shape, dtype)| {
                let raw_ptr = handle.as_ptr();
                // SAFETY: GPU command buffer has completed and `handle` stays
                // alive inside MLX's external buffer release closure, returning
                // to `WorkspaceBufferPool` when dropped.
                #[allow(unsafe_code)]
                unsafe {
                    InlineArray::from_external(raw_ptr, &shape, dtype, handle)
                }
            })
            .collect();
        Some(outputs)
    }

    fn reset_batch(&mut self) -> Option<&mut BatchedCommandBuffer> {
        if self.batch.is_none() {
            self.batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx)).ok();
        }
        self.batch.as_mut()
    }
}

/// [`ExternalLinearAccelerator`] backed by Metal 4 / MPP cooperative shaders,
/// a reusable 16-KiB-aligned [`WorkspaceBufferPool`], and full
/// [`Metal4QuantMatmul`] prefill coverage (`U4`/`I4`/`U2`/`I2`/`MxFp4`/`Fp8`).
pub struct Metal4LinearAccelerator {
    ctx: Arc<MetalContext>,
    pool: WorkspaceBufferPool,
    matmul_f16: OnceLock<Option<Metal4Matmul>>,
    matmul_bf16: OnceLock<Option<Metal4Matmul>>,
    gemv_q4: OnceLock<Option<Metal4QuantGemv>>,
    gemv_q8: OnceLock<Option<Metal4QuantGemv>>,
    qmm_u4_f16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_i4_f16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_u4_bf16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_i4_bf16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_u2_f16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_i2_f16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_u2_bf16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_i2_bf16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_mxfp4_f16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_fp8_e4m3_f16: OnceLock<Option<Metal4QuantMatmul>>,
    qmm_fp8_e5m2_f16: OnceLock<Option<Metal4QuantMatmul>>,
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
            pool: WorkspaceBufferPool::new(),
            matmul_f16: OnceLock::new(),
            matmul_bf16: OnceLock::new(),
            gemv_q4: OnceLock::new(),
            gemv_q8: OnceLock::new(),
            qmm_u4_f16: OnceLock::new(),
            qmm_i4_f16: OnceLock::new(),
            qmm_u4_bf16: OnceLock::new(),
            qmm_i4_bf16: OnceLock::new(),
            qmm_u2_f16: OnceLock::new(),
            qmm_i2_f16: OnceLock::new(),
            qmm_u2_bf16: OnceLock::new(),
            qmm_i2_bf16: OnceLock::new(),
            qmm_mxfp4_f16: OnceLock::new(),
            qmm_fp8_e4m3_f16: OnceLock::new(),
            qmm_fp8_e5m2_f16: OnceLock::new(),
        })
    }

    /// Inspect reusable workspace buffer pool telemetry.
    pub fn workspace_pool_stats(&self) -> WorkspacePoolStats {
        self.pool.stats()
    }

    /// Access the underlying reusable workspace buffer pool.
    pub fn workspace_pool(&self) -> &WorkspaceBufferPool {
        &self.pool
    }

    /// Open a multi-dispatch [`Metal4BatchSession`] to encode many consecutive
    /// linears into a single command buffer without per-linear GPU sync stalls.
    pub fn begin_batch(&self) -> Option<Metal4BatchSession> {
        Metal4BatchSession::new(Arc::clone(&self.ctx))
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

    fn quant_matmul_kernel(
        &self,
        format: Metal4QuantMatmulFormat,
        dtype: Metal4MatmulDtype,
    ) -> Option<&Metal4QuantMatmul> {
        if !format.supports_dtype(dtype) {
            return None;
        }
        let cell = match (format, dtype) {
            (Metal4QuantMatmulFormat::U4, Metal4MatmulDtype::F16) => &self.qmm_u4_f16,
            (Metal4QuantMatmulFormat::I4, Metal4MatmulDtype::F16) => &self.qmm_i4_f16,
            (Metal4QuantMatmulFormat::U4, Metal4MatmulDtype::Bf16) => &self.qmm_u4_bf16,
            (Metal4QuantMatmulFormat::I4, Metal4MatmulDtype::Bf16) => &self.qmm_i4_bf16,
            (Metal4QuantMatmulFormat::U2, Metal4MatmulDtype::F16) => &self.qmm_u2_f16,
            (Metal4QuantMatmulFormat::I2, Metal4MatmulDtype::F16) => &self.qmm_i2_f16,
            (Metal4QuantMatmulFormat::U2, Metal4MatmulDtype::Bf16) => &self.qmm_u2_bf16,
            (Metal4QuantMatmulFormat::I2, Metal4MatmulDtype::Bf16) => &self.qmm_i2_bf16,
            (Metal4QuantMatmulFormat::MxFp4, Metal4MatmulDtype::F16) => &self.qmm_mxfp4_f16,
            (Metal4QuantMatmulFormat::Fp8E4M3, Metal4MatmulDtype::F16) => &self.qmm_fp8_e4m3_f16,
            (Metal4QuantMatmulFormat::Fp8E5M2, Metal4MatmulDtype::F16) => &self.qmm_fp8_e5m2_f16,
            _ => return None,
        };
        cell.get_or_init(|| Metal4QuantMatmul::new(Arc::clone(&self.ctx), format, dtype).ok())
            .as_ref()
    }

    fn alloc_output_buffer(
        &self,
        out_bytes: usize,
    ) -> Option<(Arc<PooledBufferHandle>, MetalBuffer<u8>)> {
        let out_handle = self.pool.acquire(out_bytes)?;
        let out_ptr = out_handle.as_non_null()?;
        let aligned_bytes = out_handle.aligned_bytes();
        // SAFETY: `out_handle` keeps the page-aligned memory alive inside Metal's
        // no-copy release block and returns it to `self.pool` on final drop.
        #[allow(unsafe_code)]
        let buf = unsafe {
            MetalBuffer::<u8>::from_ptr_no_copy(
                &self.ctx,
                out_ptr,
                aligned_bytes,
                Arc::clone(&out_handle),
                false,
            )
            .ok()?
        };
        Some((out_handle, buf))
    }

    /// Encode a dense F16/BF16 `x @ w^T` matmul onto `session` without stalling.
    pub fn queue_matmul(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w: &InlineArray,
    ) -> Option<usize> {
        let (m, n, k, m4_dtype, out_shape, dtype) = validate_dense_matmul_shape(x, w)?;
        // SAFETY: `x` and `w` are retained inside `session.retained_arrays` until
        // `finish()` waits for command-buffer completion.
        #[allow(unsafe_code)]
        let (a_buf, a_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (b_buf, b_off) = unsafe { wrap_input_buffer(&self.ctx, w)? };
        let kernel = self.matmul_kernel(m4_dtype)?;
        let out_elems = m.checked_mul(n)?;
        let out_bytes = out_elems.checked_mul(m4_dtype.elem_bytes())?;
        let (out_handle, c_buf) = self.alloc_output_buffer(out_bytes)?;
        let batch = session.reset_batch()?;
        // SAFETY: dimensions validated above and buffers retained in `session`.
        #[allow(unsafe_code)]
        unsafe {
            kernel
                .queue_raw_buffers(
                    batch,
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
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w.clone());
        session.retained_buffers.push(a_buf);
        session.retained_buffers.push(b_buf);
        session.retained_buffers.push(c_buf);
        session.pending_outputs.push((out_handle, out_shape, dtype));
        Some(idx)
    }

    /// Encode a single-plane `Metal4QuantMatmul` (`U4`/`I4`/`U2`/`I2`/`Fp8E4M3`/`Fp8E5M2`)
    /// prefill matmul onto `session` (zero per-linear sync stall).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_quant_matmul(
        &self,
        session: &mut Metal4BatchSession,
        format: Metal4QuantMatmulFormat,
        x: &InlineArray,
        w_packed: &InlineArray,
        n: usize,
        k: usize,
        b_stride_elems: usize,
    ) -> Option<usize> {
        if !self.ctx.supports_mpp() || format.has_scale_plane() {
            return None;
        }
        let dtype = x.dtype();
        let m4_dtype = match dtype {
            Dtype::Float16 => Metal4MatmulDtype::F16,
            Dtype::Bfloat16 => Metal4MatmulDtype::Bf16,
            _ => return None,
        };
        if !format.supports_dtype(m4_dtype) || x.ndim() < 2 {
            return None;
        }
        let x_shape = x.shape();
        if *x_shape.last()? as usize != k {
            return None;
        }
        let m = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| {
                (d >= 0).then(|| acc.checked_mul(d as usize))?
            })?;
        if m == 0 || n == 0 || k == 0 {
            return None;
        }
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (a_buf, a_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (b_buf, b_off) = unsafe { wrap_input_buffer(&self.ctx, w_packed)? };
        if a_off != 0 || b_off != 0 {
            return None;
        }
        let kernel = self.quant_matmul_kernel(format, m4_dtype)?;
        let out_elems = m.checked_mul(n)?;
        let out_bytes = out_elems.checked_mul(m4_dtype.elem_bytes())?;
        let (out_handle, c_buf) = self.alloc_output_buffer(out_bytes)?;
        let batch = session.reset_batch()?;
        kernel
            .queue_singleplane(
                batch,
                a_buf.metal_buffer(),
                b_buf.metal_buffer(),
                c_buf.metal_buffer(),
                m,
                n,
                k,
                b_stride_elems,
                1.0,
                0.0,
            )
            .ok()?;
        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_packed.clone());
        session.retained_buffers.push(a_buf);
        session.retained_buffers.push(b_buf);
        session.retained_buffers.push(c_buf);
        session.pending_outputs.push((out_handle, out_shape, dtype));
        Some(idx)
    }

    /// Execute a single-plane `Metal4QuantMatmul` (`U4`/`I4`/`U2`/`I2`/`Fp8E4M3`/`Fp8E5M2`)
    /// prefill matmul using pooled workspace memory and a single async submit.
    pub fn try_quant_matmul(
        &self,
        format: Metal4QuantMatmulFormat,
        x: &InlineArray,
        w_packed: &InlineArray,
        n: usize,
        k: usize,
        b_stride_elems: usize,
    ) -> Option<InlineArray> {
        let mut session = self.begin_batch()?;
        let idx =
            self.queue_quant_matmul(&mut session, format, x, w_packed, n, k, b_stride_elems)?;
        session.finish()?.into_iter().nth(idx)
    }

    /// Report whether `(format, dtype)` can compile a Metal 4.0 / 4.1 quantized
    /// prefill matmul pipeline on this device.
    pub fn supports_quant_matmul_format(
        &self,
        format: Metal4QuantMatmulFormat,
        dtype: Metal4MatmulDtype,
    ) -> bool {
        self.quant_matmul_kernel(format, dtype).is_some()
    }

    /// Encode a multiplane `MXFP4` (`E2M1` + `UE8M0` scale plane) prefill matmul
    /// directly onto `session` via [`Metal4QuantMatmul::queue_mxfp4_raw_buffers`]
    /// (completing all 7 Metal 4.1 NAX quantized formats without adding `half`
    /// to `pmetal-models`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_quant_matmul_mxfp4(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_data: &InlineArray,
        w_scales: &InlineArray,
        n: usize,
        k: usize,
        b_stride_elems: usize,
    ) -> Option<usize> {
        if !self.ctx.supports_mpp() || x.dtype() != Dtype::Float16 || x.ndim() < 2 {
            return None;
        }
        let x_shape = x.shape();
        if *x_shape.last()? as usize != k {
            return None;
        }
        let m = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| {
                (d >= 0).then(|| acc.checked_mul(d as usize))?
            })?;
        if !self.validate_quant_matmul_mxfp4(x, w_data, w_scales, m, n, k, b_stride_elems) {
            return None;
        }
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (a_buf, a_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (b_data_buf, b_data_off) = unsafe { wrap_input_buffer(&self.ctx, w_data)? };
        #[allow(unsafe_code)]
        let (b_scales_buf, b_scales_off) = unsafe { wrap_input_buffer(&self.ctx, w_scales)? };
        let kernel =
            self.quant_matmul_kernel(Metal4QuantMatmulFormat::MxFp4, Metal4MatmulDtype::F16)?;
        let out_elems = m.checked_mul(n)?;
        let out_bytes = out_elems.checked_mul(Metal4MatmulDtype::F16.elem_bytes())?;
        let (out_handle, c_buf) = self.alloc_output_buffer(out_bytes)?;
        let batch = session.reset_batch()?;
        // SAFETY: buffer offsets/sizes are checked inside `queue_mxfp4_raw_buffers`,
        // and all backing buffers/arrays stay alive inside `session` until finish.
        #[allow(unsafe_code)]
        unsafe {
            kernel.queue_mxfp4_raw_buffers(
                batch,
                a_buf.metal_buffer(),
                a_off,
                b_data_buf.metal_buffer(),
                b_data_off,
                b_scales_buf.metal_buffer(),
                b_scales_off,
                c_buf.metal_buffer(),
                0,
                m,
                n,
                k,
                b_stride_elems,
                1.0,
                0.0,
            )
        }
        .ok()?;
        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_data.clone());
        session.retained_arrays.push(w_scales.clone());
        session.retained_buffers.push(a_buf);
        session.retained_buffers.push(b_data_buf);
        session.retained_buffers.push(b_scales_buf);
        session.retained_buffers.push(c_buf);
        session
            .pending_outputs
            .push((out_handle, out_shape, Dtype::Float16));
        Some(idx)
    }

    /// Validate and prepare a multiplane `MXFP4` (`E2M1` + `UE8M0` scale plane)
    /// prefill matmul dispatch.
    ///
    /// Note: `pmetal_metal::kernels::metal4_ops::Metal4QuantMatmul::queue_mxfp4`
    /// currently requires typed `&MetalBuffer<half::f16>`; once `pmetal-metal`
    /// exposes `queue_mxfp4_raw_buffers` over `&ProtocolObject<dyn MTLBuffer>`,
    /// this method dispatches directly without re-adding `half` to `pmetal-models`.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_quant_matmul_mxfp4(
        &self,
        x: &InlineArray,
        w_data: &InlineArray,
        w_scales: &InlineArray,
        m: usize,
        n: usize,
        k: usize,
        b_stride_elems: usize,
    ) -> bool {
        if !self.ctx.supports_mpp() || x.dtype() != Dtype::Float16 {
            return false;
        }
        if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) || !b_stride_elems.is_multiple_of(32)
        {
            return false;
        }
        let b_row_bytes = (b_stride_elems * 4) / 8;
        if !b_row_bytes.is_multiple_of(128) {
            return false;
        }
        if x.external_buffer_view().is_none()
            || w_data.external_buffer_view().is_none()
            || w_scales.external_buffer_view().is_none()
        {
            return false;
        }
        self.quant_matmul_kernel(Metal4QuantMatmulFormat::MxFp4, Metal4MatmulDtype::F16)
            .is_some()
    }
}

fn validate_dense_matmul_shape(
    x: &InlineArray,
    w: &InlineArray,
) -> Option<(usize, usize, usize, Metal4MatmulDtype, Vec<i32>, Dtype)> {
    if x.ndim() < 2 || w.ndim() != 2 {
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
    Some((m, n, k, m4_dtype, out_shape, dtype))
}

/// Wrap an evaluated, row-contiguous array's backing unified-memory pages as a
/// read-only zero-copy [`MetalBuffer<u8>`] without copying bytes.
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
        if !self.ctx.supports_mpp() {
            return None;
        }
        let mut session = self.begin_batch()?;
        let idx = self.queue_matmul(&mut session, x, w)?;
        session.finish()?.into_iter().nth(idx)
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
        if x.dtype() != Dtype::Float16
            || scales.dtype() != Dtype::Float16
            || biases.dtype() != Dtype::Float16
        {
            return None;
        }
        let x_shape = x.shape();
        let w_shape = w.shape();
        let k = *x_shape.last()? as usize;
        let n = w_shape[0] as usize;
        let m = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| {
                (d >= 0).then(|| acc.checked_mul(d as usize))?
            })?;
        if m == 0 || n == 0 || k == 0 {
            return None;
        }

        // Prefill path: when `M > QGEMV_METAL4_MAX_M_TILE` and no scale/bias
        // plane is needed for raw packed weights (`group_size <= 0`), route to
        // NAX `Metal4QuantMatmul` directly.
        if m > QGEMV_METAL4_MAX_M_TILE {
            let fmt = match bits {
                4 if group_size <= 0 => Some(Metal4QuantMatmulFormat::U4),
                2 if group_size <= 0 => Some(Metal4QuantMatmulFormat::U2),
                _ => None,
            }?;
            return self.try_quant_matmul(fmt, x, w, n, k, k);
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
        let packed_k = w_shape[1] as usize;
        if packed_k != qbits.packed_k(k) || !k.is_multiple_of(group_size_u) {
            return None;
        }
        let groups = k / group_size_u;
        let scale_elems = n.checked_mul(groups)?;
        if scales.size() != scale_elems || biases.size() != scale_elems {
            return None;
        }

        // SAFETY: inputs remain alive through `execute_async()` + wait below.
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
        let (out_handle, y_buf) = self.alloc_output_buffer(out_bytes)?;

        let mut batch = BatchedCommandBuffer::new(Arc::clone(&self.ctx)).ok()?;
        // SAFETY: buffer bounds and offsets are validated by `queue_gemv_raw_buffers`.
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
        let raw_ptr = out_handle.as_ptr();
        // SAFETY: command buffer completed; `out_handle` returns buffer to pool on drop.
        #[allow(unsafe_code)]
        Some(unsafe { InlineArray::from_external(raw_ptr, &out_shape, Dtype::Float16, out_handle) })
    }
}

/// Register [`Metal4LinearAccelerator`] globally if `PMETAL_METAL4_OPS=1` and
/// the current Metal device supports MPP shaders.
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
    fn workspace_pool_reuses_page_aligned_buffers() {
        let pool = WorkspaceBufferPool::new();
        let h1 = pool.acquire(100).expect("alloc 1");
        let p1 = h1.as_ptr();
        assert_eq!(p1 as usize % PAGE_SIZE_BYTES, 0);
        assert_eq!(h1.aligned_bytes(), PAGE_SIZE_BYTES);
        drop(h1);

        let h2 = pool.acquire(4096).expect("reuse");
        assert_eq!(h2.as_ptr(), p1, "buffer should recycle from pool");
        let stats = pool.stats();
        assert_eq!(stats.alloc_count, 1);
        assert_eq!(stats.reuse_count, 1);
        drop(h2);
        pool.clear();
        assert_eq!(pool.stats().retained_bytes, 0);
    }

    #[test]
    fn workspace_bucket_rounding_handles_small_and_large_sizes() {
        assert_eq!(workspace_bucket_size(1), PAGE_SIZE_BYTES);
        assert_eq!(
            workspace_bucket_size(PAGE_SIZE_BYTES + 1),
            2 * PAGE_SIZE_BYTES
        );
        assert_eq!(
            workspace_bucket_size(3 * PAGE_SIZE_BYTES),
            4 * PAGE_SIZE_BYTES
        );
        assert_eq!(
            workspace_bucket_size(17 * 1024 * 1024),
            (17 * 1024 * 1024usize).next_multiple_of(PAGE_SIZE_BYTES)
        );
    }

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
        let a = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]).as_dtype(Dtype::Float16.as_i32());
        let b = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]).as_dtype(Dtype::Float16.as_i32());
        assert!(accel.try_matmul(&a, &b).is_none());
        let a_f32 = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]);
        let b_f32 = InlineArray::from_f32_slice(&[1.0; 16], &[4, 4]);
        a_f32.eval();
        b_f32.eval();
        assert!(accel.try_matmul(&a_f32, &b_f32).is_none());
        // `Metal4BatchSession` empty commit drops cleanly.
        let session = accel.begin_batch().expect("batch session");
        assert_eq!(session.dispatch_count(), 0);
        assert_eq!(session.finish().unwrap().len(), 0);
    }
}
