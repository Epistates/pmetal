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
    MATMUL_METAL4_SMALL_BM, Metal4Matmul, Metal4MatmulDtype, Metal4MatmulSplitK, Metal4NaxMatmul,
    Metal4NaxQuantFormat, Metal4NaxSwiGlu, Metal4NaxSwiGluFormat, Metal4NaxTile, Metal4QuantAct,
    Metal4QuantBits, Metal4QuantGemv, Metal4QuantMatmul, Metal4QuantMatmulFormat,
    Metal4RowQuantGemv, Metal4SplitKReduce, QGEMV_METAL4_MAX_M_TILE, SMOOTHQUANT_DEFAULT_ALPHA,
    has_metal4_1_shaders, recommended_nax_split_k,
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

/// Weight representation for automatic Metal 4.1 NAX hardware/shape routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metal4WeightPrecision {
    /// Dense FP16 (`half`) weights.
    DenseF16,
    /// Dense BF16 (`bfloat`) weights.
    DenseBf16,
    /// MLX-style groupwise affine unsigned 4-bit weights (`scales` + `biases`).
    AffineQ4 {
        /// Elements sharing one scale/bias pair (typically 32, 64, or 128).
        group_size: usize,
    },
    /// MLX-style groupwise affine unsigned 8-bit weights (`scales` + `biases`).
    AffineQ8 {
        /// Elements sharing one scale/bias pair (typically 32, 64, or 128).
        group_size: usize,
    },
    /// Per-row signed INT8 weights (`W8A8`, 120-TOPS M5 NAX).
    RowInt8,
    /// Per-row signed INT4 weights (`W4A8`, 90-TOPS M5 NAX).
    RowInt4,
    /// Per-row OCP FP8 E4M3FN weights (`FP8 x FP8` M5 NAX).
    Fp8E4M3,
    /// OCP MXFP4 (E2M1 + UE8M0 block-32 scale plane) weights.
    MxFp4,
}

/// Selected execution route for a linear projection (`Y = X @ W^T`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metal4LinearRoute {
    /// Clean fallback to M1–M4 MLX / Metal 3 kernels (non-M5 GPU or unsupported shape).
    FallbackM1ToM4,
    /// Dense FP16/BF16 Metal 4 NAX matmul (`splits > 1` uses `16x64` Split-K + reduce).
    DenseNax {
        /// Dense activation/weight dtype.
        dtype: Metal4MatmulDtype,
        /// Selected NAX tile geometry (`16x64` or `64x64`).
        tile: Metal4NaxTile,
        /// Split-K partition count (`1` = direct, `2..=8` = Split-K + reduce).
        splits: usize,
    },
    /// Affine Q4/Q8 decode GEMV (`M <= 8`).
    AffineGemv {
        /// Bit width (`Q4` or `Q8`).
        bits: Metal4QuantBits,
    },
    /// Per-row signed INT4/INT8 decode GEMV (`M <= 8`) sharing NAX prefill layout.
    RowQuantGemv {
        /// Bit width (`Q4` or `Q8`).
        bits: Metal4QuantBits,
    },
    /// 120-TOPS `W8A8` (`quant_act_i8` -> `int8 x int8 -> int32` NAX + optional Split-K).
    NaxW8A8 {
        /// Selected NAX tile geometry.
        tile: Metal4NaxTile,
        /// Split-K partition count.
        splits: usize,
    },
    /// 90-TOPS `W4A8` (`quant_act_i8` -> `int8 x int4 -> int32` NAX + optional Split-K).
    NaxW4A8 {
        /// Selected NAX tile geometry.
        tile: Metal4NaxTile,
        /// Split-K partition count.
        splits: usize,
    },
    /// 120-TOPS SmoothQuant `W4I8` (online `alpha = 0.45` channel folding + affine U4 NAX).
    NaxSmoothW4I8 {
        /// Selected NAX tile geometry.
        tile: Metal4NaxTile,
        /// Split-K partition count.
        splits: usize,
        /// Affine weight group size.
        group_size: usize,
        /// SmoothQuant channel migration exponent (default `0.45`).
        smooth_alpha: f32,
    },
    /// W8A8 `FP8 E4M3 x FP8 E4M3` NAX GEMM + optional Split-K.
    NaxFp8Fp8 {
        /// Selected NAX tile geometry.
        tile: Metal4NaxTile,
        /// Split-K partition count.
        splits: usize,
    },
    /// Native `half x MXFP4` NAX GEMM (`splits > 1` uses `MxFp4W4A16SplitK` + reduce).
    NaxMxFp4W4A16 {
        /// Selected NAX tile geometry.
        tile: Metal4NaxTile,
        /// Split-K partition count.
        splits: usize,
    },
    /// Native `MXFP4 x MXFP4` (dual UE8M0) NAX GEMM + optional Split-K.
    NaxMxFp4W4A4 {
        /// Selected NAX tile geometry.
        tile: Metal4NaxTile,
        /// Split-K partition count.
        splits: usize,
    },
}

/// Selected execution route for fused FFN SwiGLU (`silu(X @ WG^T) * (X @ WU^T)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metal4SwiGluRoute {
    /// Clean fallback to M1–M4 separate Gate/Up + SwiGLU kernels.
    FallbackM1ToM4,
    /// Single-pass on-chip fused NAX SwiGLU with zero intermediate global-memory traffic.
    FusedNax {
        /// Quantization / numeric format.
        format: Metal4NaxSwiGluFormat,
        /// Selected NAX tile geometry (`16x64` or `64x64`).
        tile: Metal4NaxTile,
    },
    /// Split-K parallel Gate+Up (`tgid.z in 0..2*splits`) + fused SwiGLU reduction.
    FusedNaxSplitK {
        /// Quantization format (`W8A8Int8` or `MxFp4`).
        format: Metal4NaxSwiGluFormat,
        /// K-partitions per projection (`grid.depth = 2 * splits`).
        splits: usize,
    },
}

/// Hardware- and shape-aware Metal 4.1 NAX dispatch policy.
///
/// Automatically routes M5 / Apple10 (`has_nax = true`) workloads onto the
/// optimal NAX kernel, tile size (`16x64` vs `64x64`), and Split-K factor
/// (`tgid.z` core saturation) while cleanly returning `FallbackM1ToM4` on
/// M1–M4 GPUs or misaligned shapes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metal4DispatchPolicy {
    /// True on Apple M5 / Apple10+ GPUs with Neural Accelerator (NAX) units.
    pub has_nax: bool,
    /// True when compiled with `-std=metal4.1` (`cfg!(has_metal4_1)`).
    pub supports_metal4_1: bool,
    /// Physical GPU core count used to size Split-K core saturation.
    pub gpu_cores: u32,
    /// When `true`, route large-`M` MXFP4 projections through dynamic `W4A4`
    /// (`MXFP4 x MXFP4`) instead of `W4A16` (`half x MXFP4`).
    pub prefer_w4a4_mxfp4: bool,
    /// SmoothQuant channel migration exponent for `AffineQ4 -> NaxSmoothW4I8`.
    pub smoothquant_alpha: f32,
}

impl Metal4DispatchPolicy {
    /// Derive policy from live [`MetalContext`] device properties.
    pub fn from_context(ctx: &MetalContext) -> Self {
        let props = ctx.properties();
        Self::for_hardware(
            ctx.supports_mpp() && props.has_nax,
            has_metal4_1_shaders(),
            props.gpu_core_count,
        )
    }

    /// Construct a deterministic policy for explicit hardware capabilities
    /// (useful for offline testing and cross-generation dispatch verification).
    #[must_use]
    pub const fn for_hardware(has_nax: bool, supports_metal4_1: bool, gpu_cores: u32) -> Self {
        Self {
            has_nax,
            supports_metal4_1,
            gpu_cores,
            prefer_w4a4_mxfp4: false,
            smoothquant_alpha: SMOOTHQUANT_DEFAULT_ALPHA,
        }
    }

    /// Choose the optimal linear route for `(precision, m, n, k)`.
    #[must_use]
    pub fn select_linear_route(
        &self,
        precision: Metal4WeightPrecision,
        m: usize,
        n: usize,
        k: usize,
    ) -> Metal4LinearRoute {
        if !self.has_nax || m == 0 || n == 0 || k == 0 {
            return Metal4LinearRoute::FallbackM1ToM4;
        }
        let tile = Metal4NaxTile::for_m(m);
        match precision {
            Metal4WeightPrecision::DenseF16 => {
                let splits = if m <= MATMUL_METAL4_SMALL_BM && self.supports_metal4_1 {
                    recommended_nax_split_k(self.gpu_cores, m, n, k, tile.bm(), tile.bn(), 16)
                } else {
                    1
                };
                Metal4LinearRoute::DenseNax {
                    dtype: Metal4MatmulDtype::F16,
                    tile,
                    splits,
                }
            }
            Metal4WeightPrecision::DenseBf16 => {
                let splits = if m <= MATMUL_METAL4_SMALL_BM && self.supports_metal4_1 {
                    recommended_nax_split_k(self.gpu_cores, m, n, k, tile.bm(), tile.bn(), 16)
                } else {
                    1
                };
                Metal4LinearRoute::DenseNax {
                    dtype: Metal4MatmulDtype::Bf16,
                    tile,
                    splits,
                }
            }
            Metal4WeightPrecision::AffineQ4 { group_size } => {
                if group_size == 0 || !k.is_multiple_of(group_size) {
                    return Metal4LinearRoute::FallbackM1ToM4;
                }
                if m <= QGEMV_METAL4_MAX_M_TILE {
                    return Metal4LinearRoute::AffineGemv {
                        bits: Metal4QuantBits::Q4,
                    };
                }
                let k_align = group_size.max(64);
                if self.supports_metal4_1
                    && group_size >= 32
                    && group_size.is_power_of_two()
                    && k.is_multiple_of(k_align)
                {
                    let splits = recommended_nax_split_k(
                        self.gpu_cores,
                        m,
                        n,
                        k,
                        tile.bm(),
                        tile.bn(),
                        k_align,
                    );
                    Metal4LinearRoute::NaxSmoothW4I8 {
                        tile,
                        splits,
                        group_size,
                        smooth_alpha: self.smoothquant_alpha,
                    }
                } else {
                    Metal4LinearRoute::FallbackM1ToM4
                }
            }
            Metal4WeightPrecision::AffineQ8 { group_size } => {
                if m <= QGEMV_METAL4_MAX_M_TILE && group_size > 0 && k.is_multiple_of(group_size) {
                    Metal4LinearRoute::AffineGemv {
                        bits: Metal4QuantBits::Q8,
                    }
                } else {
                    Metal4LinearRoute::FallbackM1ToM4
                }
            }
            Metal4WeightPrecision::RowInt8 => {
                if m <= QGEMV_METAL4_MAX_M_TILE {
                    return Metal4LinearRoute::RowQuantGemv {
                        bits: Metal4QuantBits::Q8,
                    };
                }
                if !self.supports_metal4_1 || !k.is_multiple_of(16) {
                    return Metal4LinearRoute::FallbackM1ToM4;
                }
                let splits =
                    recommended_nax_split_k(self.gpu_cores, m, n, k, tile.bm(), tile.bn(), 16);
                Metal4LinearRoute::NaxW8A8 { tile, splits }
            }
            Metal4WeightPrecision::RowInt4 => {
                if m <= QGEMV_METAL4_MAX_M_TILE && k.is_multiple_of(2) {
                    return Metal4LinearRoute::RowQuantGemv {
                        bits: Metal4QuantBits::Q4,
                    };
                }
                if !self.supports_metal4_1 || !k.is_multiple_of(32) {
                    return Metal4LinearRoute::FallbackM1ToM4;
                }
                let splits =
                    recommended_nax_split_k(self.gpu_cores, m, n, k, tile.bm(), tile.bn(), 32);
                Metal4LinearRoute::NaxW4A8 { tile, splits }
            }
            Metal4WeightPrecision::Fp8E4M3 => {
                if !self.supports_metal4_1 || !k.is_multiple_of(16) {
                    return Metal4LinearRoute::FallbackM1ToM4;
                }
                let splits =
                    recommended_nax_split_k(self.gpu_cores, m, n, k, tile.bm(), tile.bn(), 16);
                Metal4LinearRoute::NaxFp8Fp8 { tile, splits }
            }
            Metal4WeightPrecision::MxFp4 => {
                if !self.supports_metal4_1 || !k.is_multiple_of(32) {
                    return Metal4LinearRoute::FallbackM1ToM4;
                }
                let splits =
                    recommended_nax_split_k(self.gpu_cores, m, n, k, tile.bm(), tile.bn(), 32);
                if self.prefer_w4a4_mxfp4 && m > QGEMV_METAL4_MAX_M_TILE {
                    Metal4LinearRoute::NaxMxFp4W4A4 { tile, splits }
                } else {
                    Metal4LinearRoute::NaxMxFp4W4A16 { tile, splits }
                }
            }
        }
    }

    /// Choose the optimal fused FFN SwiGLU route for `(format, m, n, k)`.
    #[must_use]
    pub fn select_swiglu_route(
        &self,
        format: Metal4NaxSwiGluFormat,
        m: usize,
        n: usize,
        k: usize,
    ) -> Metal4SwiGluRoute {
        if !self.has_nax || !self.supports_metal4_1 || m == 0 || n == 0 || k == 0 {
            return Metal4SwiGluRoute::FallbackM1ToM4;
        }
        let k_align = match format {
            Metal4NaxSwiGluFormat::F16 | Metal4NaxSwiGluFormat::Bf16 => 1,
            Metal4NaxSwiGluFormat::Fp8E4M3 | Metal4NaxSwiGluFormat::W8A8Int8 => 16,
            Metal4NaxSwiGluFormat::W4A8Int8Int4 | Metal4NaxSwiGluFormat::MxFp4 => 32,
        };
        if !k.is_multiple_of(k_align) {
            return Metal4SwiGluRoute::FallbackM1ToM4;
        }
        let tile = Metal4NaxTile::for_m(m);
        if m <= MATMUL_METAL4_SMALL_BM && format.splitk_kernel_name().is_some() {
            let splits = recommended_nax_split_k(
                self.gpu_cores,
                m,
                n,
                k,
                MATMUL_METAL4_SMALL_BM,
                tile.bn(),
                k_align,
            );
            if splits > 1 {
                return Metal4SwiGluRoute::FusedNaxSplitK { format, splits };
            }
        }
        Metal4SwiGluRoute::FusedNax { format, tile }
    }
}

/// [`ExternalLinearAccelerator`] backed by Metal 4 / MPP cooperative shaders,
/// a reusable 16-KiB-aligned [`WorkspaceBufferPool`], automatic M5 / Apple10
/// NAX hardware/shape routing ([`Metal4DispatchPolicy`]), and full Metal 4.1
/// NAX coverage (`W8A8`, `W4A8`, SmoothQuant `W4I8`, `FP8xFP8`, `MXFP4xMXFP4`,
/// Split-K, and fused SwiGLU).
pub struct Metal4LinearAccelerator {
    ctx: Arc<MetalContext>,
    pool: WorkspaceBufferPool,
    policy: Metal4DispatchPolicy,
    matmul_f16: OnceLock<Option<Metal4Matmul>>,
    matmul_bf16: OnceLock<Option<Metal4Matmul>>,
    matmul_splitk_f16: OnceLock<Option<Metal4MatmulSplitK>>,
    matmul_splitk_bf16: OnceLock<Option<Metal4MatmulSplitK>>,
    gemv_q4: OnceLock<Option<Metal4QuantGemv>>,
    gemv_q8: OnceLock<Option<Metal4QuantGemv>>,
    row_gemv_i4: OnceLock<Option<Metal4RowQuantGemv>>,
    row_gemv_i8: OnceLock<Option<Metal4RowQuantGemv>>,
    quant_act: OnceLock<Option<Metal4QuantAct>>,
    splitk_reduce: OnceLock<Option<Metal4SplitKReduce>>,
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
    nax_w8a8: OnceLock<Option<Metal4NaxMatmul>>,
    nax_w4a8: OnceLock<Option<Metal4NaxMatmul>>,
    nax_smooth_w4i8: OnceLock<Option<Metal4NaxMatmul>>,
    nax_fp8_fp8: OnceLock<Option<Metal4NaxMatmul>>,
    nax_mxfp4_mxfp4: OnceLock<Option<Metal4NaxMatmul>>,
    nax_mxfp4_w4a16_sk: OnceLock<Option<Metal4NaxMatmul>>,
    swiglu_f16: OnceLock<Option<Metal4NaxSwiGlu>>,
    swiglu_bf16: OnceLock<Option<Metal4NaxSwiGlu>>,
    swiglu_mxfp4: OnceLock<Option<Metal4NaxSwiGlu>>,
    swiglu_fp8: OnceLock<Option<Metal4NaxSwiGlu>>,
    swiglu_w8a8: OnceLock<Option<Metal4NaxSwiGlu>>,
    swiglu_w4a8: OnceLock<Option<Metal4NaxSwiGlu>>,
}

impl Metal4LinearAccelerator {
    /// Construct a new accelerator bound to `ctx`. Returns `None` if `ctx` does
    /// not support Metal 4 / MPP shaders.
    pub fn new(ctx: Arc<MetalContext>) -> Option<Self> {
        if !ctx.supports_mpp() {
            return None;
        }
        let policy = Metal4DispatchPolicy::from_context(&ctx);
        Some(Self {
            ctx,
            pool: WorkspaceBufferPool::new(),
            policy,
            matmul_f16: OnceLock::new(),
            matmul_bf16: OnceLock::new(),
            matmul_splitk_f16: OnceLock::new(),
            matmul_splitk_bf16: OnceLock::new(),
            gemv_q4: OnceLock::new(),
            gemv_q8: OnceLock::new(),
            row_gemv_i4: OnceLock::new(),
            row_gemv_i8: OnceLock::new(),
            quant_act: OnceLock::new(),
            splitk_reduce: OnceLock::new(),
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
            nax_w8a8: OnceLock::new(),
            nax_w4a8: OnceLock::new(),
            nax_smooth_w4i8: OnceLock::new(),
            nax_fp8_fp8: OnceLock::new(),
            nax_mxfp4_mxfp4: OnceLock::new(),
            nax_mxfp4_w4a16_sk: OnceLock::new(),
            swiglu_f16: OnceLock::new(),
            swiglu_bf16: OnceLock::new(),
            swiglu_mxfp4: OnceLock::new(),
            swiglu_fp8: OnceLock::new(),
            swiglu_w8a8: OnceLock::new(),
            swiglu_w4a8: OnceLock::new(),
        })
    }

    /// Hardware/shape dispatch policy derived for the active Metal device.
    #[inline]
    pub const fn dispatch_policy(&self) -> Metal4DispatchPolicy {
        self.policy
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

    fn matmul_splitk_kernel(&self, dtype: Metal4MatmulDtype) -> Option<&Metal4MatmulSplitK> {
        let cell = match dtype {
            Metal4MatmulDtype::F16 => &self.matmul_splitk_f16,
            Metal4MatmulDtype::Bf16 => &self.matmul_splitk_bf16,
        };
        cell.get_or_init(|| Metal4MatmulSplitK::new(Arc::clone(&self.ctx), dtype).ok())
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

    fn row_gemv_kernel(&self, bits: Metal4QuantBits) -> Option<&Metal4RowQuantGemv> {
        let cell = match bits {
            Metal4QuantBits::Q4 => &self.row_gemv_i4,
            Metal4QuantBits::Q8 => &self.row_gemv_i8,
        };
        cell.get_or_init(|| Metal4RowQuantGemv::new(Arc::clone(&self.ctx), bits).ok())
            .as_ref()
    }

    fn quant_act_kernel(&self) -> Option<&Metal4QuantAct> {
        self.quant_act
            .get_or_init(|| Metal4QuantAct::new(Arc::clone(&self.ctx)).ok())
            .as_ref()
    }

    fn splitk_reduce_kernel(&self) -> Option<&Metal4SplitKReduce> {
        self.splitk_reduce
            .get_or_init(|| Metal4SplitKReduce::new(Arc::clone(&self.ctx)).ok())
            .as_ref()
    }

    fn nax_matmul_kernel(&self, format: Metal4NaxQuantFormat) -> Option<&Metal4NaxMatmul> {
        let cell = match format {
            Metal4NaxQuantFormat::W8A8Int8 => &self.nax_w8a8,
            Metal4NaxQuantFormat::W4A8Int8Int4 => &self.nax_w4a8,
            Metal4NaxQuantFormat::SmoothW4I8 => &self.nax_smooth_w4i8,
            Metal4NaxQuantFormat::W8A8Fp8E4M3 => &self.nax_fp8_fp8,
            Metal4NaxQuantFormat::W4A4MxFp4 => &self.nax_mxfp4_mxfp4,
            Metal4NaxQuantFormat::MxFp4W4A16SplitK => &self.nax_mxfp4_w4a16_sk,
        };
        cell.get_or_init(|| Metal4NaxMatmul::new(Arc::clone(&self.ctx), format).ok())
            .as_ref()
    }

    fn nax_swiglu_kernel(&self, format: Metal4NaxSwiGluFormat) -> Option<&Metal4NaxSwiGlu> {
        let cell = match format {
            Metal4NaxSwiGluFormat::F16 => &self.swiglu_f16,
            Metal4NaxSwiGluFormat::Bf16 => &self.swiglu_bf16,
            Metal4NaxSwiGluFormat::MxFp4 => &self.swiglu_mxfp4,
            Metal4NaxSwiGluFormat::Fp8E4M3 => &self.swiglu_fp8,
            Metal4NaxSwiGluFormat::W8A8Int8 => &self.swiglu_w8a8,
            Metal4NaxSwiGluFormat::W4A8Int8Int4 => &self.swiglu_w4a8,
        };
        cell.get_or_init(|| Metal4NaxSwiGlu::new(Arc::clone(&self.ctx), format).ok())
            .as_ref()
    }

    fn alloc_scratch_buffer(&self, bytes: usize) -> Option<MetalBuffer<u8>> {
        let handle = self.pool.acquire(bytes)?;
        let ptr = handle.as_non_null()?;
        let aligned_bytes = handle.aligned_bytes();
        // SAFETY: `handle` stays owned by Metal's no-copy release block and returns
        // to `self.pool` automatically when dropped after command-buffer completion.
        #[allow(unsafe_code)]
        unsafe {
            MetalBuffer::<u8>::from_ptr_no_copy(&self.ctx, ptr, aligned_bytes, handle, false).ok()
        }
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
    ///
    /// Automatically uses Split-K (`16x64` + FP32 reduction) on M5/Apple10 when
    /// [`Metal4DispatchPolicy::select_linear_route`] chooses `splits > 1` for
    /// narrow small-`M` projections, and falls through to single-pass `64x64`
    /// `Metal4Matmul` otherwise.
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
        let out_elems = m.checked_mul(n)?;
        let out_bytes = out_elems.checked_mul(m4_dtype.elem_bytes())?;
        let (out_handle, c_buf) = self.alloc_output_buffer(out_bytes)?;

        let precision = match m4_dtype {
            Metal4MatmulDtype::F16 => Metal4WeightPrecision::DenseF16,
            Metal4MatmulDtype::Bf16 => Metal4WeightPrecision::DenseBf16,
        };
        if a_off == 0
            && b_off == 0
            && m4_dtype == Metal4MatmulDtype::F16
            && let Metal4LinearRoute::DenseNax { splits, .. } =
                self.policy.select_linear_route(precision, m, n, k)
            && splits > 1
            && let (Some(sk_kernel), Some(reducer)) = (
                self.matmul_splitk_kernel(m4_dtype),
                self.splitk_reduce_kernel(),
            )
        {
            let part_bytes = out_elems.checked_mul(splits)?.checked_mul(4)?;
            let part_buf = self.alloc_scratch_buffer(part_bytes)?;
            let batch = session.reset_batch()?;
            sk_kernel
                .queue_splitk(
                    batch,
                    a_buf.metal_buffer(),
                    b_buf.metal_buffer(),
                    part_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    splits,
                )
                .ok()?;
            reducer
                .queue_reduce(
                    batch,
                    part_buf.metal_buffer(),
                    c_buf.metal_buffer(),
                    c_buf.metal_buffer(),
                    c_buf.metal_buffer(),
                    m,
                    n,
                    splits,
                    true,
                    false,
                    false,
                    1.0,
                    0.0,
                )
                .ok()?;
            let idx = session.pending_outputs.len();
            session.retained_arrays.push(x.clone());
            session.retained_arrays.push(w.clone());
            session.retained_buffers.push(a_buf);
            session.retained_buffers.push(b_buf);
            session.retained_buffers.push(part_buf);
            session.retained_buffers.push(c_buf);
            session.pending_outputs.push((out_handle, out_shape, dtype));
            return Some(idx);
        }

        let kernel = self.matmul_kernel(m4_dtype)?;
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

    /// Encode automatic M5 NAX `W8A8` (`int8 x int8 -> int32`, 120 TOPS) or
    /// `W4A8` (`int8 x int4 -> int32`, 90 TOPS) linear projection onto `session`.
    ///
    /// Automatically chooses per-row signed decode GEMV for `M <= 8`, dynamic
    /// `quant_act_i8` + Split-K NAX for narrow small-`M` projections, or single-pass
    /// `64x64` NAX for prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_nax_int_linear(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_quant: &InlineArray,
        w_scales: &InlineArray,
        n: usize,
        k: usize,
        bits: Metal4QuantBits,
    ) -> Option<usize> {
        if x.dtype() != Dtype::Float16 || x.ndim() < 2 {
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
        let precision = match bits {
            Metal4QuantBits::Q8 => Metal4WeightPrecision::RowInt8,
            Metal4QuantBits::Q4 => Metal4WeightPrecision::RowInt4,
        };
        let route = self.policy.select_linear_route(precision, m, n, k);
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (x_buf, x_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (w_buf, w_off) = unsafe { wrap_input_buffer(&self.ctx, w_quant)? };
        #[allow(unsafe_code)]
        let (sw_buf, sw_off) = unsafe { wrap_input_buffer(&self.ctx, w_scales)? };
        if x_off != 0 || w_off != 0 || sw_off != 0 {
            return None;
        }
        let out_elems = m.checked_mul(n)?;
        let (out_handle, out_buf) = self.alloc_output_buffer(out_elems.checked_mul(2)?)?;

        match route {
            Metal4LinearRoute::RowQuantGemv { bits: b } => {
                let gemv = self.row_gemv_kernel(b)?;
                let batch = session.reset_batch()?;
                gemv.queue_gemv(
                    batch,
                    x_buf.metal_buffer(),
                    w_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    true,
                )
                .ok()?;
            }
            Metal4LinearRoute::NaxW8A8 { splits, .. }
            | Metal4LinearRoute::NaxW4A8 { splits, .. } => {
                let format = match bits {
                    Metal4QuantBits::Q8 => Metal4NaxQuantFormat::W8A8Int8,
                    Metal4QuantBits::Q4 => Metal4NaxQuantFormat::W4A8Int8Int4,
                };
                let qact = self.quant_act_kernel()?;
                let nax = self.nax_matmul_kernel(format)?;
                let aq_buf = self.alloc_scratch_buffer(m.checked_mul(k)?)?;
                let sa_buf = self.alloc_scratch_buffer(m.checked_mul(4)?)?;
                let part_buf = if splits > 1 {
                    Some(self.alloc_scratch_buffer(out_elems.checked_mul(splits)?.checked_mul(4)?)?)
                } else {
                    None
                };
                let batch = session.reset_batch()?;
                qact.queue_quant_act_i8(
                    batch,
                    x_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    m,
                    k,
                    true,
                    false,
                )
                .ok()?;
                if let Some(ref pbuf) = part_buf {
                    let reducer = self.splitk_reduce_kernel()?;
                    nax.queue_scaled_nax(
                        batch,
                        aq_buf.metal_buffer(),
                        sa_buf.metal_buffer(),
                        w_buf.metal_buffer(),
                        sw_buf.metal_buffer(),
                        pbuf.metal_buffer(),
                        m,
                        n,
                        k,
                        k,
                        splits,
                        true,
                        1.0,
                        0.0,
                    )
                    .ok()?;
                    reducer
                        .queue_reduce(
                            batch,
                            pbuf.metal_buffer(),
                            sa_buf.metal_buffer(),
                            sw_buf.metal_buffer(),
                            out_buf.metal_buffer(),
                            m,
                            n,
                            splits,
                            true,
                            true,
                            true,
                            1.0,
                            0.0,
                        )
                        .ok()?;
                } else {
                    nax.queue_scaled_nax(
                        batch,
                        aq_buf.metal_buffer(),
                        sa_buf.metal_buffer(),
                        w_buf.metal_buffer(),
                        sw_buf.metal_buffer(),
                        out_buf.metal_buffer(),
                        m,
                        n,
                        k,
                        k,
                        1,
                        true,
                        1.0,
                        0.0,
                    )
                    .ok()?;
                }
                session.retained_buffers.push(aq_buf);
                session.retained_buffers.push(sa_buf);
                if let Some(pbuf) = part_buf {
                    session.retained_buffers.push(pbuf);
                }
            }
            _ => return None,
        }

        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_quant.clone());
        session.retained_arrays.push(w_scales.clone());
        session.retained_buffers.push(x_buf);
        session.retained_buffers.push(w_buf);
        session.retained_buffers.push(sw_buf);
        session.retained_buffers.push(out_buf);
        session
            .pending_outputs
            .push((out_handle, out_shape, Dtype::Float16));
        Some(idx)
    }

    /// Encode 120-TOPS SmoothQuant `W4I8` (online `alpha = 0.45` channel scale
    /// folding + affine U4 weights) onto `session`, reusing [`WorkspaceBufferPool`]
    /// for channel scales, quantized activations, and Split-K partials.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_nax_smooth_w4i8(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_u4: &InlineArray,
        scales: &InlineArray,
        biases: &InlineArray,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Option<usize> {
        if x.dtype() != Dtype::Float16 || x.ndim() < 2 {
            return None;
        }
        let scales_bf16 = match (scales.dtype(), biases.dtype()) {
            (Dtype::Float16, Dtype::Float16) => false,
            (Dtype::Bfloat16, Dtype::Bfloat16) => true,
            _ => return None,
        };
        let x_shape = x.shape();
        if *x_shape.last()? as usize != k {
            return None;
        }
        let m = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| {
                (d >= 0).then(|| acc.checked_mul(d as usize))?
            })?;
        let Metal4LinearRoute::NaxSmoothW4I8 {
            splits,
            smooth_alpha,
            ..
        } = self.policy.select_linear_route(
            Metal4WeightPrecision::AffineQ4 { group_size },
            m,
            n,
            k,
        )
        else {
            return None;
        };

        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (x_buf, x_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (w_buf, w_off) = unsafe { wrap_input_buffer(&self.ctx, w_u4)? };
        #[allow(unsafe_code)]
        let (s_buf, s_off) = unsafe { wrap_input_buffer(&self.ctx, scales)? };
        #[allow(unsafe_code)]
        let (b_buf, b_off) = unsafe { wrap_input_buffer(&self.ctx, biases)? };
        if x_off != 0 || w_off != 0 || s_off != 0 || b_off != 0 {
            return None;
        }

        let qact = self.quant_act_kernel()?;
        let smooth_op = self.nax_matmul_kernel(Metal4NaxQuantFormat::SmoothW4I8)?;
        let groups = k / group_size;
        let out_elems = m.checked_mul(n)?;
        let (out_handle, out_buf) = self.alloc_output_buffer(out_elems.checked_mul(2)?)?;
        let col_s = self.alloc_scratch_buffer(k.checked_mul(2)?)?;
        let inv_col_s = self.alloc_scratch_buffer(k.checked_mul(2)?)?;
        let col_gmax = self.alloc_scratch_buffer(groups.checked_mul(4)?)?;
        let aq_buf = self.alloc_scratch_buffer(m.checked_mul(k)?)?;
        let sa_buf = self.alloc_scratch_buffer(m.checked_mul(4)?)?;
        let part_buf = if splits > 1 {
            Some(self.alloc_scratch_buffer(out_elems.checked_mul(splits)?.checked_mul(4)?)?)
        } else {
            None
        };

        let batch = session.reset_batch()?;
        qact.queue_smooth_scales(
            batch,
            x_buf.metal_buffer(),
            col_s.metal_buffer(),
            inv_col_s.metal_buffer(),
            col_gmax.metal_buffer(),
            m,
            k,
            true,
            group_size,
            smooth_alpha,
        )
        .ok()?;
        qact.queue_quant_act_i8(
            batch,
            x_buf.metal_buffer(),
            inv_col_s.metal_buffer(),
            aq_buf.metal_buffer(),
            sa_buf.metal_buffer(),
            m,
            k,
            true,
            true,
        )
        .ok()?;

        if let Some(ref pbuf) = part_buf {
            let reducer = self.splitk_reduce_kernel()?;
            smooth_op
                .queue_smooth_w4i8(
                    batch,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    col_s.metal_buffer(),
                    col_gmax.metal_buffer(),
                    w_buf.metal_buffer(),
                    s_buf.metal_buffer(),
                    b_buf.metal_buffer(),
                    pbuf.metal_buffer(),
                    m,
                    n,
                    k,
                    group_size,
                    splits,
                    true,
                    scales_bf16,
                    1.0,
                )
                .ok()?;
            reducer
                .queue_reduce(
                    batch,
                    pbuf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    splits,
                    true,
                    false,
                    false,
                    1.0,
                    0.0,
                )
                .ok()?;
        } else {
            smooth_op
                .queue_smooth_w4i8(
                    batch,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    col_s.metal_buffer(),
                    col_gmax.metal_buffer(),
                    w_buf.metal_buffer(),
                    s_buf.metal_buffer(),
                    b_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    group_size,
                    1,
                    true,
                    scales_bf16,
                    1.0,
                )
                .ok()?;
        }

        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_u4.clone());
        session.retained_arrays.push(scales.clone());
        session.retained_arrays.push(biases.clone());
        session.retained_buffers.push(x_buf);
        session.retained_buffers.push(w_buf);
        session.retained_buffers.push(s_buf);
        session.retained_buffers.push(b_buf);
        session.retained_buffers.push(col_s);
        session.retained_buffers.push(inv_col_s);
        session.retained_buffers.push(col_gmax);
        session.retained_buffers.push(aq_buf);
        session.retained_buffers.push(sa_buf);
        if let Some(pbuf) = part_buf {
            session.retained_buffers.push(pbuf);
        }
        session.retained_buffers.push(out_buf);
        session
            .pending_outputs
            .push((out_handle, out_shape, Dtype::Float16));
        Some(idx)
    }

    /// Encode W8A8 `FP8 E4M3 x FP8 E4M3` NAX matmul (with dynamic FP8 activation
    /// quantization and automatic Split-K) onto `session`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_nax_fp8_fp8(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_fp8: &InlineArray,
        w_scales: &InlineArray,
        n: usize,
        k: usize,
    ) -> Option<usize> {
        if x.dtype() != Dtype::Float16 || x.ndim() < 2 {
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
        let Metal4LinearRoute::NaxFp8Fp8 { splits, .. } =
            self.policy
                .select_linear_route(Metal4WeightPrecision::Fp8E4M3, m, n, k)
        else {
            return None;
        };
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (x_buf, x_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (w_buf, w_off) = unsafe { wrap_input_buffer(&self.ctx, w_fp8)? };
        #[allow(unsafe_code)]
        let (sw_buf, sw_off) = unsafe { wrap_input_buffer(&self.ctx, w_scales)? };
        if x_off != 0 || w_off != 0 || sw_off != 0 {
            return None;
        }

        let qact = self.quant_act_kernel()?;
        let fp8_op = self.nax_matmul_kernel(Metal4NaxQuantFormat::W8A8Fp8E4M3)?;
        let out_elems = m.checked_mul(n)?;
        let (out_handle, out_buf) = self.alloc_output_buffer(out_elems.checked_mul(2)?)?;
        let aq_buf = self.alloc_scratch_buffer(m.checked_mul(k)?)?;
        let sa_buf = self.alloc_scratch_buffer(m.checked_mul(4)?)?;
        let part_buf = if splits > 1 {
            Some(self.alloc_scratch_buffer(out_elems.checked_mul(splits)?.checked_mul(4)?)?)
        } else {
            None
        };

        let batch = session.reset_batch()?;
        qact.queue_quant_act_fp8_e4m3(
            batch,
            x_buf.metal_buffer(),
            aq_buf.metal_buffer(),
            sa_buf.metal_buffer(),
            m,
            k,
            true,
        )
        .ok()?;
        if let Some(ref pbuf) = part_buf {
            let reducer = self.splitk_reduce_kernel()?;
            fp8_op
                .queue_scaled_nax(
                    batch,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    w_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    pbuf.metal_buffer(),
                    m,
                    n,
                    k,
                    k,
                    splits,
                    true,
                    1.0,
                    0.0,
                )
                .ok()?;
            reducer
                .queue_reduce(
                    batch,
                    pbuf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    splits,
                    true,
                    true,
                    true,
                    1.0,
                    0.0,
                )
                .ok()?;
        } else {
            fp8_op
                .queue_scaled_nax(
                    batch,
                    aq_buf.metal_buffer(),
                    sa_buf.metal_buffer(),
                    w_buf.metal_buffer(),
                    sw_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    k,
                    1,
                    true,
                    1.0,
                    0.0,
                )
                .ok()?;
        }

        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_fp8.clone());
        session.retained_arrays.push(w_scales.clone());
        session.retained_buffers.push(x_buf);
        session.retained_buffers.push(w_buf);
        session.retained_buffers.push(sw_buf);
        session.retained_buffers.push(aq_buf);
        session.retained_buffers.push(sa_buf);
        if let Some(pbuf) = part_buf {
            session.retained_buffers.push(pbuf);
        }
        session.retained_buffers.push(out_buf);
        session
            .pending_outputs
            .push((out_handle, out_shape, Dtype::Float16));
        Some(idx)
    }

    /// Encode native MSL 4.1 `MXFP4 x MXFP4` (dynamic MXFP4 activation
    /// quantization + dual UE8M0 blockwise scales + automatic Split-K) onto `session`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_nax_mxfp4_mxfp4(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_data: &InlineArray,
        w_scales: &InlineArray,
        n: usize,
        k: usize,
        b_stride_elems: usize,
    ) -> Option<usize> {
        if !self.policy.has_nax || !self.policy.supports_metal4_1 || x.dtype() != Dtype::Float16 {
            return None;
        }
        if x.ndim() < 2 || k == 0 || !k.is_multiple_of(32) || !b_stride_elems.is_multiple_of(32) {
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
        if m == 0 || n == 0 {
            return None;
        }
        let tile = Metal4NaxTile::for_m(m);
        let splits =
            recommended_nax_split_k(self.policy.gpu_cores, m, n, k, tile.bm(), tile.bn(), 32);
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (x_buf, x_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (wd_buf, wd_off) = unsafe { wrap_input_buffer(&self.ctx, w_data)? };
        #[allow(unsafe_code)]
        let (ws_buf, ws_off) = unsafe { wrap_input_buffer(&self.ctx, w_scales)? };
        if x_off != 0 || wd_off != 0 || ws_off != 0 {
            return None;
        }

        let qact = self.quant_act_kernel()?;
        let mx_op = self.nax_matmul_kernel(Metal4NaxQuantFormat::W4A4MxFp4)?;
        let out_elems = m.checked_mul(n)?;
        let (out_handle, out_buf) = self.alloc_output_buffer(out_elems.checked_mul(2)?)?;
        let aq_data = self.alloc_scratch_buffer(m.checked_mul(k / 2)?)?;
        let aq_scales = self.alloc_scratch_buffer(m.checked_mul(k / 32)?)?;
        let part_buf = if splits > 1 {
            Some(self.alloc_scratch_buffer(out_elems.checked_mul(splits)?.checked_mul(4)?)?)
        } else {
            None
        };

        let batch = session.reset_batch()?;
        qact.queue_quant_act_mxfp4(
            batch,
            x_buf.metal_buffer(),
            aq_data.metal_buffer(),
            aq_scales.metal_buffer(),
            m,
            k,
            true,
        )
        .ok()?;
        if let Some(ref pbuf) = part_buf {
            let reducer = self.splitk_reduce_kernel()?;
            mx_op
                .queue_mxfp4_mxfp4(
                    batch,
                    aq_data.metal_buffer(),
                    aq_scales.metal_buffer(),
                    wd_buf.metal_buffer(),
                    ws_buf.metal_buffer(),
                    pbuf.metal_buffer(),
                    m,
                    n,
                    k,
                    b_stride_elems,
                    splits,
                    true,
                    1.0,
                    0.0,
                )
                .ok()?;
            reducer
                .queue_reduce(
                    batch,
                    pbuf.metal_buffer(),
                    aq_scales.metal_buffer(),
                    ws_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    splits,
                    true,
                    false,
                    false,
                    1.0,
                    0.0,
                )
                .ok()?;
        } else {
            mx_op
                .queue_mxfp4_mxfp4(
                    batch,
                    aq_data.metal_buffer(),
                    aq_scales.metal_buffer(),
                    wd_buf.metal_buffer(),
                    ws_buf.metal_buffer(),
                    out_buf.metal_buffer(),
                    m,
                    n,
                    k,
                    b_stride_elems,
                    1,
                    true,
                    1.0,
                    0.0,
                )
                .ok()?;
        }

        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_data.clone());
        session.retained_arrays.push(w_scales.clone());
        session.retained_buffers.push(x_buf);
        session.retained_buffers.push(wd_buf);
        session.retained_buffers.push(ws_buf);
        session.retained_buffers.push(aq_data);
        session.retained_buffers.push(aq_scales);
        if let Some(pbuf) = part_buf {
            session.retained_buffers.push(pbuf);
        }
        session.retained_buffers.push(out_buf);
        session
            .pending_outputs
            .push((out_handle, out_shape, Dtype::Float16));
        Some(idx)
    }

    /// Encode fused dense FP16/BF16 NAX SwiGLU (`silu(x @ w_gate^T) * (x @ w_up^T)`)
    /// onto `session` with zero intermediate global-memory round-trip.
    pub fn queue_nax_swiglu_dense(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_gate: &InlineArray,
        w_up: &InlineArray,
    ) -> Option<usize> {
        let (m, n, k, m4_dtype, out_shape, dtype) = validate_dense_matmul_shape(x, w_gate)?;
        if w_up.shape() != w_gate.shape() || w_up.dtype() != dtype {
            return None;
        }
        let format = match m4_dtype {
            Metal4MatmulDtype::F16 => Metal4NaxSwiGluFormat::F16,
            Metal4MatmulDtype::Bf16 => Metal4NaxSwiGluFormat::Bf16,
        };
        if matches!(
            self.policy.select_swiglu_route(format, m, n, k),
            Metal4SwiGluRoute::FallbackM1ToM4
        ) {
            return None;
        }
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (a_buf, a_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (g_buf, g_off) = unsafe { wrap_input_buffer(&self.ctx, w_gate)? };
        #[allow(unsafe_code)]
        let (u_buf, u_off) = unsafe { wrap_input_buffer(&self.ctx, w_up)? };
        if a_off != 0 || g_off != 0 || u_off != 0 {
            return None;
        }
        let kernel = self.nax_swiglu_kernel(format)?;
        let out_elems = m.checked_mul(n)?;
        let (out_handle, y_buf) =
            self.alloc_output_buffer(out_elems.checked_mul(m4_dtype.elem_bytes())?)?;
        let batch = session.reset_batch()?;
        kernel
            .queue_dense(
                batch,
                a_buf.metal_buffer(),
                g_buf.metal_buffer(),
                u_buf.metal_buffer(),
                y_buf.metal_buffer(),
                m,
                n,
                k,
                m4_dtype == Metal4MatmulDtype::F16,
                1.0,
            )
            .ok()?;

        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_gate.clone());
        session.retained_arrays.push(w_up.clone());
        session.retained_buffers.push(a_buf);
        session.retained_buffers.push(g_buf);
        session.retained_buffers.push(u_buf);
        session.retained_buffers.push(y_buf);
        session.pending_outputs.push((out_handle, out_shape, dtype));
        Some(idx)
    }

    /// Encode fused 120-TOPS W8A8 NAX SwiGLU onto `session`, automatically
    /// selecting Split-K parallel Gate+Up (`2*splits`) for narrow small-`M`
    /// decode or single-pass on-chip SwiGLU for prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_nax_swiglu_w8a8(
        &self,
        session: &mut Metal4BatchSession,
        x: &InlineArray,
        w_gate: &InlineArray,
        s_gate: &InlineArray,
        w_up: &InlineArray,
        s_up: &InlineArray,
        n: usize,
        k: usize,
    ) -> Option<usize> {
        if x.dtype() != Dtype::Float16 || x.ndim() < 2 {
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
        let route = self
            .policy
            .select_swiglu_route(Metal4NaxSwiGluFormat::W8A8Int8, m, n, k);
        if matches!(route, Metal4SwiGluRoute::FallbackM1ToM4) {
            return None;
        }
        // SAFETY: inputs are retained inside `session` until GPU completion.
        #[allow(unsafe_code)]
        let (x_buf, x_off) = unsafe { wrap_input_buffer(&self.ctx, x)? };
        #[allow(unsafe_code)]
        let (wg_buf, wg_off) = unsafe { wrap_input_buffer(&self.ctx, w_gate)? };
        #[allow(unsafe_code)]
        let (sg_buf, sg_off) = unsafe { wrap_input_buffer(&self.ctx, s_gate)? };
        #[allow(unsafe_code)]
        let (wu_buf, wu_off) = unsafe { wrap_input_buffer(&self.ctx, w_up)? };
        #[allow(unsafe_code)]
        let (su_buf, su_off) = unsafe { wrap_input_buffer(&self.ctx, s_up)? };
        if x_off != 0 || wg_off != 0 || sg_off != 0 || wu_off != 0 || su_off != 0 {
            return None;
        }

        let qact = self.quant_act_kernel()?;
        let swiglu = self.nax_swiglu_kernel(Metal4NaxSwiGluFormat::W8A8Int8)?;
        let out_elems = m.checked_mul(n)?;
        let (out_handle, y_buf) = self.alloc_output_buffer(out_elems.checked_mul(2)?)?;
        let aq_buf = self.alloc_scratch_buffer(m.checked_mul(k)?)?;
        let sa_buf = self.alloc_scratch_buffer(m.checked_mul(4)?)?;
        let mut part_buf = None;

        let batch = session.reset_batch()?;
        qact.queue_quant_act_i8(
            batch,
            x_buf.metal_buffer(),
            sa_buf.metal_buffer(),
            aq_buf.metal_buffer(),
            sa_buf.metal_buffer(),
            m,
            k,
            true,
            false,
        )
        .ok()?;
        match route {
            Metal4SwiGluRoute::FusedNaxSplitK { splits, .. } => {
                let reducer = self.splitk_reduce_kernel()?;
                let pbuf =
                    self.alloc_scratch_buffer(out_elems.checked_mul(splits * 2)?.checked_mul(4)?)?;
                swiglu
                    .queue_w8a8_splitk(
                        batch,
                        aq_buf.metal_buffer(),
                        wg_buf.metal_buffer(),
                        wu_buf.metal_buffer(),
                        pbuf.metal_buffer(),
                        m,
                        n,
                        k,
                        k,
                        splits,
                    )
                    .ok()?;
                reducer
                    .queue_reduce_swiglu(
                        batch,
                        pbuf.metal_buffer(),
                        sa_buf.metal_buffer(),
                        sg_buf.metal_buffer(),
                        su_buf.metal_buffer(),
                        y_buf.metal_buffer(),
                        m,
                        n,
                        splits,
                        true,
                        true,
                        true,
                        1.0,
                    )
                    .ok()?;
                part_buf = Some(pbuf);
            }
            Metal4SwiGluRoute::FusedNax { .. } => {
                swiglu
                    .queue_scaled(
                        batch,
                        aq_buf.metal_buffer(),
                        sa_buf.metal_buffer(),
                        wg_buf.metal_buffer(),
                        sg_buf.metal_buffer(),
                        wu_buf.metal_buffer(),
                        su_buf.metal_buffer(),
                        y_buf.metal_buffer(),
                        m,
                        n,
                        k,
                        k,
                        true,
                        1.0,
                    )
                    .ok()?;
            }
            Metal4SwiGluRoute::FallbackM1ToM4 => return None,
        }

        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n as i32);
        let idx = session.pending_outputs.len();
        session.retained_arrays.push(x.clone());
        session.retained_arrays.push(w_gate.clone());
        session.retained_arrays.push(s_gate.clone());
        session.retained_arrays.push(w_up.clone());
        session.retained_arrays.push(s_up.clone());
        session.retained_buffers.push(x_buf);
        session.retained_buffers.push(wg_buf);
        session.retained_buffers.push(sg_buf);
        session.retained_buffers.push(wu_buf);
        session.retained_buffers.push(su_buf);
        session.retained_buffers.push(aq_buf);
        session.retained_buffers.push(sa_buf);
        if let Some(pbuf) = part_buf {
            session.retained_buffers.push(pbuf);
        }
        session.retained_buffers.push(y_buf);
        session
            .pending_outputs
            .push((out_handle, out_shape, Dtype::Float16));
        Some(idx)
    }

    /// Execute a single SmoothQuant `W4I8` projection synchronously via pooled memory.
    #[allow(clippy::too_many_arguments)]
    pub fn try_nax_smooth_w4i8(
        &self,
        x: &InlineArray,
        w_u4: &InlineArray,
        scales: &InlineArray,
        biases: &InlineArray,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Option<InlineArray> {
        let mut session = self.begin_batch()?;
        let idx =
            self.queue_nax_smooth_w4i8(&mut session, x, w_u4, scales, biases, n, k, group_size)?;
        session.finish()?.into_iter().nth(idx)
    }

    /// Execute a single fused dense FP16/BF16 NAX SwiGLU synchronously.
    pub fn try_nax_swiglu_dense(
        &self,
        x: &InlineArray,
        w_gate: &InlineArray,
        w_up: &InlineArray,
    ) -> Option<InlineArray> {
        let mut session = self.begin_batch()?;
        let idx = self.queue_nax_swiglu_dense(&mut session, x, w_gate, w_up)?;
        session.finish()?.into_iter().nth(idx)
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

        // Prefill / batched decode path (`M > QGEMV_METAL4_MAX_M_TILE`):
        // 1) Affine 4-bit weights (`group_size >= 32`) -> 120-TOPS SmoothQuant W4I8 NAX
        //    with online `alpha = 0.45` channel scale folding + Split-K!
        // 2) Raw packed weights (`group_size <= 0`) -> single-plane NAX U4/U2.
        if m > QGEMV_METAL4_MAX_M_TILE {
            if bits == 4 && group_size >= 32 {
                return self.try_nax_smooth_w4i8(x, w, scales, biases, n, k, group_size as usize);
            }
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

    #[test]
    fn dispatch_policy_routes_m5_nax_and_falls_back_on_m1_to_m4() {
        // M1-M4 Max (has_nax = false): every precision and SwiGLU format MUST
        // cleanly select FallbackM1ToM4 so non-M5 Macs never touch NAX paths.
        let m4_max = Metal4DispatchPolicy::for_hardware(false, true, 40);
        for prec in [
            Metal4WeightPrecision::DenseF16,
            Metal4WeightPrecision::DenseBf16,
            Metal4WeightPrecision::AffineQ4 { group_size: 64 },
            Metal4WeightPrecision::AffineQ8 { group_size: 64 },
            Metal4WeightPrecision::RowInt8,
            Metal4WeightPrecision::RowInt4,
            Metal4WeightPrecision::Fp8E4M3,
            Metal4WeightPrecision::MxFp4,
        ] {
            assert_eq!(
                m4_max.select_linear_route(prec, 128, 4096, 4096),
                Metal4LinearRoute::FallbackM1ToM4
            );
            assert_eq!(
                m4_max.select_linear_route(prec, 4, 4096, 4096),
                Metal4LinearRoute::FallbackM1ToM4
            );
        }
        assert_eq!(
            m4_max.select_swiglu_route(Metal4NaxSwiGluFormat::W8A8Int8, 128, 4096, 4096),
            Metal4SwiGluRoute::FallbackM1ToM4
        );

        // M5 Max (40-core Apple10 NAX + Metal 4.1): verify decode vs prefill + Split-K!
        let mut m5_max = Metal4DispatchPolicy::for_hardware(true, true, 40);

        // Affine Q4: decode M<=8 -> AffineGemv; narrow M=12 -> SmoothW4I8 Split-K;
        // large prefill M=512 -> SmoothW4I8 64x64 splits=1.
        assert_eq!(
            m5_max.select_linear_route(
                Metal4WeightPrecision::AffineQ4 { group_size: 64 },
                4,
                4096,
                4096
            ),
            Metal4LinearRoute::AffineGemv {
                bits: Metal4QuantBits::Q4
            }
        );
        match m5_max.select_linear_route(
            Metal4WeightPrecision::AffineQ4 { group_size: 64 },
            12,
            512,
            4096,
        ) {
            Metal4LinearRoute::NaxSmoothW4I8 {
                tile,
                splits,
                group_size,
                smooth_alpha,
            } => {
                assert_eq!(tile, Metal4NaxTile::Tile16x64);
                assert!(
                    splits >= 2,
                    "narrow M=12 should enable Split-K (got {splits})"
                );
                assert_eq!(group_size, 64);
                assert!((smooth_alpha - SMOOTHQUANT_DEFAULT_ALPHA).abs() < 1e-6);
            }
            other => panic!("expected NaxSmoothW4I8 Split-K, got {other:?}"),
        }
        assert_eq!(
            m5_max.select_linear_route(
                Metal4WeightPrecision::AffineQ4 { group_size: 64 },
                512,
                4096,
                4096,
            ),
            Metal4LinearRoute::NaxSmoothW4I8 {
                tile: Metal4NaxTile::Tile64x64,
                splits: 1,
                group_size: 64,
                smooth_alpha: SMOOTHQUANT_DEFAULT_ALPHA,
            }
        );

        // W8A8 & W4A8: M<=8 -> RowQuantGemv (zero repacking), M=12 narrow -> Split-K, prefill -> 64x64.
        assert_eq!(
            m5_max.select_linear_route(Metal4WeightPrecision::RowInt8, 4, 4096, 4096),
            Metal4LinearRoute::RowQuantGemv {
                bits: Metal4QuantBits::Q8
            }
        );
        assert_eq!(
            m5_max.select_linear_route(Metal4WeightPrecision::RowInt4, 4, 4096, 4096),
            Metal4LinearRoute::RowQuantGemv {
                bits: Metal4QuantBits::Q4
            }
        );
        match m5_max.select_linear_route(Metal4WeightPrecision::RowInt8, 12, 512, 4096) {
            Metal4LinearRoute::NaxW8A8 { tile, splits } => {
                assert_eq!(tile, Metal4NaxTile::Tile16x64);
                assert!(splits >= 2);
            }
            other => panic!("expected NaxW8A8 Split-K, got {other:?}"),
        }
        assert_eq!(
            m5_max.select_linear_route(Metal4WeightPrecision::RowInt4, 256, 4096, 4096),
            Metal4LinearRoute::NaxW4A8 {
                tile: Metal4NaxTile::Tile64x64,
                splits: 1,
            }
        );

        // FP8 x FP8 & MXFP4 (W4A16 default vs W4A4 opt-in).
        assert_eq!(
            m5_max.select_linear_route(Metal4WeightPrecision::Fp8E4M3, 256, 4096, 4096),
            Metal4LinearRoute::NaxFp8Fp8 {
                tile: Metal4NaxTile::Tile64x64,
                splits: 1,
            }
        );
        assert_eq!(
            m5_max.select_linear_route(Metal4WeightPrecision::MxFp4, 256, 4096, 4096),
            Metal4LinearRoute::NaxMxFp4W4A16 {
                tile: Metal4NaxTile::Tile64x64,
                splits: 1,
            }
        );
        m5_max.prefer_w4a4_mxfp4 = true;
        assert_eq!(
            m5_max.select_linear_route(Metal4WeightPrecision::MxFp4, 256, 4096, 4096),
            Metal4LinearRoute::NaxMxFp4W4A4 {
                tile: Metal4NaxTile::Tile64x64,
                splits: 1,
            }
        );

        // Dense F16 narrow small-M -> Split-K; prefill -> single-pass 64x64.
        match m5_max.select_linear_route(Metal4WeightPrecision::DenseF16, 8, 512, 4096) {
            Metal4LinearRoute::DenseNax {
                dtype: Metal4MatmulDtype::F16,
                tile: Metal4NaxTile::Tile16x64,
                splits,
            } => assert!(splits >= 2),
            other => panic!("expected DenseNax Split-K, got {other:?}"),
        }

        // Fused NAX SwiGLU: narrow small-M W8A8/MXFP4 -> parallel Gate+Up Split-K;
        // large prefill -> single-pass 64x64; misaligned K -> FallbackM1ToM4.
        match m5_max.select_swiglu_route(Metal4NaxSwiGluFormat::W8A8Int8, 8, 512, 4096) {
            Metal4SwiGluRoute::FusedNaxSplitK {
                format: Metal4NaxSwiGluFormat::W8A8Int8,
                splits,
            } => assert!(splits >= 2),
            other => panic!("expected FusedNaxSplitK, got {other:?}"),
        }
        assert_eq!(
            m5_max.select_swiglu_route(Metal4NaxSwiGluFormat::MxFp4, 256, 4096, 4096),
            Metal4SwiGluRoute::FusedNax {
                format: Metal4NaxSwiGluFormat::MxFp4,
                tile: Metal4NaxTile::Tile64x64,
            }
        );
        assert_eq!(
            m5_max.select_swiglu_route(Metal4NaxSwiGluFormat::MxFp4, 256, 4096, 4090),
            Metal4SwiGluRoute::FallbackM1ToM4
        );
    }
}
