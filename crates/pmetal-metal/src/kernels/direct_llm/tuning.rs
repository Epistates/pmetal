//! Per-`AppleGPUFamily` (`Apple7`/`Apple8`/`Apple9`/`Apple10`/`Apple11`) dispatch
//! tuning table for DirectMetal 2.0 decode, speculative verification, and prefill.
//!
//! Combines pooled per-family FlashAttention tables keyed by `(family, kv_dtype,
//! head_dim, kv_len_bucket, q_len_bucket)` with occupancy-aware GEMV simdgroup
//! scaling and M1–M4 `simdgroup_half8x8` vs M5+ NAX tile selection.

use crate::context::{AppleGPUFamily, DeviceProperties};
use crate::kernels::direct_llm::KvCacheDtype;

/// KV-length bucket boundaries for FlashAttention decode tuning.
const FA_KV_LEN_BUCKETS: [usize; 3] = [1024, 4096, 16384];

/// Query-row bucket boundaries for batched/speculative attention.
const FA_Q_LEN_BUCKETS: [usize; 4] = [2, 3, 4, 5];

const FA_KV_DEFAULT: i8 = -1;
const FA_DOMAIN_DECODE: i8 = 0;
const FA_DOMAIN_BATCH: i8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FaVecKey {
    family: u8,
    dtype_group: u8, // 0 = F16/F32, 1 = Q8_0, 2 = Q4_0 / TurboQuant
    head_dim: u16,
    kv_bucket: i8,
    q_bucket: i8,
}

/// Pooled FlashAttention vector kernel geometry `(q_rows_per_tg, simdgroups_per_tg)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaVecCfg {
    /// Query rows sharing a K/V load (`1`, `2`, or `4`).
    pub q_rows: u8,
    /// Cooperating simdgroups per threadgroup (`1`, `2`, or `4`).
    pub n_sg: u8,
}

/// Complete FlashAttention decode dispatch plan for one attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaDecodePlan {
    /// Split-K partition count (`1` uses single-pass fused decode with zero reduce dispatch).
    pub n_splits: usize,
    /// Pooled per-family vector attention `(q_rows, n_sg)` geometry.
    pub vec_cfg: FaVecCfg,
}

/// Weight format class for GEMV/GEMM kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DirectWeightKind {
    /// Dense FP32 weights.
    F32,
    /// Dense FP16 weights.
    F16,
    /// Dense BF16 weights.
    Bf16,
    /// MLX affine quantized weights (`bits`, `group_size`).
    AffineQuant {
        /// Integer bit width (`2`, `3`, `4`, `5`, `6`, or `8`).
        bits: u8,
        /// Quantization group size along `K` (typically `32`, `64`, or `128`).
        group_size: u32,
    },
    /// OCP MXFP4 (`E2M1` + per-32 `UE8M0`).
    Mxfp4,
    /// NVFP4 (`E2M1` + per-16 `FP8 E4M3`).
    Nvfp4,
    /// Block-scaled FP8 E4M3.
    Fp8E4m3 {
        /// Elements per FP8 scaling block along `K`.
        block_size: u32,
    },
    /// Raw GGML quantized tensor.
    Gguf,
}

/// Selected SIMT GEMV execution kernel & occupancy configuration (`M = 1..8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvKernelPlan {
    /// 4-row-per-SIMD, 16-elem/lane (`512` cols/iter) warp-coalesced GEMV.
    Quads512 {
        /// Specialized `QUANT_M_TILE` (`1`, `2`, or `4`).
        m_tile: u32,
        /// Simdgroups per threadgroup (`2` or `4`, i.e., `64` or `128` threads).
        simdgroups_per_tg: usize,
    },
    /// 4-SIMD-per-row parallel K-reduction GEMV for narrow-row matrices (`N <= 512`, `K >= 512`).
    K4Parallel {
        /// Specialized `QUANT_M_TILE` (`1`, `2`, or `4`).
        m_tile: u32,
    },
    /// General fallback SIMT GEMV (arbitrary `K`, exotic `2/3/5/6`-bit widths, or F32/GGUF).
    FallbackSimt {
        /// Simdgroups per threadgroup (`4` = 128 threads).
        simdgroups_per_tg: usize,
    },
}

/// Selected linear projection kernel strategy across decode (`M=1..4`),
/// speculative verification (`M=5..16`), and prefill (`M > 16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearDispatchPlan {
    /// SIMT GEMV path for `M = 1..4` (or fallback when alignment doesn't match MMA tiles).
    Simt(GemvKernelPlan),
    /// M1–M4 high-occupancy `16x64` `simdgroup_half8x8` tiled GEMM (10 KB SRAM, `M = 5..16`).
    SimdgroupHalf16x64,
    /// M1–M4 throughput `64x64` `simdgroup_half8x8` tiled GEMM (16 KB SRAM, `M > 16`).
    SimdgroupHalf64x64,
    /// M5/Apple10+ Metal 4.1 MPP NAX tiled GEMM (`M > 8` when hardware & alignment match).
    Metal4Nax,
    /// Fallback FP32-accumulated tiled GEMM (`quant_gemm_f32` / `linear_*_gemm` / `gguf_mul_mm`).
    FallbackGemm,
}

/// Pooled `Apple7`/`Apple8`/`Apple9`/`Apple10`/`Apple11` FlashAttention vector
/// geometry lookup table.
const FA_VEC_TUNED_TABLE: &[(FaVecKey, FaVecCfg)] = &[
    // --- Apple7 (M1 family) ---
    (
        FaVecKey {
            family: 7,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: 3,
            q_bucket: 1,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: 3,
            q_bucket: 3,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 0,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 1,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 1,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 7,
            dtype_group: 2,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    // --- Apple8 (M2 family) ---
    (
        FaVecKey {
            family: 8,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: 3,
            q_bucket: 3,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 0,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 1,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 1,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 8,
            dtype_group: 2,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    // --- Apple9 (M3 / M4 family — Dynamic Caching) ---
    (
        FaVecKey {
            family: 9,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 1 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 0,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 0,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 1,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 1,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 1,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: 2,
            q_bucket: 3,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: 3,
            q_bucket: 3,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 9,
            dtype_group: 2,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    // --- Apple10 (M5 family — NAX) ---
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: 3,
            q_bucket: 3,
        },
        FaVecCfg { q_rows: 4, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 0,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 2 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 1,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 1,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 1,
            head_dim: 128,
            kv_bucket: 2,
            q_bucket: 3,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 1,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 10,
            dtype_group: 2,
            head_dim: 256,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_DECODE,
        },
        FaVecCfg { q_rows: 1, n_sg: 4 },
    ),
    // --- Apple11 (M6+) ---
    (
        FaVecKey {
            family: 11,
            dtype_group: 0,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 4, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 11,
            dtype_group: 0,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 11,
            dtype_group: 2,
            head_dim: 64,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 4, n_sg: 4 },
    ),
    (
        FaVecKey {
            family: 11,
            dtype_group: 2,
            head_dim: 128,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: FA_DOMAIN_BATCH,
        },
        FaVecCfg { q_rows: 2, n_sg: 4 },
    ),
];

#[inline]
fn family_code(family: AppleGPUFamily) -> u8 {
    match family {
        AppleGPUFamily::Unknown => 7,
        AppleGPUFamily::Apple7 => 7,
        AppleGPUFamily::Apple8 => 8,
        AppleGPUFamily::Apple9 => 9,
        AppleGPUFamily::Apple10 => 10,
        AppleGPUFamily::Apple11 => 11,
    }
}

#[inline]
fn kv_dtype_group(dtype: KvCacheDtype) -> u8 {
    match dtype {
        KvCacheDtype::F32 | KvCacheDtype::F16 => 0,
        KvCacheDtype::Q8_0 => 1,
        KvCacheDtype::Q4_0
        | KvCacheDtype::TurboQuant2
        | KvCacheDtype::TurboQuant3
        | KvCacheDtype::TurboQuant4 => 2,
    }
}

#[inline]
fn kv_len_bucket(kv_len: usize) -> i8 {
    for (i, &bound) in FA_KV_LEN_BUCKETS.iter().enumerate() {
        if kv_len < bound {
            return i as i8;
        }
    }
    FA_KV_LEN_BUCKETS.len() as i8
}

#[inline]
fn q_len_bucket(q_len: usize) -> i8 {
    for (i, &bound) in FA_Q_LEN_BUCKETS.iter().enumerate() {
        if q_len < bound {
            return i as i8;
        }
    }
    FA_Q_LEN_BUCKETS.len() as i8
}

#[inline]
fn fa_baseline_cfg(head_dim: usize) -> FaVecCfg {
    let n_sg = match head_dim {
        0..=32 => 4,
        33..=64 => 2,
        65..=128 => 1,
        129..=192 => 2,
        _ => 1,
    };
    FaVecCfg { q_rows: 1, n_sg }
}

/// Hardware-calibrated dispatch tuning table for DirectMetal 2.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectTuningTable {
    /// Detected Apple Silicon GPU family.
    pub family: AppleGPUFamily,
    /// Active GPU core count (used for core-saturation split-K and `nsgs` scaling).
    pub gpu_cores: usize,
    /// Whether Metal 4.1 MPP Neural Accelerators (NAX) are available.
    pub has_nax: bool,
}

impl DirectTuningTable {
    /// Construct a tuning table from live [`DeviceProperties`].
    #[must_use]
    pub fn from_properties(props: &DeviceProperties) -> Self {
        Self::for_family(
            props.gpu_family,
            props.gpu_core_count as usize,
            props.has_nax,
        )
    }

    /// Construct a tuning table for an explicit `(family, gpu_cores, has_nax)` tuple.
    #[must_use]
    pub const fn for_family(family: AppleGPUFamily, gpu_cores: usize, has_nax: bool) -> Self {
        let cores = if gpu_cores == 0 { 16 } else { gpu_cores };
        Self {
            family,
            gpu_cores: cores,
            has_nax,
        }
    }

    /// Look up the pooled `fa_vec` geometry for `(dtype, head_dim, kv_len, q_len)`.
    #[must_use]
    pub fn pick_fa_vec(
        &self,
        dtype: KvCacheDtype,
        head_dim: usize,
        kv_len: usize,
        q_len: usize,
    ) -> FaVecCfg {
        let baseline = fa_baseline_cfg(head_dim);
        let kv_b = kv_len_bucket(kv_len);
        if kv_b == 0 {
            return baseline;
        }
        let q_b = q_len_bucket(q_len);
        let fam = family_code(self.family);
        let dg = kv_dtype_group(dtype);
        let hd = head_dim.min(u16::MAX as usize) as u16;

        let exact = FaVecKey {
            family: fam,
            dtype_group: dg,
            head_dim: hd,
            kv_bucket: kv_b,
            q_bucket: q_b,
        };
        if let Some(&(_, cfg)) = FA_VEC_TUNED_TABLE.iter().find(|&&(k, _)| k == exact) {
            return cfg;
        }
        let domain = FaVecKey {
            family: fam,
            dtype_group: dg,
            head_dim: hd,
            kv_bucket: FA_KV_DEFAULT,
            q_bucket: if q_b == 0 {
                FA_DOMAIN_DECODE
            } else {
                FA_DOMAIN_BATCH
            },
        };
        if let Some(&(_, cfg)) = FA_VEC_TUNED_TABLE.iter().find(|&&(k, _)| k == domain) {
            return cfg;
        }
        baseline
    }

    /// Choose the optimal FlashAttention decode plan (split-K count + vector config)
    /// for a given `(dtype, n_q_heads, head_dim, kv_len, max_splits)`.
    ///
    /// Returns `n_splits = 1` for short KV caches so DirectMetal runs single-pass
    /// fused attention with zero partial scratch traffic and zero reduce dispatch.
    #[must_use]
    pub fn pick_flash_decode_plan(
        &self,
        dtype: KvCacheDtype,
        n_q_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_splits: usize,
    ) -> FaDecodePlan {
        let vec_cfg = self.pick_fa_vec(dtype, head_dim, kv_len, 1);
        let max_sp = max_splits.max(1);
        let n_heads = n_q_heads.max(1);

        // Single-split crossover threshold tuned by GPU family & KV density:
        // quantized / TurboQuant rows are tiny, so split-K overhead only pays off
        // once kv_len exceeds the per-family threshold.
        let single_split_cutoff = match (self.family, kv_dtype_group(dtype)) {
            (AppleGPUFamily::Apple7 | AppleGPUFamily::Unknown, 0) => 128,
            (AppleGPUFamily::Apple7 | AppleGPUFamily::Unknown, _) => 256,
            (AppleGPUFamily::Apple8, 0) => 128,
            (AppleGPUFamily::Apple8, _) => 192,
            (AppleGPUFamily::Apple9, 0) => 96,
            (AppleGPUFamily::Apple9, _) => 160,
            (AppleGPUFamily::Apple10 | AppleGPUFamily::Apple11, 0) => 64,
            (AppleGPUFamily::Apple10 | AppleGPUFamily::Apple11, _) => 128,
        };

        let n_splits = if kv_len <= single_split_cutoff || max_sp == 1 {
            1
        } else {
            // Target >= 2 threadgroups per GPU core while ensuring >= 64 KV tokens/split.
            let target_tgs = (self.gpu_cores * 2).max(16);
            let want_splits = target_tgs.div_ceil(n_heads);
            let max_by_work = (kv_len / 64).max(1);
            let raw = want_splits.min(max_by_work).min(max_sp);
            // Round down to a clean power of two in 1..=max_sp for uniform chunking.
            let p2 = raw.next_power_of_two();
            let clamped = if p2 > raw { p2 >> 1 } else { p2 };
            clamped.clamp(1, max_sp)
        };

        FaDecodePlan { n_splits, vec_cfg }
    }

    /// Maximum static split-K scratch allocation capacity for a model's `max_seq_len`.
    #[must_use]
    pub fn max_decode_splits(&self, n_q_heads: usize, max_seq_len: usize) -> usize {
        let target_tgs = (self.gpu_cores * 2).max(16);
        let want = target_tgs.div_ceil(n_q_heads.max(1));
        let by_len = (max_seq_len / 64).max(1);
        want.min(by_len).clamp(1, 16)
    }

    /// Choose optimal SIMT GEMV simdgroups per threadgroup (`nsgs` = 2 or 4)
    /// to saturate GPU cores on narrow projections while maximizing `X` reuse on wide ones.
    #[must_use]
    pub fn pick_gemv_simdgroups(&self, n: usize) -> usize {
        let rows_per_sg = 4usize;
        let total_sgs = n.div_ceil(rows_per_sg);
        // Aim for >= 2 threadgroups per GPU core across Apple9/10 Max/Ultra chips.
        let min_tgs = match self.family {
            AppleGPUFamily::Apple9 | AppleGPUFamily::Apple10 | AppleGPUFamily::Apple11 => {
                self.gpu_cores * 2
            }
            _ => self.gpu_cores,
        };
        if total_sgs >= min_tgs * 4 { 4 } else { 2 }
    }

    /// Pick `QUANT_M_TILE` (`1`, `2`, or `4`) for `M = 1..8` SIMT GEMV.
    #[inline]
    #[must_use]
    pub const fn pick_m_tile(m: usize) -> u32 {
        match m {
            0..=1 => 1,
            2 => 2,
            _ => 4,
        }
    }

    /// Select the optimal linear projection dispatch plan for `(weight, m, n, k)`.
    #[must_use]
    pub fn pick_linear_plan(
        &self,
        weight: DirectWeightKind,
        m: usize,
        n: usize,
        k: usize,
        has_mxfp4_nax_pipeline: bool,
    ) -> LinearDispatchPlan {
        if m == 0 || n == 0 || k == 0 {
            return LinearDispatchPlan::Simt(GemvKernelPlan::FallbackSimt {
                simdgroups_per_tg: 4,
            });
        }

        // Check whether the format has a specialized `quads512` 16-elem/lane path.
        let supports_quads512 = match weight {
            DirectWeightKind::F32 | DirectWeightKind::F16 | DirectWeightKind::Bf16 => {
                k.is_multiple_of(16)
            }
            DirectWeightKind::AffineQuant { bits, group_size } => {
                matches!(bits, 4 | 8)
                    && matches!(group_size, 32 | 64 | 128)
                    && k.is_multiple_of(group_size as usize)
                    && k.is_multiple_of(32)
            }
            DirectWeightKind::Mxfp4 => k.is_multiple_of(32),
            DirectWeightKind::Nvfp4 => k.is_multiple_of(16),
            DirectWeightKind::Fp8E4m3 { block_size } => {
                block_size > 0 && k.is_multiple_of(16) && (block_size as usize).is_multiple_of(16)
            }
            DirectWeightKind::Gguf => false,
        };

        // 1. Decode & small speculative verify (`M = 1..4`): SIMT GEMV.
        if m <= 4 {
            if !supports_quads512 {
                return LinearDispatchPlan::Simt(GemvKernelPlan::FallbackSimt {
                    simdgroups_per_tg: 4,
                });
            }
            let m_tile = Self::pick_m_tile(m);
            // Narrow-row matrices (e.g. MoE router `N <= 512`, or `N <= 1024, K >= 2048`
            // o_proj / down_proj on 30-48 core Max/Ultra GPUs where 4 rows/SIMD creates
            // <= 256 simdgroups = only 6.4/core!): 4 SIMDs cooperate along K per row
            // yielding 4x-16x more active simdgroups to hide DRAM latency.
            let k4_n_cap = if self.gpu_cores >= 30 && k >= 2048 {
                1024
            } else {
                512
            };
            if n <= k4_n_cap && k >= 512 && k.is_multiple_of(128) {
                return LinearDispatchPlan::Simt(GemvKernelPlan::K4Parallel { m_tile });
            }
            let nsgs = self.pick_gemv_simdgroups(n);
            return LinearDispatchPlan::Simt(GemvKernelPlan::Quads512 {
                m_tile,
                simdgroups_per_tg: nsgs,
            });
        }

        // 2. Metal 4.1 MPP NAX fast path on Apple10+ for MXFP4 prefill (`M > 8`).
        if m > 8
            && self.has_nax
            && has_mxfp4_nax_pipeline
            && matches!(weight, DirectWeightKind::Mxfp4)
            && k.is_multiple_of(32)
            && (k / 2).is_multiple_of(128)
        {
            return LinearDispatchPlan::Metal4Nax;
        }

        // 3. M1–M4 `simdgroup_half8x8` tiled MMA (`16x64` for M=5..16, `64x64` for M>16).
        // For F16/BF16, require `K >= 128` so multi-K-tile amortization outweighs FP32->F16
        // cast error on tiny K=64 test layers (real LLMs always have K >= 512).
        let supports_m3_half_gemm = match weight {
            DirectWeightKind::F16 | DirectWeightKind::Bf16 => k >= 128 && k.is_multiple_of(64),
            DirectWeightKind::AffineQuant { bits, group_size } => {
                matches!(bits, 4 | 8) && matches!(group_size, 32 | 64 | 128) && k.is_multiple_of(64)
            }
            DirectWeightKind::Mxfp4 | DirectWeightKind::Nvfp4 => k.is_multiple_of(64),
            DirectWeightKind::Fp8E4m3 { block_size } => {
                block_size >= 16 && k.is_multiple_of(64) && (block_size as usize).is_multiple_of(16)
            }
            DirectWeightKind::F32 | DirectWeightKind::Gguf => false,
        };

        if supports_m3_half_gemm {
            if m <= 16 {
                return LinearDispatchPlan::SimdgroupHalf16x64;
            }
            return LinearDispatchPlan::SimdgroupHalf64x64;
        }

        // 4. Fallback for M = 5..8 non-MMA shapes -> SIMT, M > 8 -> FallbackGemm.
        if m <= 8 {
            if supports_quads512 {
                LinearDispatchPlan::Simt(GemvKernelPlan::Quads512 {
                    m_tile: 4,
                    simdgroups_per_tg: self.pick_gemv_simdgroups(n),
                })
            } else {
                LinearDispatchPlan::Simt(GemvKernelPlan::FallbackSimt {
                    simdgroups_per_tg: 4,
                })
            }
        } else {
            LinearDispatchPlan::FallbackGemm
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuning_table_covers_all_apple_families_and_splitk_crossover() {
        for (family, cores, has_nax) in [
            (AppleGPUFamily::Apple7, 16, false),
            (AppleGPUFamily::Apple8, 30, false),
            (AppleGPUFamily::Apple9, 40, false),
            (AppleGPUFamily::Apple10, 40, true),
            (AppleGPUFamily::Apple11, 48, true),
        ] {
            let tbl = DirectTuningTable::for_family(family, cores, has_nax);

            // Short KV -> single split (eliminates reduce dispatch)
            let short = tbl.pick_flash_decode_plan(KvCacheDtype::F16, 16, 128, 32, 16);
            assert_eq!(
                short.n_splits, 1,
                "family {family:?} short KV must use 1 split"
            );

            // Long KV -> multi-split power of two
            let long = tbl.pick_flash_decode_plan(KvCacheDtype::F16, 16, 128, 4096, 16);
            assert!(
                long.n_splits >= 2 && long.n_splits.is_power_of_two(),
                "family {family:?} long KV splits={}",
                long.n_splits
            );

            // Pooled fa_vec batch lookup returns valid positive Q & n_sg
            let batch_cfg = tbl.pick_fa_vec(KvCacheDtype::Q4_0, 128, 4096, 4);
            assert!(batch_cfg.q_rows >= 1 && batch_cfg.n_sg >= 1);

            // Decode M=1 uses Quads512 for Q4 g64
            let dec = tbl.pick_linear_plan(
                DirectWeightKind::AffineQuant {
                    bits: 4,
                    group_size: 64,
                },
                1,
                3072,
                1024,
                has_nax,
            );
            assert!(matches!(
                dec,
                LinearDispatchPlan::Simt(GemvKernelPlan::Quads512 { m_tile: 1, .. })
            ));

            // Narrow MoE router (N=128, K=2048) uses K4Parallel
            let router = tbl.pick_linear_plan(DirectWeightKind::Bf16, 1, 128, 2048, has_nax);
            assert_eq!(
                router,
                LinearDispatchPlan::Simt(GemvKernelPlan::K4Parallel { m_tile: 1 })
            );

            // Speculative verify M=8 uses 16x64 simdgroup_half8x8
            let spec = tbl.pick_linear_plan(
                DirectWeightKind::AffineQuant {
                    bits: 4,
                    group_size: 64,
                },
                8,
                3072,
                1024,
                has_nax,
            );
            assert_eq!(spec, LinearDispatchPlan::SimdgroupHalf16x64);

            // Prefill M=64 uses 64x64 simdgroup_half8x8 for AffineQuant, and Metal4Nax for MXFP4 on Apple10+
            let prefill_q4 = tbl.pick_linear_plan(
                DirectWeightKind::AffineQuant {
                    bits: 4,
                    group_size: 64,
                },
                64,
                3072,
                1024,
                has_nax,
            );
            assert_eq!(prefill_q4, LinearDispatchPlan::SimdgroupHalf64x64);

            let prefill_mx = tbl.pick_linear_plan(DirectWeightKind::Mxfp4, 64, 3072, 1024, has_nax);
            if has_nax {
                assert_eq!(prefill_mx, LinearDispatchPlan::Metal4Nax);
            } else {
                assert_eq!(prefill_mx, LinearDispatchPlan::SimdgroupHalf64x64);
            }
        }
    }
}
