//! GPU compute kernels for ML operations.
//!
//! Dense attention, RoPE, SwiGLU, LoRA and GEMM are not here: the tensor
//! runtime's own ops run them inside the lazy graph, with autodiff, faster
//! than any kernel this crate carried for them, and so do the loss, the MoE
//! expert dispatch (SSD-offloaded experts included), the quantized matmuls,
//! merging and the KV-cache transforms, and so does the AdamW update (a fused
//! kernel in `pmetal-runtime`). What remains is the weight-gradient GEMM the
//! ANE trainer batches into its own command buffer.
//!
//! ## Metal 4.0 / MPP NAX Kernels (`cfg(has_metal4)`)
//!
//! When built on macOS 26.2+ with a Metal 4.0 (`-std=metal4.0`) toolchain,
//! `build.rs` additionally compiles the Apple M5+ (Apple10 / Neural Accelerator)
//! Metal 4 shaders under `src/kernels/metal4/` into `pmetal_kernels_metal4.metallib`:
//!
//! - `dw_gemm_accum_metal4` (`dw_gemm_metal4.metal`): FP32 weight-gradient GEMM
//!   using cooperative `mpp::tensor_ops::matmul2d`.
//! - `matmul_f16_metal4` & `matmul_bf16_metal4` (`matmul_f16_metal4.metal`):
//!   FP16/BF16 `64x64` cooperative `mpp::tensor_ops::matmul2d` GEMM (4 simdgroups,
//!   128 threads) for M5+ prefill and projection acceleration.
//! - `quant_gemv_q4_metal4` & `quant_gemv_q8_metal4` (`quant_gemv_metal4.metal`):
//!   group-scaled affine 4-bit and 8-bit quantized decode GEMV (`M = 1..8`) with
//!   cooperative `simd_sum` reduction.

pub mod batched_command_buffer;
pub mod direct_llm;
pub mod dw_gemm;
pub mod gguf_quant;
pub mod metal4_ops;

// Re-export main types
pub use batched_command_buffer::BatchedCommandBuffer;
pub use direct_llm::{
    DirectLlmKernels, DirectQuantGemvParams, DirectQuantMode, FlashAttnParams, GREEDY_TILE_WIDTH,
    KvCacheDtype, MoeIndirectParams, MoeRouteParams, NONFINITE_LOGIT_KEY, NormFusedParams,
    OrderedSamplePipelines, QuantDirectPipelines, QuantLinearParams, RopeKvParams, SAMPLE_MAX_K,
    SAMPLE_PAD_TOKEN_ID, SAMPLE_TILE_WIDTH, SampleParams, SwigluFusedParams,
    cpu_merge_sample_tiles, cpu_reduce_greedy_tiles, is_nonfinite_bits, logit_key_u32,
};
pub use dw_gemm::{DwGemm, GPU_DW_MIN_DIM, ScratchPool};
pub use gguf_quant::{
    GgufMatmulParams, GgufQuantKernel, GgufQuantType, TENSOR_ALIGN_BF16, TENSOR_ALIGN_F16,
    TENSOR_ALIGN_F32, tensor_is_aligned, wrap_mmap_readonly_no_copy,
};
pub use metal4_ops::{
    MATMUL_METAL4_BM, MATMUL_METAL4_BN, MATMUL_METAL4_THREADS_PER_GROUP, Metal4Matmul,
    Metal4MatmulDtype, Metal4QuantBits, Metal4QuantDtype, Metal4QuantGemv, Metal4QuantMatmul,
    Metal4QuantMatmulFormat, QGEMV_METAL4_MAX_M_TILE, QGEMV_METAL4_SIMDGROUPS,
    QGEMV_METAL4_THREADS_PER_GROUP,
};
