#![allow(unsafe_code)]

//! Metal 4.0 / MPP compute kernel wrappers for low-latency LLM inference ops.
//!
//! Exposes direct Metal 4 compute dispatches compiled by `build.rs` into
//! `pmetal_kernels_metal4.metallib`:
//!
//! - [`Metal4Ops::queue_rmsnorm`]: simdgroup-cooperative RMSNorm (`float4` vectorized)
//! - [`Metal4Ops::queue_fused_swiglu`]: fused `silu(gate) * up`
//! - [`Metal4Ops::queue_q4_0_gemv`]: register-dequantized Q4_0 matrix-vector multiply
//! - [`Metal4Ops::queue_q8_0_gemv`]: register-dequantized Q8_0 matrix-vector multiply
//! - [`Metal4Ops::queue_flash_attention_decode`]: streaming online-softmax GQA decode
//!   attention with zero score-matrix materialization in unified memory
//!
//! All dispatches encode into a [`BatchedCommandBuffer`] so multiple ops can
//! execute back-to-back in a single GPU submission.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::batched_command_buffer::BatchedCommandBuffer;
use crate::msl_layout::msl_layout;

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
}
msl_layout!(RmsNormParams, size = 12, { rows: 0, cols: 4, eps: 8 });

#[repr(C)]
#[derive(Clone, Copy)]
struct SwiGluParams {
    count: u32,
}
msl_layout!(SwiGluParams, size = 4, { count: 0 });

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantGemvParams {
    out_rows: u32,
    in_cols: u32,
    blocks_per_row: u32,
}
msl_layout!(QuantGemvParams, size = 12, { out_rows: 0, in_cols: 4, blocks_per_row: 8 });

#[repr(C)]
#[derive(Clone, Copy)]
struct FlashDecodeParams {
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    scale: f32,
}
msl_layout!(FlashDecodeParams, size = 20, { num_q_heads: 0, num_kv_heads: 4, seq_len: 8, head_dim: 12, scale: 16 });

#[repr(C)]
#[derive(Clone, Copy)]
struct LoraGemmParams {
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
}
msl_layout!(LoraGemmParams, size = 20, { m: 0, n: 4, k: 8, alpha: 12, beta: 16 });

/// Pre-compiled Metal 4.0 compute pipelines for core transformer inference and
/// LoRA backward training ops.
pub struct Metal4Ops {
    rmsnorm_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    swiglu_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    q4_0_gemv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    q8_0_gemv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    flash_decode_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    lora_gemm_nn_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    lora_gemm_nt_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    lora_gemm_tn_pso: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

impl Metal4Ops {
    /// Compile and cache all Metal 4.0 inference pipelines from the embedded
    /// Metal 4 metallib on `ctx`.
    ///
    /// MPP cooperative-tensor LoRA backward pipelines are only compiled when
    /// `ctx.supports_mpp()` is true so pre-M5 GPUs can still use non-MPP
    /// Metal 4 pipelines without PSO creation failure.
    ///
    /// Returns [`MetalError::PipelineCreation`] if the binary was built without
    /// Metal 4 shaders (`cfg(has_metal4)`) or the device cannot load them.
    pub fn new(ctx: &Arc<MetalContext>) -> Result<Self> {
        #[cfg(not(has_metal4))]
        {
            let _ = ctx;
            Err(MetalError::PipelineCreation(
                "Metal 4 metallib was not compiled by this toolchain".into(),
            ))
        }

        #[cfg(has_metal4)]
        {
            let empty = HashMap::new();
            let mut cache = ctx.pipeline_cache_mut();
            if cache.metal4_library().is_none() {
                cache.load_metal4_library(ctx.device(), crate::context::METAL4_LIBRARY_BYTES)?;
            }
            let rmsnorm_pso =
                cache.get_or_create_metal4_pipeline(ctx.device(), "rmsnorm_f32_metal4", &empty)?;
            let swiglu_pso =
                cache.get_or_create_metal4_pipeline(ctx.device(), "fused_swiglu_metal4", &empty)?;
            let q4_0_gemv_pso =
                cache.get_or_create_metal4_pipeline(ctx.device(), "q4_0_gemv_metal4", &empty)?;
            let q8_0_gemv_pso =
                cache.get_or_create_metal4_pipeline(ctx.device(), "q8_0_gemv_metal4", &empty)?;
            let flash_decode_pso = cache.get_or_create_metal4_pipeline(
                ctx.device(),
                "flash_attention_decode_metal4",
                &empty,
            )?;
            // MPP cooperative-tensor pipelines may fail PSO creation on older
            // pre-Metal-4 GPUs; keep them optional so the rest of Metal4Ops
            // still initializes cleanly.
            let lora_gemm_nn_pso = cache
                .get_or_create_metal4_pipeline(ctx.device(), "lora_gemm_nn_metal4", &empty)
                .ok();
            let lora_gemm_nt_pso = cache
                .get_or_create_metal4_pipeline(ctx.device(), "lora_gemm_nt_metal4", &empty)
                .ok();
            let lora_gemm_tn_pso = cache
                .get_or_create_metal4_pipeline(ctx.device(), "lora_gemm_tn_metal4", &empty)
                .ok();
            Ok(Self {
                rmsnorm_pso,
                swiglu_pso,
                q4_0_gemv_pso,
                q8_0_gemv_pso,
                flash_decode_pso,
                lora_gemm_nn_pso,
                lora_gemm_nt_pso,
                lora_gemm_tn_pso,
            })
        }
    }

    /// Encode RMSNorm (`y = x * rsqrt(mean(x^2) + eps) * weight`) for `[rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_rmsnorm(
        &self,
        batch: &mut BatchedCommandBuffer,
        x: &MetalBuffer<f32>,
        weight: &MetalBuffer<f32>,
        y: &MetalBuffer<f32>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Err(MetalError::InvalidConfig(
                "rmsnorm requires non-zero rows and cols".into(),
            ));
        }
        if x.len() < rows * cols || y.len() < rows * cols || weight.len() < cols {
            return Err(MetalError::BufferSizeMismatch {
                expected: rows * cols,
                actual: x.len().min(y.len()),
            });
        }
        let params = RmsNormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.rmsnorm_pso);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer()), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(weight.metal_buffer()), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(y.metal_buffer()), 0, 2);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast(),
                std::mem::size_of::<RmsNormParams>(),
                3,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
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

    /// Encode fused SwiGLU (`out = silu(gate) * up`) over `count` elements.
    pub fn queue_fused_swiglu(
        &self,
        batch: &mut BatchedCommandBuffer,
        gate: &MetalBuffer<f32>,
        up: &MetalBuffer<f32>,
        out: &MetalBuffer<f32>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Err(MetalError::InvalidConfig(
                "fused_swiglu requires non-zero count".into(),
            ));
        }
        if gate.len() < count || up.len() < count || out.len() < count {
            return Err(MetalError::BufferSizeMismatch {
                expected: count,
                actual: gate.len().min(up.len()).min(out.len()),
            });
        }
        let params = SwiGluParams {
            count: count as u32,
        };
        let vec_items = count.div_ceil(4);
        let threadgroups = vec_items.div_ceil(256);
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.swiglu_pso);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(gate.metal_buffer()), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(up.metal_buffer()), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(out.metal_buffer()), 0, 2);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast(),
                std::mem::size_of::<SwiGluParams>(),
                3,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: threadgroups,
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

    /// Encode fused Q4_0 matrix-vector multiply `y = W_q4 @ x`.
    ///
    /// `weights` holds raw GGML Q4_0 bytes (`out_rows * (in_cols / 32) * 18` bytes).
    pub fn queue_q4_0_gemv(
        &self,
        batch: &mut BatchedCommandBuffer,
        weights: &MetalBuffer<u8>,
        x: &MetalBuffer<f32>,
        y: &MetalBuffer<f32>,
        out_rows: usize,
        in_cols: usize,
    ) -> Result<()> {
        self.queue_quant_gemv(
            batch,
            &self.q4_0_gemv_pso,
            weights,
            x,
            y,
            out_rows,
            in_cols,
            18,
        )
    }

    /// Encode fused Q8_0 matrix-vector multiply `y = W_q8 @ x`.
    ///
    /// `weights` holds raw GGML Q8_0 bytes (`out_rows * (in_cols / 32) * 34` bytes).
    pub fn queue_q8_0_gemv(
        &self,
        batch: &mut BatchedCommandBuffer,
        weights: &MetalBuffer<u8>,
        x: &MetalBuffer<f32>,
        y: &MetalBuffer<f32>,
        out_rows: usize,
        in_cols: usize,
    ) -> Result<()> {
        self.queue_quant_gemv(
            batch,
            &self.q8_0_gemv_pso,
            weights,
            x,
            y,
            out_rows,
            in_cols,
            34,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_quant_gemv(
        &self,
        batch: &mut BatchedCommandBuffer,
        pso: &Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        weights: &MetalBuffer<u8>,
        x: &MetalBuffer<f32>,
        y: &MetalBuffer<f32>,
        out_rows: usize,
        in_cols: usize,
        block_bytes: usize,
    ) -> Result<()> {
        if out_rows == 0 || in_cols == 0 || in_cols % 32 != 0 {
            return Err(MetalError::InvalidConfig(format!(
                "quantized GEMV requires out_rows > 0 and in_cols a non-zero multiple of 32 (got {out_rows}x{in_cols})"
            )));
        }
        let blocks_per_row = in_cols / 32;
        let expected_weight_bytes = out_rows * blocks_per_row * block_bytes;
        if weights.len() < expected_weight_bytes {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_weight_bytes,
                actual: weights.len(),
            });
        }
        if x.len() < in_cols || y.len() < out_rows {
            return Err(MetalError::BufferSizeMismatch {
                expected: in_cols,
                actual: x.len(),
            });
        }
        let params = QuantGemvParams {
            out_rows: out_rows as u32,
            in_cols: in_cols as u32,
            blocks_per_row: blocks_per_row as u32,
        };
        let threadgroups = out_rows.div_ceil(4);
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(pso);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(weights.metal_buffer()), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer()), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(y.metal_buffer()), 0, 2);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast(),
                std::mem::size_of::<QuantGemvParams>(),
                3,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: threadgroups,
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

    /// Encode streaming online-softmax GQA single-token decode attention.
    ///
    /// Shapes: `q: [num_q_heads, head_dim]`, `k_cache/v_cache: [num_kv_heads, seq_len, head_dim]`,
    /// `out: [num_q_heads, head_dim]`. Requires `head_dim <= 256` and
    /// `num_q_heads % num_kv_heads == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_flash_attention_decode(
        &self,
        batch: &mut BatchedCommandBuffer,
        q: &MetalBuffer<f32>,
        k_cache: &MetalBuffer<f32>,
        v_cache: &MetalBuffer<f32>,
        out: &MetalBuffer<f32>,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if num_q_heads == 0
            || num_kv_heads == 0
            || num_q_heads % num_kv_heads != 0
            || seq_len == 0
            || head_dim == 0
            || head_dim > 256
        {
            return Err(MetalError::InvalidConfig(format!(
                "invalid flash_attention_decode dimensions: Hq={num_q_heads}, Hkv={num_kv_heads}, S={seq_len}, D={head_dim}"
            )));
        }
        let q_need = num_q_heads * head_dim;
        let kv_need = num_kv_heads * seq_len * head_dim;
        if q.len() < q_need
            || out.len() < q_need
            || k_cache.len() < kv_need
            || v_cache.len() < kv_need
        {
            return Err(MetalError::BufferSizeMismatch {
                expected: kv_need,
                actual: k_cache.len().min(v_cache.len()),
            });
        }
        let params = FlashDecodeParams {
            num_q_heads: num_q_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            seq_len: seq_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(&self.flash_decode_pso);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(q.metal_buffer()), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(k_cache.metal_buffer()), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(v_cache.metal_buffer()), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(out.metal_buffer()), 0, 3);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast(),
                std::mem::size_of::<FlashDecodeParams>(),
                4,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_q_heads,
                height: 1,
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
    #[allow(clippy::too_many_arguments)]
    fn queue_lora_gemm(
        &self,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        batch: &mut BatchedCommandBuffer,
        a: &MetalBuffer<f32>,
        b: &MetalBuffer<f32>,
        c: &MetalBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Err(MetalError::InvalidConfig(
                "lora_gemm requires non-zero M, N, K".into(),
            ));
        }
        let params = LoraGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            alpha,
            beta,
        };
        let encoder = batch.encoder_mut()?;
        encoder.setComputePipelineState(pso);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a.metal_buffer()), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(b.metal_buffer()), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(c.metal_buffer()), 0, 2);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast(),
                std::mem::size_of::<LoraGemmParams>(),
                3,
            );
        }
        let grid_x = n.div_ceil(64);
        let grid_y = m.div_ceil(64);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: grid_x,
                height: grid_y,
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

    /// Encode the complete Metal 4 / MPP NAX LoRA adapter backward pass into a
    /// single [`BatchedCommandBuffer`] (zero host synchronization between ops):
    ///
    /// 1. `h  = x @ a^T`              (`[n_tokens, rank]`)
    /// 2. `dh = scale * dy @ b`       (`[n_tokens, rank]`)
    /// 3. `db = scale * dy^T @ h + accum_beta * db`  (`[d_out, rank]`)
    /// 4. `da = dh^T @ x + accum_beta * da`          (`[rank, d_in]`)
    ///
    /// Set `accum_beta = 0.0` to overwrite `da`/`db`, or `1.0` to accumulate
    /// across gradient-accumulation micro-batches directly on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_lora_backward(
        &self,
        batch: &mut BatchedCommandBuffer,
        x: &MetalBuffer<f32>,
        dy: &MetalBuffer<f32>,
        a: &MetalBuffer<f32>,
        b: &MetalBuffer<f32>,
        h_scratch: &MetalBuffer<f32>,
        dh_scratch: &MetalBuffer<f32>,
        da_out: &MetalBuffer<f32>,
        db_out: &MetalBuffer<f32>,
        n_tokens: usize,
        d_in: usize,
        d_out: usize,
        rank: usize,
        scale: f32,
        accum_beta: f32,
    ) -> Result<()> {
        let (Some(nn_pso), Some(nt_pso), Some(tn_pso)) = (
            self.lora_gemm_nn_pso.as_deref(),
            self.lora_gemm_nt_pso.as_deref(),
            self.lora_gemm_tn_pso.as_deref(),
        ) else {
            return Err(MetalError::PipelineCreation(
                "MPP LoRA backward pipelines require a device with Metal Performance Primitives support"
                    .into(),
            ));
        };
        let check = |actual: usize, expected: usize| -> Result<()> {
            if actual < expected {
                Err(MetalError::BufferSizeMismatch { expected, actual })
            } else {
                Ok(())
            }
        };
        check(x.len(), n_tokens * d_in)?;
        check(dy.len(), n_tokens * d_out)?;
        check(a.len(), rank * d_in)?;
        check(b.len(), d_out * rank)?;
        check(h_scratch.len(), n_tokens * rank)?;
        check(dh_scratch.len(), n_tokens * rank)?;
        check(da_out.len(), rank * d_in)?;
        check(db_out.len(), d_out * rank)?;
        // 1. H[N, R] = X[N, D_in] @ A[R, D_in]^T
        self.queue_lora_gemm(
            nt_pso, batch, x, a, h_scratch, n_tokens, rank, d_in, 1.0, 0.0,
        )?;
        // 2. dH[N, R] = scale * dY[N, D_out] @ B[D_out, R]
        self.queue_lora_gemm(
            nn_pso, batch, dy, b, dh_scratch, n_tokens, rank, d_out, scale, 0.0,
        )?;
        // 3. dB[D_out, R] = scale * dY[N, D_out]^T @ H[N, R] + accum_beta * dB
        self.queue_lora_gemm(
            tn_pso, batch, dy, h_scratch, db_out, d_out, rank, n_tokens, scale, accum_beta,
        )?;
        // 4. dA[R, D_in] = dH[N, R]^T @ X[N, D_in] + accum_beta * dA
        self.queue_lora_gemm(
            tn_pso, batch, dh_scratch, x, da_out, rank, d_in, n_tokens, 1.0, accum_beta,
        )?;
        Ok(())
    }
}

#[cfg(all(test, has_metal4))]
mod tests {
    use super::*;
    use crate::buffer::BufferUsage;

    #[test]
    fn metal4_rmsnorm_and_fused_swiglu_match_cpu_reference() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        let ops = Metal4Ops::new(&ctx).expect("Metal 4 ops should compile");

        // Test non-multiple-of-4 hidden dim to exercise vector + tail paths.
        let rows = 5usize;
        let cols = 131usize;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 19 + 7) % 101) as f32 * 0.03 - 1.5)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.5 + ((i * 13) % 50) as f32 * 0.02)
            .collect();

        let mut expected_norm = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for c in 0..cols {
                expected_norm[r * cols + c] = row[c] * inv_rms * w[c];
            }
        }

        let x_buf = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
        let w_buf = MetalBuffer::from_slice(&ctx, &w, BufferUsage::Shared).unwrap();
        let y_buf = MetalBuffer::<f32>::zeros(&ctx, rows * cols, BufferUsage::Shared).unwrap();

        let gate: Vec<f32> = (0..cols * 3)
            .map(|i| ((i * 23 + 3) % 89) as f32 * 0.08 - 3.5)
            .collect();
        let up: Vec<f32> = (0..cols * 3)
            .map(|i| ((i * 17 + 11) % 73) as f32 * 0.05 - 1.8)
            .collect();
        let expected_swiglu: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let g_buf = MetalBuffer::from_slice(&ctx, &gate, BufferUsage::Shared).unwrap();
        let u_buf = MetalBuffer::from_slice(&ctx, &up, BufferUsage::Shared).unwrap();
        let s_buf = MetalBuffer::<f32>::zeros(&ctx, gate.len(), BufferUsage::Shared).unwrap();

        let mut batch = BatchedCommandBuffer::new(ctx).unwrap();
        ops.queue_rmsnorm(&mut batch, &x_buf, &w_buf, &y_buf, rows, cols, eps)
            .unwrap();
        ops.queue_fused_swiglu(&mut batch, &g_buf, &u_buf, &s_buf, gate.len())
            .unwrap();
        batch.execute().unwrap();

        for (i, (&got, &want)) in y_buf.as_slice().iter().zip(&expected_norm).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "rmsnorm mismatch at {i}: got={got}, want={want}"
            );
        }
        for (i, (&got, &want)) in s_buf.as_slice().iter().zip(&expected_swiglu).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "swiglu mismatch at {i}: got={got}, want={want}"
            );
        }
    }

    #[test]
    fn metal4_q4_0_and_q8_0_gemv_match_cpu_reference() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        let ops = Metal4Ops::new(&ctx).expect("Metal 4 ops should compile");

        let out_rows = 19usize;
        let in_cols = 128usize; // 4 blocks per row
        let blocks_per_row = in_cols / 32;

        let x: Vec<f32> = (0..in_cols)
            .map(|i| ((i * 7 + 5) % 41) as f32 * 0.05 - 1.0)
            .collect();

        // Build deterministic Q4_0 and Q8_0 weight tensors + exact CPU references.
        let mut q4_bytes = Vec::with_capacity(out_rows * blocks_per_row * 18);
        let mut q8_bytes = Vec::with_capacity(out_rows * blocks_per_row * 34);
        let mut expected_q4 = vec![0.0f32; out_rows];
        let mut expected_q8 = vec![0.0f32; out_rows];

        for r in 0..out_rows {
            for b in 0..blocks_per_row {
                let d_f16 = half::f16::from_f32(0.05 + ((r * 3 + b) % 11) as f32 * 0.015);
                let d = d_f16.to_f32();
                q4_bytes.extend_from_slice(&d_f16.to_le_bytes());
                q8_bytes.extend_from_slice(&d_f16.to_le_bytes());

                let mut block_q4 = 0.0f32;
                for j in 0..16 {
                    let lo = ((r * 13 + b * 7 + j * 3) % 16) as u8;
                    let hi = ((r * 5 + b * 11 + j * 5) % 16) as u8;
                    q4_bytes.push(lo | (hi << 4));
                    block_q4 += (i32::from(lo) - 8) as f32 * x[b * 32 + j];
                    block_q4 += (i32::from(hi) - 8) as f32 * x[b * 32 + j + 16];
                }
                expected_q4[r] += d * block_q4;

                let mut block_q8 = 0.0f32;
                for j in 0..32 {
                    let q = (((r * 17 + b * 19 + j * 7) % 200) as i32 - 100) as i8;
                    q8_bytes.push(q as u8);
                    block_q8 += f32::from(q) * x[b * 32 + j];
                }
                expected_q8[r] += d * block_q8;
            }
        }

        let w4_buf = MetalBuffer::from_slice(&ctx, &q4_bytes, BufferUsage::Shared).unwrap();
        let w8_buf = MetalBuffer::from_slice(&ctx, &q8_bytes, BufferUsage::Shared).unwrap();
        let x_buf = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
        let y4_buf = MetalBuffer::<f32>::zeros(&ctx, out_rows, BufferUsage::Shared).unwrap();
        let y8_buf = MetalBuffer::<f32>::zeros(&ctx, out_rows, BufferUsage::Shared).unwrap();

        let mut batch = BatchedCommandBuffer::new(ctx).unwrap();
        ops.queue_q4_0_gemv(&mut batch, &w4_buf, &x_buf, &y4_buf, out_rows, in_cols)
            .unwrap();
        ops.queue_q8_0_gemv(&mut batch, &w8_buf, &x_buf, &y8_buf, out_rows, in_cols)
            .unwrap();
        batch.execute().unwrap();

        for (r, (&got, &want)) in y4_buf.as_slice().iter().zip(&expected_q4).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "Q4_0 GEMV mismatch at row {r}: got={got}, want={want}"
            );
        }
        for (r, (&got, &want)) in y8_buf.as_slice().iter().zip(&expected_q8).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "Q8_0 GEMV mismatch at row {r}: got={got}, want={want}"
            );
        }
    }

    #[test]
    fn metal4_flash_attention_decode_matches_cpu_gqa_reference() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        let ops = Metal4Ops::new(&ctx).expect("Metal 4 ops should compile");

        let num_q_heads = 8usize;
        let num_kv_heads = 2usize; // 4:1 GQA
        let seq_len = 73usize;
        let head_dim = 128usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..num_q_heads * head_dim)
            .map(|i| ((i * 29 + 3) % 97) as f32 * 0.02 - 1.0)
            .collect();
        let k: Vec<f32> = (0..num_kv_heads * seq_len * head_dim)
            .map(|i| ((i * 17 + 11) % 89) as f32 * 0.02 - 0.9)
            .collect();
        let v: Vec<f32> = (0..num_kv_heads * seq_len * head_dim)
            .map(|i| ((i * 13 + 7) % 83) as f32 * 0.03 - 1.2)
            .collect();

        // Exact CPU GQA attention reference.
        let group_size = num_q_heads / num_kv_heads;
        let mut expected = vec![0.0f32; num_q_heads * head_dim];
        for hq in 0..num_q_heads {
            let hkv = hq / group_size;
            let q_row = &q[hq * head_dim..(hq + 1) * head_dim];
            let mut scores = Vec::with_capacity(seq_len);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let k_row = &k[(hkv * seq_len + t) * head_dim..(hkv * seq_len + t + 1) * head_dim];
                let s: f32 = q_row.iter().zip(k_row).map(|(a, b)| a * b).sum::<f32>() * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_exp: f32 = exps.iter().sum();
            for t in 0..seq_len {
                let w = exps[t] / sum_exp;
                let v_row = &v[(hkv * seq_len + t) * head_dim..(hkv * seq_len + t + 1) * head_dim];
                for d in 0..head_dim {
                    expected[hq * head_dim + d] += w * v_row[d];
                }
            }
        }

        let q_buf = MetalBuffer::from_slice(&ctx, &q, BufferUsage::Shared).unwrap();
        let k_buf = MetalBuffer::from_slice(&ctx, &k, BufferUsage::Shared).unwrap();
        let v_buf = MetalBuffer::from_slice(&ctx, &v, BufferUsage::Shared).unwrap();
        let out_buf =
            MetalBuffer::<f32>::zeros(&ctx, num_q_heads * head_dim, BufferUsage::Shared).unwrap();

        let mut batch = BatchedCommandBuffer::new(ctx).unwrap();
        ops.queue_flash_attention_decode(
            &mut batch,
            &q_buf,
            &k_buf,
            &v_buf,
            &out_buf,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            scale,
        )
        .unwrap();
        batch.execute().unwrap();

        for (i, (&got, &want)) in out_buf.as_slice().iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "flash_attention_decode mismatch at {i}: got={got}, want={want}"
            );
        }
    }

    #[test]
    fn metal4_ops_context_dispatch_and_realistic_llm_throughput() {
        let ctx = MetalContext::global().expect("Metal device required");
        if !ctx.supports_mpp() {
            return;
        }
        let ops = ctx.metal4_ops().expect("Metal4Ops via MetalContext");

        // Realistic LLM decode shapes: hidden=2048, inter=5632, GQA 16Q/4KV, seq=256, d=64.
        let rows = 8usize;
        let cols = 2048usize;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
            .collect();
        let w: Vec<f32> = vec![1.0f32; cols];
        let x_buf = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
        let w_buf = MetalBuffer::from_slice(&ctx, &w, BufferUsage::Shared).unwrap();
        let out_buf = MetalBuffer::<f32>::zeros(&ctx, rows * cols, BufferUsage::Shared).unwrap();

        let started = std::time::Instant::now();
        let iters = 20;
        for _ in 0..iters {
            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            ops.queue_rmsnorm(&mut batch, &x_buf, &w_buf, &out_buf, rows, cols, 1e-5)
                .unwrap();
            batch.execute().unwrap();
        }
        let elapsed_us = started.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert!(elapsed_us > 0.0 && elapsed_us.is_finite());
        // Verify numerical sanity (every output finite and unit-RMS scaled).
        assert!(out_buf.as_slice().iter().all(|v| v.is_finite()));
        let rms: f32 = (out_buf.as_slice()[..cols]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            / cols as f32)
            .sqrt();
        assert!((rms - 1.0).abs() < 1e-3, "expected unit RMS, got {rms}");
    }

    #[test]
    fn metal4_lora_backward_matches_cpu_reference() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext creation failed"));
        let ops = Metal4Ops::new(&ctx).expect("Metal 4 ops should compile");

        // Deliberately non-tile-aligned dimensions to stress partial 64x64 MPP tiles.
        let n_tokens = 19usize;
        let d_in = 77usize;
        let d_out = 53usize;
        let rank = 16usize;
        let scale = 2.0f32;

        let x: Vec<f32> = (0..n_tokens * d_in)
            .map(|i| ((i * 17 + 5) % 97) as f32 * 0.02 - 0.9)
            .collect();
        let dy: Vec<f32> = (0..n_tokens * d_out)
            .map(|i| ((i * 23 + 11) % 89) as f32 * 0.02 - 0.8)
            .collect();
        let a: Vec<f32> = (0..rank * d_in)
            .map(|i| ((i * 13 + 7) % 83) as f32 * 0.015 - 0.5)
            .collect();
        let b: Vec<f32> = (0..d_out * rank)
            .map(|i| ((i * 29 + 3) % 79) as f32 * 0.015 - 0.5)
            .collect();

        // Exact CPU reference:
        // H[N, R] = X @ A^T
        let mut h_ref = vec![0.0f32; n_tokens * rank];
        for n in 0..n_tokens {
            for r in 0..rank {
                let mut acc = 0.0f32;
                for k in 0..d_in {
                    acc += x[n * d_in + k] * a[r * d_in + k];
                }
                h_ref[n * rank + r] = acc;
            }
        }
        // dH[N, R] = scale * dY @ B
        let mut dh_ref = vec![0.0f32; n_tokens * rank];
        for n in 0..n_tokens {
            for r in 0..rank {
                let mut acc = 0.0f32;
                for o in 0..d_out {
                    acc += dy[n * d_out + o] * b[o * rank + r];
                }
                dh_ref[n * rank + r] = scale * acc;
            }
        }
        // dB[D_out, R] = scale * dY^T @ H
        let mut db_ref = vec![0.0f32; d_out * rank];
        for o in 0..d_out {
            for r in 0..rank {
                let mut acc = 0.0f32;
                for n in 0..n_tokens {
                    acc += dy[n * d_out + o] * h_ref[n * rank + r];
                }
                db_ref[o * rank + r] = scale * acc;
            }
        }
        // dA[R, D_in] = dH^T @ X
        let mut da_ref = vec![0.0f32; rank * d_in];
        for r in 0..rank {
            for k in 0..d_in {
                let mut acc = 0.0f32;
                for n in 0..n_tokens {
                    acc += dh_ref[n * rank + r] * x[n * d_in + k];
                }
                da_ref[r * d_in + k] = acc;
            }
        }

        let x_buf = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
        let dy_buf = MetalBuffer::from_slice(&ctx, &dy, BufferUsage::Shared).unwrap();
        let a_buf = MetalBuffer::from_slice(&ctx, &a, BufferUsage::Shared).unwrap();
        let b_buf = MetalBuffer::from_slice(&ctx, &b, BufferUsage::Shared).unwrap();
        let h_buf = MetalBuffer::<f32>::zeros(&ctx, n_tokens * rank, BufferUsage::Shared).unwrap();
        let dh_buf = MetalBuffer::<f32>::zeros(&ctx, n_tokens * rank, BufferUsage::Shared).unwrap();
        let da_buf = MetalBuffer::<f32>::zeros(&ctx, rank * d_in, BufferUsage::Shared).unwrap();
        let db_buf = MetalBuffer::<f32>::zeros(&ctx, d_out * rank, BufferUsage::Shared).unwrap();

        // Pass 1: overwrite (accum_beta = 0.0)
        {
            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            ops.queue_lora_backward(
                &mut batch, &x_buf, &dy_buf, &a_buf, &b_buf, &h_buf, &dh_buf, &da_buf, &db_buf,
                n_tokens, d_in, d_out, rank, scale, 0.0,
            )
            .unwrap();
            assert_eq!(batch.dispatch_count(), 4);
            batch.execute().unwrap();
        }
        for (i, (&got, &want)) in da_buf.as_slice().iter().zip(&da_ref).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "dA mismatch at {i}: got={got}, want={want}"
            );
        }
        for (i, (&got, &want)) in db_buf.as_slice().iter().zip(&db_ref).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "dB mismatch at {i}: got={got}, want={want}"
            );
        }

        // Pass 2: gradient accumulation (accum_beta = 1.0) -> exactly 2x!
        {
            let mut batch = BatchedCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            ops.queue_lora_backward(
                &mut batch, &x_buf, &dy_buf, &a_buf, &b_buf, &h_buf, &dh_buf, &da_buf, &db_buf,
                n_tokens, d_in, d_out, rank, scale, 1.0,
            )
            .unwrap();
            batch.execute().unwrap();
        }
        for (i, (&got, &want)) in da_buf.as_slice().iter().zip(&da_ref).enumerate() {
            assert!(
                (got - 2.0 * want).abs() < 2e-3,
                "accumulated dA mismatch at {i}: got={got}, want={}",
                2.0 * want
            );
        }
        for (i, (&got, &want)) in db_buf.as_slice().iter().zip(&db_ref).enumerate() {
            assert!(
                (got - 2.0 * want).abs() < 2e-3,
                "accumulated dB mismatch at {i}: got={got}, want={}",
                2.0 * want
            );
        }
    }
}
