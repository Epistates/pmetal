//! Zero-dequant GGUF GPU linear dispatcher bridging [`GgufPackedTensor`] directly
//! to [`pmetal_metal::kernels::gguf_quant::GgufQuantKernel`].
//!
//! Covers all 23 GGML block quantization formats (`Q4_0..Q8_0`, `Q2_K..Q6_K`,
//! `IQ1_S..IQ4_XS`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`) with zero CPU F32
//! dequantization and zero BF16 re-quantization.

use std::sync::Arc;

use pmetal_gguf::GgmlType;
use pmetal_metal::buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::gguf_quant::{GgufQuantKernel, GgufQuantType};
use pmetal_metal::pipeline::MathMode;

use crate::gguf_expert_stream::GgufExpertStreamSource;
use crate::weight_format::GgufPackedTensor;

/// Threshold above which [`GgufMetalLinear::forward_f32`] switches from
/// `gguf_mul_mv_f32` (decode GEMV) to `gguf_mul_mm_f32` (tiled prefill GEMM).
pub const GGUF_GEMM_THRESHOLD_M: usize = 8;

/// Map a [`pmetal_gguf::GgmlType`] onto its native Metal kernel discriminant.
///
/// Returns `None` for unquantized float types (`F32`/`F16`/`Bf16`/`F64`) and
/// CPU tile-repacked variants (`*_4_4`, `*_4_8`, `*_8_8`).
#[inline]
pub const fn ggml_type_to_metal(ggml_type: GgmlType) -> Option<GgufQuantType> {
    match ggml_type {
        GgmlType::Q4_0 => Some(GgufQuantType::Q4_0),
        GgmlType::Q4_1 => Some(GgufQuantType::Q4_1),
        GgmlType::Q5_0 => Some(GgufQuantType::Q5_0),
        GgmlType::Q5_1 => Some(GgufQuantType::Q5_1),
        GgmlType::Q8_0 => Some(GgufQuantType::Q8_0),
        GgmlType::Q2K => Some(GgufQuantType::Q2K),
        GgmlType::Q3K => Some(GgufQuantType::Q3K),
        GgmlType::Q4K => Some(GgufQuantType::Q4K),
        GgmlType::Q5K => Some(GgufQuantType::Q5K),
        GgmlType::Q6K => Some(GgufQuantType::Q6K),
        GgmlType::Iq4Xs => Some(GgufQuantType::Iq4Xs),
        GgmlType::Iq4Nl => Some(GgufQuantType::Iq4Nl),
        GgmlType::Iq3Xxs => Some(GgufQuantType::Iq3Xxs),
        GgmlType::Iq3S => Some(GgufQuantType::Iq3S),
        GgmlType::Iq2Xxs => Some(GgufQuantType::Iq2Xxs),
        GgmlType::Iq2Xs => Some(GgufQuantType::Iq2Xs),
        GgmlType::Iq2S => Some(GgufQuantType::Iq2S),
        GgmlType::Iq1S => Some(GgufQuantType::Iq1S),
        GgmlType::Iq1M => Some(GgufQuantType::Iq1M),
        GgmlType::Mxfp4 => Some(GgufQuantType::MxFp4),
        GgmlType::Nvfp4 => Some(GgufQuantType::NvFp4),
        GgmlType::Tq1_0 => Some(GgufQuantType::Tq1_0),
        GgmlType::Tq2_0 => Some(GgufQuantType::Tq2_0),
        _ => None,
    }
}

/// Environment gate enabling direct Metal GGUF dispatch in loader/stream helpers.
#[inline]
pub fn is_direct_metal_gguf_enabled() -> bool {
    std::env::var("PMETAL_GGUF_DIRECT_METAL").is_ok_and(|v| {
        let t = v.trim();
        !t.is_empty() && t != "0" && !t.eq_ignore_ascii_case("false")
    })
}

/// Zero-dequant GPU linear layer backed directly by raw GGML block bytes in a
/// unified-memory Metal buffer.
pub struct GgufMetalLinear {
    name: String,
    quant_type: GgufQuantType,
    rows: usize,
    cols: usize,
    num_experts: usize,
    weight_buf: MetalBuffer<u8>,
    weight_byte_offset: usize,
    gemv_kernel: GgufQuantKernel,
    gemm_kernel: GgufQuantKernel,
}

impl GgufMetalLinear {
    /// Upload or wrap a [`GgufPackedTensor`] directly on GPU without CPU F32
    /// dequantization or BF16 re-quantization.
    ///
    /// Supports 2D linear weights `[N, K]` and 3D stacked MoE expert stacks
    /// `[E, N, K]`.
    pub fn from_packed_tensor(ctx: Arc<MetalContext>, tensor: &GgufPackedTensor) -> Result<Self> {
        let quant_type = ggml_type_to_metal(tensor.ggml_type).ok_or_else(|| {
            MetalError::UnsupportedDtype(format!(
                "GGUF tensor '{}' dtype {:?} has no direct Metal block kernel",
                tensor.name, tensor.ggml_type
            ))
        })?;
        let (num_experts, rows, cols) = match tensor.shape.as_slice() {
            &[n, k] if n > 0 && k > 0 => (1, n as usize, k as usize),
            &[e, n, k] if e > 0 && n > 0 && k > 0 => (e as usize, n as usize, k as usize),
            other => {
                return Err(MetalError::InvalidConfig(format!(
                    "GGUF tensor '{}' expects 2D [N, K] or 3D [E, N, K] shape, got {:?}",
                    tensor.name, other
                )));
            }
        };
        let row_bytes = quant_type.row_bytes(cols)?;
        let expected_bytes = num_experts
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(row_bytes))
            .ok_or_else(|| MetalError::InvalidConfig("GGUF weight byte size overflow".into()))?;
        if tensor.raw_bytes.len() < expected_bytes {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_bytes,
                actual: tensor.raw_bytes.len(),
            });
        }
        let weight_buf = MetalBuffer::<u8>::from_slice(
            &ctx,
            &tensor.raw_bytes[..expected_bytes],
            BufferUsage::GpuReadOnly,
        )?;
        Ok(Self {
            name: tensor.name.clone(),
            quant_type,
            rows,
            cols,
            num_experts,
            weight_buf,
            weight_byte_offset: 0,
            gemv_kernel: GgufQuantKernel::with_math_mode(Arc::clone(&ctx), MathMode::Safe),
            gemm_kernel: GgufQuantKernel::with_math_mode(ctx, MathMode::Fast),
        })
    }

    /// Wrap an already-mapped zero-copy [`MetalBuffer<u8>`] (e.g. from
    /// `MetalBuffer::from_mmap_readonly_no_copy` / `wrap_mmap_readonly_no_copy`)
    /// at `weight_byte_offset` with zero bytes copied.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mapped_buffer(
        ctx: Arc<MetalContext>,
        name: impl Into<String>,
        ggml_type: GgmlType,
        num_experts: usize,
        rows: usize,
        cols: usize,
        weight_buf: MetalBuffer<u8>,
        weight_byte_offset: usize,
    ) -> Result<Self> {
        let quant_type = ggml_type_to_metal(ggml_type).ok_or_else(|| {
            MetalError::UnsupportedDtype(format!(
                "GGUF mapped dtype {ggml_type:?} has no direct Metal block kernel"
            ))
        })?;
        let row_bytes = quant_type.row_bytes(cols)?;
        let need = weight_byte_offset
            .checked_add(
                num_experts
                    .checked_mul(rows)
                    .and_then(|v| v.checked_mul(row_bytes))
                    .ok_or_else(|| {
                        MetalError::InvalidConfig("GGUF mapped weight size overflow".into())
                    })?,
            )
            .ok_or_else(|| {
                MetalError::InvalidConfig("GGUF mapped weight offset overflow".into())
            })?;
        if weight_buf.len() < need {
            return Err(MetalError::BufferSizeMismatch {
                expected: need,
                actual: weight_buf.len(),
            });
        }
        Ok(Self {
            name: name.into(),
            quant_type,
            rows,
            cols,
            num_experts,
            weight_buf,
            weight_byte_offset,
            gemv_kernel: GgufQuantKernel::with_math_mode(Arc::clone(&ctx), MathMode::Safe),
            gemm_kernel: GgufQuantKernel::with_math_mode(ctx, MathMode::Fast),
        })
    }

    /// Load active streamed MoE experts from `source` as stacked zero-dequant
    /// `(gate, up, down)` [`GgufMetalLinear`] layers (zero CPU dequantization).
    pub fn from_expert_stream_layer(
        ctx: Arc<MetalContext>,
        source: &GgufExpertStreamSource,
        layer: usize,
        active_experts: &[usize],
    ) -> Result<[Self; 3]> {
        let packed = source
            .load_active_packed_experts(layer, active_experts)
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF expert stream: {e}")))?;
        let first = packed
            .first()
            .ok_or_else(|| MetalError::InvalidConfig("empty active_experts".into()))?;
        let count = i32::try_from(packed.len())
            .map_err(|_| MetalError::InvalidConfig("expert count overflow".into()))?;
        let build_proj = |proj_idx: usize, label: &str| -> Result<Self> {
            let ref_t = &first[proj_idx];
            if ref_t.shape.len() != 2 {
                return Err(MetalError::InvalidConfig(format!(
                    "expected 2D expert projection '{label}', got {:?}",
                    ref_t.shape
                )));
            }
            let total_bytes = packed
                .iter()
                .try_fold(0usize, |acc, p| {
                    acc.checked_add(p[proj_idx].raw_bytes.len())
                })
                .ok_or_else(|| MetalError::InvalidConfig("expert stack size overflow".into()))?;
            let mut stacked = Vec::with_capacity(total_bytes);
            for p in &packed {
                if p[proj_idx].ggml_type != ref_t.ggml_type || p[proj_idx].shape != ref_t.shape {
                    return Err(MetalError::InvalidConfig(format!(
                        "heterogeneous expert dtype/shape in layer {layer} '{label}'"
                    )));
                }
                stacked.extend_from_slice(&p[proj_idx].raw_bytes);
            }
            let tensor = GgufPackedTensor::from_owned(
                format!("layer.{layer}.{label}"),
                ref_t.ggml_type,
                vec![count, ref_t.shape[0], ref_t.shape[1]],
                stacked,
            );
            Self::from_packed_tensor(Arc::clone(&ctx), &tensor)
        };
        Ok([
            build_proj(0, "gate")?,
            build_proj(1, "up")?,
            build_proj(2, "down")?,
        ])
    }

    /// Tensor name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Native Metal GGML quantization type.
    #[inline]
    pub fn quant_type(&self) -> GgufQuantType {
        self.quant_type
    }

    /// Number of output rows `N`.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of input columns `K`.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of stacked expert matrices (`1` for dense projections).
    #[inline]
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Underlying packed GPU weight buffer.
    #[inline]
    pub fn weight_buffer(&self) -> &MetalBuffer<u8> {
        &self.weight_buf
    }

    /// Byte offset of this tensor inside [`Self::weight_buffer`].
    #[inline]
    pub fn weight_byte_offset(&self) -> usize {
        self.weight_byte_offset
    }

    /// Compute `Y[M, N] = X[M, K] @ dequant(W[N, K])^T` directly on GPU.
    ///
    /// Automatically dispatches `gguf_mul_mv_f32` for decode (`M <= 8`) and
    /// tiled `gguf_mul_mm_f32` for prefill (`M > 8`).
    pub fn forward_f32(&self, x: &MetalBuffer<f32>, y: &MetalBuffer<f32>, m: usize) -> Result<()> {
        if self.num_experts != 1 {
            return Err(MetalError::InvalidConfig(format!(
                "GGUF tensor '{}' has {} experts; call forward_experts_f32 instead",
                self.name, self.num_experts
            )));
        }
        if m <= GGUF_GEMM_THRESHOLD_M {
            self.gemv_kernel.mul_mv_f32(
                self.quant_type,
                x,
                self.weight_buf.as_metal_buffer(),
                self.weight_byte_offset,
                y,
                m,
                self.rows,
                self.cols,
            )
        } else {
            self.gemm_kernel.mul_mm_f32(
                self.quant_type,
                x,
                self.weight_buf.as_metal_buffer(),
                self.weight_byte_offset,
                y,
                m,
                self.rows,
                self.cols,
            )
        }
    }

    /// Compute MoE indexed projection `Y[M, top_k, N] = X @ dequant(W[ids])^T`
    /// directly on raw packed expert blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_experts_f32(
        &self,
        x: &MetalBuffer<f32>,
        expert_ids: &MetalBuffer<u32>,
        y: &MetalBuffer<f32>,
        m: usize,
        top_k: usize,
        shared_x: bool,
    ) -> Result<()> {
        self.gemv_kernel.mul_mv_id_f32(
            self.quant_type,
            x,
            self.weight_buf.as_metal_buffer(),
            self.weight_byte_offset,
            expert_ids,
            y,
            m,
            self.rows,
            self.cols,
            top_k,
            self.num_experts,
            shared_x,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_gguf::dequant::dequantize;
    use pmetal_gguf::quantize::quantize_tensor;

    fn make_input(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * 0.75 + ((i % 7) as f32) * 0.03
            })
            .collect()
    }

    fn cpu_matmul_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += f64::from(x[r * k + j]) * f64::from(w[c * k + j]);
                }
                out[r * n + c] = acc as f32;
            }
        }
        out
    }

    #[test]
    fn ggml_type_mapping_covers_all_23_metal_formats() {
        let expected = [
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Xs,
            GgmlType::Iq4Nl,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq1S,
            GgmlType::Iq1M,
            GgmlType::Mxfp4,
            GgmlType::Nvfp4,
            GgmlType::Tq1_0,
            GgmlType::Tq2_0,
        ];
        for dt in expected {
            assert!(
                ggml_type_to_metal(dt).is_some(),
                "missing Metal mapping for {dt:?}"
            );
        }
        assert!(ggml_type_to_metal(GgmlType::F32).is_none());
        assert!(ggml_type_to_metal(GgmlType::F16).is_none());
    }

    #[test]
    fn gguf_metal_linear_matches_cpu_dequant_across_five_formats_and_gemm_moe() {
        let ctx = MetalContext::global().expect("MetalContext");
        let n = 16usize;
        let k = 256usize;
        let w_f32 = make_input(n * k, 11);
        let x1 = make_input(k, 23);
        let x12 = make_input(12 * k, 37);

        let formats = [
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q6K,
            GgmlType::Iq4Xs,
        ];
        for dt in formats {
            let raw = quantize_tensor(&w_f32, dt, k, None).expect("quantize");
            let w_ref = dequantize(&raw, dt, &[n as i32, k as i32]).expect("dequantize");
            let packed = GgufPackedTensor::from_owned(
                format!("test.{dt:?}"),
                dt,
                vec![n as i32, k as i32],
                raw,
            );
            let linear = GgufMetalLinear::from_packed_tensor(Arc::clone(&ctx), &packed)
                .expect("GgufMetalLinear::from_packed_tensor");

            // Decode path (M=1 -> gguf_mul_mv_f32)
            let xb1 = MetalBuffer::from_slice(&ctx, &x1, BufferUsage::Shared).expect("x1 buf");
            let yb1 = MetalBuffer::<f32>::zeros(&ctx, n, BufferUsage::Shared).expect("y1 buf");
            linear.forward_f32(&xb1, &yb1, 1).expect("forward M=1");
            let got1 = yb1.to_vec().expect("read y1");
            let ref1 = cpu_matmul_ref(&x1, &w_ref, 1, n, k);
            let max_err1 = got1
                .iter()
                .zip(ref1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err1 < 1e-2,
                "{dt:?} M=1 max_err={max_err1} exceeded 1e-2"
            );

            // Prefill path (M=12 -> gguf_mul_mm_f32)
            let xb12 = MetalBuffer::from_slice(&ctx, &x12, BufferUsage::Shared).expect("x12 buf");
            let yb12 =
                MetalBuffer::<f32>::zeros(&ctx, 12 * n, BufferUsage::Shared).expect("y12 buf");
            linear.forward_f32(&xb12, &yb12, 12).expect("forward M=12");
            let got12 = yb12.to_vec().expect("read y12");
            let ref12 = cpu_matmul_ref(&x12, &w_ref, 12, n, k);
            let max_err12 = got12
                .iter()
                .zip(ref12.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err12 < 1e-2,
                "{dt:?} M=12 max_err={max_err12} exceeded 1e-2"
            );
        }

        // MoE indexed GEMV (mul_mv_id) parity check with 3 experts, top_k=2
        let num_experts = 3usize;
        let top_k = 2usize;
        let e_f32 = make_input(num_experts * n * k, 71);
        let e_raw = quantize_tensor(&e_f32, GgmlType::Q4K, k, None).expect("quantize moe");
        let e_ref = dequantize(
            &e_raw,
            GgmlType::Q4K,
            &[num_experts as i32, n as i32, k as i32],
        )
        .expect("dequant moe");
        let e_packed = GgufPackedTensor::from_owned(
            "test.moe.q4k",
            GgmlType::Q4K,
            vec![num_experts as i32, n as i32, k as i32],
            e_raw,
        );
        let moe_linear =
            GgufMetalLinear::from_packed_tensor(Arc::clone(&ctx), &e_packed).expect("moe linear");
        let ids_vec = vec![2u32, 0u32];
        let xb = MetalBuffer::from_slice(&ctx, &x1, BufferUsage::Shared).expect("moe x");
        let ib = MetalBuffer::from_slice(&ctx, &ids_vec, BufferUsage::Shared).expect("moe ids");
        let yb = MetalBuffer::<f32>::zeros(&ctx, top_k * n, BufferUsage::Shared).expect("moe out");
        moe_linear
            .forward_experts_f32(&xb, &ib, &yb, 1, top_k, true)
            .expect("forward_experts_f32");
        let got_moe = yb.to_vec().expect("read moe");
        for (slot, &eid) in ids_vec.iter().enumerate() {
            let e_slice = &e_ref[(eid as usize) * n * k..((eid as usize) + 1) * n * k];
            let expected_slot = cpu_matmul_ref(&x1, e_slice, 1, n, k);
            let max_err = got_moe[slot * n..(slot + 1) * n]
                .iter()
                .zip(expected_slot.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-2,
                "MoE slot {slot} expert {eid} max_err={max_err} exceeded 1e-2"
            );
        }
    }
}
