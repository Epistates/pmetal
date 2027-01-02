//! DirectMetal 2.0 MoE expert weight containers and zero-CPU-sync routing helpers.
//!
//! Supports stacked contiguous 3D expert tensors `[num_experts, N, K]` across:
//! - Dense `F32`, `F16`, `BF16`
//! - MLX `AffineQuant` (`Q2/Q3/Q4/Q5/Q6/Q8`, F16/BF16 scales & biases)
//! - OCP `Mxfp4` (`E2M1` nibbles + per-32 `UE8M0`)
//! - Block-scaled `Fp8E4m3` (`UE8M0` or `F32` scales)
//! - Zero-dequant `Gguf` across all 23 GGML block formats (`gguf_mul_mv_id_f32`)

use pmetal_metal::buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::DirectMetalBuffer;
use pmetal_metal::kernels::gguf_quant::GgufQuantType;

use super::DirectWeight;

/// Contiguous stacked `[num_experts, rows, cols]` expert weight matrix for
/// zero-CPU-sync GPU-indirect MoE execution.
pub enum DirectExpertWeight {
    /// Unquantized `F32` `[E, N, K]`.
    F32 {
        buffer: MetalBuffer<f32>,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    /// Zero-expansion `F16` `[E, N, K]` stored as raw IEEE-754 bits.
    F16 {
        buffer: MetalBuffer<u16>,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    /// Zero-expansion `BF16` `[E, N, K]` stored as raw bits.
    Bf16 {
        buffer: MetalBuffer<u16>,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    /// MLX affine integer quantized experts (`u32` LSB-packed weights + `u16` scales/biases).
    AffineQuant {
        weights: MetalBuffer<u32>,
        scales: MetalBuffer<u16>,
        biases: MetalBuffer<u16>,
        bits: u8,
        group_size: u32,
        num_experts: usize,
        rows: usize,
        cols: usize,
        is_bf16_scales: bool,
    },
    /// OCP MXFP4 experts (`E2M1` nibbles `[E, N, K/2]` + `UE8M0` scales `[E, N, K/32]`).
    Mxfp4 {
        weights: MetalBuffer<u8>,
        scales_ue8m0: MetalBuffer<u8>,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    /// Block-scaled FP8 E4M3 experts (`UE8M0` bytes or LE `f32` scales).
    Fp8E4m3 {
        weights: MetalBuffer<u8>,
        scales: MetalBuffer<u8>,
        scale_is_ue8m0: bool,
        block_size: u32,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    /// Raw stacked GGML block buffer `[E, N, K]` dispatched via `gguf_mul_mv_id_f32`.
    Gguf {
        buffer: MetalBuffer<u8>,
        quant_type: GgufQuantType,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
}

impl DirectExpertWeight {
    /// Upload stacked `F32` `[num_experts, rows, cols]` experts.
    pub fn from_f32_slice(
        ctx: &MetalContext,
        data: &[f32],
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected = num_experts * rows * cols;
        if data.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self::F32 {
            buffer: MetalBuffer::from_slice(ctx, data, BufferUsage::GpuReadOnly)?,
            num_experts,
            rows,
            cols,
        })
    }

    /// Upload stacked raw little-endian `F16` `[num_experts, rows, cols]` experts.
    pub fn from_f16_bytes(
        ctx: &MetalContext,
        bytes: &[u8],
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected = num_experts * rows * cols * 2;
        if bytes.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        let words: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        Ok(Self::F16 {
            buffer: MetalBuffer::from_slice(ctx, &words, BufferUsage::GpuReadOnly)?,
            num_experts,
            rows,
            cols,
        })
    }

    /// Upload stacked raw little-endian `BF16` `[num_experts, rows, cols]` experts.
    pub fn from_bf16_bytes(
        ctx: &MetalContext,
        bytes: &[u8],
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected = num_experts * rows * cols * 2;
        if bytes.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        let words: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        Ok(Self::Bf16 {
            buffer: MetalBuffer::from_slice(ctx, &words, BufferUsage::GpuReadOnly)?,
            num_experts,
            rows,
            cols,
        })
    }

    /// Upload stacked MLX `AffineQuant` experts `[num_experts, rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_affine_quant_bytes(
        ctx: &MetalContext,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        bias_bytes: &[u8],
        bits: u8,
        group_size: u32,
        num_experts: usize,
        rows: usize,
        cols: usize,
        is_bf16_scales: bool,
    ) -> Result<Self> {
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || group_size == 0 {
            return Err(MetalError::InvalidConfig(format!(
                "unsupported MoE AffineQuant config: bits={bits}, group_size={group_size}"
            )));
        }
        let words_per_row = (cols * usize::from(bits)).div_ceil(32);
        let expected_w = num_experts * rows * words_per_row * 4;
        if weight_bytes.len() != expected_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_w,
                actual: weight_bytes.len(),
            });
        }
        let groups_per_row = cols.div_ceil(group_size as usize);
        let expected_sb = num_experts * rows * groups_per_row * 2;
        if scale_bytes.len() != expected_sb || bias_bytes.len() != expected_sb {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_sb,
                actual: scale_bytes.len().min(bias_bytes.len()),
            });
        }
        let w_words: Vec<u32> = weight_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let s_words: Vec<u16> = scale_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let b_words: Vec<u16> = bias_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        Ok(Self::AffineQuant {
            weights: MetalBuffer::from_slice(ctx, &w_words, BufferUsage::GpuReadOnly)?,
            scales: MetalBuffer::from_slice(ctx, &s_words, BufferUsage::GpuReadOnly)?,
            biases: MetalBuffer::from_slice(ctx, &b_words, BufferUsage::GpuReadOnly)?,
            bits,
            group_size,
            num_experts,
            rows,
            cols,
            is_bf16_scales,
        })
    }

    /// Upload stacked OCP MXFP4 experts `[num_experts, rows, cols]`.
    pub fn from_mxfp4_bytes(
        ctx: &MetalContext,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected_w = num_experts * rows * cols.div_ceil(2);
        let expected_s = num_experts * rows * cols.div_ceil(32);
        if weight_bytes.len() != expected_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_w,
                actual: weight_bytes.len(),
            });
        }
        if scale_bytes.len() != expected_s {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_s,
                actual: scale_bytes.len(),
            });
        }
        Ok(Self::Mxfp4 {
            weights: MetalBuffer::from_slice(ctx, weight_bytes, BufferUsage::GpuReadOnly)?,
            scales_ue8m0: MetalBuffer::from_slice(ctx, scale_bytes, BufferUsage::GpuReadOnly)?,
            num_experts,
            rows,
            cols,
        })
    }

    /// Upload stacked FP8 E4M3 experts `[num_experts, rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fp8_bytes(
        ctx: &MetalContext,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        scale_is_ue8m0: bool,
        block_size: u32,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected_w = num_experts * rows * cols;
        if weight_bytes.len() != expected_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_w,
                actual: weight_bytes.len(),
            });
        }
        let g = cols.div_ceil(block_size.max(1) as usize);
        let expected_s = num_experts * rows * g * if scale_is_ue8m0 { 1 } else { 4 };
        if scale_bytes.len() != expected_s {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_s,
                actual: scale_bytes.len(),
            });
        }
        Ok(Self::Fp8E4m3 {
            weights: MetalBuffer::from_slice(ctx, weight_bytes, BufferUsage::GpuReadOnly)?,
            scales: MetalBuffer::from_slice(ctx, scale_bytes, BufferUsage::GpuReadOnly)?,
            scale_is_ue8m0,
            block_size: block_size.max(1),
            num_experts,
            rows,
            cols,
        })
    }

    /// Upload stacked raw GGML quantized experts `[num_experts, rows, cols]`.
    pub fn from_gguf_bytes(
        ctx: &MetalContext,
        raw_bytes: &[u8],
        quant_type: GgufQuantType,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let row_bytes = quant_type.row_bytes(cols)?;
        let expected = num_experts * rows * row_bytes;
        if raw_bytes.len() != expected {
            return Err(MetalError::BufferSizeMismatch {
                expected,
                actual: raw_bytes.len(),
            });
        }
        Ok(Self::Gguf {
            buffer: MetalBuffer::from_slice(ctx, raw_bytes, BufferUsage::GpuReadOnly)?,
            quant_type,
            num_experts,
            rows,
            cols,
        })
    }

    /// Number of experts `E`.
    #[inline]
    pub fn num_experts(&self) -> usize {
        match self {
            Self::F32 { num_experts, .. }
            | Self::F16 { num_experts, .. }
            | Self::Bf16 { num_experts, .. }
            | Self::AffineQuant { num_experts, .. }
            | Self::Mxfp4 { num_experts, .. }
            | Self::Fp8E4m3 { num_experts, .. }
            | Self::Gguf { num_experts, .. } => *num_experts,
        }
    }

    /// Output rows `N` per expert.
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::AffineQuant { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Fp8E4m3 { rows, .. }
            | Self::Gguf { rows, .. } => *rows,
        }
    }

    /// Input columns `K` per expert.
    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::AffineQuant { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Fp8E4m3 { cols, .. }
            | Self::Gguf { cols, .. } => *cols,
        }
    }

    /// Return `(fmt_code, group_size, bits, flags_low, w, s, b)` for
    /// `moe_indirect_{gate_up_swiglu,down_combine}_v2` (`None` for GGUF).
    pub(super) fn v2_moe_binding(
        &self,
    ) -> Option<(
        u32,
        u32,
        u32,
        u32,
        &DirectMetalBuffer,
        &DirectMetalBuffer,
        &DirectMetalBuffer,
    )> {
        match self {
            Self::F32 { buffer, .. } => {
                let b = buffer.as_metal_buffer();
                Some((0, 1, 32, 0, b, b, b))
            }
            Self::F16 { buffer, .. } => {
                let b = buffer.as_metal_buffer();
                Some((1, 1, 16, 0, b, b, b))
            }
            Self::Bf16 { buffer, .. } => {
                let b = buffer.as_metal_buffer();
                Some((2, 1, 16, 0, b, b, b))
            }
            Self::AffineQuant {
                weights,
                scales,
                biases,
                bits,
                group_size,
                is_bf16_scales,
                ..
            } => Some((
                3,
                *group_size,
                u32::from(*bits),
                u32::from(*is_bf16_scales),
                weights.as_metal_buffer(),
                scales.as_metal_buffer(),
                biases.as_metal_buffer(),
            )),
            Self::Mxfp4 {
                weights,
                scales_ue8m0,
                ..
            } => {
                let s = scales_ue8m0.as_metal_buffer();
                Some((4, 32, 4, 2, weights.as_metal_buffer(), s, s))
            }
            Self::Fp8E4m3 {
                weights,
                scales,
                scale_is_ue8m0,
                block_size,
                ..
            } => {
                let s = scales.as_metal_buffer();
                let fl = if *scale_is_ue8m0 { 2 } else { 0 };
                Some((
                    5,
                    (*block_size).max(1),
                    8,
                    fl,
                    weights.as_metal_buffer(),
                    s,
                    s,
                ))
            }
            Self::Gguf { .. } => None,
        }
    }
}

/// Dense SwiGLU / GeGLU MLP weights for a standard decoder layer (or MoE shared expert).
pub struct DirectDenseMlpWeights {
    pub gate_proj: DirectWeight,
    pub up_proj: DirectWeight,
    pub down_proj: DirectWeight,
}

/// Sparse Mixture-of-Experts FFN weights for one decoder layer.
pub struct DirectMoeWeights {
    /// Router linear projection `[num_experts, hidden_size]`.
    pub router: DirectWeight,
    /// Stacked gate expert matrices `[num_experts, moe_intermediate_size, hidden_size]`.
    pub gate_exps: DirectExpertWeight,
    /// Stacked up expert matrices `[num_experts, moe_intermediate_size, hidden_size]`.
    pub up_exps: DirectExpertWeight,
    /// Stacked down expert matrices `[num_experts, hidden_size, moe_intermediate_size]`.
    pub down_exps: DirectExpertWeight,
    /// Optional always-active shared expert MLP (DeepSeek / Qwen2/3-MoE style).
    pub shared_expert: Option<DirectDenseMlpWeights>,
    /// Total expert count `E`.
    pub num_experts: usize,
    /// Active experts routed per token (`1..=16`).
    pub top_k: usize,
    /// Per-expert intermediate width.
    pub moe_intermediate_size: usize,
    /// Whether to renormalize selected top-K softmax weights to sum to `1.0`.
    pub norm_topk_prob: bool,
}

impl DirectMoeWeights {
    /// Validate dimensional consistency of router and stacked expert matrices.
    pub fn validate(&self, hidden_size: usize) -> Result<()> {
        if self.num_experts == 0
            || self.top_k == 0
            || self.top_k > 16
            || self.top_k > self.num_experts
            || self.moe_intermediate_size == 0
        {
            return Err(MetalError::InvalidConfig(format!(
                "invalid MoE layer config: num_experts={}, top_k={}, moe_inter={}",
                self.num_experts, self.top_k, self.moe_intermediate_size
            )));
        }
        if self.router.rows() != self.num_experts || self.router.cols() != hidden_size {
            return Err(MetalError::InvalidConfig(format!(
                "MoE router shape [{}, {}] != [{}, {hidden_size}]",
                self.router.rows(),
                self.router.cols(),
                self.num_experts
            )));
        }
        for (name, exp, want_r, want_c) in [
            (
                "gate_exps",
                &self.gate_exps,
                self.moe_intermediate_size,
                hidden_size,
            ),
            (
                "up_exps",
                &self.up_exps,
                self.moe_intermediate_size,
                hidden_size,
            ),
            (
                "down_exps",
                &self.down_exps,
                hidden_size,
                self.moe_intermediate_size,
            ),
        ] {
            if exp.num_experts() != self.num_experts || exp.rows() != want_r || exp.cols() != want_c
            {
                return Err(MetalError::InvalidConfig(format!(
                    "MoE {name} shape [{}, {}, {}] != [{}, {want_r}, {want_c}]",
                    exp.num_experts(),
                    exp.rows(),
                    exp.cols(),
                    self.num_experts
                )));
            }
        }
        Ok(())
    }
}

/// Feed-forward sublayer backing for one DirectMetal decoder layer.
pub enum DirectMlpWeights {
    /// Standard dense SwiGLU / GeGLU MLP.
    Dense(Box<DirectDenseMlpWeights>),
    /// GPU-indirect Mixture-of-Experts FFN.
    Moe(Box<DirectMoeWeights>),
}
