//! Weight containers and MLX `LlamaForCausalLM` weight extraction.

use std::sync::Arc;

use pmetal_metal::buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{
    DirectActivationDtype, DirectMetalBuffer, DirectWeightKind, KvCacheDtype, V2WeightFormat,
};

use super::moe::{DirectDenseMlpWeights, DirectMlpWeights};
use super::{DirectMetalConfig, DirectMetalDecoder};
use crate::architectures::llama::LlamaForCausalLM;
use crate::gguf_metal_linear::GgufMetalLinear;

/// Metadata describing a [`DirectWeight`] eligible for DirectMetal 2.0 fast paths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct V2WeightMeta {
    pub(super) fmt: V2WeightFormat,
    pub(super) kind: DirectWeightKind,
    pub(super) group_size: u32,
    pub(super) is_bf16_scales: bool,
    pub(super) scale_is_ue8m0: bool,
    pub(super) tensor_scale: f32,
}

/// Weight backing for one dense projection in [`DirectMetalDecoder`].
pub enum DirectWeight {
    /// Unquantized `F32` row-major `[N, K]` matrix.
    F32 {
        buffer: MetalBuffer<f32>,
        rows: usize,
        cols: usize,
    },
    /// Zero-expansion `F16` row-major `[N, K]` matrix stored as raw IEEE-754 bits.
    F16 {
        buffer: MetalBuffer<u16>,
        rows: usize,
        cols: usize,
    },
    /// Zero-expansion `BF16` row-major `[N, K]` matrix stored as raw bits.
    Bf16 {
        buffer: MetalBuffer<u16>,
        rows: usize,
        cols: usize,
    },
    /// Zero-dequant raw GGML block matrix across any of the 23 Metal formats.
    Gguf(GgufMetalLinear),
    /// MLX affine integer quantized matrix (`w = q * scale + bias`, LSB-packed `u32` words).
    AffineQuant {
        weights: MetalBuffer<u32>,
        scales: MetalBuffer<u16>,
        biases: MetalBuffer<u16>,
        bits: u8,
        group_size: u32,
        rows: usize,
        cols: usize,
        is_bf16_scales: bool,
    },
    /// OCP MXFP4 matrix (packed E2M1 nibbles `[N, K/2]` + UE8M0 scales `[N, K/32]`).
    Mxfp4 {
        weights: MetalBuffer<u8>,
        scales_ue8m0: MetalBuffer<u8>,
        rows: usize,
        cols: usize,
    },
    /// NVIDIA NVFP4 matrix (packed E2M1 nibbles `[N, K/2]` + per-16 FP8 E4M3 scales
    /// `[N, K/16]` + global per-tensor `f32` scale).
    Nvfp4 {
        weights: MetalBuffer<u8>,
        scales_fp8: MetalBuffer<u8>,
        tensor_scale: f32,
        rows: usize,
        cols: usize,
    },
    /// Block-scaled FP8 E4M3 matrix (`scales` holds UE8M0 bytes when `scale_is_ue8m0`
    /// is true, or little-endian `f32` bytes otherwise).
    Fp8E4m3 {
        weights: MetalBuffer<u8>,
        scales: MetalBuffer<u8>,
        scale_is_ue8m0: bool,
        block_size: u32,
        rows: usize,
        cols: usize,
    },
}

impl DirectWeight {
    /// Upload an `F32` `[rows, cols]` projection matrix.
    pub fn from_f32_slice(
        ctx: &MetalContext,
        data: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(MetalError::BufferSizeMismatch {
                expected: rows * cols,
                actual: data.len(),
            });
        }
        let buffer = MetalBuffer::from_slice(ctx, data, BufferUsage::GpuReadOnly)?;
        Ok(Self::F32 { buffer, rows, cols })
    }

    /// Upload a raw little-endian `F16` `[rows, cols]` projection matrix with
    /// zero `F32` expansion.
    pub fn from_f16_bytes(
        ctx: &MetalContext,
        bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected = rows * cols * 2;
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
        let buffer = MetalBuffer::from_slice(ctx, &words, BufferUsage::GpuReadOnly)?;
        Ok(Self::F16 { buffer, rows, cols })
    }

    /// Upload a raw little-endian `BF16` `[rows, cols]` projection matrix with
    /// zero `F32` expansion.
    pub fn from_bf16_bytes(
        ctx: &MetalContext,
        bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected = rows * cols * 2;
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
        let buffer = MetalBuffer::from_slice(ctx, &words, BufferUsage::GpuReadOnly)?;
        Ok(Self::Bf16 { buffer, rows, cols })
    }

    /// Upload raw MLX affine quantized tensors (`u32` packed weights + `u16` F16/BF16 scales/biases).
    #[allow(clippy::too_many_arguments)]
    pub fn from_affine_quant_bytes(
        ctx: &MetalContext,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        bias_bytes: &[u8],
        bits: u8,
        group_size: u32,
        rows: usize,
        cols: usize,
        is_bf16_scales: bool,
    ) -> Result<Self> {
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || group_size == 0 {
            return Err(MetalError::InvalidConfig(format!(
                "unsupported AffineQuant config: bits={bits}, group_size={group_size}"
            )));
        }
        let words_per_row = (cols * usize::from(bits)).div_ceil(32);
        let expected_w = rows * words_per_row * 4;
        if weight_bytes.len() != expected_w {
            return Err(MetalError::BufferSizeMismatch {
                expected: expected_w,
                actual: weight_bytes.len(),
            });
        }
        let groups_per_row = cols.div_ceil(group_size as usize);
        let expected_sb = rows * groups_per_row * 2;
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
            rows,
            cols,
            is_bf16_scales,
        })
    }

    /// Upload NVFP4 weights (`E2M1` packed nibbles `[rows, cols/2]` + per-16 FP8 E4M3 scales
    /// `[rows, cols/16]` + global `tensor_scale`).
    pub fn from_nvfp4_bytes(
        ctx: &MetalContext,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        tensor_scale: f32,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let expected_w = rows * cols.div_ceil(2);
        let expected_s = rows * cols.div_ceil(16);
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
        Ok(Self::Nvfp4 {
            weights: MetalBuffer::from_slice(ctx, weight_bytes, BufferUsage::GpuReadOnly)?,
            scales_fp8: MetalBuffer::from_slice(ctx, scale_bytes, BufferUsage::GpuReadOnly)?,
            tensor_scale,
            rows,
            cols,
        })
    }

    /// Output dimension `N`.
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::AffineQuant { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Nvfp4 { rows, .. }
            | Self::Fp8E4m3 { rows, .. } => *rows,
            Self::Gguf(g) => g.rows(),
        }
    }

    /// Input dimension `K`.
    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::AffineQuant { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Nvfp4 { cols, .. }
            | Self::Fp8E4m3 { cols, .. } => *cols,
            Self::Gguf(g) => g.cols(),
        }
    }

    /// Return DirectMetal 2.0 fast-path format metadata if supported by the V2 shader suite.
    pub(super) fn v2_meta(&self) -> Option<V2WeightMeta> {
        match self {
            Self::F32 { .. } => Some(V2WeightMeta {
                fmt: V2WeightFormat::F32,
                kind: DirectWeightKind::F32,
                group_size: 1,
                is_bf16_scales: false,
                scale_is_ue8m0: false,
                tensor_scale: 1.0,
            }),
            Self::F16 { .. } => Some(V2WeightMeta {
                fmt: V2WeightFormat::F16,
                kind: DirectWeightKind::F16,
                group_size: 1,
                is_bf16_scales: false,
                scale_is_ue8m0: false,
                tensor_scale: 1.0,
            }),
            Self::Bf16 { .. } => Some(V2WeightMeta {
                fmt: V2WeightFormat::Bf16,
                kind: DirectWeightKind::Bf16,
                group_size: 1,
                is_bf16_scales: false,
                scale_is_ue8m0: false,
                tensor_scale: 1.0,
            }),
            Self::AffineQuant {
                bits: 4,
                group_size,
                is_bf16_scales,
                ..
            } => Some(V2WeightMeta {
                fmt: V2WeightFormat::Affine4,
                kind: DirectWeightKind::AffineQuant {
                    bits: 4,
                    group_size: *group_size,
                },
                group_size: *group_size,
                is_bf16_scales: *is_bf16_scales,
                scale_is_ue8m0: false,
                tensor_scale: 1.0,
            }),
            Self::AffineQuant {
                bits: 8,
                group_size,
                is_bf16_scales,
                ..
            } => Some(V2WeightMeta {
                fmt: V2WeightFormat::Affine8,
                kind: DirectWeightKind::AffineQuant {
                    bits: 8,
                    group_size: *group_size,
                },
                group_size: *group_size,
                is_bf16_scales: *is_bf16_scales,
                scale_is_ue8m0: false,
                tensor_scale: 1.0,
            }),
            Self::Mxfp4 { .. } => Some(V2WeightMeta {
                fmt: V2WeightFormat::Mxfp4,
                kind: DirectWeightKind::Mxfp4,
                group_size: 32,
                is_bf16_scales: false,
                scale_is_ue8m0: true,
                tensor_scale: 1.0,
            }),
            Self::Nvfp4 { tensor_scale, .. } => Some(V2WeightMeta {
                fmt: V2WeightFormat::Nvfp4,
                kind: DirectWeightKind::Nvfp4,
                group_size: 16,
                is_bf16_scales: false,
                scale_is_ue8m0: false,
                tensor_scale: *tensor_scale,
            }),
            Self::Fp8E4m3 {
                scale_is_ue8m0,
                block_size,
                ..
            } => Some(V2WeightMeta {
                fmt: V2WeightFormat::Fp8E4m3,
                kind: DirectWeightKind::Fp8E4m3 {
                    block_size: *block_size,
                },
                group_size: (*block_size).max(1),
                is_bf16_scales: false,
                scale_is_ue8m0: *scale_is_ue8m0,
                tensor_scale: 1.0,
            }),
            Self::AffineQuant { .. } | Self::Gguf(_) => None,
        }
    }

    /// Return `(weights, scales, biases)` Metal buffers for V2 shader binding.
    /// Formats without separate scale/bias buffers bind `weights` as a safe placeholder.
    pub(super) fn v2_buffers(
        &self,
    ) -> Option<(&DirectMetalBuffer, &DirectMetalBuffer, &DirectMetalBuffer)> {
        match self {
            Self::F32 { buffer, .. } => {
                let b = buffer.as_metal_buffer();
                Some((b, b, b))
            }
            Self::F16 { buffer, .. } | Self::Bf16 { buffer, .. } => {
                let b = buffer.as_metal_buffer();
                Some((b, b, b))
            }
            Self::AffineQuant {
                weights,
                scales,
                biases,
                ..
            } => Some((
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
                Some((weights.as_metal_buffer(), s, s))
            }
            Self::Nvfp4 {
                weights,
                scales_fp8,
                ..
            } => {
                let s = scales_fp8.as_metal_buffer();
                Some((weights.as_metal_buffer(), s, s))
            }
            Self::Fp8E4m3 {
                weights, scales, ..
            } => {
                let s = scales.as_metal_buffer();
                Some((weights.as_metal_buffer(), s, s))
            }
            Self::Gguf(_) => None,
        }
    }

    /// Check whether this weight's `K` and `group_size` satisfy `v2_multi3` / `v2_swiglu_simt`
    /// 16-element-per-lane coalesced alignment requirements.
    pub(super) fn supports_v2_simt_16(&self) -> bool {
        let Some(meta) = self.v2_meta() else {
            return false;
        };
        let k = self.cols();
        match meta.kind {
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
                block_size >= 16 && k.is_multiple_of(16) && (block_size as usize).is_multiple_of(16)
            }
            DirectWeightKind::Gguf => false,
        }
    }
}

/// Weights for one transformer decoder layer (dense or MoE, with optional QK-Norm,
/// QKV/O biases, Gemma2/3 4-norm post/pre-FFN norms, and per-layer sliding-window/RoPE overrides).
pub struct DirectLayerWeights {
    pub input_norm: MetalBuffer<f32>,
    pub q_proj: DirectWeight,
    pub k_proj: DirectWeight,
    pub v_proj: DirectWeight,
    pub o_proj: DirectWeight,
    pub q_bias: Option<MetalBuffer<f32>>,
    pub k_bias: Option<MetalBuffer<f32>>,
    pub v_bias: Option<MetalBuffer<f32>>,
    pub o_bias: Option<MetalBuffer<f32>>,
    pub post_attn_norm: MetalBuffer<f32>,
    /// Gemma2/3 pre-feedforward RMSNorm (when present, `post_attn_norm` normalizes
    /// the attention projection output before the first residual add).
    pub pre_feedforward_norm: Option<MetalBuffer<f32>>,
    /// Gemma2/3 post-feedforward RMSNorm applied to the MLP output before the second residual add.
    pub post_feedforward_norm: Option<MetalBuffer<f32>>,
    /// Feed-forward sublayer (dense SwiGLU/GeGLU or GPU-indirect MoE).
    pub mlp: DirectMlpWeights,
    pub q_norm: Option<MetalBuffer<f32>>,
    pub k_norm: Option<MetalBuffer<f32>>,
    /// Optional per-layer sliding window override (`Some(0)` = full global attention on Gemma3).
    pub sliding_window_override: Option<usize>,
    /// Optional per-layer RoPE theta base override (Gemma3 local vs global RoPE).
    pub rope_base_override: Option<f32>,
}

impl DirectLayerWeights {
    /// Construct a standard dense decoder layer (Llama / Qwen2 / Qwen3 / Mistral).
    #[allow(clippy::too_many_arguments)]
    pub fn dense(
        input_norm: MetalBuffer<f32>,
        q_proj: DirectWeight,
        k_proj: DirectWeight,
        v_proj: DirectWeight,
        o_proj: DirectWeight,
        post_attn_norm: MetalBuffer<f32>,
        gate_proj: DirectWeight,
        up_proj: DirectWeight,
        down_proj: DirectWeight,
        q_norm: Option<MetalBuffer<f32>>,
        k_norm: Option<MetalBuffer<f32>>,
    ) -> Self {
        Self {
            input_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            post_attn_norm,
            pre_feedforward_norm: None,
            post_feedforward_norm: None,
            mlp: DirectMlpWeights::Dense(Box::new(DirectDenseMlpWeights {
                gate_proj,
                up_proj,
                down_proj,
            })),
            q_norm,
            k_norm,
            sliding_window_override: None,
            rope_base_override: None,
        }
    }

    /// Whether this layer uses Gemma2/3 4-norm sandwich normalization.
    #[inline]
    pub fn has_sandwich_norms(&self) -> bool {
        self.pre_feedforward_norm.is_some() || self.post_feedforward_norm.is_some()
    }
}

impl DirectMetalDecoder {
    /// Extract weights from an MLX [`LlamaForCausalLM`] into a direct-Metal
    /// decoder (for deterministic parity checks and fast F32/GGUF serving).
    pub fn from_llama_for_causal_lm(
        ctx: Arc<MetalContext>,
        model: &LlamaForCausalLM,
        max_seq_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<Self> {
        use pmetal_runtime::compat::Dtype;
        let to_f32_vec = |arr: &pmetal_runtime::compat::Array| -> Result<Vec<f32>> {
            let mut f32_arr = arr.as_dtype(Dtype::Float32.as_i32());
            f32_arr.eval();
            let count = f32_arr.size();
            f32_arr
                .to_f32_vec(count)
                .ok_or_else(|| MetalError::Internal("MLX array f32 readback returned None".into()))
        };
        let cfg = &model.model.config;
        let dm_cfg = DirectMetalConfig {
            vocab_size: cfg.vocab_size as usize,
            hidden_size: cfg.hidden_size as usize,
            intermediate_size: cfg.intermediate_size as usize,
            num_hidden_layers: cfg.num_hidden_layers as usize,
            num_attention_heads: cfg.num_attention_heads as usize,
            num_key_value_heads: cfg.num_kv_heads() as usize,
            head_dim: cfg.get_head_dim() as usize,
            rotary_dim: cfg.get_head_dim() as usize,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_base: cfg.rope_theta,
            rope_scale: 1.0,
            rope_traditional: false,
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 256),
            kv_dtype,
            sliding_window: 0,
            attn_softcap: 0.0,
            attn_scale_override: 0.0,
            embed_scale: 1.0,
            final_logit_softcap: 0.0,
            swiglu_limit: 0.0,
            use_gelu_mlp: false,
            activation_dtype: DirectActivationDtype::F32,
        };
        dm_cfg.validate()?;

        let embed_vec = to_f32_vec(&model.model.embed_tokens.weight.value)?;
        let embed_tokens = MetalBuffer::from_slice(&ctx, &embed_vec, BufferUsage::GpuReadOnly)?;
        let final_norm_vec = to_f32_vec(&model.model.norm.weight.value)?;
        let final_norm = MetalBuffer::from_slice(&ctx, &final_norm_vec, BufferUsage::GpuReadOnly)?;

        let lm_head = match &model.lm_head {
            Some(head) => {
                let w = to_f32_vec(&head.weight.value)?;
                DirectWeight::from_f32_slice(&ctx, &w, dm_cfg.vocab_size, dm_cfg.hidden_size)?
            }
            None => DirectWeight::from_f32_slice(
                &ctx,
                &embed_vec,
                dm_cfg.vocab_size,
                dm_cfg.hidden_size,
            )?,
        };

        let q_dim = dm_cfg.num_attention_heads * dm_cfg.head_dim;
        let kv_dim = dm_cfg.num_key_value_heads * dm_cfg.head_dim;
        let mut layers = Vec::with_capacity(dm_cfg.num_hidden_layers);
        for layer in &model.model.layers {
            layers.push(DirectLayerWeights::dense(
                MetalBuffer::from_slice(
                    &ctx,
                    &to_f32_vec(&layer.input_layernorm.weight.value)?,
                    BufferUsage::GpuReadOnly,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.q_proj.weight.value)?,
                    q_dim,
                    dm_cfg.hidden_size,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.k_proj.weight.value)?,
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.v_proj.weight.value)?,
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.o_proj.weight.value)?,
                    dm_cfg.hidden_size,
                    q_dim,
                )?,
                MetalBuffer::from_slice(
                    &ctx,
                    &to_f32_vec(&layer.post_attention_layernorm.weight.value)?,
                    BufferUsage::GpuReadOnly,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.mlp.gate_proj.weight.value)?,
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.mlp.up_proj.weight.value)?,
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.mlp.down_proj.weight.value)?,
                    dm_cfg.hidden_size,
                    dm_cfg.intermediate_size,
                )?,
                None,
                None,
            ));
        }
        Self::new(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }
}
