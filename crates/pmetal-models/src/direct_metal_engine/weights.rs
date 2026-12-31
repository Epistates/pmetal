//! Weight containers and MLX `LlamaForCausalLM` weight extraction.

use std::sync::Arc;

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::KvCacheDtype;

use super::{DirectMetalConfig, DirectMetalDecoder};
use crate::architectures::llama::LlamaForCausalLM;
use crate::gguf_metal_linear::GgufMetalLinear;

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

    /// Output dimension `N`.
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::F16 { rows, .. } | Self::Bf16 { rows, .. } => *rows,
            Self::Gguf(g) => g.rows(),
        }
    }

    /// Input dimension `K`.
    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::F16 { cols, .. } | Self::Bf16 { cols, .. } => *cols,
            Self::Gguf(g) => g.cols(),
        }
    }
}

/// Weights for one dense transformer decoder layer.
pub struct DirectLayerWeights {
    pub input_norm: MetalBuffer<f32>,
    pub q_proj: DirectWeight,
    pub k_proj: DirectWeight,
    pub v_proj: DirectWeight,
    pub o_proj: DirectWeight,
    pub post_attn_norm: MetalBuffer<f32>,
    pub gate_proj: DirectWeight,
    pub up_proj: DirectWeight,
    pub down_proj: DirectWeight,
    pub q_norm: Option<MetalBuffer<f32>>,
    pub k_norm: Option<MetalBuffer<f32>>,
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
            rms_norm_eps: cfg.rms_norm_eps,
            rope_base: cfg.rope_theta,
            rope_scale: 1.0,
            rope_traditional: false,
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 64),
            kv_dtype,
            sliding_window: 0,
            attn_softcap: 0.0,
            swiglu_limit: 0.0,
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
            layers.push(DirectLayerWeights {
                input_norm: MetalBuffer::from_slice(
                    &ctx,
                    &to_f32_vec(&layer.input_layernorm.weight.value)?,
                    BufferUsage::GpuReadOnly,
                )?,
                q_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.q_proj.weight.value)?,
                    q_dim,
                    dm_cfg.hidden_size,
                )?,
                k_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.k_proj.weight.value)?,
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                v_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.v_proj.weight.value)?,
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                o_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.self_attn.o_proj.weight.value)?,
                    dm_cfg.hidden_size,
                    q_dim,
                )?,
                post_attn_norm: MetalBuffer::from_slice(
                    &ctx,
                    &to_f32_vec(&layer.post_attention_layernorm.weight.value)?,
                    BufferUsage::GpuReadOnly,
                )?,
                gate_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.mlp.gate_proj.weight.value)?,
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                up_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.mlp.up_proj.weight.value)?,
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                down_proj: DirectWeight::from_f32_slice(
                    &ctx,
                    &to_f32_vec(&layer.mlp.down_proj.weight.value)?,
                    dm_cfg.hidden_size,
                    dm_cfg.intermediate_size,
                )?,
                q_norm: None,
                k_norm: None,
            });
        }
        Self::new(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }
}
