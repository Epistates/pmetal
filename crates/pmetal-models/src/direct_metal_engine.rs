//! Zero-allocation direct-Metal dense transformer fast path.
//!
//! Executes standard dense Llama / Qwen2 / Qwen3 / Mistral architectures
//! directly through `pmetal-metal` with:
//! - Pre-allocated [`MetalWorkspaceArena`] scratch buffers (zero per-token
//!   heap or `MTLBuffer` allocations during steady-state decode).
//! - Single-command-buffer decode via [`DirectMetalCommandBuffer`] with
//!   automatic RAW/WAR/WAW hazard barriers.
//! - Zero MLX lazy graph construction on the forward/decode hot path.
//! - Dual weight backing: exact `F32` dense buffers AND zero-dequant
//!   [`GgufMetalLinear`] raw GGML block buffers across all 23 formats.
//! - Optional [`AnePrefillSplitter`] integration hook for large prefill FFN slices.
//!
//! All Objective-C / Metal / unsafe buffer plumbing stays encapsulated inside
//! `pmetal-metal`; this module is 100% safe Rust.

use std::path::Path;
use std::sync::Arc;

use pmetal_gguf::{GgmlType, GgufModel};
use pmetal_metal::ane::coexec::{AnePrefillConfig, AnePrefillSplitter};
use pmetal_metal::arena::{DirectMetalCommandBuffer, MetalWorkspaceArena};
use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{
    DirectTransformerPipelines, FlashAttnParams, KvCacheDtype, RopeKvParams,
};

use crate::architectures::llama::LlamaForCausalLM;
use crate::gguf_metal_linear::{GGUF_GEMM_THRESHOLD_M, GgufMetalLinear, ggml_type_to_metal};
use crate::weight_format::{
    GgufModelConfig, GgufPackedTensor, gguf_shape_to_i32, resolve_gguf_path,
};

/// Configuration for [`DirectMetalDecoder`].
#[derive(Debug, Clone)]
pub struct DirectMetalConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model hidden dimension (`D`).
    pub hidden_size: usize,
    /// Intermediate MLP dimension.
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA when `< num_attention_heads`).
    pub num_key_value_heads: usize,
    /// Dimension per head (`<= 256`).
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE theta base frequency.
    pub rope_base: f32,
    /// RoPE position scale (`1.0` default).
    pub rope_scale: f32,
    /// `true` for interleaved `(2i, 2i+1)` RoPE, `false` for NeoX split-half.
    pub rope_traditional: bool,
    /// Maximum sequence length pre-allocated in KV caches and arena.
    pub max_seq_len: usize,
    /// Maximum prefill batch chunk size accommodated by the pre-allocated arena.
    pub max_prefill_tokens: usize,
    /// Storage format for K/V cache buffers (`F32`, `F16`, `Q8_0`, or `Q4_0`).
    pub kv_dtype: KvCacheDtype,
    /// Optional sliding window attention size (`0` = full causal).
    pub sliding_window: usize,
    /// Optional attention logit softcap (`0.0` = disabled).
    pub attn_softcap: f32,
    /// Optional SwiGLU activation clamp (`0.0` = disabled).
    pub swiglu_limit: f32,
}

impl DirectMetalConfig {
    /// Validate invariants before allocating GPU buffers.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.head_dim > 256
            || self.max_seq_len == 0
            || self.max_prefill_tokens == 0
        {
            return Err(MetalError::InvalidConfig(
                "DirectMetalConfig has zero or out-of-range dimension".into(),
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(MetalError::InvalidConfig(format!(
                "num_attention_heads ({}) must divide by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        self.kv_dtype.row_bytes(self.head_dim)?;
        Ok(())
    }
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

struct ScratchOffsets {
    hidden: usize,
    hidden_bytes: usize,
    normed: usize,
    normed_bytes: usize,
    q_raw: usize,
    q_raw_bytes: usize,
    q_rot: usize,
    q_rot_bytes: usize,
    k_raw: usize,
    k_raw_bytes: usize,
    v_raw: usize,
    v_raw_bytes: usize,
    attn_out: usize,
    attn_out_bytes: usize,
    proj_out: usize,
    proj_out_bytes: usize,
    residual: usize,
    residual_bytes: usize,
    gate: usize,
    gate_bytes: usize,
    up: usize,
    up_bytes: usize,
    swiglu_out: usize,
    swiglu_out_bytes: usize,
    partial_o: usize,
    partial_o_bytes: usize,
    partial_m: usize,
    partial_m_bytes: usize,
    partial_l: usize,
    partial_l_bytes: usize,
    logits: usize,
    logits_bytes: usize,
    dummy: usize,
    dummy_bytes: usize,
    token_in: usize,
    token_out: usize,
    total_bytes: usize,
}

impl ScratchOffsets {
    fn compute(cfg: &DirectMetalConfig, n_splits: usize) -> Result<Self> {
        let mut cursor = 0usize;
        let mut alloc = |bytes: usize| -> Result<(usize, usize)> {
            let aligned = cursor.next_multiple_of(256);
            let sz = bytes.max(256);
            cursor = aligned
                .checked_add(sz)
                .ok_or_else(|| MetalError::InvalidConfig("arena layout overflow".into()))?;
            Ok((aligned, sz))
        };
        let t = cfg.max_prefill_tokens;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let (hidden, hidden_bytes) = alloc(t * cfg.hidden_size * 4)?;
        let (normed, normed_bytes) = alloc(t * cfg.hidden_size * 4)?;
        let (q_raw, q_raw_bytes) = alloc(t * q_dim * 4)?;
        let (q_rot, q_rot_bytes) = alloc(t * q_dim * 4)?;
        let (k_raw, k_raw_bytes) = alloc(t * kv_dim * 4)?;
        let (v_raw, v_raw_bytes) = alloc(t * kv_dim * 4)?;
        let (attn_out, attn_out_bytes) = alloc(t * q_dim * 4)?;
        let (proj_out, proj_out_bytes) = alloc(t * cfg.hidden_size * 4)?;
        let (residual, residual_bytes) = alloc(t * cfg.hidden_size * 4)?;
        let (gate, gate_bytes) = alloc(t * cfg.intermediate_size * 4)?;
        let (up, up_bytes) = alloc(t * cfg.intermediate_size * 4)?;
        let (swiglu_out, swiglu_out_bytes) = alloc(t * cfg.intermediate_size * 4)?;
        let ml = cfg.num_attention_heads * n_splits;
        let (partial_o, partial_o_bytes) = alloc(ml * cfg.head_dim * 4)?;
        let (partial_m, partial_m_bytes) = alloc(ml * 4)?;
        let (partial_l, partial_l_bytes) = alloc(ml * 4)?;
        let (logits, logits_bytes) = alloc(t * cfg.vocab_size * 4)?;
        let (dummy, dummy_bytes) = alloc(cfg.num_attention_heads.max(16) * 4)?;
        let (token_in, _) = alloc(t * 4)?;
        let (token_out, _) = alloc(16)?;
        Ok(Self {
            hidden,
            hidden_bytes,
            normed,
            normed_bytes,
            q_raw,
            q_raw_bytes,
            q_rot,
            q_rot_bytes,
            k_raw,
            k_raw_bytes,
            v_raw,
            v_raw_bytes,
            attn_out,
            attn_out_bytes,
            proj_out,
            proj_out_bytes,
            residual,
            residual_bytes,
            gate,
            gate_bytes,
            up,
            up_bytes,
            swiglu_out,
            swiglu_out_bytes,
            partial_o,
            partial_o_bytes,
            partial_m,
            partial_m_bytes,
            partial_l,
            partial_l_bytes,
            logits,
            logits_bytes,
            dummy,
            dummy_bytes,
            token_in,
            token_out,
            total_bytes: cursor,
        })
    }
}

/// Zero-allocation single-command-buffer direct-Metal dense transformer engine.
pub struct DirectMetalDecoder {
    ctx: Arc<MetalContext>,
    config: DirectMetalConfig,
    embed_tokens: MetalBuffer<f32>,
    layers: Vec<DirectLayerWeights>,
    final_norm: MetalBuffer<f32>,
    lm_head: DirectWeight,
    k_caches: Vec<MetalBuffer<u8>>,
    v_caches: Vec<MetalBuffer<u8>>,
    arena: MetalWorkspaceArena,
    scratch: ScratchOffsets,
    pipelines: DirectTransformerPipelines,
    ane_splitter: AnePrefillSplitter,
    position: usize,
    n_splits: usize,
}

impl DirectMetalDecoder {
    /// Construct a new [`DirectMetalDecoder`], pre-allocating KV caches and a
    /// single reusable [`MetalWorkspaceArena`] for zero-alloc decode.
    pub fn new(
        ctx: Arc<MetalContext>,
        config: DirectMetalConfig,
        embed_tokens: MetalBuffer<f32>,
        layers: Vec<DirectLayerWeights>,
        final_norm: MetalBuffer<f32>,
        lm_head: DirectWeight,
    ) -> Result<Self> {
        config.validate()?;
        if layers.len() != config.num_hidden_layers {
            return Err(MetalError::InvalidConfig(format!(
                "expected {} layers, got {}",
                config.num_hidden_layers,
                layers.len()
            )));
        }
        let n_splits = 4usize;
        let scratch = ScratchOffsets::compute(&config, n_splits)?;
        let arena = MetalWorkspaceArena::new(&ctx, scratch.total_bytes, BufferUsage::Shared)?;
        let kv_row = config.kv_dtype.row_bytes(config.head_dim)?;
        let kv_bytes = config
            .num_key_value_heads
            .checked_mul(config.max_seq_len)
            .and_then(|v| v.checked_mul(kv_row))
            .ok_or_else(|| MetalError::InvalidConfig("KV cache size overflow".into()))?;
        let mut k_caches = Vec::with_capacity(config.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            k_caches.push(MetalBuffer::<u8>::zeros(
                &ctx,
                kv_bytes,
                BufferUsage::Shared,
            )?);
            v_caches.push(MetalBuffer::<u8>::zeros(
                &ctx,
                kv_bytes,
                BufferUsage::Shared,
            )?);
        }
        let pipelines = DirectTransformerPipelines::compile(&ctx, config.kv_dtype)?;
        let ane_splitter = AnePrefillSplitter::new(AnePrefillConfig::default());
        Ok(Self {
            ctx,
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            k_caches,
            v_caches,
            arena,
            scratch,
            pipelines,
            ane_splitter,
            position: 0,
            n_splits,
        })
    }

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

    /// Load a dense `llama`, `qwen2`, `qwen3`, or `mistral` GGUF checkpoint
    /// directly onto Metal with zero CPU dequantization across all 23 GGML
    /// block formats.
    ///
    /// Returns `Err(MetalError::InvalidConfig(_))` for unsupported architectures,
    /// MoE layers, QKV biases, or scaled/partial RoPE so callers can fall back
    /// cleanly to `DynamicModel::load_gguf`.
    pub fn from_gguf_path(
        ctx: Arc<MetalContext>,
        path: impl AsRef<Path>,
        max_seq_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<Self> {
        let gguf_path = resolve_gguf_path(path.as_ref())
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF path: {e}")))?;
        let model = GgufModel::open(&gguf_path)
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF open: {e}")))?;
        let gguf_cfg = GgufModelConfig::from_gguf(model.metadata_content())
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF config: {e}")))?;
        let arch = gguf_cfg.architecture.trim().to_ascii_lowercase();
        if !matches!(arch.as_str(), "llama" | "qwen2" | "qwen3" | "mistral") {
            return Err(MetalError::InvalidConfig(format!(
                "DirectMetalDecoder does not support GGUF architecture '{arch}'"
            )));
        }
        if gguf_cfg.num_experts.unwrap_or(0) > 0 {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support MoE GGUF checkpoints".into(),
            ));
        }
        if gguf_cfg.rope_scaling.is_some() || model.tensor_info("rope_freqs.weight").is_some() {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support scaled or frequency_factors RoPE".into(),
            ));
        }
        if model.tensor_names().any(|n| {
            n.ends_with(".attn_q.bias")
                || n.ends_with(".attn_k.bias")
                || n.ends_with(".attn_v.bias")
                || n.ends_with(".attn_output.bias")
        }) {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support GGUF attention biases".into(),
            ));
        }

        let num_heads = gguf_cfg.num_attention_heads as usize;
        let num_kv_heads = gguf_cfg
            .num_kv_heads
            .unwrap_or(gguf_cfg.num_attention_heads) as usize;
        let head_dim = gguf_cfg
            .head_dim
            .unwrap_or(gguf_cfg.hidden_size / gguf_cfg.num_attention_heads)
            as usize;
        if gguf_cfg
            .rope_dimension_count
            .is_some_and(|rd| rd as usize != head_dim)
        {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder requires full-dimension RoPE".into(),
            ));
        }
        let dm_cfg = DirectMetalConfig {
            vocab_size: gguf_cfg.vocab_size as usize,
            hidden_size: gguf_cfg.hidden_size as usize,
            intermediate_size: gguf_cfg.intermediate_size as usize,
            num_hidden_layers: gguf_cfg.num_hidden_layers as usize,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rms_norm_eps: gguf_cfg.rms_norm_eps,
            rope_base: gguf_cfg.rope_theta,
            rope_scale: 1.0,
            // llama.cpp permutes Q/K rows for interleaved RoPE in `llama` GGUFs.
            rope_traditional: arch == "llama",
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 64),
            kv_dtype,
            sliding_window: gguf_cfg.sliding_window.unwrap_or(0).max(0) as usize,
            attn_softcap: gguf_cfg.attn_logit_softcapping.unwrap_or(0.0),
            swiglu_limit: 0.0,
        };
        dm_cfg.validate()?;

        let load_f32_tensor = |name: &str, expected_shape: &[i32]| -> Result<Vec<f32>> {
            let info = model.tensor_info(name).ok_or_else(|| {
                MetalError::InvalidConfig(format!("missing GGUF tensor '{name}'"))
            })?;
            let shape = gguf_shape_to_i32(&info.dimensions, name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF shape '{name}': {e}")))?;
            if shape != expected_shape {
                return Err(MetalError::InvalidConfig(format!(
                    "GGUF tensor '{name}' shape {shape:?} != expected {expected_shape:?}"
                )));
            }
            let bytes = model
                .tensor_data(name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF data '{name}': {e}")))?;
            pmetal_gguf::dequant::dequantize(bytes, info.dtype, &shape)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF dequant '{name}': {e}")))
        };
        let load_norm = |name: &str, len: usize| -> Result<MetalBuffer<f32>> {
            let vec = load_f32_tensor(name, &[len as i32])?;
            MetalBuffer::from_slice(&ctx, &vec, BufferUsage::GpuReadOnly)
        };
        let load_proj = |name: &str, rows: usize, cols: usize| -> Result<DirectWeight> {
            let info = model.tensor_info(name).ok_or_else(|| {
                MetalError::InvalidConfig(format!("missing GGUF tensor '{name}'"))
            })?;
            let shape = gguf_shape_to_i32(&info.dimensions, name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF shape '{name}': {e}")))?;
            if shape != [rows as i32, cols as i32] {
                return Err(MetalError::InvalidConfig(format!(
                    "GGUF tensor '{name}' shape {shape:?} != expected [{rows}, {cols}]"
                )));
            }
            let bytes = model
                .tensor_data(name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF data '{name}': {e}")))?;
            if ggml_type_to_metal(info.dtype).is_some() {
                let packed = GgufPackedTensor::from_owned(
                    name.to_string(),
                    info.dtype,
                    shape,
                    bytes.to_vec(),
                );
                Ok(DirectWeight::Gguf(GgufMetalLinear::from_packed_tensor(
                    Arc::clone(&ctx),
                    &packed,
                )?))
            } else if info.dtype == GgmlType::F16 {
                DirectWeight::from_f16_bytes(&ctx, bytes, rows, cols)
            } else if info.dtype == GgmlType::Bf16 {
                DirectWeight::from_bf16_bytes(&ctx, bytes, rows, cols)
            } else {
                let floats =
                    pmetal_gguf::dequant::dequantize(bytes, info.dtype, &shape).map_err(|e| {
                        MetalError::InvalidConfig(format!("GGUF dequant '{name}': {e}"))
                    })?;
                DirectWeight::from_f32_slice(&ctx, &floats, rows, cols)
            }
        };

        let embed_info = model.tensor_info("token_embd.weight").ok_or_else(|| {
            MetalError::InvalidConfig("missing GGUF tensor 'token_embd.weight'".into())
        })?;
        let embed_vec = load_f32_tensor(
            "token_embd.weight",
            &[dm_cfg.vocab_size as i32, dm_cfg.hidden_size as i32],
        )?;
        let embed_tokens = MetalBuffer::from_slice(&ctx, &embed_vec, BufferUsage::GpuReadOnly)?;
        let final_norm = load_norm("output_norm.weight", dm_cfg.hidden_size)?;
        let lm_head = if model.tensor_info("output.weight").is_some() {
            load_proj("output.weight", dm_cfg.vocab_size, dm_cfg.hidden_size)?
        } else if matches!(embed_info.dtype, GgmlType::F16 | GgmlType::Bf16)
            || ggml_type_to_metal(embed_info.dtype).is_some()
        {
            load_proj("token_embd.weight", dm_cfg.vocab_size, dm_cfg.hidden_size)?
        } else {
            DirectWeight::from_f32_slice(&ctx, &embed_vec, dm_cfg.vocab_size, dm_cfg.hidden_size)?
        };

        let q_dim = dm_cfg.num_attention_heads * dm_cfg.head_dim;
        let kv_dim = dm_cfg.num_key_value_heads * dm_cfg.head_dim;
        let mut layers = Vec::with_capacity(dm_cfg.num_hidden_layers);
        for l in 0..dm_cfg.num_hidden_layers {
            let qn_name = format!("blk.{l}.attn_q_norm.weight");
            let kn_name = format!("blk.{l}.attn_k_norm.weight");
            let q_norm = if model.tensor_info(&qn_name).is_some() {
                Some(load_norm(&qn_name, dm_cfg.head_dim)?)
            } else {
                None
            };
            let k_norm = if model.tensor_info(&kn_name).is_some() {
                Some(load_norm(&kn_name, dm_cfg.head_dim)?)
            } else {
                None
            };
            layers.push(DirectLayerWeights {
                input_norm: load_norm(&format!("blk.{l}.attn_norm.weight"), dm_cfg.hidden_size)?,
                q_proj: load_proj(&format!("blk.{l}.attn_q.weight"), q_dim, dm_cfg.hidden_size)?,
                k_proj: load_proj(
                    &format!("blk.{l}.attn_k.weight"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                v_proj: load_proj(
                    &format!("blk.{l}.attn_v.weight"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                o_proj: load_proj(
                    &format!("blk.{l}.attn_output.weight"),
                    dm_cfg.hidden_size,
                    q_dim,
                )?,
                post_attn_norm: load_norm(&format!("blk.{l}.ffn_norm.weight"), dm_cfg.hidden_size)?,
                gate_proj: load_proj(
                    &format!("blk.{l}.ffn_gate.weight"),
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                up_proj: load_proj(
                    &format!("blk.{l}.ffn_up.weight"),
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                down_proj: load_proj(
                    &format!("blk.{l}.ffn_down.weight"),
                    dm_cfg.hidden_size,
                    dm_cfg.intermediate_size,
                )?,
                q_norm,
                k_norm,
            });
        }
        Self::new(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }

    /// Borrow the decoder configuration.
    #[inline]
    pub fn config(&self) -> &DirectMetalConfig {
        &self.config
    }

    /// Borrow the embedded [`AnePrefillSplitter`].
    #[inline]
    pub fn ane_splitter(&self) -> &AnePrefillSplitter {
        &self.ane_splitter
    }

    /// Current cached sequence position.
    #[inline]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Reset KV position to zero.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Reusable workspace arena lifetime stats: `(capacity, peak_used, reset_count)`.
    pub fn arena_stats(&self) -> (usize, usize, u64) {
        (
            self.arena.capacity(),
            self.arena.peak_used(),
            self.arena.reset_count(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        weight: &DirectWeight,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        m: usize,
    ) -> Result<()> {
        let n = weight.rows();
        let k = weight.cols();
        match weight {
            DirectWeight::F32 { buffer, .. } => self.pipelines.encode_linear_f32(
                cmd,
                &self.arena,
                buffer,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            ),
            DirectWeight::F16 { buffer, .. } => self.pipelines.encode_linear_f16w(
                cmd,
                &self.arena,
                buffer,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            ),
            DirectWeight::Bf16 { buffer, .. } => self.pipelines.encode_linear_bf16w(
                cmd,
                &self.arena,
                buffer,
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                self.scratch.dummy,
                self.scratch.dummy_bytes,
                m,
                n,
                k,
            ),
            DirectWeight::Gguf(g) => self.pipelines.encode_gguf_linear_f32(
                cmd,
                &self.arena,
                g.quant_type(),
                g.weight_buffer(),
                g.weight_byte_offset(),
                x_off,
                x_bytes,
                y_off,
                y_bytes,
                m,
                n,
                k,
                GGUF_GEMM_THRESHOLD_M,
            ),
        }
    }

    fn encode_forward_single_cb(&mut self, seq_len: usize, run_argmax: bool) -> Result<()> {
        let cfg = &self.config;
        let s = &self.scratch;
        let pos_offset = self.position;
        let kv_len = pos_offset + seq_len;
        if kv_len > cfg.max_seq_len {
            return Err(MetalError::InvalidConfig(format!(
                "sequence length {kv_len} exceeds max_seq_len {}",
                cfg.max_seq_len
            )));
        }
        if seq_len == 0 || seq_len > cfg.max_prefill_tokens {
            return Err(MetalError::InvalidConfig(format!(
                "chunk length {seq_len} outside 1..={}",
                cfg.max_prefill_tokens
            )));
        }
        self.arena.reset();
        let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&self.ctx))?;

        // 1. GPU token embedding lookup
        self.pipelines.encode_embed_lookup(
            &mut cmd,
            &self.arena,
            s.token_in,
            &self.embed_tokens,
            s.hidden,
            s.hidden_bytes,
            seq_len,
            cfg.hidden_size,
            cfg.vocab_size,
        )?;

        let hidden_elems = seq_len * cfg.hidden_size;
        let ffn_elems = seq_len * cfg.intermediate_size;
        let scale = (cfg.head_dim as f32).sqrt().recip();

        for l in 0..cfg.num_hidden_layers {
            let lw = &self.layers[l];
            let k_cache = &self.k_caches[l];
            let v_cache = &self.v_caches[l];

            // Input RMSNorm
            self.pipelines.encode_rmsnorm_f32(
                &mut cmd,
                &self.arena,
                s.hidden,
                s.hidden_bytes,
                &lw.input_norm,
                s.normed,
                s.normed_bytes,
                s.dummy,
                s.dummy_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            // Q, K, V projections
            self.encode_linear(
                &mut cmd,
                &lw.q_proj,
                s.normed,
                s.normed_bytes,
                s.q_raw,
                s.q_raw_bytes,
                seq_len,
            )?;
            self.encode_linear(
                &mut cmd,
                &lw.k_proj,
                s.normed,
                s.normed_bytes,
                s.k_raw,
                s.k_raw_bytes,
                seq_len,
            )?;
            self.encode_linear(
                &mut cmd,
                &lw.v_proj,
                s.normed,
                s.normed_bytes,
                s.v_raw,
                s.v_raw_bytes,
                seq_len,
            )?;

            // Fused QK-Norm (optional) + RoPE + KV cache write
            let has_qk = u32::from(lw.q_norm.is_some() && lw.k_norm.is_some());
            self.pipelines.encode_rope_kv(
                &mut cmd,
                &self.arena,
                s.q_raw,
                s.q_raw_bytes,
                s.k_raw,
                s.k_raw_bytes,
                s.v_raw,
                s.v_raw_bytes,
                lw.q_norm.as_ref(),
                lw.k_norm.as_ref(),
                s.q_rot,
                s.q_rot_bytes,
                k_cache,
                v_cache,
                s.dummy,
                RopeKvParams {
                    seq_len: seq_len as u32,
                    n_q_heads: cfg.num_attention_heads as u32,
                    n_kv_heads: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    pos_offset: pos_offset as u32,
                    kv_capacity: cfg.max_seq_len as u32,
                    rope_base: cfg.rope_base,
                    rope_scale: cfg.rope_scale,
                    eps: cfg.rms_norm_eps,
                    traditional: u32::from(cfg.rope_traditional),
                    has_qk_norm: has_qk,
                    rotary_dim: cfg.head_dim as u32,
                },
            )?;

            // Attention
            let attn_p = FlashAttnParams {
                q_len: seq_len as u32,
                kv_len: kv_len as u32,
                q_pos_offset: pos_offset as u32,
                kv_capacity: cfg.max_seq_len as u32,
                n_q_heads: cfg.num_attention_heads as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                n_splits: self.n_splits as u32,
                scale,
                softcap: cfg.attn_softcap,
                window_size: cfg.sliding_window as u32,
                causal: 1,
                kv_mode: cfg.kv_dtype as u32,
                has_sinks: 0,
            };
            if seq_len == 1 {
                self.pipelines.encode_flash_decode(
                    &mut cmd,
                    &self.arena,
                    s.q_rot,
                    s.q_rot_bytes,
                    k_cache,
                    v_cache,
                    s.dummy,
                    s.dummy_bytes,
                    s.partial_o,
                    s.partial_o_bytes,
                    s.partial_m,
                    s.partial_m_bytes,
                    s.partial_l,
                    s.partial_l_bytes,
                    s.attn_out,
                    s.attn_out_bytes,
                    attn_p,
                )?;
            } else {
                self.pipelines.encode_flash_prefill(
                    &mut cmd,
                    &self.arena,
                    s.q_rot,
                    s.q_rot_bytes,
                    k_cache,
                    v_cache,
                    s.dummy,
                    s.dummy_bytes,
                    s.attn_out,
                    s.attn_out_bytes,
                    attn_p,
                )?;
            }

            // O projection + residual add
            self.encode_linear(
                &mut cmd,
                &lw.o_proj,
                s.attn_out,
                s.attn_out_bytes,
                s.proj_out,
                s.proj_out_bytes,
                seq_len,
            )?;
            self.pipelines.encode_vec_add_f32(
                &mut cmd,
                &self.arena,
                s.hidden,
                s.hidden_bytes,
                s.proj_out,
                s.proj_out_bytes,
                s.residual,
                s.residual_bytes,
                hidden_elems,
            )?;

            // Post-attention RMSNorm
            self.pipelines.encode_rmsnorm_f32(
                &mut cmd,
                &self.arena,
                s.residual,
                s.residual_bytes,
                &lw.post_attn_norm,
                s.normed,
                s.normed_bytes,
                s.dummy,
                s.dummy_bytes,
                seq_len,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            // Track ANE prefill split eligibility
            if seq_len > 1 {
                let _ = self
                    .ane_splitter
                    .plan_ffn(seq_len, cfg.intermediate_size, false);
            }

            // MLP: gate, up, fused SwiGLU, down, residual add
            self.encode_linear(
                &mut cmd,
                &lw.gate_proj,
                s.normed,
                s.normed_bytes,
                s.gate,
                s.gate_bytes,
                seq_len,
            )?;
            self.encode_linear(
                &mut cmd,
                &lw.up_proj,
                s.normed,
                s.normed_bytes,
                s.up,
                s.up_bytes,
                seq_len,
            )?;
            self.pipelines.encode_swiglu_f32(
                &mut cmd,
                &self.arena,
                s.gate,
                s.gate_bytes,
                s.up,
                s.up_bytes,
                s.swiglu_out,
                s.swiglu_out_bytes,
                ffn_elems,
                cfg.swiglu_limit,
            )?;
            self.encode_linear(
                &mut cmd,
                &lw.down_proj,
                s.swiglu_out,
                s.swiglu_out_bytes,
                s.proj_out,
                s.proj_out_bytes,
                seq_len,
            )?;
            self.pipelines.encode_vec_add_f32(
                &mut cmd,
                &self.arena,
                s.residual,
                s.residual_bytes,
                s.proj_out,
                s.proj_out_bytes,
                s.hidden,
                s.hidden_bytes,
                hidden_elems,
            )?;
        }

        // Final RMSNorm + LM head + optional GPU argmax
        self.pipelines.encode_rmsnorm_f32(
            &mut cmd,
            &self.arena,
            s.hidden,
            s.hidden_bytes,
            &self.final_norm,
            s.normed,
            s.normed_bytes,
            s.dummy,
            s.dummy_bytes,
            seq_len,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        self.encode_linear(
            &mut cmd,
            &self.lm_head,
            s.normed,
            s.normed_bytes,
            s.logits,
            s.logits_bytes,
            seq_len,
        )?;

        if run_argmax {
            let last_logit_off = s.logits + (seq_len - 1) * cfg.vocab_size * 4;
            self.pipelines.encode_gpu_argmax_f32(
                &mut cmd,
                &self.arena,
                last_logit_off,
                s.token_out,
                cfg.vocab_size,
            )?;
        }

        cmd.execute()?;
        self.position = kv_len;
        Ok(())
    }

    /// Prefill `token_ids` (chunked if longer than `max_prefill_tokens`) and
    /// return logits for the final prompt token `[vocab_size]`.
    pub fn prefill(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(MetalError::InvalidConfig("empty prefill prompt".into()));
        }
        let chunk_max = self.config.max_prefill_tokens;
        let mut last_len = 0usize;
        for chunk in token_ids.chunks(chunk_max) {
            self.arena.write_slice_at(self.scratch.token_in, chunk)?;
            self.encode_forward_single_cb(chunk.len(), false)?;
            last_len = chunk.len();
        }
        let off = self.scratch.logits + (last_len - 1) * self.config.vocab_size * 4;
        self.arena.read_vec_at(off, self.config.vocab_size)
    }

    /// Decode a single token inside ONE command buffer and return full logits.
    pub fn decode_token(&mut self, token_id: u32) -> Result<Vec<f32>> {
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        self.encode_forward_single_cb(1, true)?;
        self.arena
            .read_vec_at(self.scratch.logits, self.config.vocab_size)
    }

    /// Zero-heap-allocation steady-state greedy decode: runs embed -> all layers
    /// -> final norm -> LM head -> argmax in ONE single Metal command buffer and
    /// returns the next token ID directly from the shared arena.
    pub fn decode_greedy_single_cb(&mut self, token_id: u32) -> Result<u32> {
        self.arena
            .write_slice_at(self.scratch.token_in, &[token_id])?;
        self.encode_forward_single_cb(1, true)?;
        self.arena.read_scalar_at(self.scratch.token_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::llama::LlamaConfig;
    use pmetal_runtime::compat::{Array, Dtype};

    #[test]
    fn direct_metal_decoder_matches_mlx_llama_logits_and_greedy_tokens() {
        let ctx = MetalContext::global().expect("MetalContext");
        let cfg = LlamaConfig {
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: true,
            ..Default::default()
        };
        let mut mlx_model = LlamaForCausalLM::new(cfg.clone()).expect("LlamaForCausalLM::new");
        let mut direct = DirectMetalDecoder::from_llama_for_causal_lm(
            Arc::clone(&ctx),
            &mlx_model,
            64,
            KvCacheDtype::F32,
        )
        .expect("DirectMetalDecoder::from_llama_for_causal_lm");

        // 1. Prefill parity across 6 prompt tokens
        let prompt = [3u32, 17, 42, 7, 99, 12];
        let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut mlx_cache = mlx_model.create_cache(64);
        let inp = Array::from_slice(&prompt_i32, &[1, prompt.len() as i32]);
        let mlx_logits = mlx_model
            .forward_with_cache(&inp, None, Some(&mut mlx_cache))
            .expect("mlx prefill");
        mlx_logits.eval();
        let mut mlx_f32 = mlx_logits.as_dtype(Dtype::Float32.as_i32());
        mlx_f32.eval();
        let v = cfg.vocab_size as usize;
        let all_mlx = mlx_f32.to_f32_vec(prompt.len() * v).expect("mlx vec");
        let mlx_last = &all_mlx[(prompt.len() - 1) * v..prompt.len() * v];

        let dm_last = direct.prefill(&prompt).expect("direct prefill");
        let max_err_prefill = dm_last
            .iter()
            .zip(mlx_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_prefill < 5e-3,
            "prefill max logit diff {max_err_prefill} exceeded 5e-3"
        );
        let argmax = |xs: &[f32]| -> u32 {
            xs.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                    if val > bv { (i, val) } else { (bi, bv) }
                })
                .0 as u32
        };
        let mut next_tok = argmax(mlx_last);
        assert_eq!(argmax(&dm_last), next_tok, "prefill greedy token mismatch");

        // 2. Multi-step decode parity (4 greedy steps) using single-CB zero-alloc decode
        for step in 0..4 {
            let step_in = Array::from_slice(&[next_tok as i32], &[1, 1]);
            let step_logits = mlx_model
                .forward_with_cache(&step_in, None, Some(&mut mlx_cache))
                .expect("mlx decode");
            step_logits.eval();
            let mut step_f32 = step_logits.as_dtype(Dtype::Float32.as_i32());
            step_f32.eval();
            let mlx_row = step_f32.to_f32_vec(v).expect("mlx step vec");
            let mlx_tok = argmax(&mlx_row);

            let dm_tok = direct
                .decode_greedy_single_cb(next_tok)
                .expect("direct greedy decode");
            assert_eq!(dm_tok, mlx_tok, "step {step} greedy token mismatch");
            next_tok = mlx_tok;
        }
        let (cap, peak, resets) = direct.arena_stats();
        assert!(cap > 0 && peak <= cap);
        assert_eq!(resets, 5);
    }

    #[test]
    fn direct_metal_decoder_runs_gguf_q4k_weights_single_cb() {
        use crate::weight_format::GgufPackedTensor;
        use pmetal_gguf::GgmlType;
        use pmetal_gguf::dequant::dequantize;
        use pmetal_gguf::quantize::quantize_tensor;

        let ctx = MetalContext::global().expect("MetalContext");
        let cfg = DirectMetalConfig {
            vocab_size: 256,
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            rms_norm_eps: 1e-5,
            rope_base: 10_000.0,
            rope_scale: 1.0,
            rope_traditional: false,
            max_seq_len: 32,
            max_prefill_tokens: 16,
            kv_dtype: KvCacheDtype::F32,
            sliding_window: 0,
            attn_softcap: 0.0,
            swiglu_limit: 0.0,
        };
        let make_vec = |len: usize, seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            (0..len)
                .map(|i| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * 0.08 + ((i % 13) as f32 - 6.0) * 0.003
                })
                .collect()
        };
        let make_pair =
            |name: &str, rows: usize, cols: usize, seed: u64| -> (DirectWeight, DirectWeight) {
                let w = make_vec(rows * cols, seed);
                let raw = quantize_tensor(&w, GgmlType::Q4K, cols, None).expect("quantize Q4K");
                let w_deq = dequantize(&raw, GgmlType::Q4K, &[rows as i32, cols as i32])
                    .expect("dequant Q4K");
                let packed = GgufPackedTensor::from_owned(
                    name.to_string(),
                    GgmlType::Q4K,
                    vec![rows as i32, cols as i32],
                    raw,
                );
                let gguf_w = DirectWeight::Gguf(
                    GgufMetalLinear::from_packed_tensor(Arc::clone(&ctx), &packed)
                        .expect("GgufMetalLinear"),
                );
                let f32_w =
                    DirectWeight::from_f32_slice(&ctx, &w_deq, rows, cols).expect("f32 weight");
                (gguf_w, f32_w)
            };
        let ones = |n: usize| -> MetalBuffer<f32> {
            MetalBuffer::from_slice(&ctx, &vec![1.0f32; n], BufferUsage::GpuReadOnly).expect("norm")
        };

        let embed_data = make_vec(cfg.vocab_size * cfg.hidden_size, 1);
        let embed_g =
            MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).expect("embed_g");
        let embed_f =
            MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).expect("embed_f");

        let (qg, qf) = make_pair("q", 256, 256, 10);
        let (kg, kf) = make_pair("k", 128, 256, 20);
        let (vg, vf) = make_pair("v", 128, 256, 30);
        let (og, of) = make_pair("o", 256, 256, 40);
        let (gg, gf) = make_pair("gate", 256, 256, 50);
        let (ug, uf) = make_pair("up", 256, 256, 60);
        let (dg, df) = make_pair("down", 256, 256, 70);
        let (hg, hf) = make_pair("lm_head", 256, 256, 80);

        let mut dec_gguf = DirectMetalDecoder::new(
            Arc::clone(&ctx),
            cfg.clone(),
            embed_g,
            vec![DirectLayerWeights {
                input_norm: ones(256),
                q_proj: qg,
                k_proj: kg,
                v_proj: vg,
                o_proj: og,
                post_attn_norm: ones(256),
                gate_proj: gg,
                up_proj: ug,
                down_proj: dg,
                q_norm: None,
                k_norm: None,
            }],
            ones(256),
            hg,
        )
        .expect("dec_gguf");
        let mut dec_f32 = DirectMetalDecoder::new(
            Arc::clone(&ctx),
            cfg.clone(),
            embed_f,
            vec![DirectLayerWeights {
                input_norm: ones(256),
                q_proj: qf,
                k_proj: kf,
                v_proj: vf,
                o_proj: of,
                post_attn_norm: ones(256),
                gate_proj: gf,
                up_proj: uf,
                down_proj: df,
                q_norm: None,
                k_norm: None,
            }],
            ones(256),
            hf,
        )
        .expect("dec_f32");

        // M=10 exercises the tiled GEMM path on prefill
        let prompt = [1u32, 5, 9, 13, 17, 21, 25, 29, 33, 37];
        let lg = dec_gguf.prefill(&prompt).expect("gguf prefill");
        let lf = dec_f32.prefill(&prompt).expect("f32 prefill");
        let max_err = lg
            .iter()
            .zip(lf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-2,
            "GGUF Q4K vs F32 dequant prefill max_err={max_err} exceeded 1e-2"
        );
        let argmax = |xs: &[f32]| -> u32 {
            xs.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                    if val > bv { (i, val) } else { (bi, bv) }
                })
                .0 as u32
        };
        let mut tok = argmax(&lf);
        assert_eq!(argmax(&lg), tok, "prefill argmax mismatch");
        for step in 0..3 {
            let tg = dec_gguf.decode_greedy_single_cb(tok).expect("gguf decode");
            let tf = dec_f32.decode_greedy_single_cb(tok).expect("f32 decode");
            assert_eq!(tg, tf, "step {step} GGUF decode token mismatch");
            tok = tf;
        }
        let (cap, peak, resets) = dec_gguf.arena_stats();
        assert!(cap > 0 && peak <= cap);
        assert_eq!(resets, 4);
    }

    #[test]
    fn direct_metal_decoder_from_gguf_q4k_matches_dynamic_model_llama_and_qwen3() {
        use crate::dispatcher::{DynamicModel, DynamicModelLoadOptions};
        use pmetal_gguf::GgufBuilder;
        use pmetal_gguf::quantize::quantize_tensor;
        use pmetal_runtime::compat::{Array, Dtype};

        let ctx = MetalContext::global().expect("MetalContext");
        let vocab = 256usize;
        let hidden = 256usize;
        let inter = 256usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_dim = kv_heads * head_dim;

        let make_vec = |len: usize, seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            (0..len)
                .map(|i| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * 0.08 + ((i % 11) as f32 - 5.0) * 0.004
                })
                .collect()
        };
        let argmax = |xs: &[f32]| -> u32 {
            xs.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                    if val > bv { (i, val) } else { (bi, bv) }
                })
                .0 as u32
        };

        let dir = tempfile::tempdir().expect("tempdir");
        for arch in ["llama", "qwen3"] {
            let mut b = GgufBuilder::new();
            b.add_string("general.architecture", arch);
            b.add_string("general.name", format!("tiny-{arch}"));
            b.add_u32(format!("{arch}.embedding_length"), hidden as u32);
            b.add_u32(format!("{arch}.block_count"), 1);
            b.add_u32(format!("{arch}.attention.head_count"), heads as u32);
            b.add_u32(format!("{arch}.attention.head_count_kv"), kv_heads as u32);
            b.add_u32(format!("{arch}.feed_forward_length"), inter as u32);
            b.add_u32(format!("{arch}.context_length"), 64);
            b.add_u32(format!("{arch}.vocab_size"), vocab as u32);
            b.add_u32(format!("{arch}.attention.key_length"), head_dim as u32);
            b.add_f32(format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
            b.add_f32(format!("{arch}.rope.freq_base"), 10_000.0);

            b.add_f32_tensor(
                "token_embd.weight",
                vec![vocab as u64, hidden as u64],
                make_vec(vocab * hidden, 1),
            );
            b.add_f32_tensor("output_norm.weight", vec![hidden as u64], vec![1.0; hidden]);
            b.add_f32_tensor(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                vec![1.0; hidden],
            );
            b.add_f32_tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                vec![1.0; hidden],
            );
            if arch == "qwen3" {
                b.add_f32_tensor(
                    "blk.0.attn_q_norm.weight",
                    vec![head_dim as u64],
                    vec![1.0; head_dim],
                );
                b.add_f32_tensor(
                    "blk.0.attn_k_norm.weight",
                    vec![head_dim as u64],
                    vec![1.0; head_dim],
                );
            }
            let add_q4k = |b: &mut GgufBuilder, name: &str, rows: usize, cols: usize, seed: u64| {
                let raw = quantize_tensor(&make_vec(rows * cols, seed), GgmlType::Q4K, cols, None)
                    .expect("quantize Q4K");
                b.add_raw_tensor(name, vec![rows as u64, cols as u64], GgmlType::Q4K, raw);
            };
            add_q4k(&mut b, "blk.0.attn_q.weight", hidden, hidden, 11);
            add_q4k(&mut b, "blk.0.attn_k.weight", kv_dim, hidden, 22);
            add_q4k(&mut b, "blk.0.attn_v.weight", kv_dim, hidden, 33);
            add_q4k(&mut b, "blk.0.attn_output.weight", hidden, hidden, 44);
            add_q4k(&mut b, "blk.0.ffn_gate.weight", inter, hidden, 55);
            add_q4k(&mut b, "blk.0.ffn_up.weight", inter, hidden, 66);
            add_q4k(&mut b, "blk.0.ffn_down.weight", hidden, inter, 77);

            let path = dir.path().join(format!("{arch}.gguf"));
            b.write_file(&path).expect("write gguf");

            let mut dm =
                DirectMetalDecoder::from_gguf_path(Arc::clone(&ctx), &path, 64, KvCacheDtype::F32)
                    .expect("from_gguf_path");
            let mut dyn_model = DynamicModel::load_gguf(&path, DynamicModelLoadOptions::default())
                .expect("DynamicModel::load_gguf");

            let prompt = [2u32, 9, 14, 27, 45, 81];
            let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            let inp = Array::from_slice(&prompt_i32, &[1, prompt.len() as i32]);
            let mut kv = dyn_model.create_cache(64);
            let ref_logits = dyn_model
                .forward_with_cache(&inp, None, Some(&mut kv))
                .expect("dyn prefill");
            ref_logits.eval();
            let mut ref_f32 = ref_logits.as_dtype(Dtype::Float32.as_i32());
            ref_f32.eval();
            let all_ref = ref_f32.to_f32_vec(prompt.len() * vocab).expect("ref vec");
            let ref_last = &all_ref[(prompt.len() - 1) * vocab..prompt.len() * vocab];

            let dm_last = dm.prefill(&prompt).expect("dm prefill");
            let max_err = dm_last
                .iter()
                .zip(ref_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 3e-2,
                "{arch} Q4K GGUF prefill max_err={max_err} exceeded 3e-2"
            );
            let mut tok = argmax(ref_last);
            assert_eq!(argmax(&dm_last), tok, "{arch} prefill argmax mismatch");
            for step in 0..3 {
                let step_in = Array::from_slice(&[tok as i32], &[1, 1]);
                let step_logits = dyn_model
                    .forward_with_cache(&step_in, None, Some(&mut kv))
                    .expect("dyn step");
                step_logits.eval();
                let mut step_f32 = step_logits.as_dtype(Dtype::Float32.as_i32());
                step_f32.eval();
                let ref_tok = argmax(&step_f32.to_f32_vec(vocab).expect("step vec"));
                let dm_tok = dm.decode_greedy_single_cb(tok).expect("dm decode");
                assert_eq!(dm_tok, ref_tok, "{arch} step {step} token mismatch");
                tok = ref_tok;
            }
        }
    }

    #[test]
    fn direct_metal_decoder_f16_and_bf16_match_f32_across_gemv_and_gemm() {
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };
        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x7f_ffff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        };
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = u32::from(h & 0x8000) << 16;
            let exp = u32::from((h >> 10) & 0x1f);
            let mant = u32::from(h & 0x03ff);
            if exp == 0 {
                f32::from_bits(sign)
            } else if exp == 31 {
                f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
            } else {
                f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
            }
        };

        let ctx = MetalContext::global().expect("MetalContext");
        let cfg = DirectMetalConfig {
            vocab_size: 97,
            hidden_size: 64,
            intermediate_size: 96,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-5,
            rope_base: 10_000.0,
            rope_scale: 1.0,
            rope_traditional: false,
            max_seq_len: 64,
            max_prefill_tokens: 32,
            kv_dtype: KvCacheDtype::F32,
            sliding_window: 0,
            attn_softcap: 0.0,
            swiglu_limit: 0.0,
        };
        let make_vec = |len: usize, seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            (0..len)
                .map(|i| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * 0.12 + ((i % 7) as f32 - 3.0) * 0.008
                })
                .collect()
        };
        let ones = |n: usize| -> MetalBuffer<f32> {
            MetalBuffer::from_slice(&ctx, &vec![1.0f32; n], BufferUsage::GpuReadOnly).expect("norm")
        };
        let argmax = |xs: &[f32]| -> u32 {
            xs.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                    if val > bv { (i, val) } else { (bi, bv) }
                })
                .0 as u32
        };

        let embed_data = make_vec(cfg.vocab_size * cfg.hidden_size, 1);
        for is_bf16 in [false, true] {
            let make_pair = |rows: usize, cols: usize, seed: u64| -> (DirectWeight, DirectWeight) {
                let raw = make_vec(rows * cols, seed);
                if is_bf16 {
                    let words: Vec<u16> = raw.iter().map(|&v| f32_to_bf16(v)).collect();
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let ref_f32: Vec<f32> = words.iter().map(|&w| bf16_to_f32(w)).collect();
                    (
                        DirectWeight::from_bf16_bytes(&ctx, &bytes, rows, cols).expect("bf16"),
                        DirectWeight::from_f32_slice(&ctx, &ref_f32, rows, cols).expect("f32"),
                    )
                } else {
                    let words: Vec<u16> = raw.iter().map(|&v| f32_to_f16(v)).collect();
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let ref_f32: Vec<f32> = words.iter().map(|&w| f16_to_f32(w)).collect();
                    (
                        DirectWeight::from_f16_bytes(&ctx, &bytes, rows, cols).expect("f16"),
                        DirectWeight::from_f32_slice(&ctx, &ref_f32, rows, cols).expect("f32"),
                    )
                }
            };
            let (q16, q32) = make_pair(64, 64, 10);
            let (k16, k32) = make_pair(32, 64, 20);
            let (v16, v32) = make_pair(32, 64, 30);
            let (o16, o32) = make_pair(64, 64, 40);
            let (g16, g32) = make_pair(96, 64, 50);
            let (u16w, u32w) = make_pair(96, 64, 60);
            let (d16, d32) = make_pair(64, 96, 70);
            let (h16, h32) = make_pair(97, 64, 80);

            let mut dec16 = DirectMetalDecoder::new(
                Arc::clone(&ctx),
                cfg.clone(),
                MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).unwrap(),
                vec![DirectLayerWeights {
                    input_norm: ones(64),
                    q_proj: q16,
                    k_proj: k16,
                    v_proj: v16,
                    o_proj: o16,
                    post_attn_norm: ones(64),
                    gate_proj: g16,
                    up_proj: u16w,
                    down_proj: d16,
                    q_norm: None,
                    k_norm: None,
                }],
                ones(64),
                h16,
            )
            .unwrap();
            let mut dec32 = DirectMetalDecoder::new(
                Arc::clone(&ctx),
                cfg.clone(),
                MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).unwrap(),
                vec![DirectLayerWeights {
                    input_norm: ones(64),
                    q_proj: q32,
                    k_proj: k32,
                    v_proj: v32,
                    o_proj: o32,
                    post_attn_norm: ones(64),
                    gate_proj: g32,
                    up_proj: u32w,
                    down_proj: d32,
                    q_norm: None,
                    k_norm: None,
                }],
                ones(64),
                h32,
            )
            .unwrap();

            let label = if is_bf16 { "BF16" } else { "F16" };
            // M=1 (GEMV), M=12 (tiled MMA GEMM), M=19 (non-multiple-of-32 GEMM edge)
            for prompt_len in [1usize, 12, 19] {
                dec16.reset();
                dec32.reset();
                let prompt: Vec<u32> = (0..prompt_len).map(|i| ((i * 7 + 3) % 97) as u32).collect();
                let l16 = dec16.prefill(&prompt).unwrap();
                let l32 = dec32.prefill(&prompt).unwrap();
                let max_err = l16
                    .iter()
                    .zip(l32.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "{label} M={prompt_len} max_err={max_err} exceeded 1e-4"
                );
                let mut tok = argmax(&l32);
                assert_eq!(argmax(&l16), tok, "{label} M={prompt_len} prefill argmax");
                if prompt_len == 19 {
                    for step in 0..3 {
                        let t16 = dec16.decode_greedy_single_cb(tok).unwrap();
                        let t32 = dec32.decode_greedy_single_cb(tok).unwrap();
                        assert_eq!(t16, t32, "{label} step {step} decode mismatch");
                        tok = t32;
                    }
                }
            }
        }
    }
}
