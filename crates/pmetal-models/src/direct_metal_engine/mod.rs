//! Zero-allocation direct-Metal dense transformer fast path.
//!
//! Executes standard dense Llama / Qwen2 / Qwen3 / Mistral architectures
//! directly through `pmetal-metal` with:
//! - Pre-allocated [`MetalWorkspaceArena`] scratch buffers (zero per-token
//!   heap or `MTLBuffer` allocations during steady-state decode).
//! - Pre-baked [`DispatchTable`] replay for steady-state `seq_len == 1` decode,
//!   updating only `pos_offset` and `kv_len` inline constants in place.
//! - Zero MLX lazy graph construction on the forward/decode hot path.
//! - Dual weight backing: exact `F32` dense buffers, zero-expansion `F16`/`BF16`
//!   buffers, and zero-dequant [`crate::gguf_metal_linear::GgufMetalLinear`] raw GGML block buffers across
//!   all 23 formats.
//!
//! All Objective-C / Metal / unsafe buffer plumbing stays encapsulated inside
//! `pmetal-metal`; this module is 100% safe Rust.

mod forward;
mod gguf;
mod safetensors;
mod sampling;
mod weights;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ext;

use std::sync::Arc;

use pmetal_metal::arena::{DispatchTable, MetalWorkspaceArena};
use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{
    DirectTransformerPipelines, FlashAttnParams, KvCacheDtype, OrderedSamplePipelines,
    QuantDirectPipelines, RopeKvParams, SAMPLE_MAX_K, SAMPLE_TILE_WIDTH,
};

pub use sampling::DirectSampleConfig;
pub use weights::{DirectLayerWeights, DirectWeight};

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

pub(super) struct ScratchOffsets {
    pub(super) hidden: usize,
    pub(super) hidden_bytes: usize,
    pub(super) normed: usize,
    pub(super) normed_bytes: usize,
    pub(super) q_raw: usize,
    pub(super) q_raw_bytes: usize,
    pub(super) q_rot: usize,
    pub(super) q_rot_bytes: usize,
    pub(super) k_raw: usize,
    pub(super) k_raw_bytes: usize,
    pub(super) v_raw: usize,
    pub(super) v_raw_bytes: usize,
    pub(super) attn_out: usize,
    pub(super) attn_out_bytes: usize,
    pub(super) proj_out: usize,
    pub(super) proj_out_bytes: usize,
    pub(super) residual: usize,
    pub(super) residual_bytes: usize,
    pub(super) gate: usize,
    pub(super) gate_bytes: usize,
    pub(super) up: usize,
    pub(super) up_bytes: usize,
    pub(super) swiglu_out: usize,
    pub(super) swiglu_out_bytes: usize,
    pub(super) partial_o: usize,
    pub(super) partial_o_bytes: usize,
    pub(super) partial_m: usize,
    pub(super) partial_m_bytes: usize,
    pub(super) partial_l: usize,
    pub(super) partial_l_bytes: usize,
    pub(super) logits: usize,
    pub(super) logits_bytes: usize,
    pub(super) dummy: usize,
    pub(super) dummy_bytes: usize,
    pub(super) f16_act: usize,
    pub(super) f16_act_bytes: usize,
    pub(super) f16_out: usize,
    pub(super) f16_out_bytes: usize,
    pub(super) token_in: usize,
    pub(super) token_out: usize,
    pub(super) total_bytes: usize,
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
        let f16_max_dim = cfg
            .hidden_size
            .max(cfg.intermediate_size)
            .max(cfg.num_attention_heads * cfg.head_dim);
        let (f16_act, f16_act_bytes) = alloc(t * f16_max_dim * 2)?;
        let (f16_out, f16_out_bytes) = alloc(t * f16_max_dim.max(cfg.vocab_size) * 2)?;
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
            f16_act,
            f16_act_bytes,
            f16_out,
            f16_out_bytes,
            token_in,
            token_out,
            total_bytes: cursor,
        })
    }
}

pub(super) struct DecodePlan {
    pub(super) table: DispatchTable,
    pub(super) rope_dispatches: Vec<(usize, RopeKvParams)>,
    pub(super) attn_split_dispatches: Vec<(usize, FlashAttnParams)>,
    pub(super) attn_reduce_dispatches: Vec<(usize, FlashAttnParams)>,
    pub(super) run_argmax: bool,
}

/// Zero-allocation single-command-buffer direct-Metal dense transformer engine.
pub struct DirectMetalDecoder {
    pub(super) ctx: Arc<MetalContext>,
    pub(super) config: DirectMetalConfig,
    pub(super) embed_tokens: Arc<DirectWeight>,
    pub(super) layers: Vec<DirectLayerWeights>,
    pub(super) final_norm: MetalBuffer<f32>,
    pub(super) lm_head: Arc<DirectWeight>,
    pub(super) k_caches: Vec<MetalBuffer<u8>>,
    pub(super) v_caches: Vec<MetalBuffer<u8>>,
    pub(super) arena: MetalWorkspaceArena,
    pub(super) scratch: ScratchOffsets,
    pub(super) pipelines: DirectTransformerPipelines,
    pub(super) quant_pipelines: QuantDirectPipelines,
    pub(super) sample_pipelines: OrderedSamplePipelines,
    pub(super) sample_tiles_buf: MetalBuffer<u32>,
    pub(super) sample_step: u64,
    pub(super) decode_plan: Option<DecodePlan>,
    pub(super) decode_replays: u64,
    pub(super) position: usize,
    pub(super) n_splits: usize,
}

impl DirectMetalDecoder {
    /// Construct a new [`DirectMetalDecoder`] from an `F32` embedding buffer.
    pub fn new(
        ctx: Arc<MetalContext>,
        config: DirectMetalConfig,
        embed_tokens: MetalBuffer<f32>,
        layers: Vec<DirectLayerWeights>,
        final_norm: MetalBuffer<f32>,
        lm_head: DirectWeight,
    ) -> Result<Self> {
        let embed_w = Arc::new(DirectWeight::F32 {
            buffer: embed_tokens,
            rows: config.vocab_size,
            cols: config.hidden_size,
        });
        Self::new_with_embed_weight(ctx, config, embed_w, layers, final_norm, Arc::new(lm_head))
    }

    /// Construct a new [`DirectMetalDecoder`] supporting dense or quantized
    /// `embed_tokens` and optionally shared/tied `lm_head`.
    pub fn new_with_embed_weight(
        ctx: Arc<MetalContext>,
        config: DirectMetalConfig,
        embed_tokens: Arc<DirectWeight>,
        layers: Vec<DirectLayerWeights>,
        final_norm: MetalBuffer<f32>,
        lm_head: Arc<DirectWeight>,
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
        let quant_pipelines = QuantDirectPipelines::compile(&ctx)?;
        let sample_pipelines = OrderedSamplePipelines::compile(&ctx)?;
        let sample_tiles_len = config.vocab_size.div_ceil(SAMPLE_TILE_WIDTH) * SAMPLE_MAX_K * 2;
        let sample_tiles_buf =
            MetalBuffer::<u32>::zeros(&ctx, sample_tiles_len.max(16), BufferUsage::Shared)?;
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
            quant_pipelines,
            sample_pipelines,
            sample_tiles_buf,
            sample_step: 0,
            decode_plan: None,
            decode_replays: 0,
            position: 0,
            n_splits,
        })
    }

    /// Borrow the decoder configuration.
    #[inline]
    pub fn config(&self) -> &DirectMetalConfig {
        &self.config
    }

    /// Current cached sequence position.
    #[inline]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Reset KV position and sampling step counter (retaining the pre-baked [`DispatchTable`]).
    pub fn reset(&mut self) {
        self.position = 0;
        self.sample_step = 0;
    }

    /// Reusable workspace arena lifetime stats: `(capacity, peak_used, reset_count)`.
    pub fn arena_stats(&self) -> (usize, usize, u64) {
        (
            self.arena.capacity(),
            self.arena.peak_used(),
            self.arena.reset_count(),
        )
    }

    /// Total steady-state single-token steps executed via pre-baked [`DispatchTable`] replay.
    #[inline]
    pub fn decode_plan_replays(&self) -> u64 {
        self.decode_replays
    }
}
