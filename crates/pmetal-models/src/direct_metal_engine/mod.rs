//! DirectMetal 2.0 zero-allocation Metal 3.1/3.2 transformer engine.
//!
//! Executes dense and MoE transformers (`llama`, `qwen2`, `qwen3`, `qwen3_moe`,
//! `mistral`, `mixtral`, `gemma2`, `gemma3`, `phi3`, `phi4`) directly through
//! `pmetal-metal` with:
//! - **6 dispatches/layer** ultra-fused decode (`v2_multi3` + inline RMSNorm,
//!   SIMD `rope_kv`, single-pass `flash_decode_fused`, `o_proj + residual`,
//!   `v2_swiglu_simt` + inline RMSNorm, `down_proj + residual`) and dynamic
//!   per-`AppleGPUFamily` split-K crossover.
//! - **Zero F32↔F16 cast churn** across `F32`, `F16`, `BF16`, `AffineQuant`,
//!   `Mxfp4`, `Nvfp4`, `Fp8E4m3`, and all 23 raw GGML formats, supporting both
//!   direct-F32 and native-F16 (`QUANT_X_F16`) activation streams.
//! - **M1–M4 `simdgroup_half8x8` tiled MMA** (`16x64` & `64x64` GEMM + fused
//!   `16x64` Gate+Up SwiGLU/GeGLU) for prefill and speculative verification.
//! - **Zero-CPU-sync GPU-indirect MoE** across dense, affine/MXFP4/FP8, and
//!   GGUF experts, plus **TurboQuant 2/3/4-bit rotated KV caches**.
//! - Pre-allocated [`MetalWorkspaceArena`] with telemetry (`arena_active_bytes`,
//!   `arena_retained_bytes`, `scratch_high_water_bytes`), `stop_addr` GPU early
//!   exit, and pre-baked [`DispatchTable`] replay.
//!
//! All Objective-C / Metal / unsafe buffer plumbing stays encapsulated inside
//! `pmetal-metal`; this module is 100% safe Rust.

mod forward;
mod gguf;
pub mod moe;
mod safetensors;
mod sampling;
pub mod turboquant;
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
    DirectActivationDtype, DirectTransformerPipelines, DirectTuningTable, DirectV2Pipelines,
    FlashAttnParams, KvCacheDtype, OrderedSamplePipelines, QuantDirectPipelines, RopeKvParams,
    SAMPLE_MAX_K, SAMPLE_TILE_WIDTH,
};

pub use moe::{DirectDenseMlpWeights, DirectExpertWeight, DirectMlpWeights, DirectMoeWeights};
pub use sampling::DirectSampleConfig;
pub use turboquant::DirectTurboQuantTables;
pub use weights::{DirectLayerWeights, DirectWeight};

/// Configuration for [`DirectMetalDecoder`].
#[derive(Debug, Clone)]
pub struct DirectMetalConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model hidden dimension (`D`).
    pub hidden_size: usize,
    /// Intermediate MLP dimension (dense layers).
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA when `< num_attention_heads`).
    pub num_key_value_heads: usize,
    /// Dimension per head (`<= 256`).
    pub head_dim: usize,
    /// Rotary embedding dimension (`0` or `head_dim` = full RoPE; `< head_dim` for Phi3/4 partial RoPE).
    pub rotary_dim: usize,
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
    /// Storage format for K/V cache buffers (`F32`, `F16`, `Q8_0`, `Q4_0`, `TurboQuant{2,3,4}`).
    pub kv_dtype: KvCacheDtype,
    /// Optional default sliding window attention size (`0` = full causal).
    pub sliding_window: usize,
    /// Optional attention logit softcap (`0.0` = disabled).
    pub attn_softcap: f32,
    /// Optional attention QK dot scale override (`<= 0.0` uses `1 / sqrt(head_dim)`).
    pub attn_scale_override: f32,
    /// Optional embedding multiplier (`<= 0.0` or `1.0` = no scaling; Gemma uses `sqrt(hidden_size)`).
    pub embed_scale: f32,
    /// Optional final LM-head logit softcap (`<= 0.0` = disabled; Gemma2 uses `30.0`).
    pub final_logit_softcap: f32,
    /// Optional SwiGLU activation clamp (`0.0` = disabled).
    pub swiglu_limit: f32,
    /// Use tanh-approximated GeGLU (`gelu_tanh(gate) * up`) instead of SwiGLU (Gemma2/3).
    pub use_gelu_mlp: bool,
    /// Inter-layer activation precision (`F32` default or native `F16` via `QUANT_X_F16`).
    pub activation_dtype: DirectActivationDtype,
}

impl DirectMetalConfig {
    /// Effective rotary dimension (`head_dim` when `rotary_dim == 0`).
    #[inline]
    pub fn effective_rotary_dim(&self) -> usize {
        if self.rotary_dim == 0 {
            self.head_dim
        } else {
            self.rotary_dim
        }
    }

    /// Effective attention scale (`attn_scale_override` if positive, else `1 / sqrt(head_dim)`).
    #[inline]
    pub fn effective_attn_scale(&self) -> f32 {
        if self.attn_scale_override > 0.0 {
            self.attn_scale_override
        } else {
            (self.head_dim as f32).sqrt().recip()
        }
    }

    /// Effective embedding scale (`1.0` when unset).
    #[inline]
    pub fn effective_embed_scale(&self) -> f32 {
        if self.embed_scale > 0.0 {
            self.embed_scale
        } else {
            1.0
        }
    }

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
        let rd = self.effective_rotary_dim();
        if rd > self.head_dim || !rd.is_multiple_of(2) {
            return Err(MetalError::InvalidConfig(format!(
                "rotary_dim ({rd}) must be an even integer <= head_dim ({})",
                self.head_dim
            )));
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
    pub(super) normed: usize,
    pub(super) normed_bytes: usize,
    // Strictly consecutive so `v2_multi3` binds `[q_raw .. v_raw + v_raw_bytes]` as ONE tight range.
    pub(super) q_raw: usize,
    pub(super) k_raw: usize,
    pub(super) v_raw: usize,
    pub(super) v_raw_bytes: usize,
    pub(super) q_rot: usize,
    pub(super) attn_out: usize,
    pub(super) proj_out: usize,
    pub(super) residual: usize,
    pub(super) gate: usize,
    pub(super) up: usize,
    pub(super) swiglu_out: usize,
    pub(super) partial_o: usize,
    pub(super) partial_o_bytes: usize,
    pub(super) partial_m: usize,
    pub(super) partial_m_bytes: usize,
    pub(super) partial_l: usize,
    pub(super) partial_l_bytes: usize,
    pub(super) logits: usize,
    pub(super) dummy: usize,
    pub(super) dummy_bytes: usize,
    pub(super) f16_act: usize,
    pub(super) f16_act_bytes: usize,
    pub(super) f16_out: usize,
    pub(super) f16_out_bytes: usize,
    // Optional MoE scratch (zero-sized unless model contains MoE layers).
    pub(super) moe_router_logits: usize,
    pub(super) moe_expert_ids: usize,
    pub(super) moe_expert_wts: usize,
    pub(super) moe_mid: usize,
    pub(super) moe_gguf_gate: usize,
    pub(super) moe_gguf_up: usize,
    pub(super) moe_gguf_down: usize,
    pub(super) moe_shared_out: usize,
    // Control region starts at `token_in` (Gate 6 poisons `[0..token_in]` + `token_out`).
    pub(super) token_in: usize,
    pub(super) token_out: usize,
    pub(super) stop_flag: usize,
    pub(super) total_bytes: usize,
}

impl ScratchOffsets {
    fn compute(
        cfg: &DirectMetalConfig,
        layers: &[DirectLayerWeights],
        max_splits: usize,
    ) -> Result<Self> {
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

        let mut max_experts = 0usize;
        let mut max_topk = 0usize;
        let mut max_moe_inter = 0usize;
        let mut has_gguf_moe = false;
        let mut has_shared_expert = false;
        let mut max_shared_inter = 0usize;
        for l in layers {
            if let DirectMlpWeights::Moe(m) = &l.mlp {
                max_experts = max_experts.max(m.num_experts);
                max_topk = max_topk.max(m.top_k);
                max_moe_inter = max_moe_inter.max(m.moe_intermediate_size);
                if matches!(m.gate_exps, DirectExpertWeight::Gguf { .. }) {
                    has_gguf_moe = true;
                }
                if let Some(se) = &m.shared_expert {
                    has_shared_expert = true;
                    max_shared_inter = max_shared_inter.max(se.gate_proj.rows());
                }
            }
        }
        let max_dense_inter = cfg.intermediate_size.max(max_shared_inter);

        let (hidden, _) = alloc(t * cfg.hidden_size * 4)?;
        let (normed, normed_bytes) = alloc(t * cfg.hidden_size * 4)?;
        // Contiguous Q, K, V raw scratch region for single-dispatch `v2_multi3`.
        let (q_raw, _) = alloc(t * q_dim * 4)?;
        let (k_raw, _) = alloc(t * kv_dim * 4)?;
        let (v_raw, v_raw_bytes) = alloc(t * kv_dim * 4)?;
        let (q_rot, _) = alloc(t * q_dim * 4)?;
        let (attn_out, _) = alloc(t * q_dim * 4)?;
        let (proj_out, _) = alloc(t * cfg.hidden_size * 4)?;
        let (residual, _) = alloc(t * cfg.hidden_size * 4)?;
        let (gate, _) = alloc(t * max_dense_inter * 4)?;
        let (up, _) = alloc(t * max_dense_inter * 4)?;
        let (swiglu_out, _) = alloc(t * max_dense_inter * 4)?;
        let ml = cfg.num_attention_heads * max_splits.max(1);
        let (partial_o, partial_o_bytes) = alloc(ml * cfg.head_dim * 4)?;
        let (partial_m, partial_m_bytes) = alloc(ml * 4)?;
        let (partial_l, partial_l_bytes) = alloc(ml * 4)?;
        let (logits, _) = alloc(t * cfg.vocab_size * 4)?;
        let (dummy, dummy_bytes) = alloc(cfg.num_attention_heads.max(16) * 4)?;
        let f16_max_dim = cfg
            .hidden_size
            .max(max_dense_inter)
            .max(cfg.num_attention_heads * cfg.head_dim);
        let (f16_act, f16_act_bytes) = alloc(t * f16_max_dim * 2)?;
        let (f16_out, f16_out_bytes) = alloc(t * f16_max_dim.max(cfg.vocab_size) * 2)?;

        let (moe_router_logits, _) = if max_experts > 0 {
            alloc(t * max_experts * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_expert_ids, _) = if max_topk > 0 {
            alloc(t * max_topk * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_expert_wts, _) = if max_topk > 0 {
            alloc(t * max_topk * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_mid, _) = if max_topk > 0 && max_moe_inter > 0 {
            alloc(t * max_topk * max_moe_inter * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_gguf_gate, _) = if has_gguf_moe {
            alloc(t * max_topk * max_moe_inter * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_gguf_up, _) = if has_gguf_moe {
            alloc(t * max_topk * max_moe_inter * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_gguf_down, _) = if has_gguf_moe {
            alloc(t * max_topk * cfg.hidden_size * 4)?
        } else {
            (dummy, dummy_bytes)
        };
        let (moe_shared_out, _) = if has_shared_expert {
            alloc(t * cfg.hidden_size * 4)?
        } else {
            (dummy, dummy_bytes)
        };

        let (token_in, _) = alloc(t * 4)?;
        let (token_out, _) = alloc(16)?;
        let (stop_flag, _) = alloc(16)?;

        Ok(Self {
            hidden,
            normed,
            normed_bytes,
            q_raw,
            k_raw,
            v_raw,
            v_raw_bytes,
            q_rot,
            attn_out,
            proj_out,
            residual,
            gate,
            up,
            swiglu_out,
            partial_o,
            partial_o_bytes,
            partial_m,
            partial_m_bytes,
            partial_l,
            partial_l_bytes,
            logits,
            dummy,
            dummy_bytes,
            f16_act,
            f16_act_bytes,
            f16_out,
            f16_out_bytes,
            moe_router_logits,
            moe_expert_ids,
            moe_expert_wts,
            moe_mid,
            moe_gguf_gate,
            moe_gguf_up,
            moe_gguf_down,
            moe_shared_out,
            token_in,
            token_out,
            stop_flag,
            total_bytes: cursor,
        })
    }

    /// Estimate the live byte footprint touched during a forward pass of `seq_len` tokens
    /// with `active_splits` FlashAttention partitions (for serving telemetry).
    pub(super) fn live_bytes_for_step(
        &self,
        cfg: &DirectMetalConfig,
        seq_len: usize,
        active_splits: usize,
    ) -> usize {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let elem = cfg.activation_dtype.elem_bytes();
        let mut bytes = 0usize;
        // Hidden + residual + normed + proj_out
        bytes += seq_len * cfg.hidden_size * elem * 4;
        // Q/K/V + Q_rot + attn_out (always F32)
        bytes += seq_len * (q_dim * 3 + kv_dim * 2) * 4;
        // MLP scratch
        bytes += seq_len * cfg.intermediate_size * elem * 3;
        // Split-K partials (0 when fused single-pass!)
        if active_splits > 1 {
            bytes += cfg.num_attention_heads * active_splits * (cfg.head_dim + 2) * 4;
        }
        // Logits + control slots
        bytes += seq_len * cfg.vocab_size * 4 + 512;
        bytes.min(self.total_bytes)
    }
}

/// Optional F16 mirrors of 1D RMSNorm vectors used only when `activation_dtype == F16`.
pub(super) struct LayerNormsF16 {
    pub(super) input_norm: MetalBuffer<u16>,
    pub(super) post_attn_norm: MetalBuffer<u16>,
    pub(super) pre_feedforward_norm: Option<MetalBuffer<u16>>,
    pub(super) post_feedforward_norm: Option<MetalBuffer<u16>>,
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased <= 0 {
        sign
    } else if unbiased >= 31 {
        sign | 0x7c00
    } else {
        // Round to nearest even
        let round_bit = 1u32 << 12;
        let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
        let m10 = rounded >> 13;
        if m10 >= 0x0400 {
            sign | (((unbiased + 1) as u16) << 10)
        } else {
            sign | ((unbiased as u16) << 10) | (m10 as u16)
        }
    }
}

fn upload_norm_f16(ctx: &MetalContext, src: &MetalBuffer<f32>) -> Result<MetalBuffer<u16>> {
    let vals = src.to_vec()?;
    let halfs: Vec<u16> = vals.into_iter().map(f32_to_f16_bits).collect();
    MetalBuffer::from_slice(ctx, &halfs, BufferUsage::GpuReadOnly)
}

pub(super) struct DecodePlan {
    pub(super) table: DispatchTable,
    pub(super) rope_dispatches: Vec<(usize, usize, RopeKvParams)>,
    pub(super) attn_fused_dispatches: Vec<(usize, usize, FlashAttnParams)>,
    pub(super) attn_split_dispatches: Vec<(usize, usize, FlashAttnParams)>,
    pub(super) attn_reduce_dispatches: Vec<(usize, usize, FlashAttnParams)>,
    pub(super) active_n_splits: usize,
    pub(super) run_argmax: bool,
}

/// Zero-allocation single-command-buffer DirectMetal 2.0 transformer engine.
pub struct DirectMetalDecoder {
    pub(super) ctx: Arc<MetalContext>,
    pub(super) config: DirectMetalConfig,
    pub(super) embed_tokens: Arc<DirectWeight>,
    pub(super) layers: Vec<DirectLayerWeights>,
    pub(super) final_norm: MetalBuffer<f32>,
    pub(super) layers_f16: Option<Vec<LayerNormsF16>>,
    pub(super) final_norm_f16: Option<MetalBuffer<u16>>,
    pub(super) lm_head: Arc<DirectWeight>,
    pub(super) k_caches: Vec<MetalBuffer<u8>>,
    pub(super) v_caches: Vec<MetalBuffer<u8>>,
    pub(super) turboquant: Option<DirectTurboQuantTables>,
    pub(super) arena: MetalWorkspaceArena,
    pub(super) scratch: ScratchOffsets,
    pub(super) pipelines: DirectTransformerPipelines,
    pub(super) quant_pipelines: QuantDirectPipelines,
    pub(super) v2_pipelines: DirectV2Pipelines,
    pub(super) sample_pipelines: OrderedSamplePipelines,
    pub(super) sample_tiles_buf: MetalBuffer<u32>,
    pub(super) sample_step: u64,
    pub(super) decode_plan: Option<DecodePlan>,
    pub(super) decode_replays: u64,
    pub(super) position: usize,
    pub(super) max_splits: usize,
    pub(super) stop_flag_gpu_addr: u64,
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

    /// Construct a new [`DirectMetalDecoder`] supporting dense, quantized, or MoE
    /// layers, quantized `embed_tokens`, tied `lm_head`, and TurboQuant KV caches.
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
        for l in &layers {
            if let DirectMlpWeights::Moe(m) = &l.mlp {
                m.validate(config.hidden_size)?;
            }
        }

        let v2_pipelines =
            DirectV2Pipelines::compile(&ctx, config.kv_dtype, config.activation_dtype)?;
        let turboquant = DirectTurboQuantTables::maybe_new(&ctx, config.kv_dtype, config.head_dim)?;
        let max_splits = v2_pipelines
            .tuning()
            .max_decode_splits(config.num_attention_heads, config.max_seq_len)
            .max(4);
        let scratch = ScratchOffsets::compute(&config, &layers, max_splits)?;
        let arena = MetalWorkspaceArena::new(&ctx, scratch.total_bytes, BufferUsage::Shared)?;
        // Initialize resident GPU stop flag to 0 (not stopped).
        arena.write_slice_at(scratch.stop_flag, &[0u32])?;
        let stop_flag_gpu_addr = arena.gpu_address_at(scratch.stop_flag);

        let (layers_f16, final_norm_f16) = if config.activation_dtype.is_f16() {
            let mut lf16 = Vec::with_capacity(layers.len());
            for l in &layers {
                lf16.push(LayerNormsF16 {
                    input_norm: upload_norm_f16(&ctx, &l.input_norm)?,
                    post_attn_norm: upload_norm_f16(&ctx, &l.post_attn_norm)?,
                    pre_feedforward_norm: l
                        .pre_feedforward_norm
                        .as_ref()
                        .map(|b| upload_norm_f16(&ctx, b))
                        .transpose()?,
                    post_feedforward_norm: l
                        .post_feedforward_norm
                        .as_ref()
                        .map(|b| upload_norm_f16(&ctx, b))
                        .transpose()?,
                });
            }
            (Some(lf16), Some(upload_norm_f16(&ctx, &final_norm)?))
        } else {
            (None, None)
        };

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
        // Standard pipelines compile for legacy/non-TQ KV kernels; use F32 slot for TQ since
        // TurboQuant dispatches go through `v2_pipelines`.
        let legacy_kv_dtype = if config.kv_dtype.turboquant_bits().is_some() {
            KvCacheDtype::F32
        } else {
            config.kv_dtype
        };
        let pipelines = DirectTransformerPipelines::compile(&ctx, legacy_kv_dtype)?;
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
            layers_f16,
            final_norm_f16,
            lm_head,
            k_caches,
            v_caches,
            turboquant,
            arena,
            scratch,
            pipelines,
            quant_pipelines,
            v2_pipelines,
            sample_pipelines,
            sample_tiles_buf,
            sample_step: 0,
            decode_plan: None,
            decode_replays: 0,
            position: 0,
            max_splits,
            stop_flag_gpu_addr,
        })
    }

    /// Borrow the decoder configuration.
    #[inline]
    pub fn config(&self) -> &DirectMetalConfig {
        &self.config
    }

    /// Borrow the active per-`AppleGPUFamily` dispatch tuning table.
    #[inline]
    pub fn tuning(&self) -> &DirectTuningTable {
        self.v2_pipelines.tuning()
    }

    /// Borrow the TurboQuant codebook & signed-FWHT tables if active.
    #[inline]
    pub fn turboquant_tables(&self) -> Option<&DirectTurboQuantTables> {
        self.turboquant.as_ref()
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

    /// Live scratch bytes active for the most recent forward submission.
    #[inline]
    pub fn arena_active_bytes(&self) -> usize {
        self.arena.arena_active_bytes()
    }

    /// Total retained backing GPU workspace arena capacity in bytes.
    #[inline]
    pub fn arena_retained_bytes(&self) -> usize {
        self.arena.arena_retained_bytes()
    }

    /// Lifetime high-water mark of scratch bytes observed on this decoder's arena.
    #[inline]
    pub fn scratch_high_water_bytes(&self) -> usize {
        self.arena.scratch_high_water_bytes()
    }

    /// Set or clear the resident GPU early-exit stop flag (`stop_addr`).
    /// When set to `true`, all DirectMetal 2.0 compute kernels short-circuit on entry.
    pub fn set_stop_flag(&mut self, stop: bool) -> Result<()> {
        self.arena
            .write_slice_at(self.scratch.stop_flag, &[u32::from(stop)])
    }

    /// GPU virtual address of the resident early-exit stop flag inside the arena.
    #[inline]
    pub fn stop_flag_gpu_address(&self) -> u64 {
        self.stop_flag_gpu_addr
    }

    /// Total steady-state single-token steps executed via pre-baked [`DispatchTable`] replay.
    #[inline]
    pub fn decode_plan_replays(&self) -> u64 {
        self.decode_replays
    }

    /// Number of compute dispatches recorded in the active pre-baked decode [`DispatchTable`].
    #[inline]
    pub fn decode_plan_dispatch_count(&self) -> Option<usize> {
        self.decode_plan.as_ref().map(|p| p.table.len())
    }

    /// Read back raw K and V cache bytes for `layer` (for Gate 6 bit-exact verification).
    pub fn read_kv_cache_bytes(&self, layer: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        let k = self
            .k_caches
            .get(layer)
            .ok_or_else(|| MetalError::InvalidConfig(format!("invalid layer index {layer}")))?
            .to_vec()?;
        let v = self.v_caches[layer].to_vec()?;
        Ok((k, v))
    }

    /// Clear all K/V cache backing memory to zero (used by Gate 6 parity harnesses).
    pub fn clear_kv_caches(&mut self) -> Result<()> {
        for (k, v) in self.k_caches.iter_mut().zip(self.v_caches.iter_mut()) {
            let zeros = vec![0u8; k.len()];
            k.copy_from_slice(&zeros)?;
            v.copy_from_slice(&zeros)?;
        }
        Ok(())
    }
}
