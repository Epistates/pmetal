//! Shared serial GQA / MHA attention forward pass and projection builders.
//!
//! Centralises the `Q/K/V proj → reshape → optional QK-norm → transpose →
//! RoPE → optional compressed-KV fast path → KV cache update → windowed mask →
//! fused SDPA → output projection` pipeline shared across all dense transformer
//! architectures.

use crate::common::local_attention::windowed_mask;
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::distributed::Group;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, RopePositions, fused_sdpa, is_training, rope,
    rope_embedding,
};
use pmetal_runtime::rope::RotaryEmbedding;
use std::sync::Arc;

/// Construct `(q_proj, k_proj, v_proj, o_proj)` linear projections for a GQA
/// attention layer.
pub fn build_gqa_projections(
    hidden_size: i32,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    qkv_bias: bool,
    o_bias: bool,
) -> Result<(nn::Linear, nn::Linear, nn::Linear, nn::Linear), Exception> {
    let q_proj = nn::LinearBuilder::new(hidden_size, n_heads * head_dim)
        .bias(qkv_bias)
        .build()?;
    let k_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
        .bias(qkv_bias)
        .build()?;
    let v_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
        .bias(qkv_bias)
        .build()?;
    let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden_size)
        .bias(o_bias)
        .build()?;
    Ok((q_proj, k_proj, v_proj, o_proj))
}

/// How queries and keys are rotated in [`gqa_sdpa_forward`].
#[derive(Clone, Copy)]
pub enum RopeMode<'a> {
    /// No rotary position embedding (NoPE layer).
    None,
    /// Full [`RotaryEmbedding`] (supports scalar, linear, NTK, YaRN, LongRoPE,
    /// Llama 3 bands, proportional, traditional/split-half).
    Embedding(&'a RotaryEmbedding),
    /// Multimodal 3-axis M-RoPE (`positions` `[3, L]`, interleaved for
    /// Qwen3-VL or chunked for Qwen2-VL/2.5-VL), falling back to standard
    /// [`RotaryEmbedding`] for `[L]` or offset decoding.
    MRope {
        rope: &'a RotaryEmbedding,
        section: [usize; 3],
        interleaved: bool,
    },
    /// Scalar plain RoPE with explicit `(dims, base, scale, traditional)`.
    Plain {
        dims: i32,
        base: f32,
        scale: f32,
        traditional: bool,
    },
}

/// Static parameters for a single GQA attention layer forward pass.
#[derive(Clone, Copy)]
pub struct GqaAttnParams<'a> {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope: RopeMode<'a>,
    /// Effective sliding-window size for this layer (`None` = full causal).
    pub sliding_window: Option<i32>,
    /// Optional attention logit softcap (Gemma 2).
    pub logit_softcap: Option<f32>,
    /// Whether `KVCache::try_compressed_attention` may run when `mask.is_none()`.
    pub allow_compressed: bool,
    /// Whether to skip `try_compressed_attention` while `is_training()` is true.
    pub skip_compressed_in_training: bool,
    /// Whether to intersect a caller-supplied mask with `sliding_window` via
    /// [`windowed_mask`].
    pub apply_windowed_mask: bool,
}

/// Shared serial GQA attention forward pass.
///
/// `qk_norm` receives `(queries, keys)` in `[B, L, heads, head_dim]` layout
/// (before the `[0, 2, 1, 3]` transpose and before RoPE), allowing Qwen3's
/// `nn::RmsNorm`, Cohere's per-head `HeadLayerNorm`, and Gemma 3's
/// `GemmaRmsNorm` to plug in with zero per-arch duplication.
#[allow(clippy::too_many_arguments)]
pub fn gqa_sdpa_forward<F>(
    x: &Array,
    q_proj: &mut nn::Linear,
    k_proj: &mut nn::Linear,
    v_proj: &mut nn::Linear,
    o_proj: &mut nn::Linear,
    params: GqaAttnParams<'_>,
    mask: Option<&Array>,
    mut cache: Option<(&mut KVCache, usize)>,
    positions: Option<&Array>,
    mut qk_norm: F,
) -> Result<Array, Exception>
where
    F: FnMut(Array, Array) -> Result<(Array, Array), Exception>,
{
    let shape = x.shape();
    let batch = shape[0];
    let seq_len = shape[1];

    let queries = Module::forward(q_proj, x)?;
    let keys = Module::forward(k_proj, x)?;
    let values = Module::forward(v_proj, x)?;

    let queries = queries.reshape(&[batch, seq_len, params.n_heads, params.head_dim]);
    let keys = keys.reshape(&[batch, seq_len, params.n_kv_heads, params.head_dim]);
    let values = values.reshape(&[batch, seq_len, params.n_kv_heads, params.head_dim]);

    let (queries, keys) = qk_norm(queries, keys)?;

    let queries = queries.transpose_axes(&[0, 2, 1, 3]);
    let keys = keys.transpose_axes(&[0, 2, 1, 3]);
    let values = values.transpose_axes(&[0, 2, 1, 3]);

    let (queries, keys) = match params.rope {
        RopeMode::None => (queries, keys),
        RopeMode::Embedding(rotary) => {
            let rope_positions = RopePositions::resolve(
                positions,
                cache
                    .as_ref()
                    .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
            );
            (
                rope_embedding(&queries, rope_positions, rotary),
                rope_embedding(&keys, rope_positions, rotary),
            )
        }
        RopeMode::MRope {
            rope: rotary,
            section,
            interleaved,
        } => {
            let offset = cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer));
            rotate_qk_with_mrope(
                &queries,
                &keys,
                positions,
                offset,
                rotary,
                section,
                interleaved,
            )
        }
        RopeMode::Plain {
            dims,
            base,
            scale,
            traditional,
        } => {
            let rope_positions = RopePositions::resolve(
                positions,
                cache
                    .as_ref()
                    .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
            );
            (
                rope(&queries, rope_positions, dims, traditional, base, scale)?,
                rope(&keys, rope_positions, dims, traditional, base, scale)?,
            )
        }
    };

    let mask_type = if mask.is_some() {
        AttentionMaskType::None
    } else if let Some(window) = params.sliding_window {
        AttentionMaskType::SlidingWindow(window)
    } else {
        AttentionMaskType::Causal
    };

    let mut attn_config =
        FusedAttentionConfig::new(params.n_heads, params.n_kv_heads, params.head_dim)
            .with_scale(params.scale)
            .with_mask_type(mask_type);
    if let Some(cap) = params.logit_softcap {
        attn_config = attn_config.with_logit_softcapping(cap);
    }

    let can_compress = params.allow_compressed
        && mask.is_none()
        && (!params.skip_compressed_in_training || !is_training());
    if can_compress {
        if let Some((cache_ref, layer_idx)) = cache.as_mut() {
            if let Some(output) = (*cache_ref).try_compressed_attention(
                *layer_idx,
                &queries,
                &keys,
                &values,
                &attn_config,
            )? {
                let output = output
                    .transpose_axes(&[0, 2, 1, 3])
                    .reshape(&[batch, seq_len, -1]);
                return Module::forward(o_proj, &output);
            }
        }
    }

    if mask.is_none()
        && let Some((cache_ref, layer_idx)) = cache.as_mut()
        && let Some(output) = (*cache_ref).try_two_segment_attention(
            *layer_idx,
            &queries,
            &keys,
            &values,
            &attn_config,
            mask,
        )?
    {
        let output = output
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, -1]);
        return Module::forward(o_proj, &output);
    }

    let (keys, values, cache_mask) = if let Some((cache, layer_idx)) = cache {
        let (k, v) = cache.update_and_fetch(layer_idx, &keys, &values)?;
        let wmask = if mask.is_none() {
            cache.window_mask(layer_idx, seq_len as usize)
        } else {
            None
        };
        (k, v, wmask)
    } else {
        (keys, values, None)
    };

    let windowed = if let Some(wmask) = cache_mask {
        Some(wmask)
    } else if params.apply_windowed_mask {
        windowed_mask(mask, params.sliding_window, seq_len, keys.dim(2))?
    } else {
        None
    };
    let effective_mask = windowed.as_ref().or(mask);

    let output = fused_sdpa(&queries, &keys, &values, &attn_config, effective_mask)?;
    let output = output
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[batch, seq_len, -1]);
    Module::forward(o_proj, &output)
}

/// Validate read-only whether a GQA/MHA attention block can shard cleanly.
#[allow(clippy::too_many_arguments)]
pub fn validate_gqa_projections(
    rank: i32,
    world_size: i32,
    q_proj: &nn::Linear,
    k_proj: &nn::Linear,
    v_proj: Option<&nn::Linear>,
    o_proj: &nn::Linear,
    n_heads: i32,
    n_kv_heads: i32,
) -> Result<(), Exception> {
    let world = world_size.max(1);
    if n_heads % world != 0 || n_kv_heads % world != 0 {
        return Err(Exception::custom(format!(
            "tensor-parallel world size {world} must divide n_heads ({n_heads}) and n_kv_heads ({n_kv_heads})"
        )));
    }
    q_proj.validate_shard_column(rank, world_size)?;
    k_proj.validate_shard_column(rank, world_size)?;
    if let Some(v) = v_proj {
        v.validate_shard_column(rank, world_size)?;
    }
    o_proj.validate_shard_row(rank, world_size)?;
    Ok(())
}

/// Shard a GQA/MHA attention block for Megatron-style tensor parallelism:
/// `q_proj`, `k_proj`, and optional `v_proj` column-wise, `o_proj` row-wise
/// (with an all-reduce), dividing `n_heads` and `n_kv_heads` by `group.size()`.
pub fn shard_gqa_projections(
    group: Arc<Group>,
    q_proj: &mut nn::Linear,
    k_proj: &mut nn::Linear,
    v_proj: Option<&mut nn::Linear>,
    o_proj: &mut nn::Linear,
    n_heads: &mut i32,
    n_kv_heads: &mut i32,
) -> Result<(), Exception> {
    let world_size = group.size().max(1);
    if *n_heads % world_size != 0 || *n_kv_heads % world_size != 0 {
        return Err(Exception::custom(format!(
            "tensor-parallel world size {world_size} must divide n_heads ({}) and n_kv_heads ({})",
            *n_heads, *n_kv_heads
        )));
    }
    q_proj.shard_column(group.clone())?;
    k_proj.shard_column(group.clone())?;
    if let Some(v) = v_proj {
        v.shard_column(group.clone())?;
    }
    o_proj.shard_row(group)?;
    *n_heads /= world_size;
    *n_kv_heads /= world_size;
    Ok(())
}

/// Rotate queries and keys (`[B, heads, L, head_dim]`) with either 3-D multimodal
/// M-RoPE (`positions` `[3, L]`) or ordinary 1-D rotary embeddings.
pub fn rotate_qk_with_mrope(
    queries: &Array,
    keys: &Array,
    positions: Option<&Array>,
    offset: i32,
    rotary: &RotaryEmbedding,
    section: [usize; 3],
    interleaved: bool,
) -> (Array, Array) {
    if let Some(pos) = positions.filter(|p| p.ndim() == 2 && p.dim(0) == 3) {
        let tables = pmetal_runtime::qwen3_native::mrope::MropeTables::new_with_layout(
            pos,
            rotary,
            section,
            interleaved,
        );
        return (tables.apply(queries), tables.apply(keys));
    }
    let rope_positions = RopePositions::resolve(positions, offset);
    (
        rope_embedding(queries, rope_positions, rotary),
        rope_embedding(keys, rope_positions, rotary),
    )
}

/// Extract `(mrope_section, interleaved)` from HF `rope_scaling` / `rope_parameters` JSON.
pub fn parse_mrope_section(
    rope_scaling: Option<&serde_json::Value>,
    rope_parameters: Option<&serde_json::Value>,
) -> Option<([usize; 3], bool)> {
    let dict = rope_scaling.or(rope_parameters)?;
    let arr = dict.get("mrope_section")?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let section = [
        arr[0].as_u64()? as usize,
        arr[1].as_u64()? as usize,
        arr[2].as_u64()? as usize,
    ];
    let interleaved = dict
        .get("mrope_interleaved")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    Some((section, interleaved))
}
