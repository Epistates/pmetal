//! Shared serial GQA / MHA attention forward pass and projection builders.
//!
//! Centralises the `Q/K/V proj → reshape → optional QK-norm → transpose →
//! RoPE → optional compressed-KV fast path → KV cache update → windowed mask →
//! fused SDPA → output projection` pipeline shared across all dense transformer
//! architectures.

use crate::common::local_attention::windowed_mask;
use crate::common::norm::build_rms_norm_pair;
use crate::impl_attention_module;
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::distributed::Group;
use pmetal_runtime::impl_module_params;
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
    cache: Option<(&mut KVCache, usize)>,
    positions: Option<&Array>,
    qk_norm: F,
) -> Result<Array, Exception>
where
    F: FnMut(Array, Array) -> Result<(Array, Array), Exception>,
{
    gqa_sdpa_with_output(
        x,
        q_proj,
        k_proj,
        v_proj,
        params,
        mask,
        cache,
        positions,
        qk_norm,
        |output| Module::forward(o_proj, output),
    )
}

/// Apply the architecture's output transform on every attention backend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_sdpa_with_output<F>(
    x: &Array,
    q_proj: &mut nn::Linear,
    k_proj: &mut nn::Linear,
    v_proj: &mut nn::Linear,
    params: GqaAttnParams<'_>,
    mask: Option<&Array>,
    mut cache: Option<(&mut KVCache, usize)>,
    positions: Option<&Array>,
    mut qk_norm: F,
    mut project: impl FnMut(&Array) -> Result<Array, Exception>,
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
                return project(&output);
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
        return project(&output);
    }

    let (keys, values, cache_mask) = if let Some((cache, layer_idx)) = cache {
        let (k, v) = cache.update_and_fetch(layer_idx, &keys, &values)?;
        // A matching contiguous cache already returns the reachable keys.
        // Let SDPA apply the local band without building a second dense mask.
        let same_window = params.sliding_window.is_some_and(|size| {
            cache.config().sliding_window_for(layer_idx) == Some(size as usize)
        });
        let wmask = if mask.is_none() && !same_window {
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
    project(&output)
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
        let tables = pmetal_native_models::qwen3_native::mrope::MropeTables::new_with_layout(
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

/// Declarative builder configuration for [`GqaAttention`].
#[derive(Debug, Clone)]
pub struct GqaAttentionConfig {
    /// Model hidden dimension.
    pub hidden_size: i32,
    /// Number of query attention heads.
    pub n_heads: i32,
    /// Number of key/value attention heads.
    pub n_kv_heads: i32,
    /// Per-head dimension.
    pub head_dim: i32,
    /// Optional explicit attention scale (defaults to `head_dim.sqrt().recip()`).
    pub scale: Option<f32>,
    /// Whether `q_proj`, `k_proj`, and `v_proj` carry additive biases.
    pub qkv_bias: bool,
    /// Whether `o_proj` carries an additive bias.
    pub o_bias: bool,
    /// Optional epsilon enabling per-head RMSNorm (`q_norm`, `k_norm`) before RoPE.
    pub qk_norm_eps: Option<f32>,
    /// Optional sliding window size (`None` = full causal attention).
    pub sliding_window: Option<i32>,
    /// Whether `KVCache::try_compressed_attention` may run when `mask.is_none()`.
    pub allow_compressed: bool,
    /// Whether to skip `try_compressed_attention` while `is_training()` is true.
    pub skip_compressed_in_training: bool,
    /// Whether to intersect a caller-supplied mask with `sliding_window`.
    pub apply_windowed_mask: bool,
    /// Optional 3-D multimodal M-RoPE `(section, interleaved)`.
    pub mrope: Option<([usize; 3], bool)>,
}

impl GqaAttentionConfig {
    /// Start a standard bias-free, full-causal GQA attention configuration.
    pub const fn new(hidden_size: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32) -> Self {
        Self {
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: None,
            qkv_bias: false,
            o_bias: false,
            qk_norm_eps: None,
            sliding_window: None,
            allow_compressed: false,
            skip_compressed_in_training: false,
            apply_windowed_mask: false,
            mrope: None,
        }
    }

    /// Enable or disable Q/K/V projection biases.
    #[must_use]
    pub const fn with_qkv_bias(mut self, bias: bool) -> Self {
        self.qkv_bias = bias;
        self
    }

    /// Enable or disable output projection bias.
    #[must_use]
    pub const fn with_o_bias(mut self, bias: bool) -> Self {
        self.o_bias = bias;
        self
    }

    /// Enable per-head Q/K RMSNorm before RoPE when `enabled` is `true`.
    #[must_use]
    pub const fn with_qk_norm(mut self, enabled: bool, eps: f32) -> Self {
        self.qk_norm_eps = if enabled { Some(eps) } else { None };
        self
    }

    /// Configure an optional sliding window and whether caller masks are clipped to it.
    #[must_use]
    pub const fn with_sliding_window(
        mut self,
        sliding_window: Option<i32>,
        apply_windowed_mask: bool,
    ) -> Self {
        self.sliding_window = sliding_window;
        self.apply_windowed_mask = apply_windowed_mask;
        self
    }

    /// Configure compressed-KV fast-path eligibility.
    #[must_use]
    pub const fn with_compressed_kv(
        mut self,
        allow_compressed: bool,
        skip_in_training: bool,
    ) -> Self {
        self.allow_compressed = allow_compressed;
        self.skip_compressed_in_training = skip_in_training;
        self
    }

    /// Configure optional multimodal 3-axis M-RoPE.
    #[must_use]
    pub const fn with_mrope(mut self, mrope: Option<([usize; 3], bool)>) -> Self {
        self.mrope = mrope;
        self
    }

    /// Build the [`GqaAttention`] module with the supplied [`RotaryEmbedding`].
    pub fn build(self, rotary: RotaryEmbedding) -> Result<GqaAttention, Exception> {
        GqaAttention::new(self, rotary)
    }
}

/// Reusable standard grouped-query attention block (`q_proj`, `k_proj`,
/// `v_proj`, `o_proj`, optional per-head `q_norm` / `k_norm`, and RoPE).
///
/// Emits exact HuggingFace parameter paths (`q_proj`, `k_proj`, `v_proj`,
/// `o_proj`, and `q_norm` / `k_norm` only when enabled) with zero runtime
/// indirection compared to hand-written per-architecture structs.
#[derive(Debug, Clone)]
pub struct GqaAttention {
    /// Number of query heads.
    pub n_heads: i32,
    /// Number of key/value heads.
    pub n_kv_heads: i32,
    /// Per-head dimension.
    pub head_dim: i32,
    /// Attention scale factor (`1 / sqrt(head_dim)` by default).
    pub scale: f32,
    /// Rotary position embedding.
    pub rotary: RotaryEmbedding,
    /// Optional sliding window size.
    pub sliding_window: Option<i32>,
    /// Whether `KVCache::try_compressed_attention` may run.
    pub allow_compressed: bool,
    /// Whether to bypass compressed attention during training.
    pub skip_compressed_in_training: bool,
    /// Whether to intersect caller masks with `sliding_window`.
    pub apply_windowed_mask: bool,
    /// Optional multimodal 3-axis M-RoPE `(section, interleaved)`.
    pub mrope: Option<([usize; 3], bool)>,
    /// Query projection.
    pub q_proj: nn::Linear,
    /// Key projection.
    pub k_proj: nn::Linear,
    /// Value projection.
    pub v_proj: nn::Linear,
    /// Output projection.
    pub o_proj: nn::Linear,
    /// Optional per-head query RMSNorm before RoPE.
    pub q_norm: Option<nn::RmsNorm>,
    /// Optional per-head key RMSNorm before RoPE.
    pub k_norm: Option<nn::RmsNorm>,
}
impl_module_params!(GqaAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl GqaAttention {
    /// Construct a new [`GqaAttention`] from [`GqaAttentionConfig`] and [`RotaryEmbedding`].
    pub fn new(config: GqaAttentionConfig, rotary: RotaryEmbedding) -> Result<Self, Exception> {
        let scale = config
            .scale
            .unwrap_or_else(|| (config.head_dim as f32).sqrt().recip());
        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            config.hidden_size,
            config.n_heads,
            config.n_kv_heads,
            config.head_dim,
            config.qkv_bias,
            config.o_bias,
        )?;
        let (q_norm, k_norm) = match config.qk_norm_eps {
            Some(eps) => {
                let (qn, kn) = build_rms_norm_pair(config.head_dim, eps)?;
                (Some(qn), Some(kn))
            }
            None => (None, None),
        };
        Ok(Self {
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            head_dim: config.head_dim,
            scale,
            rotary,
            sliding_window: config.sliding_window,
            allow_compressed: config.allow_compressed,
            skip_compressed_in_training: config.skip_compressed_in_training,
            apply_windowed_mask: config.apply_windowed_mask,
            mrope: config.mrope,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        })
    }

    /// Forward pass without KV cache.
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(x, mask, None, None)
    }

    /// Forward pass with optional KV cache and explicit rotary positions.
    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let rope = match self.mrope {
            Some((section, interleaved)) => RopeMode::MRope {
                rope: &self.rotary,
                section,
                interleaved,
            },
            None => RopeMode::Embedding(&self.rotary),
        };
        let q_norm = self.q_norm.as_ref();
        let k_norm = self.k_norm.as_ref();
        gqa_sdpa_forward(
            x,
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
            GqaAttnParams {
                n_heads: self.n_heads,
                n_kv_heads: self.n_kv_heads,
                head_dim: self.head_dim,
                scale: self.scale,
                rope,
                sliding_window: self.sliding_window,
                logit_softcap: None,
                allow_compressed: self.allow_compressed,
                skip_compressed_in_training: self.skip_compressed_in_training,
                apply_windowed_mask: self.apply_windowed_mask,
            },
            mask,
            cache,
            positions,
            |mut q, mut k| {
                if let Some(qn) = q_norm {
                    q = qn.forward(&q);
                }
                if let Some(kn) = k_norm {
                    k = kn.forward(&k);
                }
                Ok((q, k))
            },
        )
    }
}
impl_attention_module!(GqaAttention);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::rotary_embedding;
    use pmetal_cache::kv_cache::KVCacheConfig;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, ops, random};
    use pmetal_runtime::rope::RopeConfig;

    #[test]
    #[serial_test::serial]
    fn gqa_attention_emits_exact_param_keys_and_matches_cached_decode() {
        random::seed(19);
        let rotary = rotary_embedding("test", 8, RopeConfig::default(), 1.0, false).unwrap();
        let mut plain = GqaAttentionConfig::new(32, 4, 2, 8)
            .build(rotary.clone())
            .unwrap();

        let plain_keys: Vec<String> = plain
            .flatten_params()
            .keys()
            .map(|k| k.to_string())
            .collect();
        assert_eq!(
            plain_keys,
            vec![
                "k_proj.weight",
                "o_proj.weight",
                "q_proj.weight",
                "v_proj.weight",
            ]
        );

        let mut qk = GqaAttentionConfig::new(32, 4, 2, 8)
            .with_qkv_bias(true)
            .with_qk_norm(true, 1e-6)
            .build(rotary)
            .unwrap();
        let qk_keys: Vec<String> = qk.flatten_params().keys().map(|k| k.to_string()).collect();
        assert!(qk_keys.contains(&"q_norm.weight".to_string()));
        assert!(qk_keys.contains(&"k_norm.weight".to_string()));
        assert!(qk_keys.contains(&"q_proj.bias".to_string()));

        // Verify uncached forward vs prefill+decode cached forward parity.
        let x = random::uniform_range(-0.5, 0.5, &[1, 4, 32], Dtype::Float32);
        let full = plain.forward(&x, None).unwrap();
        let mut cache = KVCache::new(KVCacheConfig::new(1, 16, 2, 8));
        let prefix = ops::slice_axis(&x, 1, 0, 3);
        let last = ops::slice_axis(&x, 1, 3, 4);
        let _ = plain
            .forward_with_cache(&prefix, None, Some((&mut cache, 0)), None)
            .unwrap();
        let step = plain
            .forward_with_cache(&last, None, Some((&mut cache, 0)), None)
            .unwrap();
        let full_last = ops::slice_axis(&full, 1, 3, 4);
        full_last.eval();
        step.eval();
        assert_eq!(full.shape(), &[1, 4, 32]);
        assert_eq!(step.shape(), &[1, 1, 32]);
        let diff = full_last.subtract(&step).abs().max(None).item_f32();
        assert!(diff < 1e-4, "cached vs uncached GqaAttention diff: {diff}");

        let qk_out = qk.forward(&x, None).unwrap();
        qk_out.eval();
        assert_eq!(qk_out.shape(), &[1, 4, 32]);
    }
}
