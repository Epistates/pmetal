use super::config::Gemma4Config;
use pmetal_runtime::InlineArray;
use pmetal_runtime::native_weight::{EmbeddingWeight, LayerWeight};

/// Per-layer weight bundle. A dense linear is pre-transposed to `[in, out]`
/// form so the matmul hot path is contiguous; a packed one keeps the
/// checkpoint's `[out, in]` and transposes in-kernel. [`LayerWeight`] hides
/// the difference from every call site.
pub struct PerLayerInputWeights {
    pub embed_w: EmbeddingWeight,
    pub projection_w: LayerWeight,
    pub projection_norm_w: InlineArray,
    pub embed_scale_scalar: InlineArray,
    pub projection_scale_scalar: InlineArray,
    pub input_scale_scalar: InlineArray,
    pub vocab_size: i32,
    pub hidden_size: i32,
}

pub struct PerLayerGateWeights {
    pub gate_w: LayerWeight,
    pub projection_w: LayerWeight,
    pub post_norm_w: InlineArray,
}

/// Where a layer's keys and values come from.
///
/// A Gemma 4 layer either projects its own K/V or reuses an earlier layer's
/// cache. The E2B/E4B checkpoints ship *no* `k_proj`, `v_proj` or `k_norm` for
/// a shared layer, so the two cases carry different tensors and this keeps the
/// combination that cannot exist out of the type.
// One per layer and never moved after load, so the size difference between the
// variants costs nothing worth a `Box` indirection on the decode path. Same
// reasoning as `LayerWeight` and `EmbeddingWeight` in `native_weight`.
#[allow(clippy::large_enum_variant)]
pub enum AttentionKv {
    /// The layer projects its own keys and values.
    Projected {
        k_w: LayerWeight,
        k_norm_w: InlineArray,
        /// `None` for full-attention layers under `attention_k_eq_v`, where
        /// values are the raw k_proj output taken *before* `k_norm`, so there
        /// is no `v_proj` to load.
        v_w: Option<LayerWeight>,
    },
    /// The layer reuses the cache of the last non-shared layer with the same
    /// attention type, and projects queries only.
    Shared { source_layer: usize },
}

impl AttentionKv {
    /// The layer whose cache this one reads, when it does not fill its own.
    pub fn source_layer(&self) -> Option<usize> {
        match self {
            Self::Projected { .. } => None,
            Self::Shared { source_layer } => Some(*source_layer),
        }
    }
}

/// One layer's routed-experts branch (`Gemma4TextRouter` + `Gemma4TextExperts`).
///
/// It runs beside the dense MLP rather than in place of it. Each branch is
/// post-normed on its own, the two are summed, and the layer's shared
/// `post_feedforward_layernorm` applies to the sum.
pub struct MoeWeights {
    pub router_proj_w: LayerWeight,
    /// The router's per-channel `scale` times `hidden_size^-0.5`, folded once.
    pub router_scale: InlineArray,
    /// `[num_experts]`, multiplied into each routed weight after renormalising.
    pub per_expert_scale: InlineArray,
    /// Stacked over experts, `[E, ...]`, dense or packed.
    pub gate_w: LayerWeight,
    pub up_w: LayerWeight,
    pub down_w: LayerWeight,
    /// Applied to the expert branch's input, which is the raw residual.
    pub pre_ffn_norm_2_w: InlineArray,
    /// Post-norms for the dense branch (`_1`) and the expert branch (`_2`).
    pub post_ffn_norm_1_w: InlineArray,
    pub post_ffn_norm_2_w: InlineArray,
    pub top_k: i32,
}

pub struct LayerWeights {
    pub input_norm_w: InlineArray,
    pub q_w: LayerWeight,
    pub kv: AttentionKv,
    pub o_w: LayerWeight,
    pub q_norm_w: InlineArray,
    pub post_attn_norm_w: InlineArray,
    pub pre_ffn_norm_w: InlineArray,
    pub gate_w: LayerWeight,
    pub up_w: LayerWeight,
    pub down_w: LayerWeight,
    pub post_ffn_norm_w: InlineArray,
    pub layer_scalar: InlineArray,
    pub per_layer_gate: Option<PerLayerGateWeights>,
    /// The routed-experts branch, on `enable_moe_block` checkpoints.
    pub moe: Option<MoeWeights>,
    /// Precomputed inverse-frequency array for partial RoPE (full layers).
    /// `None` for full-rotation sliding layers.
    pub rope_freqs: Option<InlineArray>,

    // Per-layer attributes used by the forward step.
    pub is_full_attention: bool,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rope_base: f32,
    pub rope_dims: i32,
    pub sliding_window: Option<i32>,
}

/// Full model weight bundle. `lm_head_w` is `None` when the model ties
/// embeddings (the norm step uses `embed_w` directly).
pub struct NativeWeights {
    pub embed_w: EmbeddingWeight,
    pub per_layer_inputs: Option<PerLayerInputWeights>,
    pub final_norm_w: InlineArray,
    pub lm_head_w: Option<LayerWeight>,
    pub layers: Vec<LayerWeights>,
    pub model_dtype: i32,
    pub config: Gemma4Config,
    /// `sqrt(hidden_size)` pre-cast to `model_dtype`. Broadcasting against
    /// a bf16 embedding must NOT promote — an f32 scalar here would turn
    /// the entire hidden state f32 and force every downstream matmul to
    /// cast its weights per-op. Owned here so the forward step can reuse
    /// it without per-step construction.
    pub embed_scale_scalar: InlineArray,
}
