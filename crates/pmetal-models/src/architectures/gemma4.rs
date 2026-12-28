//! Gemma 4 language model (text tower only).
//!
//! This is the text-only path of the Gemma 4 architecture from
//! `Gemma4ForConditionalGeneration`. Ported against the reference
//! Gemma 4 language model.
//!
//! Supported features (sufficient for the gemma-4-31B checkpoint):
//! * Per-layer-type attention head_dim and num_kv_heads (full-attention
//!   layers use `global_head_dim` and `num_global_key_value_heads`).
//! * `attention_k_eq_v`: full-attention layers have NO `v_proj`; values
//!   are taken from the raw `k_proj` output BEFORE `k_norm` is applied.
//! * `v_norm`: RMSNorm without a learnable scale (applied to values). Uses
//!   the weight-less `fast::rms_norm_opt(x, None, eps)` path to match
//!   Python's `mx.fast.rms_norm(x, None, eps)` — passing an all-ones
//!   weight goes through a different kernel with subtly different rounding.
//! * Per-layer-type RoPE base frequency (full = 1e6, sliding = 1e4).
//! * Partial-rotary RoPE for full-attention layers
//!   (`partial_rotary_factor = 0.25`) via `apply_gemma4_partial_rope`,
//!   which translates the reference `ProportionalRoPE` — `theta_i = base^(-2i / head_dim)`
//!   — into the standard rope formula by passing
//!   `effective_base = base^(rotated_dims / head_dim)`.
//! * Per-layer `layer_scalar` multiplier applied to the layer output.
//! * Final logit softcap: `softcap * tanh(logits / softcap)`.
//! * Scale factor of `1.0` on SDPA (not `1/sqrt(head_dim)`).
//! * Embedding scale by `sqrt(hidden_size)` (shared with Gemma 2/3).
//! * RMSNorm with learnable scale and NO `+1` offset (a.k.a. `scale_shift=0`
//!   in the reference).
//! * `gelu_tanh_approx`: the MLP gate activation uses the tanh-based GELU
//!   approximation (matching MLX `nn.gelu_approx`), not the exact erf GELU.
//!
//! NOT supported:
//! * MoE block (`enable_moe_block`)
//! * Double-wide MLP (`use_double_wide_mlp`)
//! * Vision / audio towers
//!
//! # Correctness status
//!
//! Numerically verified against the reference implementation via the
//! `gemma4_synthetic_parity` integration test in
//! `crates/pmetal-models/tests/gemma4_parity.rs`. All tapped checkpoints
//! (post-embedding, each per-layer hidden state, post-norm hidden, softcap
//! logits, argmax tokens) match the Python reference to single-precision
//! round-off (`max_abs_diff ≤ 1e-5` on the f32 synthetic config). The real
//! 31B path runs under the same test when `PMETAL_GEMMA4_REFERENCE` points
//! at taps of transformers' `Gemma4ForCausalLM` on that checkpoint (the
//! layout is described in the test).

use crate::common::{shard_gqa_projections, validate_gqa_projections};
use std::collections::HashMap;
use std::sync::Arc;

use pmetal_runtime::compat::{Array, Exception, Param, nn, ops};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::distributed::Group;
use pmetal_runtime::impl_module_params;
use serde::{Deserialize, Serialize};

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, fused_sdpa, restrict_to_sliding_window,
    rope::{RopePositions, rope, rope_with_periods},
};

/// Apply Gemma 4 partial rotary embedding to a `[B, H, L, head_dim]` tensor.
///
/// Gemma 4's `ProportionalRoPE` (reference `ProportionalRoPE`)
/// rotates only a fraction of each head dimension and **uses the full
/// `head_dim` as the freq denominator**, not the rotated subset:
///
/// ```text
///     theta_i = base^(-2i / head_dim)     for i in 0..rotated_dims/2
/// ```
///
/// Standard rope (`apply_rope(dims=N)`) computes
/// `theta_i = base^(-2i / N)`, so calling it with `dims = rotated_dims`
/// would use the wrong denominator. We translate by passing
/// `effective_base = base ^ (rotated_dims / head_dim)` so that the standard
/// formula collapses to Gemma 4's:
///
/// ```text
///     effective_base ^ (-2i / rotated_dims)
///         = base ^ ((rotated_dims/head_dim) * (-2i/rotated_dims))
///         = base ^ (-2i / head_dim)         ✓
/// ```
///
/// On top of that, Gemma 4 pairs `(x[i], x[head_dim/2 + i])` rather than
/// `(x[i], x[rotated_dims/2 + i])`, so we have to extract the rotated
/// subset by gathering the first `rotated_dims/2` entries of each half,
/// rotate that contiguous tensor, then scatter the result back into the
/// originally-untouched positions.
pub(crate) fn apply_gemma4_partial_rope(
    x: &Array,
    head_dim: i32,
    rotated_dims: i32,
    base: f32,
    rope_positions: RopePositions<'_>,
    partial_freqs: Option<&Array>,
) -> Result<Array, Exception> {
    if rotated_dims == 0 {
        return Ok(x.clone());
    }
    if rotated_dims == head_dim {
        // Full rotation — standard rope works directly.
        return rope(x, rope_positions, head_dim, false, base, 1.0);
    }
    // Fast path: a precomputed `[head_dim / 2]` inverse-frequency array
    // with `inf` in the non-rotated slots lets us call `fast::rope` once
    // over the whole head — no slicing, no concats. This matches
    // the reference `ProportionalRoPE` and is ~5-7x faster than the manual
    // slice/concat dance (the old fallback path) during decode.
    if let Some(freqs) = partial_freqs {
        return rope_with_periods(x, rope_positions, freqs, head_dim, false, 1.0);
    }
    if rotated_dims % 2 != 0 || head_dim % 2 != 0 {
        return Err(Exception::custom(format!(
            "gemma4 partial rope requires even head_dim ({head_dim}) and rotated_dims ({rotated_dims})"
        )));
    }

    let shape = x.shape();
    if shape.len() != 4 {
        return Err(Exception::custom(format!(
            "gemma4 partial rope expects [B,H,L,D], got {shape:?}"
        )));
    }
    let b = shape[0];
    let h = shape[1];
    let l = shape[2];
    let d = shape[3];
    if d != head_dim {
        return Err(Exception::custom(format!(
            "gemma4 partial rope: last dim {d} != head_dim {head_dim}"
        )));
    }

    let half = head_dim / 2;
    let rot_half = rotated_dims / 2;

    // left  = x[..., :half]            (shape [B,H,L,half])
    // right = x[..., half:]            (shape [B,H,L,half])
    let left = x.slice(&[0, 0, 0, 0], &[b, h, l, half]);
    let right = x.slice(&[0, 0, 0, half], &[b, h, l, head_dim]);

    // left_rot  = left[..., :rot_half]   (shape [B,H,L,rot_half])
    // right_rot = right[..., :rot_half]  (shape [B,H,L,rot_half])
    let left_rot = left.slice(&[0, 0, 0, 0], &[b, h, l, rot_half]);
    let right_rot = right.slice(&[0, 0, 0, 0], &[b, h, l, rot_half]);

    // Concatenate the two rotated halves along the last dim and apply
    // standard MLX rope. The resulting tensor's pairs are
    //   (rotated[i], rotated[rot_half + i])  for i in 0..rot_half
    // which corresponds to the original
    //   (left_rot[i], right_rot[i]) = (x[i], x[half + i]).
    let rotated_input = ops::concatenate_axis(&[&left_rot, &right_rot], -1);
    let effective_base = base.powf(rotated_dims as f32 / head_dim as f32);
    let rotated = rope(
        &rotated_input,
        rope_positions,
        rotated_dims,
        false,
        effective_base,
        1.0,
    )?;

    // Split rotated back into its two halves.
    let new_left_rot = rotated.slice(&[0, 0, 0, 0], &[b, h, l, rot_half]);
    let new_right_rot = rotated.slice(&[0, 0, 0, rot_half], &[b, h, l, rotated_dims]);

    // Recombine: replace the first `rot_half` slots of each half with the
    // rotated values, leaving the trailing slots untouched.
    let left_tail = left.slice(&[0, 0, 0, rot_half], &[b, h, l, half]);
    let right_tail = right.slice(&[0, 0, 0, rot_half], &[b, h, l, half]);
    let new_left = ops::concatenate_axis(&[&new_left_rot, &left_tail], -1);
    let new_right = ops::concatenate_axis(&[&new_right_rot, &right_tail], -1);
    Ok(ops::concatenate_axis(&[&new_left, &new_right], -1))
}

// ----------------------------------------------------------------------------
// Config
// ----------------------------------------------------------------------------

fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_hidden_size() -> i32 {
    5376
}
fn default_num_hidden_layers() -> i32 {
    60
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_num_key_value_heads() -> i32 {
    16
}
fn default_head_dim() -> i32 {
    256
}
fn default_vocab_size() -> i32 {
    262144
}
fn default_max_position_embeddings() -> i32 {
    262_144
}
fn default_sliding_window() -> i32 {
    1024
}
fn default_final_logit_softcapping() -> Option<f32> {
    Some(30.0)
}
fn default_partial_rotary_factor() -> f32 {
    1.0
}
fn default_rope_theta_sliding() -> f32 {
    10_000.0
}
fn default_rope_theta_global() -> f32 {
    1_000_000.0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Gemma4RopeLayerConfig {
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub rope_type: Option<String>,
    /// Proportional RoPE's frequency divisor; Gemma 4 releases set none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Gemma4RopeConfig {
    #[serde(default)]
    pub full_attention: Gemma4RopeLayerConfig,
    #[serde(default)]
    pub sliding_attention: Gemma4RopeLayerConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4Config {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    #[serde(default)]
    pub intermediate_size: i32,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: i32,
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    /// Head dim used by full-attention layers. `None` reuses `head_dim`.
    #[serde(default)]
    pub global_head_dim: Option<i32>,
    /// Number of KV heads used by full-attention layers when
    /// `attention_k_eq_v` is set. `None` reuses `num_key_value_heads`.
    #[serde(default)]
    pub num_global_key_value_heads: Option<i32>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: i32,
    #[serde(default = "default_final_logit_softcapping")]
    pub final_logit_softcapping: Option<f32>,
    /// Per-layer-type attention mode: `"full_attention"` or `"sliding_attention"`.
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub rope_parameters: Option<Gemma4RopeConfig>,
    /// Alternative per-layer rope stored as a free-form map (fallback when
    /// `rope_parameters` is not directly deserialisable).
    #[serde(default)]
    pub _raw_rope_parameters: Option<HashMap<String, serde_json::Value>>,
    #[serde(default)]
    pub hidden_size_per_layer_input: Option<i32>,
    #[serde(default)]
    pub vocab_size_per_layer_input: Option<i32>,
    #[serde(default)]
    pub hidden_activation: Option<String>,
    #[serde(default)]
    pub num_kv_shared_layers: Option<i32>,
    #[serde(default)]
    pub use_double_wide_mlp: Option<bool>,
    #[serde(default)]
    pub enable_moe_block: Option<bool>,
    /// MoE expert count (`enable_moe_block` layers only). `None` for dense.
    #[serde(default)]
    pub num_experts: Option<i32>,
    /// Experts activated per token (top-k routing).
    #[serde(default)]
    pub top_k_experts: Option<i32>,
    /// Per-expert FFN intermediate size.
    #[serde(default)]
    pub moe_intermediate_size: Option<i32>,
    /// Bidirectional attention mode (`"vision"` allows intra-image bidirectional attention).
    #[serde(default)]
    pub use_bidirectional_attention: Option<String>,
}

fn default_model_type() -> String {
    "gemma4_text".to_string()
}

impl Gemma4Config {
    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .map(|s| s == "full_attention")
            .unwrap_or(false)
    }

    pub fn layer_head_dim(&self, layer_idx: usize) -> i32 {
        if self.is_full_attention(layer_idx) {
            self.global_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub fn layer_num_kv_heads(&self, layer_idx: usize) -> i32 {
        if self.is_full_attention(layer_idx) && self.attention_k_eq_v {
            if let Some(h) = self.num_global_key_value_heads {
                return h;
            }
        }
        self.num_key_value_heads
    }

    pub fn layer_uses_k_eq_v(&self, layer_idx: usize) -> bool {
        self.attention_k_eq_v && self.is_full_attention(layer_idx)
    }

    /// Layer `layer_idx`'s rotation, resolved the way the native engine
    /// resolves it ([`pmetal_native_models::gemma4_native::gemma4_layer_rope`]):
    /// an unsupported `rope_type` is an error naming it.
    pub fn layer_rope(
        &self,
        layer_idx: usize,
    ) -> Result<pmetal_native_models::gemma4_native::Gemma4LayerRope, Exception> {
        let is_full = self.is_full_attention(layer_idx);
        let (default_base, default_frac) = if is_full {
            (default_rope_theta_global(), 0.25)
        } else {
            (default_rope_theta_sliding(), 1.0)
        };
        let cfg = self.rope_parameters.as_ref().map(|rp| {
            if is_full {
                &rp.full_attention
            } else {
                &rp.sliding_attention
            }
        });
        pmetal_native_models::gemma4_native::gemma4_layer_rope(
            self.layer_head_dim(layer_idx),
            cfg.and_then(|c| c.rope_type.as_deref()),
            cfg.and_then(|c| c.rope_theta).unwrap_or(default_base),
            cfg.map_or(default_frac, |c| c.partial_rotary_factor),
            cfg.and_then(|c| c.factor),
            is_full,
        )
        .map_err(Exception::from)
    }

    pub fn uses_per_layer_inputs(&self) -> bool {
        self.hidden_size_per_layer_input.unwrap_or(0) > 0
    }

    pub fn per_layer_input_dim(&self) -> i32 {
        self.hidden_size_per_layer_input.unwrap_or(0)
    }

    pub fn per_layer_input_vocab_size(&self) -> i32 {
        self.vocab_size_per_layer_input.unwrap_or(self.vocab_size)
    }

    pub fn num_kv_shared_layers(&self) -> usize {
        self.num_kv_shared_layers.unwrap_or(0).max(0) as usize
    }

    pub fn first_kv_shared_layer_idx(&self) -> usize {
        let total = self.num_hidden_layers.max(0) as usize;
        total.saturating_sub(self.num_kv_shared_layers())
    }

    pub fn kv_shared_source_layer(&self, layer_idx: usize) -> Option<usize> {
        let first_shared = self.first_kv_shared_layer_idx();
        if layer_idx < first_shared || first_shared == 0 {
            return None;
        }
        let is_full = self.is_full_attention(layer_idx);
        (0..first_shared)
            .rev()
            .find(|&src| self.is_full_attention(src) == is_full)
    }

    pub fn pruned_unsupported_blocks(&self) -> Result<(), Exception> {
        if let Some(ref act) = self.hidden_activation
            && self.uses_per_layer_inputs()
            && !matches!(act.as_str(), "gelu" | "gelu_pytorch_tanh" | "gelu_tanh")
        {
            return Err(Exception::custom(format!(
                "Gemma 4 unsupported per-layer-input activation {act:?}"
            )));
        }
        if self.enable_moe_block.unwrap_or(false)
            && (self.num_experts.is_none()
                || self.top_k_experts.is_none()
                || self.moe_intermediate_size.is_none())
        {
            return Err(Exception::custom(
                "Gemma 4 MoE block enabled but num_experts / top_k_experts / \
                 moe_intermediate_size are missing from the config.",
            ));
        }
        // `use_double_wide_mlp` doubles intermediate_size on KV-shared layers.
        Ok(())
    }
}

// ----------------------------------------------------------------------------
// Building blocks
// ----------------------------------------------------------------------------

/// RMSNorm with a learnable scale but without the Gemma 2/3 `(1+w)` offset.
#[derive(Debug)]
pub struct Gemma4RmsNorm {
    pub weight: Param<Array>,
    pub eps: f32,
}
impl_module_params!(Gemma4RmsNorm; weight);

impl Gemma4RmsNorm {
    pub fn new(dim: i32, eps: f32) -> Self {
        Self {
            weight: Param::new(Array::ones_f32(&[dim])),
            eps,
        }
    }

    pub fn forward(&self, x: &Array) -> Array {
        pmetal_runtime::compat::fast::rms_norm(x, self.weight.as_ref(), self.eps)
    }
}

/// RMSNorm without a learnable scale (Gemma 4's `RMSNormNoScale`). Matches
/// the Python reference which calls `mx.fast.rms_norm(x, None, eps)` —
/// passing `None` lets MLX take the weight-less kernel path instead of
/// materialising an all-ones tensor and doing an identity multiply, which
/// avoids the tiny rounding drift that the ones path introduces.
pub(crate) fn rms_norm_noscale(x: &Array, eps: f32) -> Array {
    pmetal_runtime::compat::fast::rms_norm_opt(x, None, eps)
}

/// `gelu_tanh(gate) * up`, in `gate`'s dtype: Gemma 4's gated activation, with
/// the tanh-approximation GELU rather than the exact erf one.
///
/// The activation is rounded to the gate's dtype before the product, as the
/// reference does (`act_fn(gate) * up` on bf16 tensors), so the whole gated
/// activation, and the backward pass's copy of it, is half width under a half
/// width model rather than f32. The routed experts matter most here: they are
/// a `matmul` or `gather_qmm` against the stacked weights, with no `Linear`
/// after the activation to absorb an f32 one.
fn geglu(gate: &Array, up: &Array) -> Array {
    super::utils::gelu_tanh(gate)
        .multiply(up)
        .as_dtype(gate.dtype_raw())
}

fn layer_per_input(per_layer_inputs: &Array, layer_idx: usize) -> Array {
    let b = per_layer_inputs.dim(0);
    let s = per_layer_inputs.dim(1);
    let d = per_layer_inputs.dim(3);
    per_layer_inputs
        .slice(
            &[0, 0, layer_idx as i32, 0],
            &[b, s, layer_idx as i32 + 1, d],
        )
        .squeeze(2)
}

// ----------------------------------------------------------------------------
// Per-layer inputs
// ----------------------------------------------------------------------------

#[derive(Debug)]
pub struct Gemma4PerLayerInputs {
    pub embed_tokens: nn::Embedding,
    pub model_projection: nn::Linear,
    pub projection_norm: Gemma4RmsNorm,
    pub disk_embed_tokens: Option<Arc<pmetal_runtime::disk_embedding::DiskEmbeddingTable>>,
    pub embed_scale: f32,
    pub projection_scale: f32,
    pub input_scale: f32,
    pub num_layers: i32,
    pub per_layer_dim: i32,
    pub vocab_size: i32,
}
impl_module_params!(Gemma4PerLayerInputs; embed_tokens, model_projection, projection_norm);

impl Gemma4PerLayerInputs {
    pub fn new(config: &Gemma4Config) -> Result<Self, Exception> {
        let per_layer_dim = config.per_layer_input_dim();
        let total_ple_dim = config.num_hidden_layers * per_layer_dim;
        Ok(Self {
            embed_tokens: nn::Embedding::new(config.per_layer_input_vocab_size(), total_ple_dim)?,
            model_projection: nn::LinearBuilder::new(config.hidden_size, total_ple_dim)
                .bias(false)
                .build()?,
            projection_norm: Gemma4RmsNorm::new(per_layer_dim, config.rms_norm_eps),
            disk_embed_tokens: None,
            embed_scale: (per_layer_dim as f32).sqrt(),
            projection_scale: (config.hidden_size as f32).powf(-0.5),
            input_scale: 2.0f32.powf(-0.5),
            num_layers: config.num_hidden_layers,
            per_layer_dim,
            vocab_size: config.per_layer_input_vocab_size(),
        })
    }

    /// Serve `embed_tokens_per_layer` rows from `table` on SSD/NVMe and free
    /// the resident embedding table weight.
    pub fn set_disk_embed_tokens(
        &mut self,
        table: Arc<pmetal_runtime::disk_embedding::DiskEmbeddingTable>,
    ) {
        self.disk_embed_tokens = Some(table);
        self.embed_tokens.weight = Param::new(Array::zeros_f32(&[1, 1]));
    }

    pub fn compute(&self, input_ids: &Array, inputs_embeds: &Array) -> Result<Array, Exception> {
        let ge_zero = ops::greater_equal(input_ids, &Array::from_i32(0));
        let lt_vocab = ops::less(input_ids, &Array::from_i32(self.vocab_size));
        let mask = ops::logical_and(&ge_zero, &lt_vocab);
        let safe_input_ids = mask.where_cond(input_ids, &ops::zeros_like(input_ids));

        let per_layer_raw = match &self.disk_embed_tokens {
            Some(disk) => disk
                .gather_array(&safe_input_ids)
                .map_err(|e| Exception::custom(format!("Gemma 4 disk PLE lookup failed: {e}")))?,
            None => self.embed_tokens.forward(&safe_input_ids),
        };
        let embed_dtype = per_layer_raw.dtype_raw();
        let per_layer_embeds = per_layer_raw
            .multiply(&Array::from_f32(self.embed_scale).as_dtype(embed_dtype))
            .reshape(&[
                input_ids.dim(0),
                input_ids.dim(1),
                self.num_layers,
                self.per_layer_dim,
            ]);
        let proj_raw = self.model_projection.forward(inputs_embeds);
        let proj_dtype = proj_raw.dtype_raw();
        let projection = proj_raw
            .multiply(&Array::from_f32(self.projection_scale).as_dtype(proj_dtype))
            .reshape(&[
                input_ids.dim(0),
                input_ids.dim(1),
                self.num_layers,
                self.per_layer_dim,
            ]);
        let projection = self.projection_norm.forward(&projection);
        let out_dtype = projection.dtype_raw();
        Ok(projection
            .add(&per_layer_embeds.as_dtype(out_dtype))
            .multiply(&Array::from_f32(self.input_scale).as_dtype(out_dtype)))
    }
}

#[derive(Debug)]
pub struct Gemma4PerLayerInputBlock {
    pub gate_proj: nn::Linear,
    pub projection: nn::Linear,
    pub post_norm: Gemma4RmsNorm,
}
impl_module_params!(Gemma4PerLayerInputBlock; gate_proj, projection, post_norm);

impl Gemma4PerLayerInputBlock {
    pub fn new(config: &Gemma4Config) -> Result<Self, Exception> {
        let per_layer_dim = config.per_layer_input_dim();
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(config.hidden_size, per_layer_dim)
                .bias(false)
                .build()?,
            projection: nn::LinearBuilder::new(per_layer_dim, config.hidden_size)
                .bias(false)
                .build()?,
            post_norm: Gemma4RmsNorm::new(config.hidden_size, config.rms_norm_eps),
        })
    }

    pub fn forward(&mut self, hidden: &Array, layer_input: &Array) -> Result<Array, Exception> {
        let residual = hidden.clone();
        let gate = self.gate_proj.forward(hidden);
        let projected = self.projection.forward(&geglu(&gate, layer_input));
        let projected = self.post_norm.forward(&projected);
        Ok(residual.add(&projected))
    }
}

// ----------------------------------------------------------------------------
// MLP
// ----------------------------------------------------------------------------

#[derive(Debug)]
pub struct Gemma4Mlp {
    pub gate_proj: nn::Linear,
    pub up_proj: nn::Linear,
    pub down_proj: nn::Linear,
}
impl_module_params!(Gemma4Mlp; gate_proj, up_proj, down_proj);

impl Gemma4Mlp {
    pub fn new(config: &Gemma4Config) -> Result<Self, Exception> {
        Self::new_with_intermediate(config, config.intermediate_size)
    }

    pub fn new_with_intermediate(
        config: &Gemma4Config,
        intermediate_size: i32,
    ) -> Result<Self, Exception> {
        let gate_proj = nn::LinearBuilder::new(config.hidden_size, intermediate_size)
            .bias(false)
            .build()?;
        let up_proj = nn::LinearBuilder::new(config.hidden_size, intermediate_size)
            .bias(false)
            .build()?;
        let down_proj = nn::LinearBuilder::new(intermediate_size, config.hidden_size)
            .bias(false)
            .build()?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        Ok(self.down_proj.forward(&geglu(&gate, &up)))
    }

    /// Validate read-only that `gate_proj`, `up_proj`, and `down_proj` can shard cleanly.
    pub fn validate_shard_for_tensor_parallel(
        &self,
        rank: i32,
        world_size: i32,
    ) -> Result<(), Exception> {
        self.gate_proj.validate_shard_column(rank, world_size)?;
        self.up_proj.validate_shard_column(rank, world_size)?;
        self.down_proj.validate_shard_row(rank, world_size)?;
        Ok(())
    }

    /// Shard `gate_proj` and `up_proj` column-wise and `down_proj` row-wise
    /// across tensor-parallel `group` (Megatron-style all-reduce on `down_proj`).
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<(), Exception> {
        self.gate_proj.shard_column(group.clone())?;
        self.up_proj.shard_column(group.clone())?;
        self.down_proj.shard_row(group)?;
        Ok(())
    }
}

// ----------------------------------------------------------------------------
// MoE block (parallel dense + routed experts)
// ----------------------------------------------------------------------------

/// Gemma 4 MoE router (`Gemma4TextRouter`).
///
/// `softmax(proj(norm(x) · scale · hidden^-0.5))` over experts, then top-k,
/// renormalise to sum 1, and multiply by the learned `per_expert_scale`. The
/// softmax runs in fp32; `norm` is weight-less RMSNorm. Also reused by
/// DiffusionGemma (its `DiffusionGemmaRouter` is an alias).
#[derive(Debug)]
pub struct Gemma4Router {
    pub proj: nn::Linear,
    /// Per-channel pre-projection scale `[hidden_size]`.
    pub scale: Param<Array>,
    /// Per-expert output scale `[num_experts]`.
    pub per_expert_scale: Param<Array>,
    pub top_k: i32,
    pub scalar_root_size: f32,
    pub eps: f32,
}
impl_module_params!(Gemma4Router; proj, scale, per_expert_scale);

impl Gemma4Router {
    pub fn new(
        hidden_size: i32,
        num_experts: i32,
        top_k: i32,
        eps: f32,
    ) -> Result<Self, Exception> {
        Ok(Self {
            proj: nn::LinearBuilder::new(hidden_size, num_experts)
                .bias(false)
                .build()?,
            scale: Param::new(Array::ones_f32(&[hidden_size])),
            per_expert_scale: Param::new(Array::ones_f32(&[num_experts])),
            top_k,
            scalar_root_size: (hidden_size as f32).powf(-0.5),
            eps,
        })
    }

    /// Route a `[N, hidden]` tensor of (flattened) tokens. Returns
    /// `(top_indices, top_weights)`, both `[N, top_k]` — indices `i32`,
    /// weights already renormalised and per-expert-scaled.
    pub fn route(&mut self, hidden_flat: &Array) -> Result<(Array, Array), Exception> {
        let normed = rms_norm_noscale(hidden_flat, self.eps);
        let scaled_base = normed.multiply(self.scale.as_ref());
        let scaled = scaled_base
            .multiply(&Array::from_f32(self.scalar_root_size).as_dtype(scaled_base.dtype_raw()));
        let scores = self.proj.forward(&scaled);
        let scores_f32 = scores.as_type::<f32>();
        let probs = ops::softmax_axis(&scores_f32, -1);

        let (top_indices, top_weights) =
            crate::moe_routing::topk_normalize(&probs, self.top_k, true)?;

        let n = top_indices.dim(0);
        let k = top_indices.dim(1);
        let idx_flat = top_indices.reshape(&[n * k]);
        let gathered = self
            .per_expert_scale
            .as_ref()
            .take_axis(&idx_flat, 0)
            .reshape(&[n, k]);
        let top_weights = top_weights.multiply(&gathered);
        Ok((top_indices, top_weights))
    }
}

/// Quantized (QLoRA) base for [`Gemma4Experts`]: the fused expert weights in
/// 4-/8-bit affine form. `gate_up`/`down` are each `(packed_weights, scales,
/// biases)` from `quantize_weights`, quantized along the `in` axis (`H` for
/// `gate_up_proj [E, 2I, H]`, `I` for `down_proj [E, H, I]`). The forward routes
/// them through the fused `gather_qmm` (SwitchGLU rank), never materialising the
/// experts at full precision — this is the parameter-mass win for the 26B-A4B
/// model.
#[derive(Debug, Clone)]
pub struct Gemma4ExpertsQuant {
    pub gate_up: (Array, Array, Array),
    pub down: (Array, Array, Array),
    pub group_size: i32,
    pub bits: i32,
}

/// Gemma 4 grouped expert FFNs (`Gemma4TextExperts`).
///
/// Fused 3-D parameters `gate_up_proj [E, 2·I, H]` (gate and up concatenated
/// along the output axis) and `down_proj [E, H, I]`, matching `nn.Linear`
/// weight layout (`out_features` first). Activation is gelu-tanh. Reused by
/// DiffusionGemma (alias `DiffusionGemmaExperts`).
#[derive(Debug)]
pub struct Gemma4Experts {
    pub gate_up_proj: Param<Array>,
    pub down_proj: Param<Array>,
    pub num_experts: i32,
    pub moe_intermediate_size: i32,
    pub hidden_size: i32,
    /// Optional quantized base (QLoRA). `None` = dense path (fused `gather_mm`
    /// over a zero-copy transposed view of `gate_up_proj` and `down_proj`).
    /// Populated by [`Gemma4Experts::quantize`]; kept outside the
    /// module-parameter tree.
    quant: Option<Gemma4ExpertsQuant>,
    placeholder: bool,
    offloaded: Option<(usize, Arc<crate::expert_offload::OffloadedExperts>)>,
}
impl_module_params!(Gemma4Experts; gate_up_proj, down_proj);

impl Gemma4Experts {
    pub fn new(
        num_experts: i32,
        moe_intermediate_size: i32,
        hidden_size: i32,
    ) -> Result<Self, Exception> {
        Ok(Self {
            gate_up_proj: Param::new(Array::zeros_f32(&[
                num_experts,
                2 * moe_intermediate_size,
                hidden_size,
            ])),
            down_proj: Param::new(Array::zeros_f32(&[
                num_experts,
                hidden_size,
                moe_intermediate_size,
            ])),
            num_experts,
            moe_intermediate_size,
            hidden_size,
            quant: None,
            placeholder: false,
            offloaded: None,
        })
    }

    /// Shrink routed expert weights to `[1, 1, 1]` placeholders before loading
    /// a checkpoint with `prefer_expert_offload = true`.
    pub fn set_placeholder(&mut self) {
        self.gate_up_proj = Param::new(Array::zeros_f32(&[1, 1, 1]));
        self.down_proj = Param::new(Array::zeros_f32(&[1, 1, 1]));
        self.quant = None;
        self.placeholder = true;
    }

    /// Whether routed experts are placeholders awaiting `attach_offload`.
    pub fn is_placeholder(&self) -> bool {
        self.placeholder && self.offloaded.is_none()
    }

    /// Whether routed experts are served from SSD/NVMe offload.
    pub fn is_offloaded(&self) -> bool {
        self.offloaded.is_some()
    }

    /// Attach an SSD/NVMe expert reader for `layer_idx` and free resident arrays.
    pub fn attach_offload(
        &mut self,
        layer_idx: usize,
        experts: Arc<crate::expert_offload::OffloadedExperts>,
    ) {
        self.offloaded = Some((layer_idx, experts));
        self.placeholder = false;
        self.quant = None;
        self.gate_up_proj = Param::new(Array::zeros_f32(&[1, 1, 1]));
        self.down_proj = Param::new(Array::zeros_f32(&[1, 1, 1]));
    }

    /// Quantize the fused expert weights to `bits`-bit affine (group size
    /// `group_size`) for the QLoRA base. After this, `forward` routes through the
    /// fused `gather_qmm` instead of the dense pre-transposed cache. Both
    /// `hidden_size` and `moe_intermediate_size` must be a multiple of
    /// `group_size ∈ {32, 64, 128}`. Validated up front — MLX's `quantize`
    /// throws a foreign C++ exception Rust cannot catch.
    pub fn quantize(&mut self, group_size: i32, bits: i32) -> Result<(), Exception> {
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(Exception::custom(format!(
                "Gemma4Experts::quantize: unsupported group_size {group_size} (expected 32, 64, or 128)"
            )));
        }
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(Exception::custom(format!(
                "Gemma4Experts::quantize: unsupported bits {bits} (expected one of 2,3,4,5,6,8)"
            )));
        }
        if self.hidden_size % group_size != 0 {
            return Err(Exception::custom(format!(
                "Gemma4Experts::quantize: hidden_size {} not a multiple of group_size {group_size}",
                self.hidden_size
            )));
        }
        if self.moe_intermediate_size % group_size != 0 {
            return Err(Exception::custom(format!(
                "Gemma4Experts::quantize: moe_intermediate_size {} not a multiple of group_size {group_size}",
                self.moe_intermediate_size
            )));
        }
        let gate_up = self
            .gate_up_proj
            .as_ref()
            .quantize_weights(group_size, bits);
        let down = self.down_proj.as_ref().quantize_weights(group_size, bits);
        self.quant = Some(Gemma4ExpertsQuant {
            gate_up,
            down,
            group_size,
            bits,
        });
        Ok(())
    }

    /// Keep the experts of an MLX-quantized checkpoint packed: `gate_up` and
    /// `down` are `(words, scales, biases)` as the checkpoint stores them
    /// (the gate and up projections already fused along the output axis, which
    /// packing allows since every row is quantized on its own), all at one
    /// width and group size. The words stand in the parameters, as a packed
    /// `Linear`'s do, and the forward runs the packed path (`forward_quantized`).
    pub fn install_packed(
        &mut self,
        gate_up: (Array, Array, Array),
        down: (Array, Array, Array),
        group_size: i32,
        bits: i32,
    ) {
        *self.gate_up_proj = gate_up.0.clone();
        *self.down_proj = down.0.clone();
        self.quant = Some(Gemma4ExpertsQuant {
            gate_up,
            down,
            group_size,
            bits,
        });
    }

    /// Whether the experts run from packed words.
    pub fn is_packed(&self) -> bool {
        self.quant.is_some()
    }

    /// Quantized expert dispatch via the fused `gather_qmm` (SwitchGLU rank),
    /// numerically equivalent to the dense [`Self::forward`] within quantization
    /// tolerance. `x [N, H] -> [N, 1, 1, H]`, gathered per `top_indices
    /// [N, top_k]` to `[N, top_k, 1, ·]`, then weighted-summed over `top_k`.
    ///
    /// Training (QLoRA) runs through this too: MLX's `GatherQMM::vjp` gives
    /// the gradient with respect to `x`, which is all the frozen experts pass
    /// back to the adapters below them, so the packed weights are never
    /// unpacked. See `packed_experts_backpropagate_to_the_tokens`.
    fn forward_quantized(
        &self,
        hidden_flat: &Array,
        top_indices: &Array,
        top_weights: &Array,
    ) -> Result<Array, Exception> {
        let q = self
            .quant
            .as_ref()
            .expect("forward_quantized: quant present");
        let n = hidden_flat.dim(0);
        let i = self.moe_intermediate_size;
        let top_k = top_indices.dim(1);

        // x: [N, H] -> [N, 1, 1, H] (SwitchGLU rank).
        let switch_in = hidden_flat.expand_dims(1).expand_dims(2);
        // gate_up: [N, top_k, 1, 2I]
        let gate_up = switch_in.gather_qmm(
            &q.gate_up.0,
            &q.gate_up.1,
            Some(&q.gate_up.2),
            None,
            Some(top_indices),
            true,
            q.group_size,
            q.bits,
            false,
        );
        let gate = ops::slice_axis(&gate_up, -1, 0, i);
        let up = ops::slice_axis(&gate_up, -1, i, 2 * i);
        let activated = geglu(&gate, &up); // [N, top_k, 1, I]

        // down: [N, top_k, 1, H] -> squeeze the singleton -> [N, top_k, H]
        let down = activated
            .gather_qmm(
                &q.down.0,
                &q.down.1,
                Some(&q.down.2),
                None,
                Some(top_indices),
                true,
                q.group_size,
                q.bits,
                false,
            )
            .squeeze_axes(&[2]);

        let top_weights = top_weights.as_dtype(down.dtype_raw());
        let weighted = down.multiply(&top_weights.reshape(&[n, top_k, 1]));
        Ok(weighted.sum_axis(1, false)) // [N, H]
    }

    /// Kept for API compatibility; dense experts now run via fused `gather_mm`
    /// on zero-copy transposed views without duplicating weights in VRAM.
    pub fn init_expert_cache(&mut self) -> Result<(), Exception> {
        Ok(())
    }

    /// Apply the experts to a `[N, hidden]` tensor, dispatching each token to
    /// its `top_indices` experts and weighting by `top_weights`
    /// (both `[N, top_k]`). Returns `[N, hidden]`.
    ///
    /// Uses fused `gather_mm` on zero-copy transposed views of `gate_up_proj`
    /// (`[E, 2I, H]` -> `[E, H, 2I]`) and `down_proj` (`[E, H, I]` -> `[E, I, H]`)
    /// so expert weights are never duplicated in memory and autograd flows
    /// through without eager `.eval()` barriers.
    pub fn forward(
        &mut self,
        hidden_flat: &Array,
        top_indices: &Array,
        top_weights: &Array,
    ) -> Result<Array, Exception> {
        if let Some((layer_idx, ref experts)) = self.offloaded {
            let weights_cast = top_weights.as_dtype(hidden_flat.dtype_raw());
            let (routed, _) =
                experts.routed_with(layer_idx, hidden_flat, top_indices, &weights_cast, geglu)?;
            return Ok(routed);
        }
        if self.quant.is_some() {
            return self.forward_quantized(hidden_flat, top_indices, top_weights);
        }

        let n = hidden_flat.dim(0);
        let i = self.moe_intermediate_size;
        let top_k = top_indices.dim(1);

        // Zero-copy transposed views: [E, 2I, H] -> [E, H, 2I] and [E, H, I] -> [E, I, H].
        let gate_up_t = self.gate_up_proj.as_ref().transpose_axes(&[0, 2, 1]);
        let down_t = self.down_proj.as_ref().transpose_axes(&[0, 2, 1]);

        // x: [N, H] -> [N, 1, 1, H] (SwitchGLU rank).
        let switch_in = hidden_flat.expand_dims(1).expand_dims(2);
        // gate_up: [N, top_k, 1, 2I]
        let gate_up = switch_in.gather_mm(&gate_up_t, None, Some(top_indices), false);
        let gate = ops::slice_axis(&gate_up, -1, 0, i);
        let up = ops::slice_axis(&gate_up, -1, i, 2 * i);
        let activated = geglu(&gate, &up); // [N, top_k, 1, I]

        // down: [N, top_k, 1, H] -> squeeze singleton -> [N, top_k, H]
        let down = activated
            .gather_mm(&down_t, None, Some(top_indices), false)
            .squeeze_axes(&[2]);

        // The routing weights are f32 (the softmax runs there); against bf16
        // activations they would promote the whole residual stream.
        let top_weights = top_weights.as_dtype(down.dtype_raw());
        let weighted = down.multiply(&top_weights.reshape(&[n, top_k, 1]));
        Ok(weighted.sum_axis(1, false)) // [N, H]
    }

    /// Reference forward that transposes the fused params inline every call (no
    /// cache). Kept for the parity guard test that pins the cached path to this.
    #[cfg(test)]
    pub fn forward_reference(
        &self,
        hidden_flat: &Array,
        top_indices: &Array,
        top_weights: &Array,
    ) -> Result<Array, Exception> {
        let n = hidden_flat.dim(0);
        let h = self.hidden_size;
        let i = self.moe_intermediate_size;
        let k = top_indices.dim(1);

        let mut out = ops::zeros_dtype(&[n, h], hidden_flat.dtype());
        for slot in 0..k {
            let slot_experts = ops::slice_axis(top_indices, -1, slot, slot + 1).reshape(&[n]);
            let slot_weights = ops::slice_axis(top_weights, -1, slot, slot + 1);

            let gate_up_w = self
                .gate_up_proj
                .as_ref()
                .take_axis(&slot_experts, 0)
                .transpose_axes(&[0, 2, 1]);
            let x_b = hidden_flat.reshape(&[n, 1, h]);
            let gate_up = ops::matmul(&x_b, &gate_up_w).squeeze_axes(&[1]);
            let gate = ops::slice_axis(&gate_up, -1, 0, i);
            let up = ops::slice_axis(&gate_up, -1, i, 2 * i);
            let activated = geglu(&gate, &up);

            let down_w = self
                .down_proj
                .as_ref()
                .take_axis(&slot_experts, 0)
                .transpose_axes(&[0, 2, 1]);
            let act_b = activated.reshape(&[n, 1, i]);
            let down = ops::matmul(&act_b, &down_w).squeeze_axes(&[1]);

            out = out.add(&down.multiply(&slot_weights));
        }
        Ok(out)
    }
}

/// Gemma 4 per-layer MoE block: the routed-experts branch that runs in
/// *parallel* with the dense MLP and is summed into the same residual. Present
/// only on `enable_moe_block` layers. Holds the router, the grouped experts,
/// and the three MoE-only RMSNorms (the dense branch's post-norm `_1`, and the
/// expert branch's pre/post norms `_2`).
#[derive(Debug)]
pub struct Gemma4MoeBlock {
    pub router: Gemma4Router,
    pub experts: Gemma4Experts,
    pub post_feedforward_layernorm_1: Gemma4RmsNorm,
    pub pre_feedforward_layernorm_2: Gemma4RmsNorm,
    pub post_feedforward_layernorm_2: Gemma4RmsNorm,
}
impl_module_params!(
    Gemma4MoeBlock;
    router,
    experts,
    post_feedforward_layernorm_1,
    pre_feedforward_layernorm_2,
    post_feedforward_layernorm_2
);

impl Gemma4MoeBlock {
    pub fn new(config: &Gemma4Config) -> Result<Self, Exception> {
        let num_experts = config
            .num_experts
            .ok_or_else(|| Exception::custom("Gemma4MoeBlock: num_experts missing from config"))?;
        let top_k = config.top_k_experts.ok_or_else(|| {
            Exception::custom("Gemma4MoeBlock: top_k_experts missing from config")
        })?;
        let moe_intermediate = config.moe_intermediate_size.ok_or_else(|| {
            Exception::custom("Gemma4MoeBlock: moe_intermediate_size missing from config")
        })?;
        let h = config.hidden_size;
        let eps = config.rms_norm_eps;
        Ok(Self {
            router: Gemma4Router::new(h, num_experts, top_k, eps)?,
            experts: Gemma4Experts::new(num_experts, moe_intermediate, h)?,
            post_feedforward_layernorm_1: Gemma4RmsNorm::new(h, eps),
            pre_feedforward_layernorm_2: Gemma4RmsNorm::new(h, eps),
            post_feedforward_layernorm_2: Gemma4RmsNorm::new(h, eps),
        })
    }

    /// Combine the dense-MLP output with the routed-experts output.
    ///
    /// `dense` is the dense branch's output (`mlp(pre_feedforward_layernorm(h))`,
    /// before any post-norm); `residual` is the raw post-attention residual
    /// `[B, S, H]` that the router reads. Returns `dense_1 + moe_2` (each
    /// post-normed), still pre the shared `post_feedforward_layernorm`.
    pub fn forward(&mut self, dense: &Array, residual: &Array) -> Result<Array, Exception> {
        let dense = self.post_feedforward_layernorm_1.forward(dense);

        let b = residual.dim(0);
        let s = residual.dim(1);
        let hidden = residual.dim(2);
        let flat = residual.reshape(&[b * s, hidden]);
        let (top_indices, top_weights) = self.router.route(&flat)?;
        let experts_in = self.pre_feedforward_layernorm_2.forward(&flat);
        let moe = self
            .experts
            .forward(&experts_in, &top_indices, &top_weights)?
            .reshape(&[b, s, hidden]);
        let moe = self.post_feedforward_layernorm_2.forward(&moe);

        Ok(dense.add(&moe))
    }
}

// ----------------------------------------------------------------------------
// Attention (per-layer)
// ----------------------------------------------------------------------------

#[derive(Debug)]
pub struct Gemma4Attention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: Option<nn::Linear>,
    pub o_proj: nn::Linear,
    pub q_norm: Gemma4RmsNorm,
    pub k_norm: Gemma4RmsNorm,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rope_base: f32,
    pub rope_partial_dims: i32,
    pub is_full_attention: bool,
    pub rms_norm_eps: f32,
    pub use_k_eq_v: bool,
    pub sliding_window: Option<i32>,
    /// Precomputed inverse-frequency array for the fast partial-rope
    /// path (`[head_dim / 2]`, non-rotated slots are `inf`). Built once
    /// per layer at construction time — `None` for full-rotation layers
    /// that already use the fused-kernel direct path.
    pub rope_partial_freqs: Option<Array>,
}
impl_module_params!(Gemma4Attention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl Gemma4Attention {
    pub fn new(config: &Gemma4Config, layer_idx: usize) -> Result<Self, Exception> {
        let head_dim = config.layer_head_dim(layer_idx);
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.layer_num_kv_heads(layer_idx);
        let use_k_eq_v = config.layer_uses_k_eq_v(layer_idx);
        let is_full = config.is_full_attention(layer_idx);
        let rope = config.layer_rope(layer_idx)?;
        let (rope_base, rope_partial_dims) = (rope.base, rope.rotated_dims);
        let sliding_window = if is_full {
            None
        } else {
            Some(config.sliding_window)
        };

        let q_proj = nn::LinearBuilder::new(config.hidden_size, n_heads * head_dim)
            .bias(false)
            .build()?;
        let k_proj = nn::LinearBuilder::new(config.hidden_size, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let v_proj = if use_k_eq_v {
            None
        } else {
            Some(
                nn::LinearBuilder::new(config.hidden_size, n_kv_heads * head_dim)
                    .bias(false)
                    .build()?,
            )
        };
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, config.hidden_size)
            .bias(false)
            .build()?;
        let q_norm = Gemma4RmsNorm::new(head_dim, config.rms_norm_eps);
        let k_norm = Gemma4RmsNorm::new(head_dim, config.rms_norm_eps);

        let rope_partial_freqs = rope
            .periods
            .map(|p| Array::from_f32_slice(&p, &[p.len() as i32]));
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
            rope_partial_dims,
            is_full_attention: is_full,
            rms_norm_eps: config.rms_norm_eps,
            use_k_eq_v,
            sliding_window,
            rope_partial_freqs,
        })
    }

    fn attention_mask_type(
        &self,
        query_len: i32,
        key_len: i32,
        mask: Option<&Array>,
    ) -> AttentionMaskType {
        if mask.is_some() {
            AttentionMaskType::None
        } else if let Some(w) = self.sliding_window {
            if query_len == 1 && key_len <= w {
                AttentionMaskType::None
            } else {
                AttentionMaskType::SlidingWindow(w)
            }
        } else if query_len == 1 {
            AttentionMaskType::None
        } else {
            AttentionMaskType::Causal
        }
    }

    fn attend(
        &mut self,
        q: &Array,
        k: &Array,
        v: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        let query_len = q.dim(2);
        let key_len = k.dim(2);
        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
            .with_scale(1.0)
            .with_mask_type(self.attention_mask_type(query_len, key_len, mask));
        let output = fused_sdpa(q, k, v, &attn_config, mask)?;
        let b = q.dim(0);
        let output = output.transpose_axes(&[0, 2, 1, 3]).reshape(&[
            b,
            query_len,
            self.n_heads * self.head_dim,
        ]);
        Ok(self.o_proj.forward(&output))
    }

    fn project_queries(
        &mut self,
        x: &Array,
        rope_positions: RopePositions<'_>,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];
        let q = self
            .q_proj
            .forward(x)
            .reshape(&[b, l, self.n_heads, self.head_dim]);
        let q = self.q_norm.forward(&q).transpose_axes(&[0, 2, 1, 3]);
        apply_gemma4_partial_rope(
            &q,
            self.head_dim,
            self.rope_partial_dims,
            self.rope_base,
            rope_positions,
            self.rope_partial_freqs.as_ref(),
        )
    }

    fn project_qkv(
        &mut self,
        x: &Array,
        rope_positions: RopePositions<'_>,
    ) -> Result<(Array, Array, Array), Exception> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];

        let q = self
            .q_proj
            .forward(x)
            .reshape(&[b, l, self.n_heads, self.head_dim]);
        let k = self
            .k_proj
            .forward(x)
            .reshape(&[b, l, self.n_kv_heads, self.head_dim]);
        let v_raw = match self.v_proj.as_ref() {
            Some(v_proj) => v_proj
                .forward(x)
                .reshape(&[b, l, self.n_kv_heads, self.head_dim]),
            None => k.clone(),
        };

        let q = self.q_norm.forward(&q).transpose_axes(&[0, 2, 1, 3]);
        let k = self.k_norm.forward(&k).transpose_axes(&[0, 2, 1, 3]);
        let v = rms_norm_noscale(&v_raw, self.rms_norm_eps).transpose_axes(&[0, 2, 1, 3]);

        let partial_freqs = self.rope_partial_freqs.as_ref();
        let q = apply_gemma4_partial_rope(
            &q,
            self.head_dim,
            self.rope_partial_dims,
            self.rope_base,
            rope_positions,
            partial_freqs,
        )?;
        let k = apply_gemma4_partial_rope(
            &k,
            self.head_dim,
            self.rope_partial_dims,
            self.rope_base,
            rope_positions,
            partial_freqs,
        )?;
        Ok((q, k, v))
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        mut cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let (q, k, v) = self.project_qkv(x, rope_positions)?;

        // Two-segment fast path (shared immutable prefix + tiny private tail).
        if mask.is_none()
            && let Some((cache_ref, layer_idx)) = cache.as_mut()
        {
            let mask_type = match self.sliding_window {
                Some(w) => AttentionMaskType::SlidingWindow(w),
                None => AttentionMaskType::Causal,
            };
            let two_seg_cfg =
                FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
                    .with_scale(1.0)
                    .with_mask_type(mask_type);
            if let Some(output) = (*cache_ref).try_two_segment_attention(
                *layer_idx,
                &q,
                &k,
                &v,
                &two_seg_cfg,
                mask,
            )? {
                let b = q.dim(0);
                let query_len = q.dim(2);
                let output = output.transpose_axes(&[0, 2, 1, 3]).reshape(&[
                    b,
                    query_len,
                    self.n_heads * self.head_dim,
                ]);
                return Ok(self.o_proj.forward(&output));
            }
        }

        // Update KV cache.
        let (k, v) = if let Some((cache_ref, layer_idx)) = cache.as_mut() {
            (*cache_ref).update_and_fetch(*layer_idx, &k, &v)?
        } else {
            (k, v)
        };

        self.attend(&q, &k, &v, mask)
    }

    pub fn forward_collect_kv(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        rope_positions: RopePositions<'_>,
    ) -> Result<(Array, Array, Array), Exception> {
        let (q, k, v) = self.project_qkv(x, rope_positions)?;
        let output = self.attend(&q, &k, &v, mask)?;
        Ok((output, k, v))
    }

    pub fn forward_with_shared_kv(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        source_keys: &Array,
        source_values: &Array,
        rope_positions: RopePositions<'_>,
    ) -> Result<Array, Exception> {
        let q = self.project_queries(x, rope_positions)?;
        self.attend(&q, source_keys, source_values, mask)
    }

    /// Cross/self attention that prepends a read-only set of encoder keys and
    /// values to this layer's freshly-projected K/V and attends with an
    /// explicit (bidirectional) mask. Used by the DiffusionGemma decoder,
    /// where each layer reads the encoder KV cache (never writing to it) and
    /// the canvas attends bidirectionally over `[encoder_kv | canvas]`.
    ///
    /// `encoder_keys` / `encoder_values` are `[B, n_kv_heads, enc_len,
    /// head_dim]` (post-norm, post-rope), matching this layer's geometry.
    /// `offset` positions the canvas RoPE after the encoder sequence.
    pub fn forward_with_encoder_kv(
        &mut self,
        x: &Array,
        encoder_keys: &Array,
        encoder_values: &Array,
        mask: Option<&Array>,
        rope_positions: RopePositions<'_>,
    ) -> Result<Array, Exception> {
        let (q, k, v) = self.project_qkv(x, rope_positions)?;
        let k = ops::concatenate_axis(&[encoder_keys, &k], 2);
        let v = ops::concatenate_axis(&[encoder_values, &v], 2);
        self.attend(&q, &k, &v, mask)
    }

    /// Incremental causal encoder attention extending cached prefix K/V with
    /// newly appended tokens, returning `(output, k_all, v_all)`.
    pub fn forward_collect_kv_with_prefix(
        &mut self,
        x: &Array,
        prefix_keys: &Array,
        prefix_values: &Array,
        mask: Option<&Array>,
        rope_positions: RopePositions<'_>,
    ) -> Result<(Array, Array, Array), Exception> {
        let (q, k_new, v_new) = self.project_qkv(x, rope_positions)?;
        let k_all = ops::concatenate_axis(&[prefix_keys, &k_new], 2);
        let v_all = ops::concatenate_axis(&[prefix_values, &v_new], 2);
        let output = self.attend(&q, &k_all, &v_all, mask)?;
        Ok((output, k_all, v_all))
    }
}

// ----------------------------------------------------------------------------
// Decoder layer
// ----------------------------------------------------------------------------

#[derive(Debug)]
pub struct Gemma4DecoderLayer {
    pub input_layernorm: Gemma4RmsNorm,
    pub self_attn: Gemma4Attention,
    pub post_attention_layernorm: Gemma4RmsNorm,
    pub pre_feedforward_layernorm: Gemma4RmsNorm,
    pub mlp: Gemma4Mlp,
    pub post_feedforward_layernorm: Gemma4RmsNorm,
    pub per_layer_input_block: Option<Gemma4PerLayerInputBlock>,
    /// Parallel routed-experts branch, present only on `enable_moe_block`
    /// layers. When `Some`, the dense MLP and the MoE block both feed the
    /// same residual and are summed before `post_feedforward_layernorm`.
    pub moe: Option<Gemma4MoeBlock>,
    /// Per-layer scalar multiplier. The reference stores it as a 1-element
    /// tensor initialised to 1.0; applied as `h = h * layer_scalar` at the
    /// end of the layer forward.
    pub layer_scalar: Param<Array>,
    pub kv_shared_source_layer: Option<usize>,
}
impl_module_params!(
    Gemma4DecoderLayer;
    input_layernorm,
    self_attn,
    post_attention_layernorm,
    pre_feedforward_layernorm,
    mlp,
    post_feedforward_layernorm,
    per_layer_input_block,
    moe,
    layer_scalar
);

impl Gemma4DecoderLayer {
    pub fn new(config: &Gemma4Config, layer_idx: usize) -> Result<Self, Exception> {
        let kv_shared_source_layer = config.kv_shared_source_layer(layer_idx);
        let intermediate =
            if config.use_double_wide_mlp.unwrap_or(false) && kv_shared_source_layer.is_some() {
                config.intermediate_size * 2
            } else {
                config.intermediate_size
            };
        Ok(Self {
            input_layernorm: Gemma4RmsNorm::new(config.hidden_size, config.rms_norm_eps),
            self_attn: Gemma4Attention::new(config, layer_idx)?,
            post_attention_layernorm: Gemma4RmsNorm::new(config.hidden_size, config.rms_norm_eps),
            pre_feedforward_layernorm: Gemma4RmsNorm::new(config.hidden_size, config.rms_norm_eps),
            mlp: Gemma4Mlp::new_with_intermediate(config, intermediate)?,
            post_feedforward_layernorm: Gemma4RmsNorm::new(config.hidden_size, config.rms_norm_eps),
            per_layer_input_block: if config.uses_per_layer_inputs() {
                Some(Gemma4PerLayerInputBlock::new(config)?)
            } else {
                None
            },
            moe: if config.enable_moe_block.unwrap_or(false) {
                Some(Gemma4MoeBlock::new(config)?)
            } else {
                None
            },
            layer_scalar: Param::new(Array::ones_f32(&[1])),
            kv_shared_source_layer,
        })
    }

    fn finish_forward(
        &mut self,
        residual_in: &Array,
        attn_out: &Array,
        layer_input: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = self.post_attention_layernorm.forward(attn_out);
        let h = residual_in.add(&h);

        let residual = h.clone();
        let dense = self
            .mlp
            .forward(&self.pre_feedforward_layernorm.forward(&h))?;
        // MoE layers add a routed-experts branch (reading the RAW residual)
        // in parallel with the dense MLP; both are summed before the shared
        // post-feedforward norm. Dense-only layers pass `dense` through.
        let ffn = if let Some(ref mut moe) = self.moe {
            moe.forward(&dense, &residual)?
        } else {
            dense
        };
        let h = self.post_feedforward_layernorm.forward(&ffn);
        let mut h = residual.add(&h);

        if let Some(layer_input) = layer_input
            && let Some(ref mut block) = self.per_layer_input_block
        {
            h = block.forward(&h, layer_input)?;
        }

        Ok(h.multiply(self.layer_scalar.as_ref()))
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
        layer_input: Option<&Array>,
    ) -> Result<Array, Exception> {
        // Dynamic-path decoder (used by training, parity tests, and
        // generation when the native bridge isn't available). The fused
        // compiled layer blocks live in `pmetal-runtime::gemma4_native`
        // and require pre-transposed weights, so we keep this side on
        // the plain per-op path — `cargo test gemma4_synthetic_parity`
        // exercises exactly what's below.
        let residual = x.clone();
        let h = self.input_layernorm.forward(x);
        let h = self.self_attn.forward(&h, mask, cache, positions)?;
        self.finish_forward(&residual, &h, layer_input)
    }

    pub fn forward_collect_kv(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        rope_positions: RopePositions<'_>,
        layer_input: Option<&Array>,
    ) -> Result<(Array, Array, Array), Exception> {
        let residual = x.clone();
        let h = self.input_layernorm.forward(x);
        let (attn_out, keys, values) =
            self.self_attn
                .forward_collect_kv(&h, mask, rope_positions)?;
        let hidden = self.finish_forward(&residual, &attn_out, layer_input)?;
        Ok((hidden, keys, values))
    }

    pub fn forward_with_shared_kv(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        source_keys: &Array,
        source_values: &Array,
        rope_positions: RopePositions<'_>,
        layer_input: Option<&Array>,
    ) -> Result<Array, Exception> {
        let residual = x.clone();
        let h = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward_with_shared_kv(
            &h,
            mask,
            source_keys,
            source_values,
            rope_positions,
        )?;
        self.finish_forward(&residual, &attn_out, layer_input)
    }
}

// ----------------------------------------------------------------------------
// Model
// ----------------------------------------------------------------------------

#[derive(Debug)]
pub struct Gemma4Model {
    pub embed_tokens: nn::Embedding,
    pub per_layer_inputs: Option<Gemma4PerLayerInputs>,
    pub layers: Vec<Gemma4DecoderLayer>,
    pub norm: Gemma4RmsNorm,
    pub config: Gemma4Config,
    pub embed_scale: f32,
}
impl_module_params!(Gemma4Model; embed_tokens, per_layer_inputs, layers, norm);

impl Gemma4Model {
    pub fn new(config: Gemma4Config) -> Result<Self, Exception> {
        config.pruned_unsupported_blocks()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let per_layer_inputs = if config.uses_per_layer_inputs() {
            Some(Gemma4PerLayerInputs::new(&config)?)
        } else {
            None
        };
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| Gemma4DecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = Gemma4RmsNorm::new(config.hidden_size, config.rms_norm_eps);
        let embed_scale = (config.hidden_size as f32).sqrt();
        Ok(Self {
            embed_tokens,
            per_layer_inputs,
            layers,
            norm,
            config,
            embed_scale,
        })
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, cache, None, None)
    }

    /// The token embedding times `sqrt(hidden_size)`: what the first layer
    /// reads, and what an MTP assistant reads for the newest token.
    ///
    /// `mul_scalar` casts the scalar to the embedding's dtype first. A bare
    /// f32 here promotes a bf16 checkpoint's residual stream to f32 and
    /// carries it through all forty-eight layers.
    pub fn embed_scaled(&self, input_ids: &Array) -> Array {
        self.embed_tokens
            .forward(input_ids)
            .mul_scalar(self.embed_scale)
    }

    /// Forward pass with one rotary position per token, `[seq_len]`.
    ///
    /// Packed training concatenates several sequences into one row, so the
    /// positions have to restart at each boundary instead of running through
    /// it. The block-diagonal mask keeps the content apart; this keeps the
    /// positions apart.
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, None, positions, None)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let h = self.embed_scaled(input_ids);
        let per_layer_inputs = self
            .per_layer_inputs
            .as_ref()
            .map(|inputs| inputs.compute(input_ids, &h))
            .transpose()?;
        if let Some(buf) = capture.as_deref_mut()
            && buf.wants_embedding()
        {
            buf.record_embedding(h.clone());
        }
        // A mask the caller gives (packed sequences' block-diagonal one, a
        // padding mask) says which sequence a token belongs to, not how far
        // back a local layer reaches. Without the window a sliding layer
        // attends to its whole sequence, and the model trained under that mask
        // is not the model served without it.
        let seq_len = input_ids.dim(1);
        let sliding_mask = match mask {
            Some(mask) => Some(restrict_to_sliding_window(
                mask,
                seq_len,
                mask.dim(mask.ndim() - 1),
                self.config.sliding_window,
            )?),
            None => None,
        };
        self.forward_layers(
            h,
            seq_len,
            per_layer_inputs.as_ref(),
            mask,
            sliding_mask.as_ref(),
            cache,
            positions,
            capture,
        )
    }

    /// Forward pass from pre-merged multimodal embeddings `[1, seq, hidden]`.
    ///
    /// Uses `input_ids` with `image_token_id` slots zeroed for
    /// `per_layer_inputs` (E2B/E4B) and builds `(full_mask, sliding_mask)` with
    /// bidirectional intra-image attention when `mask` is `None` and
    /// `use_bidirectional_attention` is `"vision"` or `"all"`.
    pub fn forward_embeddings_with_cache(
        &mut self,
        input_ids: &Array,
        inputs_embeds: &Array,
        image_token_id: u32,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let seq_len = inputs_embeds.dim(1);
        let image_mask = ops::equal(input_ids, &Array::from_i32(image_token_id as i32));
        let per_layer_inputs = self
            .per_layer_inputs
            .as_ref()
            .map(|inputs| {
                let safe_ids = ops::where_fn(&image_mask, &ops::zeros_like(input_ids), input_ids);
                inputs.compute(&safe_ids, inputs_embeds)
            })
            .transpose()?;

        let (auto_full, auto_sliding) = if mask.is_none()
            && matches!(
                self.config.use_bidirectional_attention.as_deref(),
                Some("vision" | "all")
            )
            && image_mask.as_type::<f32>().sum_all().item_f32() > 0.0
        {
            let prefix_len = cache.as_ref().map_or(0, |c| c.seq_len() as i32);
            let block_ids = super::gemma4_vision::derive_image_block_ids(&image_mask);
            let (full_m, sliding_m) = super::gemma4_vision::build_multimodal_masks(
                &block_ids,
                self.config.sliding_window,
                inputs_embeds.dtype(),
            );
            if prefix_len == 0 {
                (Some(full_m), Some(sliding_m))
            } else {
                // Multi-turn image prefill: every new token may attend to cached
                // prefix tokens (bounded by sliding_window on local layers), while
                // keeping bidirectional attention strictly inside each new image block.
                let batch = inputs_embeds.dim(0);
                let out_dtype = inputs_embeds.dtype().as_i32();
                let prefix_full =
                    ops::zeros(&[batch, 1, seq_len, prefix_len], inputs_embeds.dtype());
                let full_cat = ops::concatenate_axis(&[&prefix_full, &full_m], -1);

                let q_pos =
                    ops::arange_from(prefix_len, prefix_len + seq_len).reshape(&[1, 1, seq_len, 1]);
                let k_pos = ops::arange_from(0, prefix_len).reshape(&[1, 1, 1, prefix_len]);
                let win = Array::from_i32(self.config.sliding_window);
                let in_window = ops::less(&q_pos.subtract(&k_pos), &win);
                let zero = Array::from_f32(0.0).as_dtype(out_dtype);
                let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(out_dtype);
                let prefix_sliding = ops::where_fn(&in_window, &zero, &neg_inf)
                    .broadcast_to(&[batch, 1, seq_len, prefix_len]);
                let sliding_cat = ops::concatenate_axis(&[&prefix_sliding, &sliding_m], -1);
                (Some(full_cat), Some(sliding_cat))
            }
        } else {
            (None, None)
        };

        let sliding_override = match mask {
            Some(m) => Some(restrict_to_sliding_window(
                m,
                seq_len,
                m.dim(m.ndim() - 1),
                self.config.sliding_window,
            )?),
            None => None,
        };

        self.forward_layers(
            inputs_embeds.clone(),
            seq_len,
            per_layer_inputs.as_ref(),
            mask.or(auto_full.as_ref()),
            sliding_override.as_ref().or(auto_sliding.as_ref()),
            cache,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layers(
        &mut self,
        mut h: Array,
        seq_len: i32,
        per_layer_inputs: Option<&Array>,
        full_mask: Option<&Array>,
        sliding_mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut local_shared_kv = if cache.is_none() && self.config.num_kv_shared_layers() > 0 {
            Some((0..self.layers.len()).map(|_| None).collect::<Vec<_>>())
        } else {
            None
        };
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let layer_mask = if layer.self_attn.sliding_window.is_some() {
                sliding_mask
            } else {
                full_mask
            };
            let layer_input = per_layer_inputs.map(|inputs| layer_per_input(inputs, i));
            let layer_input_ref = layer_input.as_ref();
            if let Some(shared_source) = layer.kv_shared_source_layer {
                // A shared layer has no cache of its own to count positions
                // in. Its source, an earlier layer, has already taken this
                // call's tokens, so they start that many before its count.
                let rope_positions = RopePositions::resolve(
                    positions,
                    cache
                        .as_ref()
                        .map_or(0, |c| c.rope_offset_for(shared_source) - seq_len),
                );
                if let Some(cache_ref) = cache.as_ref() {
                    let (source_keys, source_values) = cache_ref.get_for_chunk(shared_source, seq_len as usize).ok_or_else(|| {
                        Exception::custom(format!(
                            "Gemma 4 shared-KV layer {i} missing source layer {shared_source} cache"
                        ))
                    })?;
                    h = layer.forward_with_shared_kv(
                        &h,
                        layer_mask,
                        &source_keys,
                        &source_values,
                        rope_positions,
                        layer_input_ref,
                    )?;
                } else {
                    let (source_keys, source_values) = local_shared_kv
                        .as_ref()
                        .and_then(|entries| entries.get(shared_source))
                        .and_then(|entry| entry.as_ref())
                        .ok_or_else(|| {
                            Exception::custom(format!(
                                "Gemma 4 shared-KV layer {i} missing source layer {shared_source} activations"
                            ))
                        })?;
                    h = layer.forward_with_shared_kv(
                        &h,
                        layer_mask,
                        source_keys,
                        source_values,
                        rope_positions,
                        layer_input_ref,
                    )?;
                }
            } else if let Some(ref mut shared_kv) = local_shared_kv {
                let (next_h, keys, values) = layer.forward_collect_kv(
                    &h,
                    layer_mask,
                    RopePositions::resolve(positions, 0),
                    layer_input_ref,
                )?;
                shared_kv[i] = Some((keys, values));
                h = next_h;
            } else {
                let c = cache.as_deref_mut().map(|c| (c, i));
                h = layer.forward(&h, layer_mask, c, positions, layer_input_ref)?;
            }
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(i)
            {
                buf.record_hidden(i, h.clone());
            }
        }
        Ok(self.norm.forward(&h))
    }
}

// ----------------------------------------------------------------------------
// ForCausalLM
// ----------------------------------------------------------------------------

#[derive(Debug)]
pub struct Gemma4ForCausalLM {
    pub model: Gemma4Model,
    pub config: Gemma4Config,
}
impl_module_params!(Gemma4ForCausalLM; model);

impl Gemma4ForCausalLM {
    pub fn new(config: Gemma4Config) -> Result<Self, Exception> {
        let model = Gemma4Model::new(config.clone())?;
        Ok(Self { model, config })
    }

    fn logit_softcap(&self, logits: &Array) -> Array {
        match self.config.final_logit_softcapping {
            Some(cap) => pmetal_runtime::nn::softcap(logits, cap),
            None => logits.clone(),
        }
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_cache(input_ids, mask, cache)?;
        Ok(self.project_logits(&hidden))
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning the last
    /// position's logits, `[B, 1, vocab]`: the tied head and its softcap run on
    /// one hidden state per sequence instead of every prompt token's, for a
    /// caller that samples from the last position alone (a prefill, a decode
    /// step).
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_cache(input_ids, mask, cache)?;
        Ok(self.project_logits(&last_token_hidden(&hidden)))
    }

    pub fn forward_embeddings_with_cache(
        &mut self,
        input_ids: &Array,
        inputs_embeds: &Array,
        image_token_id: u32,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_embeddings_with_cache(
            input_ids,
            inputs_embeds,
            image_token_id,
            mask,
            cache,
        )?;
        Ok(self.project_logits(&hidden))
    }

    pub fn forward_embeddings_with_cache_last(
        &mut self,
        input_ids: &Array,
        inputs_embeds: &Array,
        image_token_id: u32,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_embeddings_with_cache(
            input_ids,
            inputs_embeds,
            image_token_id,
            mask,
            cache,
        )?;
        Ok(self.project_logits(&last_token_hidden(&hidden)))
    }

    /// Forward pass with one rotary position per token; see
    /// [`Gemma4Model::forward_with_positions`].
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        Ok(self.project_logits(&hidden))
    }

    /// Gemma 4 ties embeddings, so logits come off the transposed embed table
    /// and then through the softcap.
    fn project_logits(&mut self, hidden: &Array) -> Array {
        let logits = self.model.embed_tokens.as_linear(hidden);
        self.logit_softcap(&logits)
    }

    /// Replace routed expert tensors with `[1, 1, 1]` placeholders before
    /// loading a checkpoint with `prefer_expert_offload = true`.
    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let Some(ref mut moe) = layer.moe {
                moe.experts.set_placeholder();
            }
        }
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        capture: &mut pmetal_cache::speculative::SpecCapture,
    ) -> Result<Array, Exception> {
        let (_hidden, logits) =
            self.forward_hidden_with_capture(input_ids, mask, cache, capture)?;
        Ok(logits)
    }

    /// Forward pass that returns both final normalized hidden states and logits.
    ///
    /// Gemma 4 MTP assistants consume the target model's final hidden state for
    /// the last accepted token, while the verifier still needs logits. Keeping
    /// this as a single trunk pass avoids recomputing the target block stack.
    pub fn forward_hidden_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        capture: &mut pmetal_cache::speculative::SpecCapture,
    ) -> Result<(Array, Array), Exception> {
        let hidden =
            self.model
                .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
        let logits = self.model.embed_tokens.as_linear(&hidden);
        Ok((hidden, self.logit_softcap(&logits)))
    }

    /// Shard dense attention and MLP projections for Megatron-style tensor
    /// parallelism. Rejects MoE layers cleanly before mutating any weights.
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<(), Exception> {
        let rank = group.rank();
        let raw_world = group.size();
        let world_size = raw_world.max(1);
        if self.config.num_attention_heads % world_size != 0
            || self.config.num_key_value_heads % world_size != 0
            || self
                .config
                .num_global_key_value_heads
                .is_some_and(|g| g % world_size != 0)
        {
            return Err(Exception::custom(format!(
                "Gemma4ForCausalLM: config head counts not divisible by TP world size {world_size}"
            )));
        }
        for (idx, layer) in self.model.layers.iter().enumerate() {
            if layer.moe.is_some() {
                return Err(Exception::custom(format!(
                    "Gemma4ForCausalLM: tensor parallelism is not supported for MoE layer {idx}"
                )));
            }
            validate_gqa_projections(
                rank,
                raw_world,
                &layer.self_attn.q_proj,
                &layer.self_attn.k_proj,
                layer.self_attn.v_proj.as_ref(),
                &layer.self_attn.o_proj,
                layer.self_attn.n_heads,
                layer.self_attn.n_kv_heads,
            )?;
            layer
                .mlp
                .validate_shard_for_tensor_parallel(rank, raw_world)?;
        }
        for layer in &mut self.model.layers {
            shard_gqa_projections(
                group.clone(),
                &mut layer.self_attn.q_proj,
                &mut layer.self_attn.k_proj,
                layer.self_attn.v_proj.as_mut(),
                &mut layer.self_attn.o_proj,
                &mut layer.self_attn.n_heads,
                &mut layer.self_attn.n_kv_heads,
            )?;
            layer.mlp.shard_for_tensor_parallel(group.clone())?;
        }
        for cfg in [&mut self.config, &mut self.model.config] {
            cfg.num_attention_heads /= world_size;
            cfg.num_key_value_heads /= world_size;
            if let Some(ref mut g) = cfg.num_global_key_value_heads {
                *g /= world_size;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    Gemma4ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| l.moe.as_ref().is_some_and(|m| m.experts.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| {
        l.moe
            .as_ref()
            .and_then(|m| m.experts.offloaded.as_ref().map(|(_, e)| e))
    }),
    attach: |this, experts_dir, options| {
        let expected = this.config.num_experts.unwrap_or(0) as usize;
        let moe_layers: Vec<(usize, &mut Gemma4MoeBlock)> = this
            .model
            .layers
            .iter_mut()
            .enumerate()
            .filter_map(|(i, l)| l.moe.as_mut().map(|m| (i, m)))
            .collect();
        crate::common::moe_offload::attach_gated_offload_with_options(
            "Gemma 4",
            experts_dir,
            options,
            expected,
            moe_layers,
            |block, layer_idx, experts| block.experts.attach_offload(layer_idx, experts),
        )
    },
);

// ----------------------------------------------------------------------------
// Weight loading
// ----------------------------------------------------------------------------

/// A checkpoint's tensors, remembering which ones the loader asked for, so the
/// ones nothing asked for can be reported.
struct CheckpointTensors {
    tensors: HashMap<String, Array>,
    claimed: std::cell::RefCell<std::collections::HashSet<String>>,
}

impl CheckpointTensors {
    fn get(&self, key: &str) -> Option<&Array> {
        let tensor = self.tensors.get(key)?;
        self.claimed.borrow_mut().insert(key.to_string());
        Some(tensor)
    }

    /// Keys nothing asked for, sorted.
    fn unclaimed(&self) -> Vec<&str> {
        let claimed = self.claimed.borrow();
        let mut keys: Vec<&str> = self
            .tensors
            .keys()
            .filter(|key| !claimed.contains(*key))
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }
}

/// MLX conversions stack each layer's experts as
/// `experts.switch_glu.{gate,up,down}_proj.weight`, `[E, out, in]`; the module
/// holds them as Hugging Face ships them, `gate_up_proj` `[E, 2·I, H]` (gate
/// first) and `down_proj` `[E, H, I]`. Rewrites the first spelling into the
/// second.
fn fuse_stacked_experts(weights: &mut HashMap<String, Array>) {
    let layers: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(".experts.switch_glu.gate_proj.weight"))
        .map(str::to_string)
        .collect();
    for layer in layers {
        let stacked = |name: &str| format!("{layer}.experts.switch_glu.{name}_proj.weight");
        let fused = format!("{layer}.experts.gate_up_proj");
        // Both spellings, or a half-stacked set: leave it for the loader to
        // report rather than guess.
        if weights.contains_key(&fused)
            || ["gate", "up", "down"]
                .iter()
                .any(|name| !weights.contains_key(&stacked(name)))
        {
            continue;
        }
        let (gate, up, down) = (
            weights.remove(&stacked("gate")).expect("checked above"),
            weights.remove(&stacked("up")).expect("checked above"),
            weights.remove(&stacked("down")).expect("checked above"),
        );
        weights.insert(fused, ops::concatenate_axis(&[&gate, &up], 1));
        weights.insert(format!("{layer}.experts.down_proj"), down);
    }
}

/// Load Gemma 4 weights into an existing [`Gemma4ForCausalLM`] instance.
///
/// Keys arrive in any of the released layouts and are normalised onto the bare
/// `model.*` text tower by
/// [`pmetal_native_models::gemma4_native::normalize_checkpoint_key`]; vision and
/// audio weights are skipped. Experts may be fused (`gate_up_proj`) or stacked
/// per projection (`switch_glu`).
///
/// A tensor the model needs and the checkpoint lacks, or a tensor under
/// `model.layers` that the model has no place for, is an error naming it: both
/// mean the loader does not understand this layout, and the model that results
/// runs on whatever the missing tensor was initialised to.
pub fn load_gemma4_weights(
    model: &mut Gemma4ForCausalLM,
    raw_weights: &HashMap<String, Array>,
) -> Result<LoadReport, Exception> {
    let mut report = LoadReport::default();

    // Strip the multimodal prefix + skip vision / audio tower entries. The
    // rule lives in `pmetal_native_models::gemma4_native` so the native engine and
    // this loader accept exactly the same set of checkpoints.
    let mut normalized: HashMap<String, Array> = raw_weights
        .iter()
        .filter_map(|(key, value)| {
            pmetal_native_models::gemma4_native::normalize_checkpoint_key(key)
                .map(|stripped| (stripped, value.clone()))
        })
        .collect();
    fuse_stacked_experts(&mut normalized);
    let weights = CheckpointTensors {
        tensors: normalized,
        claimed: Default::default(),
    };
    // Tensors a complete checkpoint may leave out: a KV-shared layer reads an
    // earlier layer's keys and values, so releases ship it no `k_proj`,
    // `v_proj` or `k_norm`, and `layer_scalar` is a buffer that defaults to 1.
    let mut optional: std::collections::HashSet<String> = Default::default();

    if let Some(w) = weights.get("model.embed_tokens.weight") {
        model.model.embed_tokens.weight = Param::new(w.clone());
        report.loaded += 1;
    } else {
        return Err(Exception::custom(
            "Gemma 4: missing model.embed_tokens.weight after prefix strip",
        ));
    }
    load_norm(
        &mut model.model.norm.weight,
        &weights,
        "model.norm.weight",
        &mut report,
    );
    if let Some(ref mut per_layer_inputs) = model.model.per_layer_inputs {
        if per_layer_inputs.disk_embed_tokens.is_some() {
            optional.insert("model.embed_tokens_per_layer.weight".to_string());
            let _ = weights.get("model.embed_tokens_per_layer.weight");
        } else if let Some(w) = weights.get("model.embed_tokens_per_layer.weight") {
            per_layer_inputs.embed_tokens.weight = Param::new(w.clone());
            report.loaded += 1;
        } else {
            report
                .skipped
                .push("model.embed_tokens_per_layer.weight".to_string());
        }
        load_linear(
            &mut per_layer_inputs.model_projection,
            &weights,
            "model.per_layer_model_projection",
            &mut report,
        );
        load_norm(
            &mut per_layer_inputs.projection_norm.weight,
            &weights,
            "model.per_layer_projection_norm.weight",
            &mut report,
        );
    }

    for (layer_idx, layer) in model.model.layers.iter_mut().enumerate() {
        let prefix = format!("model.layers.{layer_idx}");
        optional.insert(format!("{prefix}.layer_scalar"));
        if layer.kv_shared_source_layer.is_some() {
            optional.extend(
                [
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.k_norm.weight",
                ]
                .map(|name| format!("{prefix}.{name}")),
            );
        }

        // Load each norm's learnable weight. Inlined to avoid a slice-of-
        // mut-references dance (which would require `**slot` deref through
        // the for-loop binding).
        load_norm(
            &mut layer.input_layernorm.weight,
            &weights,
            &format!("{prefix}.input_layernorm.weight"),
            &mut report,
        );
        load_norm(
            &mut layer.post_attention_layernorm.weight,
            &weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
            &mut report,
        );
        load_norm(
            &mut layer.pre_feedforward_layernorm.weight,
            &weights,
            &format!("{prefix}.pre_feedforward_layernorm.weight"),
            &mut report,
        );
        load_norm(
            &mut layer.post_feedforward_layernorm.weight,
            &weights,
            &format!("{prefix}.post_feedforward_layernorm.weight"),
            &mut report,
        );
        load_norm(
            &mut layer.self_attn.q_norm.weight,
            &weights,
            &format!("{prefix}.self_attn.q_norm.weight"),
            &mut report,
        );
        load_norm(
            &mut layer.self_attn.k_norm.weight,
            &weights,
            &format!("{prefix}.self_attn.k_norm.weight"),
            &mut report,
        );
        if let Some(ref mut block) = layer.per_layer_input_block {
            load_linear(
                &mut block.gate_proj,
                &weights,
                &format!("{prefix}.per_layer_input_gate"),
                &mut report,
            );
            load_linear(
                &mut block.projection,
                &weights,
                &format!("{prefix}.per_layer_projection"),
                &mut report,
            );
            load_norm(
                &mut block.post_norm.weight,
                &weights,
                &format!("{prefix}.post_per_layer_input_norm.weight"),
                &mut report,
            );
        }

        load_linear(
            &mut layer.self_attn.q_proj,
            &weights,
            &format!("{prefix}.self_attn.q_proj"),
            &mut report,
        );
        load_linear(
            &mut layer.self_attn.k_proj,
            &weights,
            &format!("{prefix}.self_attn.k_proj"),
            &mut report,
        );
        if let Some(ref mut v) = layer.self_attn.v_proj {
            load_linear(
                v,
                &weights,
                &format!("{prefix}.self_attn.v_proj"),
                &mut report,
            );
        }
        load_linear(
            &mut layer.self_attn.o_proj,
            &weights,
            &format!("{prefix}.self_attn.o_proj"),
            &mut report,
        );

        load_linear(
            &mut layer.mlp.gate_proj,
            &weights,
            &format!("{prefix}.mlp.gate_proj"),
            &mut report,
        );
        load_linear(
            &mut layer.mlp.up_proj,
            &weights,
            &format!("{prefix}.mlp.up_proj"),
            &mut report,
        );
        load_linear(
            &mut layer.mlp.down_proj,
            &weights,
            &format!("{prefix}.mlp.down_proj"),
            &mut report,
        );

        if let Some(ref mut moe) = layer.moe {
            load_linear(
                &mut moe.router.proj,
                &weights,
                &format!("{prefix}.router.proj"),
                &mut report,
            );
            load_norm(
                &mut moe.router.scale,
                &weights,
                &format!("{prefix}.router.scale"),
                &mut report,
            );
            load_norm(
                &mut moe.router.per_expert_scale,
                &weights,
                &format!("{prefix}.router.per_expert_scale"),
                &mut report,
            );
            if moe.experts.is_placeholder() || moe.experts.is_offloaded() {
                optional.insert(format!("{prefix}.experts.gate_up_proj"));
                optional.insert(format!("{prefix}.experts.down_proj"));
                let _ = weights.get(&format!("{prefix}.experts.gate_up_proj"));
                let _ = weights.get(&format!("{prefix}.experts.down_proj"));
            } else {
                load_norm(
                    &mut moe.experts.gate_up_proj,
                    &weights,
                    &format!("{prefix}.experts.gate_up_proj"),
                    &mut report,
                );
                load_norm(
                    &mut moe.experts.down_proj,
                    &weights,
                    &format!("{prefix}.experts.down_proj"),
                    &mut report,
                );
            }
            load_norm(
                &mut moe.post_feedforward_layernorm_1.weight,
                &weights,
                &format!("{prefix}.post_feedforward_layernorm_1.weight"),
                &mut report,
            );
            load_norm(
                &mut moe.pre_feedforward_layernorm_2.weight,
                &weights,
                &format!("{prefix}.pre_feedforward_layernorm_2.weight"),
                &mut report,
            );
            load_norm(
                &mut moe.post_feedforward_layernorm_2.weight,
                &weights,
                &format!("{prefix}.post_feedforward_layernorm_2.weight"),
                &mut report,
            );
        }

        if let Some(w) = weights.get(&format!("{prefix}.layer_scalar")) {
            layer.layer_scalar = Param::new(w.clone());
            report.loaded += 1;
        } else {
            report.skipped.push(format!("{prefix}.layer_scalar"));
        }
    }

    let missing: Vec<&String> = report
        .skipped
        .iter()
        .filter(|key| !optional.contains(*key))
        .collect();
    if !missing.is_empty() {
        return Err(Exception::custom(format!(
            "Gemma 4: the checkpoint lacks {} tensor(s) the model needs, first: {:?}",
            missing.len(),
            &missing[..missing.len().min(5)]
        )));
    }
    let unclaimed = weights.unclaimed();
    if let Some(stray) = unclaimed
        .iter()
        .find(|key| key.starts_with("model.layers."))
    {
        return Err(Exception::custom(format!(
            "Gemma 4: {} checkpoint tensor(s) have no place in the model, first: {stray:?}; \
             this layout is not one the loader understands",
            unclaimed.len(),
        )));
    }
    if !unclaimed.is_empty() {
        tracing::warn!(
            count = unclaimed.len(),
            first = unclaimed[0],
            "Gemma 4 checkpoint tensors the model does not read"
        );
    }

    Ok(report)
}

fn load_linear(
    linear: &mut nn::Linear,
    weights: &CheckpointTensors,
    prefix: &str,
    report: &mut LoadReport,
) {
    if let Some(w) = weights.get(&format!("{prefix}.weight")) {
        linear.weight = Param::new(w.clone());
        report.loaded += 1;
    } else {
        report.skipped.push(format!("{prefix}.weight"));
    }
}

fn load_norm(
    slot: &mut Param<Array>,
    weights: &CheckpointTensors,
    key: &str,
    report: &mut LoadReport,
) {
    if let Some(w) = weights.get(key) {
        *slot = Param::new(w.clone());
        report.loaded += 1;
    } else {
        report.skipped.push(key.to_string());
    }
}

/// Re-exported so the long-standing `use super::gemma4::LoadReport` in
/// `gemma4_vision` / `diffusion_gemma` keeps working; the type is shared with
/// every other hand-written loader.
pub use crate::architectures::utils::LoadReport;

#[cfg(test)]
mod moe_tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
    use serial_test::serial;

    const VOCAB: i32 = 64;
    const HIDDEN: i32 = 32;
    const NUM_EXPERTS: i32 = 4;
    const TOP_K: i32 = 2;
    const MOE_INTER: i32 = 16;

    /// Tiny 2-layer (1 sliding, 1 full) Gemma 4 text config. `moe` toggles the
    /// always-on MoE block.
    fn tiny_config(moe: bool) -> Gemma4Config {
        Gemma4Config {
            model_type: "gemma4_text".to_string(),
            vocab_size: VOCAB,
            hidden_size: HIDDEN,
            intermediate_size: 48,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            global_head_dim: Some(16),
            num_global_key_value_heads: Some(1),
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            attention_k_eq_v: true,
            tie_word_embeddings: true,
            sliding_window: 8,
            final_logit_softcapping: Some(30.0),
            layer_types: vec![
                "sliding_attention".to_string(),
                "full_attention".to_string(),
            ],
            rope_parameters: None,
            _raw_rope_parameters: None,
            hidden_size_per_layer_input: None,
            vocab_size_per_layer_input: None,
            hidden_activation: Some("gelu_pytorch_tanh".to_string()),
            num_kv_shared_layers: None,
            use_double_wide_mlp: Some(false),
            enable_moe_block: Some(moe),
            num_experts: moe.then_some(NUM_EXPERTS),
            top_k_experts: moe.then_some(TOP_K),
            moe_intermediate_size: moe.then_some(MOE_INTER),
            use_bidirectional_attention: None,
        }
    }

    fn max_abs_diff(a: &Array, b: &Array, len: usize) -> f32 {
        let mut a = a.clone();
        let mut b = b.clone();
        let av = a.to_f32_vec(len).expect("a vec");
        let bv = b.to_f32_vec(len).expect("b vec");
        av.iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Packing the attention projections (QLoRA's base) keeps `forward` close
    /// to the dense output: the attention reaches its projections only
    /// through `Linear::forward`, never their stored weight.
    #[test]
    #[serial_test::serial]
    fn local_verify_cache_matches_full_history_after_rejection() {
        let mut c = tiny_config(false);
        c.sliding_window = 2;
        crate::dispatcher::check_local_verify_cache(crate::DynamicModel::Gemma4(
            Gemma4ForCausalLM::new(c).unwrap(),
        ));
    }

    #[test]
    #[serial]
    fn shared_local_verify_cache_preserves_early_queries() {
        let mut c = tiny_config(false);
        c.sliding_window = 2;
        c.num_hidden_layers = 4;
        c.layer_types.extend_from_within(..);
        c.num_kv_shared_layers = Some(2);
        crate::dispatcher::check_local_verify_cache(crate::DynamicModel::Gemma4(
            Gemma4ForCausalLM::new(c).unwrap(),
        ));
    }

    #[test]
    #[serial]
    fn packed_projections_preserve_attention_within_tolerance() {
        use pmetal_runtime::compat::{Dtype, VisitLinears, random};
        use pmetal_runtime::native_weight::QuantParams;
        let rand = |shape: &[i32]| random::uniform_range(-0.5, 0.5, shape, Dtype::Float32);
        let cfg = tiny_config(false);
        let mut attn = Gemma4Attention::new(&cfg, 0).unwrap();
        let out_q = attn.n_heads * attn.head_dim;
        let out_kv = attn.n_kv_heads * attn.head_dim;
        attn.q_proj.weight = Param::new(rand(&[out_q, HIDDEN]));
        attn.k_proj.weight = Param::new(rand(&[out_kv, HIDDEN]));
        if let Some(v) = attn.v_proj.as_mut() {
            v.weight = Param::new(rand(&[out_kv, HIDDEN]));
        }
        attn.o_proj.weight = Param::new(rand(&[HIDDEN, out_q]));

        let x = rand(&[1, 5, HIDDEN]);
        let dense = attn.forward(&x, None, None, None).unwrap();
        let mut packed = 0;
        attn.visit_linears_mut("", &mut |_, linear| {
            linear
                .quantize(QuantParams {
                    group_size: 32,
                    bits: 8,
                    mode: pmetal_runtime::QuantizedMode::Affine,
                })
                .unwrap();
            packed += 1;
        });
        assert_eq!(packed, 3 + usize::from(attn.v_proj.is_some()));
        let quant = attn.forward(&x, None, None, None).unwrap();

        let len = (5 * HIDDEN) as usize;
        let mut dense_c = dense.clone();
        let scale = dense_c
            .to_f32_vec(len)
            .unwrap()
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1e-3);
        let d = max_abs_diff(&dense, &quant, len);
        assert!(
            d < 0.15 * scale,
            "8-bit quantized attention diverged: diff={d}, scale={scale}"
        );
    }

    /// The pre-transposed expert cache must produce output identical to the
    /// inline-transpose reference path, and must refresh when the underlying
    /// weights are replaced (load / merge).
    #[test]
    #[serial]
    fn expert_cache_matches_reference_and_refreshes() {
        use pmetal_runtime::compat::{Dtype, random};
        let n = 6;
        let len = (n * HIDDEN) as usize;
        let rand = |shape: &[i32]| random::uniform_range(-0.5, 0.5, shape, Dtype::Float32);

        let mut experts = Gemma4Experts::new(NUM_EXPERTS, MOE_INTER, HIDDEN).unwrap();
        experts.gate_up_proj = Param::new(rand(&[NUM_EXPERTS, 2 * MOE_INTER, HIDDEN]));
        experts.down_proj = Param::new(rand(&[NUM_EXPERTS, HIDDEN, MOE_INTER]));

        let mut router = Gemma4Router::new(HIDDEN, NUM_EXPERTS, TOP_K, 1e-6).unwrap();
        let x = random::uniform_range(-1.0, 1.0, &[n, HIDDEN], Dtype::Float32);
        let (idx, w) = router.route(&x).unwrap();

        let reference = experts.forward_reference(&x, &idx, &w).unwrap();
        let cached = experts.forward(&x, &idx, &w).unwrap();
        assert!(
            max_abs_diff(&cached, &reference, len) < 1e-6,
            "cached expert forward drifted from reference"
        );

        // Replace the weights: the Array::id() signature changes, so the cache
        // must rebuild rather than serve stale transposed tensors.
        experts.gate_up_proj = Param::new(rand(&[NUM_EXPERTS, 2 * MOE_INTER, HIDDEN]));
        let reference2 = experts.forward_reference(&x, &idx, &w).unwrap();
        let cached2 = experts.forward(&x, &idx, &w).unwrap();
        assert!(
            max_abs_diff(&cached2, &reference2, len) < 1e-6,
            "expert cache failed to refresh after weight change"
        );
    }

    /// Quantized (QLoRA) experts via `gather_qmm` must track the dense expert
    /// forward within 8-bit quantization tolerance, and `quantize` must reject an
    /// unsupported group size instead of aborting. Uses `H`/`I` divisible by the
    /// minimum group size (32).
    #[test]
    #[serial]
    fn quantized_experts_match_dense_within_tolerance() {
        use pmetal_runtime::compat::{Dtype, random};
        let (h, i, e, k, n) = (64, 32, NUM_EXPERTS, TOP_K, 6);
        let rand = |shape: &[i32]| random::uniform_range(-0.3, 0.3, shape, Dtype::Float32);

        let mut experts = Gemma4Experts::new(e, i, h).unwrap();
        experts.gate_up_proj = Param::new(rand(&[e, 2 * i, h]));
        experts.down_proj = Param::new(rand(&[e, h, i]));

        let mut router = Gemma4Router::new(h, e, k, 1e-6).unwrap();
        let x = random::uniform_range(-1.0, 1.0, &[n, h], Dtype::Float32);
        let (idx, w) = router.route(&x).unwrap();

        // A bad group size must error cleanly (not abort the process).
        assert!(
            experts.quantize(48, 8).is_err(),
            "48 is not a valid group size"
        );

        let dense = experts.forward(&x, &idx, &w).unwrap();
        experts.quantize(32, 8).unwrap();
        let quant = experts.forward(&x, &idx, &w).unwrap();

        let len = (n * h) as usize;
        let mut dense_c = dense.clone();
        let scale = dense_c
            .to_f32_vec(len)
            .unwrap()
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1e-3);
        let d = max_abs_diff(&dense, &quant, len);
        assert!(
            d < 0.2 * scale,
            "8-bit quantized experts diverged: diff={d}, scale={scale}"
        );
    }

    /// Packed experts with their dense twin: the same layer with the packed
    /// weights unpacked, so the two compute the same function.
    fn packed_and_unpacked_experts(
        e: i32,
        i: i32,
        h: i32,
        group: i32,
        bits: i32,
        dtype: Dtype,
    ) -> (Gemma4Experts, Gemma4Experts) {
        let rand = |shape: &[i32]| {
            random::uniform_range(-0.3, 0.3, shape, Dtype::Float32).as_dtype(dtype.as_i32())
        };
        let mut packed = Gemma4Experts::new(e, i, h).unwrap();
        packed.gate_up_proj = Param::new(rand(&[e, 2 * i, h]));
        packed.down_proj = Param::new(rand(&[e, h, i]));
        packed.quantize(group, bits).unwrap();
        let q = packed.quant.as_ref().unwrap();
        let mut dense = Gemma4Experts::new(e, i, h).unwrap();
        dense.gate_up_proj = Param::new(q.gate_up.0.dequantize(
            &q.gate_up.1,
            &q.gate_up.2,
            group,
            bits,
        ));
        dense.down_proj = Param::new(q.down.0.dequantize(&q.down.1, &q.down.2, group, bits));
        (packed, dense)
    }

    /// The gradient with respect to the tokens through packed experts, which
    /// QLoRA training takes to reach every adapter below an MoE layer.
    ///
    /// MLX's `GatherQMM::vjp` has the gradient with respect to `x` (a
    /// `gather_qmm` against the transposed packed weight, in the MLX this
    /// workspace pins). It refuses only the indices and the packed
    /// weight, and the router's indices never enter the trace. So the fused
    /// kernel trains: its gradient matches the unpacked layer's, and a
    /// central difference of the loss along it.
    #[test]
    #[serial]
    fn packed_experts_backpropagate_to_the_tokens() {
        use pmetal_runtime::inline_array::value_and_grad;
        random::seed(21);
        let (h, i, e, k, n) = (64, 32, NUM_EXPERTS, TOP_K, 6);
        let (packed, mut dense) = packed_and_unpacked_experts(e, i, h, 32, 4, Dtype::Float32);
        let mut router = Gemma4Router::new(h, e, k, 1e-6).unwrap();
        let x = random::uniform_range(-1.0, 1.0, &[n, h], Dtype::Float32);
        let (idx, w) = router.route(&x).unwrap();
        let probe = random::uniform_range(-1.0, 1.0, &[n, h], Dtype::Float32);
        let loss = |y: Array| y.multiply(&probe).sum_all();

        let (_, fused) = value_and_grad(
            |a| loss(packed.forward_quantized(&a[0], &idx, &w).unwrap()),
            std::slice::from_ref(&x),
            &[],
        );
        let (_, unpacked) = value_and_grad(
            |a| loss(dense.forward(&a[0], &idx, &w).unwrap()),
            std::slice::from_ref(&x),
            &[],
        );
        pmetal_runtime::check_unobserved_error().expect("a bridge op threw");
        let g = &fused[0];
        let scale = g.abs().max(None).item_f32();
        let diff = g.subtract(&unpacked[0]).abs().max(None).item_f32();
        assert!(
            scale > 0.0,
            "the packed experts gave the tokens no gradient"
        );
        assert!(
            diff <= 1e-4 * scale,
            "gather_qmm's gradient is off the unpacked layer's by {diff} (scale {scale})"
        );

        // Along the gradient's own direction the loss changes at |g|.
        // Richardson over (H, H/2) and (H/2, H/4), failing only if both
        // disagree: the experts are linear in the tokens for fixed routing,
        // so neither should.
        let norm = g.square().sum_all().sqrt().item_f32();
        let u = g.divide(&Array::from_f32(norm));
        let at = |step: f32| {
            let moved = x.add(&u.multiply(&Array::from_f32(step)));
            loss(packed.forward_quantized(&moved, &idx, &w).unwrap()).item_f32()
        };
        let d = |step: f32| (at(step) - at(-step)) / (2.0 * step);
        let h0 = 1e-2;
        let r1 = (4.0 * d(h0 / 2.0) - d(h0)) / 3.0;
        let r2 = (4.0 * d(h0 / 4.0) - d(h0 / 2.0)) / 3.0;
        let off = |r: f32| (r - norm).abs() > 1e-2 * norm;
        assert!(
            !(off(r1) && off(r2)),
            "|g| {norm} vs the loss's slope along g {r1}, {r2}"
        );
        pmetal_runtime::check_unobserved_error().expect("a bridge op threw");
    }

    /// The MoE block is built only when `enable_moe_block` is set, and is
    /// wired into the module-parameter tree (so load / train / eval traverse
    /// it). A dense config leaves every layer's `moe` as `None`.
    #[test]
    #[serial]
    fn moe_block_present_only_when_enabled_and_wired() {
        let dense = Gemma4ForCausalLM::new(tiny_config(false)).unwrap();
        assert!(dense.model.layers.iter().all(|l| l.moe.is_none()));

        let moe = Gemma4ForCausalLM::new(tiny_config(true)).unwrap();
        assert!(moe.model.layers.iter().all(|l| l.moe.is_some()));

        // The MoE tensors must appear in the flattened parameter map.
        let params = moe.flatten_params();
        assert!(
            params.keys().any(|k| k.ends_with("experts.gate_up_proj")),
            "expected fused expert weights in the param tree"
        );
        assert!(
            params
                .keys()
                .any(|k| k.ends_with("router.per_expert_scale")),
            "expected router per-expert scale in the param tree"
        );
    }

    /// An MoE model runs end-to-end through the parallel dense+MoE layer and
    /// produces finite, correctly-shaped logits.
    #[test]
    #[serial]
    fn moe_forward_runs_and_is_finite() {
        let mut model = Gemma4ForCausalLM::new(tiny_config(true)).unwrap();
        let input_ids = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();
        assert_eq!(logits.shape(), &[1, 4, VOCAB]);

        let host = {
            let l = logits.as_type::<f32>();
            l.eval();
            l.as_slice::<f32>().to_vec()
        };
        assert!(
            host.iter().all(|v| v.is_finite()),
            "MoE forward produced non-finite logits"
        );
    }

    /// A bf16 model's residual stream stays bf16 through every block: the
    /// routed experts, the per-layer inputs, the layer scalar and the
    /// embedding scale each carry a constant (or an f32 routing weight) that
    /// promotes the stream to f32 if it is built as an f32 array. One such op
    /// carries f32 through every layer after it, doubling what a training step
    /// holds and diverging from the engine that serves the model.
    #[test]
    #[serial]
    fn residual_stream_stays_in_the_models_dtype() {
        let bf16 = Dtype::Bfloat16.as_i32();
        let mut per_layer = tiny_config(false);
        per_layer.hidden_size_per_layer_input = Some(8);
        per_layer.vocab_size_per_layer_input = Some(VOCAB);
        for (label, config) in [
            ("dense", tiny_config(false)),
            ("MoE", tiny_config(true)),
            ("per-layer inputs", per_layer),
        ] {
            let mut model = Gemma4ForCausalLM::new(config).unwrap();
            // Non-trivial weights, in the model's dtype.
            for (_, p) in model.flatten_params_mut() {
                let w = random::uniform_range(-0.3, 0.3, p.shape(), Dtype::Float32);
                *p = w.as_dtype(bf16);
            }
            let ids = Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]);
            let hidden = model.model.forward_with_cache(&ids, None, None).unwrap();
            let logits = model.forward(&ids, None).unwrap();
            pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
            assert_eq!(hidden.dtype_raw(), bf16, "{label}: trunk output dtype");
            assert_eq!(logits.dtype_raw(), bf16, "{label}: logits dtype");
        }
    }

    /// Two sequences packed into one row, under the block-diagonal causal mask
    /// packed training builds, give each sequence what it gets alone. The mask
    /// alone is a causal one; a sliding layer that took it as the whole story
    /// would attend past its window inside every sequence longer than the
    /// window, and the model trained would not be the model served.
    #[test]
    #[serial]
    fn packed_sequences_keep_their_sliding_window() {
        for moe in [false, true] {
            random::seed(9);
            let mut model = Gemma4ForCausalLM::new(tiny_config(moe)).unwrap();
            for (_, p) in model.flatten_params_mut() {
                *p = random::uniform_range(-0.5, 0.5, p.shape(), Dtype::Float32);
            }
            let (first, second) = (11usize, 13usize); // window 8
            let n = first + second;
            let mut mask = vec![f32::NEG_INFINITY; n * n];
            for (start, len) in [(0, first), (first, second)] {
                for i in 0..len {
                    for j in 0..=i {
                        mask[(start + i) * n + start + j] = 0.0;
                    }
                }
            }
            let mask = Array::from_f32_slice(&mask, &[1, 1, n as i32, n as i32]);
            let positions: Vec<i32> = (0..first as i32).chain(0..second as i32).collect();
            let positions = Array::from_slice(&positions, &[n as i32]);
            let tokens: Vec<i32> = (0..n as i32).map(|i| (i * 7 + 3) % VOCAB).collect();
            let vocab = VOCAB as usize;

            let packed = Array::from_slice(&tokens, &[1, n as i32]);
            let mut logits = model
                .forward_with_positions(&packed, Some(&mask), Some(&positions))
                .unwrap();
            let packed_logits = logits.to_f32_vec(n * vocab).unwrap();
            for (start, len) in [(0, first), (first, second)] {
                let alone = Array::from_slice(&tokens[start..start + len], &[1, len as i32]);
                let mut logits = model.forward(&alone, None).unwrap();
                let alone_logits = logits.to_f32_vec(len * vocab).unwrap();
                let rows = &packed_logits[start * vocab..(start + len) * vocab];
                let worst = rows
                    .iter()
                    .zip(&alone_logits)
                    .map(|(g, w)| (g - w).abs())
                    .fold(0.0f32, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) });
                assert!(
                    worst < 1e-3,
                    "moe={moe}: a packed sequence is off by {worst}"
                );
            }
            pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
        }
    }

    /// A checkpoint holding exactly the model's own tensors, under the names a
    /// checkpoint gives them (the module nests the routed branch under `moe`,
    /// which checkpoints do not).
    fn own_tensors(model: &Gemma4ForCausalLM) -> HashMap<String, Array> {
        model
            .flatten_params()
            .iter()
            .map(|(key, value)| (key.replace(".moe.", "."), value.clone()))
            .collect()
    }

    /// The loader claims every tensor of the model it loads, MoE branch
    /// included, and reports none missing.
    #[test]
    #[serial]
    fn load_gemma4_weights_claims_every_parameter() {
        for moe in [false, true] {
            let mut model = Gemma4ForCausalLM::new(tiny_config(moe)).unwrap();
            let weights = own_tensors(&model);
            let report = load_gemma4_weights(&mut model, &weights).unwrap();
            assert_eq!(report.loaded, weights.len(), "moe={moe}");
            assert!(report.skipped.is_empty(), "moe={moe}: {:?}", report.skipped);
        }
    }

    /// A tensor the model needs and the checkpoint lacks is an error, wherever
    /// it is: this used to leave the layer on its initial value and log it.
    #[test]
    #[serial]
    fn load_gemma4_weights_refuses_a_missing_tensor() {
        let mut model = Gemma4ForCausalLM::new(tiny_config(true)).unwrap();
        for victim in [
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.0.experts.down_proj",
            "model.layers.1.router.per_expert_scale",
            "model.norm.weight",
        ] {
            let mut weights = own_tensors(&model);
            assert!(weights.remove(victim).is_some(), "{victim} is a parameter");
            let err = match load_gemma4_weights(&mut model, &weights) {
                Ok(report) => panic!("{victim} is missing, yet the load succeeded: {report:?}"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains(victim), "{err}");
        }
    }

    /// A tensor under `model.layers` with no place in the model is an error
    /// too: it is the layout the loader does not understand.
    #[test]
    #[serial]
    fn load_gemma4_weights_refuses_a_stray_layer_tensor() {
        let mut model = Gemma4ForCausalLM::new(tiny_config(false)).unwrap();
        let mut weights = own_tensors(&model);
        let stray = "model.layers.0.experts.switch_glu.gate_proj.weight";
        weights.insert(stray.to_string(), Array::zeros_f32(&[2, 2, 2]));
        let err = load_gemma4_weights(&mut model, &weights)
            .expect_err("a stray tensor loaded")
            .to_string();
        assert!(err.contains(stray), "{err}");
        // What is not under a layer is a warning: a checkpoint's `lm_head`
        // when the embeddings are tied, say.
        weights.remove(stray);
        weights.insert("lm_head.weight".to_string(), Array::zeros_f32(&[2, 2]));
        load_gemma4_weights(&mut model, &weights).expect("a stray lm_head is not an error");
    }

    /// A KV-shared layer reads an earlier layer's keys and values, so releases
    /// ship it no `k_proj`, `v_proj` or `k_norm`; that is not a missing tensor.
    #[test]
    #[serial]
    fn load_gemma4_weights_accepts_a_shared_layer_without_kv() {
        let mut config = tiny_config(false);
        config.num_hidden_layers = 4;
        config.layer_types = ["sliding_attention", "full_attention"]
            .iter()
            .cycle()
            .take(4)
            .map(|s| s.to_string())
            .collect();
        config.num_kv_shared_layers = Some(2);
        let mut model = Gemma4ForCausalLM::new(config).unwrap();
        let shared: Vec<usize> = (0..4)
            .filter(|&i| model.model.layers[i].kv_shared_source_layer.is_some())
            .collect();
        assert_eq!(shared, [2, 3]);
        let mut weights = own_tensors(&model);
        for i in shared {
            for name in [
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.k_norm.weight",
            ] {
                weights.remove(&format!("model.layers.{i}.{name}"));
            }
        }
        load_gemma4_weights(&mut model, &weights).expect("shared layers need no keys or values");
    }

    /// MLX conversions stack experts as `switch_glu.{gate,up,down}_proj`,
    /// `[E, out, in]`. They load as the fused layout the module holds, gate
    /// first.
    #[test]
    #[serial]
    fn load_gemma4_weights_fuses_stacked_experts() {
        let mut model = Gemma4ForCausalLM::new(tiny_config(true)).unwrap();
        let mut weights = own_tensors(&model);
        let rand = |shape: &[i32]| random::uniform_range(-0.5, 0.5, shape, Dtype::Float32);
        let (e, i, h) = (NUM_EXPERTS, MOE_INTER, HIDDEN);
        let (gate, up, down) = (rand(&[e, i, h]), rand(&[e, i, h]), rand(&[e, h, i]));
        for layer in 0..2 {
            let p = format!("model.layers.{layer}.experts");
            weights.remove(&format!("{p}.gate_up_proj"));
            weights.remove(&format!("{p}.down_proj"));
            weights.insert(format!("{p}.switch_glu.gate_proj.weight"), gate.clone());
            weights.insert(format!("{p}.switch_glu.up_proj.weight"), up.clone());
            weights.insert(format!("{p}.switch_glu.down_proj.weight"), down.clone());
        }
        load_gemma4_weights(&mut model, &weights).expect("stacked experts load");

        let fused = model.model.layers[1]
            .moe
            .as_ref()
            .unwrap()
            .experts
            .gate_up_proj
            .as_ref();
        assert_eq!(fused.shape(), &[e, 2 * i, h]);
        let want = ops::concatenate_axis(&[&gate, &up], 1);
        assert_eq!(max_abs_diff(fused, &want, (e * 2 * i * h) as usize), 0.0);
        let down_loaded = model.model.layers[0]
            .moe
            .as_ref()
            .unwrap()
            .experts
            .down_proj
            .as_ref();
        assert_eq!(max_abs_diff(down_loaded, &down, (e * h * i) as usize), 0.0);
    }

    #[test]
    #[serial]
    fn dynamic_model_gemma4_ple_offload_and_donor_override() {
        use crate::dispatcher::{DynamicModel, DynamicModelLoadOptions};
        use pmetal_runtime::disk_embedding::PleOffloadMode;

        random::seed(7);
        let mut config = tiny_config(false);
        config.hidden_size_per_layer_input = Some(8);
        config.vocab_size_per_layer_input = Some(VOCAB);

        let src = Gemma4ForCausalLM::new(config.clone()).unwrap();
        let to_ckpt_key = |k: &str| {
            k.replace(".moe.", ".")
                .replace(".per_layer_input_block.gate_proj", ".per_layer_input_gate")
                .replace(".per_layer_input_block.projection", ".per_layer_projection")
                .replace(
                    ".per_layer_input_block.post_norm",
                    ".post_per_layer_input_norm",
                )
                .replace(
                    "model.per_layer_inputs.model_projection",
                    "model.per_layer_model_projection",
                )
                .replace(
                    "model.per_layer_inputs.embed_tokens",
                    "model.embed_tokens_per_layer",
                )
                .replace(
                    "model.per_layer_inputs.projection_norm",
                    "model.per_layer_projection_norm",
                )
        };

        let mut donor_entries: Vec<(String, Array)> = Vec::new();
        let mut base_entries: Vec<(String, Array)> = Vec::new();
        for (k, v) in src.flatten_params() {
            let arr = v.as_dtype(Dtype::Bfloat16.as_i32());
            arr.eval();
            let ck = to_ckpt_key(&k);
            let is_ple = ck.starts_with("model.embed_tokens_per_layer.")
                || ck.starts_with("model.per_layer_model_projection.")
                || ck.starts_with("model.per_layer_projection_norm.")
                || ck.contains(".per_layer_input_gate.")
                || ck.contains(".per_layer_projection.")
                || ck.contains(".post_per_layer_input_norm.");
            donor_entries.push((ck.clone(), arr.clone()));
            if is_ple {
                let z = pmetal_runtime::compat::ops::zeros_dtype(arr.shape(), Dtype::Bfloat16);
                z.eval();
                base_entries.push((ck, z));
            } else {
                base_entries.push((ck, arr));
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().join("base");
        let donor_dir = dir.path().join("donor");
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::create_dir_all(&donor_dir).unwrap();
        let cfg_json = serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4_text",
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "global_head_dim": config.global_head_dim,
            "num_global_key_value_heads": config.num_global_key_value_heads,
            "max_position_embeddings": config.max_position_embeddings,
            "rms_norm_eps": config.rms_norm_eps,
            "attention_k_eq_v": config.attention_k_eq_v,
            "tie_word_embeddings": config.tie_word_embeddings,
            "sliding_window": config.sliding_window,
            "final_logit_softcapping": config.final_logit_softcapping,
            "layer_types": config.layer_types,
            "hidden_size_per_layer_input": config.hidden_size_per_layer_input,
            "vocab_size_per_layer_input": config.vocab_size_per_layer_input,
            "hidden_activation": config.hidden_activation,
            "use_double_wide_mlp": config.use_double_wide_mlp,
            "enable_moe_block": config.enable_moe_block,
        });
        std::fs::write(base_dir.join("config.json"), cfg_json.to_string()).unwrap();
        std::fs::write(donor_dir.join("config.json"), cfg_json.to_string()).unwrap();

        let save = |p: &std::path::Path, items: &[(String, Array)]| {
            let refs: Vec<(&str, &Array)> = items.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Array::save_safetensors(p.join("model.safetensors").to_str().unwrap(), &refs).unwrap();
        };
        save(&base_dir, &base_entries);
        save(&donor_dir, &donor_entries);

        let mut ref_model =
            DynamicModel::load_with_options(&donor_dir, DynamicModelLoadOptions::default())
                .unwrap();
        let mut swapped = DynamicModel::load_with_options(
            &base_dir,
            DynamicModelLoadOptions {
                ple_model_dir: Some(donor_dir),
                ple_offload: PleOffloadMode::On,
                ..Default::default()
            },
        )
        .unwrap();

        let ids = Array::from_slice(&[2i32, 5, 9, 12], &[1, 4]);
        let ref_logits = ref_model.forward(&ids, None).unwrap();
        let got_logits = swapped.forward(&ids, None).unwrap();
        let len = (4 * VOCAB) as usize;
        let diff = max_abs_diff(&ref_logits, &got_logits, len);
        assert!(diff < 1e-3, "gemma4 PLE offload + donor diff = {diff}");
    }

    #[test]
    #[serial]
    fn disk_ple_lookup_failure_returns_err_instead_of_panicking() {
        use pmetal_runtime::disk_embedding::{DiskEmbeddingTable, DiskRowRange, RowEncoding};

        let mut config = tiny_config(false);
        config.hidden_size_per_layer_input = Some(8);
        config.vocab_size_per_layer_input = Some(VOCAB);

        let dir = tempfile::tempdir().unwrap();
        let truncated_path = dir.path().join("truncated_ple.bin");
        // Empty file: any row read hits UnexpectedEof.
        std::fs::write(&truncated_path, []).unwrap();
        let file = Arc::new(std::fs::File::open(&truncated_path).unwrap());

        let total_ple_dim = (config.num_hidden_layers * config.per_layer_input_dim()) as usize;
        let table = Arc::new(DiskEmbeddingTable::new(
            vec![DiskRowRange {
                file,
                start: 0,
                rows: config.per_layer_input_vocab_size() as u64,
                scales: None,
                biases: None,
            }],
            total_ple_dim,
            RowEncoding::Bf16,
            Dtype::Bfloat16,
        ));

        let mut model = Gemma4ForCausalLM::new(config).unwrap();
        model
            .model
            .per_layer_inputs
            .as_mut()
            .unwrap()
            .set_disk_embed_tokens(table);

        let ids = Array::from_slice(&[1i32, 2], &[1, 2]);
        let embeds = Array::zeros_f32(&[1, 2, HIDDEN]);

        // Direct compute() returns Err instead of panicking.
        let compute_err = model
            .model
            .per_layer_inputs
            .as_ref()
            .unwrap()
            .compute(&ids, &embeds)
            .expect_err("truncated disk PLE file must return Err");
        assert!(
            compute_err
                .to_string()
                .contains("Gemma 4 disk PLE lookup failed"),
            "unexpected error: {compute_err}"
        );

        // Full model forward() propagates the Err cleanly.
        let fwd_err = model
            .forward(&ids, None)
            .expect_err("model forward must propagate disk PLE Err");
        assert!(
            fwd_err
                .to_string()
                .contains("Gemma 4 disk PLE lookup failed"),
            "unexpected error: {fwd_err}"
        );
    }

    #[test]
    fn test_gemma4_double_wide_mlp_and_ple_bf16_dtype() {
        let mut config = tiny_config(false);
        config.num_hidden_layers = 4;
        config.num_kv_shared_layers = Some(2);
        config.use_double_wide_mlp = Some(true);

        let model = Gemma4ForCausalLM::new(config.clone()).unwrap();
        // Layers 0..2 own KV -> normal intermediate_size; layers 2..4 share KV -> 2x.
        assert_eq!(
            model.model.layers[0].mlp.gate_proj.weight.dim(0),
            config.intermediate_size
        );
        assert_eq!(
            model.model.layers[1].mlp.gate_proj.weight.dim(0),
            config.intermediate_size
        );
        assert_eq!(
            model.model.layers[2].mlp.gate_proj.weight.dim(0),
            config.intermediate_size * 2
        );
        assert_eq!(
            model.model.layers[3].mlp.gate_proj.weight.dim(0),
            config.intermediate_size * 2
        );
    }
}
