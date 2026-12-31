//! Standalone Qwen3/Qwen3.5 inference engine, independent of pmetal-models.
//!
//! Supports three variants:
//!   - **Qwen3 dense** (`model_type = "qwen3"`): standard attention (no gate), full RoPE.
//!   - **Qwen3.5 dense** (`model_type = "qwen3_5"` / `"qwen3_5_text"`): gated attention,
//!     partial RoPE, GDN layers.
//!   - **Qwen3.5 MoE** (same type fields but `num_experts > 0`): like Qwen3.5 dense but
//!     MLP replaced with routed expert dispatch (SwitchGLU) plus a shared expert.
//!
//! Every op on the hot path uses [`InlineArray`](pmetal_runtime::InlineArray) (stack-allocated `mlx::core::array`,
//! direct C++ bridge). This eliminates ALL per-op heap allocation, matching
//! Python/nanobind's direct C++ binding performance.
//!
//! The stack is split across focused submodules:
//!   * `weights` — layer + model weight bundles + Hadamard/QJL/outlier preconditioning
//!   * `cache` — GDN state + KV caches (bf16 / affine-quantized / TurboQuant)
//!   * `load` — safetensors loading + sanitization + expert stacking
//!   * `attention` — per-position RoPE + attn_forward + tree-verify variant
//!   * `mlp_moe` — dense SwiGLU + SwitchGLU MoE + GDN step
//!   * `forward` — forward_step + capture + tree-verify + compact/rollback
//!   * `speculative` — rewinding GDN layers to a verified block's accepted prefix
//!   * [`generate`] — prefill/prime/generate loops + benchmarks

use crate::{RuntimeError, RuntimeResult};
use serde::Deserialize;

mod attention;
mod cache;
pub mod family;
mod forward;
mod generate;
mod load;
mod mlp_moe;
pub mod mrope;
mod speculative;
mod weights;

pub use cache::{
    GdnCache, KvLayerCache, MixedBitConfig, NativeCache, NativeTurboQuantCheckpoint,
    QuantCacheConfig, QuantizedTuple,
};
pub use forward::{
    compact_tree_cache, compact_tree_cache_with_gdn, embed_tokens, forward_embeddings_hidden,
    forward_embeddings_last, forward_step, forward_step_hidden, forward_step_hidden_recording,
    forward_step_last, forward_step_tree_verify, forward_step_with_capture, lm_head,
    prefill_last_logits, rollback_cache, try_forward_step_tree_verify,
    try_forward_step_tree_verify_pruned, try_rollback_cache,
};
pub use generate::{
    benchmark_trial, generate, prefill_chunk, prefill_first_token, try_generate,
    try_generate_with_hidden, try_prefill_first_token,
};
pub use load::load_model;
pub use speculative::{
    GdnReplay, GdnTreeReplay, TreePruneResult, apply_grammar_prune_to_tree_mask, commit_tree_gdn,
    prune_tree_by_grammar, prune_tree_by_root_bitmask, rewind_verify, token_allowed_by_bitmask,
};
pub use weights::{
    EmbeddingWeight, LayerWeight, NativeWeights, apply_kv_preconditioning,
    apply_outlier_permutation, apply_qjl_matrix,
};

// ============================================================================
// Config
// ============================================================================

fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_quantization_bits() -> i32 {
    4
}
fn default_quantization_group_size() -> i32 {
    64
}
fn default_intermediate_size() -> i32 {
    14_336
}
fn default_rope_theta() -> f64 {
    100_000.0
}
fn default_true() -> bool {
    true
}
fn default_full_attn_interval() -> i32 {
    4
}
fn default_decoder_sparse_step() -> i32 {
    1
}
fn default_conv_kernel() -> i32 {
    4
}
fn default_model_type() -> String {
    "qwen3_5".to_string()
}

fn bundled_mlx_supports_quant_bits(bits: i32) -> bool {
    matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
}

pub(super) fn validate_quantization_runtime_support_for(
    bits: i32,
    mlx_kind: &str,
    mlx_git_tag: &str,
) -> RuntimeResult<()> {
    if mlx_kind == "bundled-upstream" && !bundled_mlx_supports_quant_bits(bits) {
        return Err(RuntimeError::Config(format!(
            "This pmetal build uses bundled upstream MLX {mlx_git_tag}, whose Metal affine quantized kernels only support bits in {{2, 3, 4, 5, 6, 8}}. The requested model uses {bits}-bit quantization. Rebuild pmetal against a compatible libmlx by setting PMETAL_MLX_LIB_DIR to the directory containing libmlx.dylib before running `cargo build --release -p pmetal`. 1-bit checkpoints such as PrismML Bonsai require a 1-bit-capable MLX fork."
        )));
    }
    Ok(())
}

pub(super) fn validate_quantization_runtime_support(bits: i32) -> RuntimeResult<()> {
    validate_quantization_runtime_support_for(
        bits,
        option_env!("PMETAL_RUNTIME_MLX_KIND").unwrap_or("bundled-upstream"),
        option_env!("PMETAL_RUNTIME_MLX_GIT_TAG").unwrap_or("unknown"),
    )
}

/// Minimal, serde-deserializable Qwen3/Qwen3.5 config.
///
/// Only the fields required for inference are included; unknown keys are
/// silently ignored by serde.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3Config {
    /// Distinguishes model families: `"qwen3"` = dense Qwen3; `"qwen3_5"` /
    /// `"qwen3_5_text"` = Qwen3.5 hybrid (dense or MoE).
    #[serde(default = "default_model_type")]
    pub model_type: String,

    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,

    #[serde(default)]
    pub num_key_value_heads: Option<i32>,

    #[serde(default)]
    pub head_dim: Option<i32>,

    /// Dense MLP intermediate size.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,

    /// Fraction of head_dim rotated. Stored as Option so we can fall back to
    /// nested `rope_parameters.partial_rotary_factor` at parse time.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,

    /// Nested rope config — only used during `finalize()` to promote
    /// `partial_rotary_factor` when the top-level field is absent.
    #[serde(default)]
    rope_parameters: Option<RopeParameters>,

    /// transformers' `Qwen3Config` defaults this to `false`. The Qwen3.5
    /// family always carries it, from [`family::normalize_text_config`].
    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: i32,

    // GDN / linear-attention params (Qwen3.5 only)
    #[serde(default)]
    pub linear_num_key_heads: Option<i32>,
    #[serde(default)]
    pub linear_num_value_heads: Option<i32>,
    #[serde(default)]
    pub linear_key_head_dim: Option<i32>,
    #[serde(default)]
    pub linear_value_head_dim: Option<i32>,

    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: i32,

    /// Per-layer `"linear_attention"` / `"full_attention"`. Always present
    /// for the Qwen3.5 family once [`family::normalize_text_config`] has run
    /// (it expands `full_attention_interval`); absent for Qwen3 dense.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    /// Activation of the gated-delta-net output gate, normalized to
    /// `"silu"` or `"sigmoid"`. See [`family::GdnGateActivation`].
    #[serde(default)]
    pub output_gate_type: Option<String>,

    // MoE fields (Qwen3.5 MoE only)
    #[serde(default)]
    pub num_experts: i32,
    #[serde(default)]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_decoder_sparse_step")]
    pub decoder_sparse_step: i32,
    #[serde(default)]
    pub shared_expert_intermediate_size: i32,
    #[serde(default)]
    pub moe_intermediate_size: i32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Layer indices that use dense MLP even when MoE is active.
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,

    /// Quantization parameters under MLX's own key.
    ///
    /// ⚠️ MLX's converter writes **both** `quantization` and
    /// `quantization_config`, with the same contents, so HF tooling that only
    /// knows the latter still sees them. A serde `alias` maps both spellings
    /// onto one field and then rejects the checkpoint for a duplicate, which
    /// is why every `mlx-community` 4-bit Qwen3 failed to load with
    /// "duplicate field `quantization_config`". They are two fields here, and
    /// [`quantization`](Self::quantization) picks.
    #[serde(default, rename = "quantization")]
    pub quantization_mlx: Option<QuantizationConfig>,

    /// The same object under the Hugging Face key.
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,

    /// The quantization block read MLX's way, per-module overrides included
    /// (sibling keys under `quantization`, keyed by module path). Set by
    /// `parse_config_text`; `None` when unquantized or a sidecar scheme.
    #[serde(skip)]
    pub mlx_quantization: Option<pmetal_runtime::native_weight::MlxQuantization>,

    /// The rotary embedding `config.json` describes, scaling included (YaRN,
    /// as the Qwen3 and Qwen3.5-family cards document). Set by
    /// `parse_config_text`; `None` for a config built in code, which rotates
    /// with plain RoPE at `rope_theta`.
    #[serde(skip)]
    pub rotary: Option<pmetal_runtime::rope::Rotary>,
}

/// Weight quantization parameters (from `quantization_config` in config.json).
///
/// Present in models quantized with MLX's converter (`--q-bits 4` or similar).
/// FP8 checkpoint metadata uses the same JSON key in HF configs; those entries
/// are filtered out during parsing because FP8 is normalized from
/// `weight_scale_inv` sidecars instead of MLX affine `.scales/.biases`.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    #[serde(default)]
    pub quant_method: Option<String>,
    #[serde(default = "default_quantization_bits")]
    pub bits: i32,
    #[serde(default = "default_quantization_group_size")]
    pub group_size: i32,
    #[serde(default)]
    pub per_tensor_overrides: std::collections::HashMap<String, i32>,
}

impl QuantizationConfig {
    fn is_sidecar_metadata(&self) -> bool {
        self.quant_method.as_deref().is_some_and(is_sidecar_method)
    }
}

/// Schemes the loader reads from per-tensor sidecars rather than MLX's
/// `.scales`/`.biases`.
///
/// ⚠️ Letting one through reads its block as MLX affine (`bits` and
/// `group_size` default to 4 and 64), finds no `.scales`, and loads every
/// packed tensor as a dense weight: the model runs and decodes noise.
/// - `fp8`: Qwen's block-scaled FP8, from `weight_scale_inv`.
/// - `modelopt`: NVIDIA's nvfp4 and per-tensor fp8, from `weight_scale`,
///   `weight_scale_2` and `input_scale`.
fn is_sidecar_method(method: &str) -> bool {
    method.eq_ignore_ascii_case("fp8") || method.eq_ignore_ascii_case("modelopt")
}

#[derive(Debug, Clone, Deserialize, Default)]
struct RopeParameters {
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    mrope_section: Option<Vec<i32>>,
}

impl Qwen3Config {
    /// The checkpoint's quantization parameters, under whichever key it used.
    ///
    /// MLX's own `quantization` wins when a checkpoint carries both, since it
    /// is the one MLX's converter writes first and the one the per-module
    /// overrides live under.
    pub fn quantization(&self) -> Option<&QuantizationConfig> {
        self.quantization_mlx
            .as_ref()
            .or(self.quantization_config.as_ref())
    }

    /// Promote nested `rope_parameters.partial_rotary_factor` when the
    /// top-level field is absent. Call once after deserializing.
    pub fn finalize(&mut self) {
        if let Some(ref rp) = self.rope_parameters.clone() {
            if self.partial_rotary_factor.is_none() {
                if let Some(prf) = rp.partial_rotary_factor {
                    self.partial_rotary_factor = Some(prf);
                }
            }
            if self.rope_theta == default_rope_theta() {
                if let Some(theta) = rp.rope_theta {
                    self.rope_theta = theta;
                }
            }
        }
    }

    /// Returns `true` for dense Qwen3 (standard attention, no GDN).
    pub fn is_qwen3_dense(&self) -> bool {
        let mt = self.model_type.to_ascii_lowercase();
        mt == "qwen3" || mt == "qwen3dense"
    }

    /// Returns `true` for Qwen3-MoE (`qwen3_moe`: Qwen3-30B-A3B and its family),
    /// Qwen3's attention over sparse MLPs with no shared expert.
    pub fn is_qwen3_moe(&self) -> bool {
        self.model_type.eq_ignore_ascii_case("qwen3_moe")
    }

    /// Returns `true` for the models with Qwen3's own attention (no output
    /// gate, full rotary, no GatedDeltaNet layers): `qwen3` and `qwen3_moe`.
    /// The Qwen3.5 family is the other branch.
    pub fn has_plain_attention(&self) -> bool {
        self.is_qwen3_dense() || self.is_qwen3_moe()
    }

    /// Returns `true` when this is a MoE model (routed experts).
    pub fn is_moe(&self) -> bool {
        self.num_experts > 0
    }

    /// Returns `true` when a sparse layer also runs a shared expert behind its
    /// own gate (the Qwen3.5 family); Qwen3-MoE's is the routed experts alone.
    pub fn has_shared_expert(&self) -> bool {
        self.shared_expert_intermediate_size > 0
    }

    /// Returns `true` when the MLP at the given layer index should be dense.
    ///
    /// For Qwen3.5 MoE the MLP is dense when:
    ///   - the layer is listed in `mlp_only_layers`, OR
    ///   - `decoder_sparse_step > 0` and `(layer_idx + 1) % decoder_sparse_step != 0`
    pub fn is_dense_mlp_layer(&self, layer_idx: usize) -> bool {
        if !self.is_moe() {
            return true;
        }
        if self.mlp_only_layers.contains(&layer_idx) {
            return true;
        }
        if self.decoder_sparse_step > 1 {
            return ((layer_idx as i32) + 1) % self.decoder_sparse_step != 0;
        }
        false
    }

    /// Effective partial rotary factor.
    ///
    /// - Qwen3 dense and Qwen3-MoE: always 1.0 (full RoPE).
    /// - Qwen3.5: stored value, defaulting to 0.25.
    pub fn effective_partial_rotary_factor(&self) -> f64 {
        if self.has_plain_attention() {
            1.0
        } else {
            self.partial_rotary_factor.unwrap_or(0.25)
        }
    }

    /// Effective head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Effective number of KV heads.
    pub fn get_num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// RoPE dimensions for partial rotary.
    pub fn rope_dims(&self) -> i32 {
        (self.get_head_dim() as f64 * self.effective_partial_rotary_factor()) as i32
    }

    /// How many rotary frequencies each position axis (temporal, row,
    /// column) of a multimodal prompt drives; transformers' default when the
    /// config names none.
    pub fn mrope_section(&self) -> [usize; 3] {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.mrope_section.as_deref())
            .and_then(|s| <[i32; 3]>::try_from(s).ok())
            .map_or([11, 11, 10], |s| s.map(|v| v.max(0) as usize))
    }

    /// The rotary embedding: [`rotary`](Self::rotary) when the config carried
    /// one, plain RoPE at `rope_theta` otherwise.
    pub fn rotary_embedding(&self) -> pmetal_runtime::rope::RotaryEmbedding {
        let rotary = self.rotary.clone().unwrap_or_else(|| {
            pmetal_runtime::rope::Rotary::plain(
                self.get_head_dim(),
                self.rope_dims(),
                self.rope_theta,
            )
        });
        pmetal_runtime::rope::RotaryEmbedding::new(rotary, false)
    }

    /// The rotation for a scaled rotary embedding (YaRN and the rest), which
    /// the fused kernel's `theta` alone cannot describe; `None` for plain
    /// RoPE.
    pub fn scaled_rope(&self) -> Option<pmetal_runtime::rope::RotaryEmbedding> {
        let rope = self.rotary_embedding();
        (rope.rotary().scaling != pmetal_runtime::rope::RopeScaling::Default).then_some(rope)
    }

    /// The mRoPE tables for a prompt's `[3, T]` int32 positions.
    pub fn mrope_tables(&self, positions: &pmetal_runtime::InlineArray) -> mrope::MropeTables {
        mrope::MropeTables::new(positions, &self.rotary_embedding(), self.mrope_section())
    }

    /// Returns `true` when layer `i` is a GDN (linear-attention) layer.
    ///
    /// For Qwen3 dense and Qwen3-MoE, all layers are attention — never GDN.
    /// For Qwen3.5 the checkpoint's `layer_types` decides. When a config
    /// carries none (only one built in code, since parsing expands it), every
    /// `full_attention_interval`-th layer (1-indexed) is full attention.
    pub fn is_linear_layer(&self, i: usize) -> bool {
        if self.has_plain_attention() {
            return false;
        }
        if let Some(types) = self.layer_types.as_ref().and_then(|t| t.get(i)) {
            return types == "linear_attention";
        }
        ((i as i32) + 1) % self.full_attention_interval != 0
    }

    /// Activation of the gated-delta-net output gate.
    pub fn gdn_gate(&self) -> RuntimeResult<family::GdnGateActivation> {
        family::GdnGateActivation::resolve(self.output_gate_type.as_deref(), None)
    }

    // GDN dimension accessors (with Qwen3.5 defaults)
    pub fn gdn_nk(&self) -> i32 {
        self.linear_num_key_heads.unwrap_or(4)
    }
    pub fn gdn_nv(&self) -> i32 {
        self.linear_num_value_heads.unwrap_or(8)
    }
    pub fn gdn_dk(&self) -> i32 {
        self.linear_key_head_dim.unwrap_or(128)
    }
    pub fn gdn_dv(&self) -> i32 {
        self.linear_value_head_dim.unwrap_or(128)
    }
}

/// Parse `config.json` from a model directory.
pub fn load_config(model_dir: &std::path::Path) -> RuntimeResult<Qwen3Config> {
    let text = pmetal_runtime::native_loader::read_config_json(model_dir)?;
    parse_config_text(&text)
}

pub(super) fn parse_config_text(text: &str) -> RuntimeResult<Qwen3Config> {
    let json: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| RuntimeError::Config(format!("failed to parse config.json: {e}")))?;

    let text_model_type = json
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .or_else(|| json.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    let qwen35 = family::is_qwen35_family(text_model_type);
    let mut rotary = None;

    // Qwen3.5 nests the LM config under `text_config`.
    // For plain Qwen3, the config.json is flat.
    let config_str = if json.get("text_config").is_some() || qwen35 {
        // The Qwen3.5 family is read the way transformers reads it, shared
        // with the `DynamicModel` path. Otherwise inject `model_type` from the
        // outer object if absent from text_config, so `is_qwen3_dense()` can
        // distinguish the families.
        let mut tc = if qwen35 {
            family::normalize_text_config(&json)?
        } else {
            json["text_config"].clone()
        };
        if tc.get("model_type").is_none() {
            if let Some(mt) = json.get("model_type") {
                tc["model_type"] = mt.clone();
            }
        }
        if qwen35 {
            rotary = Some(family::rotary(&tc)?);
        }
        // Promote quantization metadata from the outer JSON into text_config
        // when present at the top level but absent from the nested config.
        // `quantization` is preferred over `quantization_config` here for the
        // same reason `Qwen3Config::quantization` prefers it: a checkpoint
        // carrying both puts the per-module overrides under MLX's own key.
        if tc.get("quantization_config").is_none() && tc.get("quantization").is_none() {
            if let Some(qc) = json
                .get("quantization")
                .or_else(|| json.get("quantization_config"))
            {
                if !json_quantization_is_sidecar(qc) {
                    tc["quantization"] = qc.clone();
                }
            }
        }
        serde_json::to_string(&tc).map_err(|e| RuntimeError::Config(e.to_string()))?
    } else {
        text.to_owned()
    };

    refuse_unrun_features(&config_str)?;
    let mut cfg: Qwen3Config = serde_json::from_str(&config_str)
        .map_err(|e| RuntimeError::Config(format!("failed to parse config: {e}")))?;
    // MLX's per-module overrides, with their paths canonicalized the way the
    // loader canonicalizes tensor keys so the two match (#30).
    cfg.mlx_quantization = serde_json::from_str::<serde_json::Value>(&config_str)
        .ok()
        .and_then(|v| {
            v.get("quantization")
                .or_else(|| v.get("quantization_config"))
                .cloned()
        })
        .and_then(|block| {
            pmetal_runtime::native_weight::MlxQuantization::from_json(&block, |path| {
                Some(family::canonical_checkpoint_key(path))
            })
        });
    // Sidecar schemes are normalised from their own tensors, so their metadata
    // must not be mistaken for an affine quantization. Both spellings get
    // cleared, or whichever survives would put the loader back on that path.
    if cfg
        .quantization()
        .is_some_and(QuantizationConfig::is_sidecar_metadata)
    {
        cfg.quantization_mlx = None;
        cfg.quantization_config = None;
        cfg.mlx_quantization = None;
    }
    // transformers' `Qwen3MoeConfig` renormalizes the top-k weights only when
    // told to (`norm_topk_prob` defaults to false; the released checkpoints
    // say true). The Qwen3.5 family's defaults are filled in by `family`.
    if cfg.is_qwen3_moe() {
        let named = serde_json::from_str::<serde_json::Value>(&config_str)
            .ok()
            .and_then(|v| v.get("norm_topk_prob").cloned())
            .is_some_and(|v| !v.is_null());
        if !named {
            cfg.norm_topk_prob = false;
        }
    }
    cfg.rotary = rotary;
    cfg.finalize();
    // Dense Qwen3 carries its scaling in `rope_scaling` (YaRN, `factor` 4 over
    // the native 32768, as the Qwen3 card documents) or `rope_parameters`.
    // Read it with the same parser the family's goes through; an unknown
    // `rope_type` is refused rather than run as plain RoPE.
    if cfg.rotary.is_none() {
        let flat: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| RuntimeError::Config(format!("failed to parse config: {e}")))?;
        cfg.rotary = Some(pmetal_runtime::rope::Rotary::from_config(
            cfg.get_head_dim(),
            pmetal_runtime::rope::RopeConfig::from_json(&flat),
            cfg.rope_theta,
            cfg.effective_partial_rotary_factor(),
        )?);
    }
    Ok(cfg)
}

/// Refuse, by name, what a text config asks for and the engine would run
/// without: the checkpoint would load and decode as a different model.
///
/// * `use_sliding_window`: windowed attention on the layers past
///   `max_window_layers`. Only the flag matters; `sliding_window` alone is
///   inert, as in transformers.
/// * `attention_bias`: biases on the attention projections, which the loader
///   does not read.
fn refuse_unrun_features(config: &str) -> RuntimeResult<()> {
    let value: serde_json::Value = serde_json::from_str(config)
        .map_err(|e| RuntimeError::Config(format!("failed to parse config: {e}")))?;
    let on = |key: &str| value.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    if on("use_sliding_window") {
        return Err(RuntimeError::Config(
            "use_sliding_window is not supported: the native engine attends over the whole \
             context in every layer"
                .into(),
        ));
    }
    if on("attention_bias") {
        return Err(RuntimeError::Config(
            "attention_bias is not supported: the attention projections load no biases".into(),
        ));
    }
    Ok(())
}

fn json_quantization_is_sidecar(value: &serde_json::Value) -> bool {
    value
        .get("quant_method")
        .and_then(serde_json::Value::as_str)
        .is_some_and(is_sidecar_method)
}

#[cfg(test)]
mod tests {
    use super::{parse_config_text, validate_quantization_runtime_support_for};
    use crate::{compat::Dtype, inline_array::InlineArray};
    use pmetal_runtime::native_moe::switch_glu_input as moe_switch_glu_input;

    /// Dense Qwen3 reads its `rope_scaling` (the card's YaRN) and refuses a
    /// type it cannot run by name, instead of rotating with plain RoPE.
    #[test]
    fn dense_qwen3_reads_rope_scaling_and_refuses_unknown_types() {
        let config = |scaling: &str| {
            format!(
                r#"{{"model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2,
                    "num_attention_heads": 4, "head_dim": 16, "rope_theta": 1000000.0,
                    "max_position_embeddings": 131072, "rope_scaling": {scaling}}}"#
            )
        };
        let plain = parse_config_text(&config("null")).expect("plain parses");
        assert!(plain.scaled_rope().is_none());
        let yarn = parse_config_text(&config(
            r#"{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}"#,
        ))
        .expect("yarn parses");
        let rope = yarn.scaled_rope().expect("yarn is scaled");
        assert_eq!(rope.rotary().scaling.rope_type(), "yarn");
        assert_eq!(rope.dims(), 16);
        let err = parse_config_text(&config(r#"{"rope_type": "xpos", "factor": 2.0}"#))
            .expect_err("unknown type refused");
        assert!(err.to_string().contains("xpos"), "{err}");
    }

    /// What the engine would silently drop is refused by name: windowed
    /// attention on some layers, and projection biases it never loads.
    /// `sliding_window` alone, with `use_sliding_window` false (what every
    /// released Qwen3 ships), is inert, as in transformers.
    #[test]
    fn features_the_engine_does_not_run_are_refused() {
        let config = |extra: &str| {
            format!(
                r#"{{"model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2,
                    "num_attention_heads": 4, "head_dim": 16{extra}}}"#
            )
        };
        for (extra, needle) in [
            (
                r#", "use_sliding_window": true, "sliding_window": 4096"#,
                "use_sliding_window",
            ),
            (r#", "attention_bias": true"#, "attention_bias"),
        ] {
            let err = parse_config_text(&config(extra)).expect_err(extra);
            assert!(err.to_string().contains(needle), "{extra}: {err}");
        }
        for extra in [
            r#", "use_sliding_window": false, "sliding_window": 4096"#,
            r#", "sliding_window": null"#,
            r#", "attention_bias": false"#,
        ] {
            parse_config_text(&config(extra)).unwrap_or_else(|e| panic!("{extra}: {e}"));
        }
        // The same keys inside a Qwen3.5 text config.
        let nested = r#"{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text",
            "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 32, "linear_key_head_dim": 32,
            "attention_bias": true}}"#;
        let err = parse_config_text(nested).expect_err("Qwen3.5 attention_bias");
        assert!(err.to_string().contains("attention_bias"), "{err}");
    }

    #[test]
    fn parse_nested_qwen35_promotes_rope_parameters() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 1536,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 12,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "intermediate_size": 3584,
                    "rope_parameters": {
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25,
                        "rope_type": "default"
                    }
                }
            }"#,
        )
        .expect("config parses");

        assert_eq!(config.model_type, "qwen3_5_text");
        assert_eq!(config.rope_theta, 10_000_000.0);
        assert_eq!(config.partial_rotary_factor, Some(0.25));
    }

    #[test]
    fn parse_qwen35_moe_uses_mlx_reference_defaults_for_missing_fields() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "rope_parameters": {
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25,
                        "rope_type": "default"
                    }
                }
            }"#,
        )
        .expect("moe config parses");

        assert!(config.is_moe());
        assert_eq!(config.intermediate_size, 14_336);
        assert_eq!(config.decoder_sparse_step, 1);
        assert!(config.norm_topk_prob);
        assert_eq!(config.rope_theta, 10_000_000.0);
    }

    /// transformers' `Qwen3Config.tie_word_embeddings` defaults to `false`; a
    /// config that omits it has its own `lm_head.weight`.
    #[test]
    fn qwen3_dense_head_is_untied_unless_the_config_says_so() {
        let parse = |tie: &str| {
            parse_config_text(&format!(
                r#"{{
                    "model_type": "qwen3",
                    "hidden_size": 1024,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "head_dim": 128{tie}
                }}"#
            ))
            .expect("qwen3 config parses")
            .tie_word_embeddings
        };
        assert!(!parse(""));
        assert!(parse(r#", "tie_word_embeddings": true"#));
        assert!(!parse(r#", "tie_word_embeddings": false"#));
    }

    #[test]
    fn parse_qwen3_accepts_mlx_quantization_alias() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 4096,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "quantization": {
                    "group_size": 128,
                    "bits": 1,
                    "per_tensor_overrides": {
                        "model.layers.0.self_attn.q_proj.weight": 8
                    }
                }
            }"#,
        )
        .expect("quantized qwen3 config parses");

        let qc = config.quantization().expect("quantization config present");
        assert_eq!(qc.group_size, 128);
        assert_eq!(qc.bits, 1);
        assert_eq!(
            qc.per_tensor_overrides
                .get("model.layers.0.self_attn.q_proj.weight"),
            Some(&8)
        );
    }

    #[test]
    fn parse_nested_qwen35_promotes_outer_quantization_alias() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3_5",
                "quantization": {
                    "group_size": 64,
                    "bits": 4
                },
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 1536,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 12,
                    "num_key_value_heads": 2,
                    "head_dim": 128
                }
            }"#,
        )
        .expect("nested quantized qwen3.5 config parses");

        let qc = config.quantization().expect("quantization config promoted");
        assert_eq!(qc.group_size, 64);
        assert_eq!(qc.bits, 4);
    }

    #[test]
    fn parse_nested_qwen35_ignores_outer_fp8_quantization_metadata() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3_5",
                "quantization_config": {
                    "activation_scheme": "dynamic",
                    "fmt": "e4m3",
                    "quant_method": "fp8"
                },
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 5120,
                    "num_hidden_layers": 64,
                    "num_attention_heads": 20,
                    "num_key_value_heads": 2,
                    "head_dim": 256
                }
            }"#,
        )
        .expect("nested fp8 qwen3.5 config parses");

        assert!(config.quantization().is_none());
        assert!(!config.is_qwen3_dense());
    }

    /// ⚠️ `nvidia/Qwen3.8-27B-NVFP4` ships a ModelOpt block with no `bits` or
    /// `group_size`. Read as MLX's, it became "4-bit affine, group 64", found
    /// no `.scales`, and loaded all 401 packed tensors as dense weights.
    #[test]
    fn parse_nested_qwen35_ignores_outer_modelopt_quantization_metadata() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3_5",
                "quantization_config": {
                    "quant_method": "modelopt",
                    "config_groups": {
                        "group_1": {
                            "weights": {"num_bits": 4, "type": "float", "group_size": 16},
                            "targets": ["model.language_model.layers.0.mlp.down_proj"]
                        }
                    },
                    "ignore": ["mtp*"]
                },
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 5120,
                    "num_hidden_layers": 64,
                    "num_attention_heads": 20,
                    "num_key_value_heads": 2,
                    "head_dim": 256
                }
            }"#,
        )
        .expect("nested modelopt qwen3.5 config parses");

        assert!(config.quantization().is_none());
    }

    /// ⚠️ MLX's converter writes the quantization block twice, once under its
    /// own key and once under the Hugging Face one, so tooling that knows only
    /// `quantization_config` still finds it. A serde `alias` folded both onto
    /// one field and then rejected the file for a duplicate, which meant no
    /// stock `mlx-community` 4-bit Qwen3 ever reached the native engine.
    ///
    /// The literal below is the head of
    /// `mlx-community/Qwen3-1.7B-4bit`'s `config.json`.
    #[test]
    fn a_checkpoint_carrying_both_quantization_keys_parses() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "quantization": {"group_size": 64, "bits": 4},
                "quantization_config": {"group_size": 64, "bits": 4}
            }"#,
        )
        .expect("a checkpoint with both spellings parses");

        let qc = config.quantization().expect("quantization is found");
        assert_eq!((qc.group_size, qc.bits), (64, 4));
    }

    /// When the two disagree, MLX's own key is the one carrying per-module
    /// overrides, so it wins.
    #[test]
    fn mlx_own_quantization_key_wins_over_the_hugging_face_one() {
        let config = parse_config_text(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "quantization": {"group_size": 32, "bits": 8},
                "quantization_config": {"group_size": 64, "bits": 4}
            }"#,
        )
        .expect("config parses");

        let qc = config.quantization().expect("quantization is found");
        assert_eq!((qc.group_size, qc.bits), (32, 8));
    }

    #[test]
    fn bundled_upstream_mlx_rejects_one_bit_quantization() {
        let err = validate_quantization_runtime_support_for(1, "bundled-upstream", "v0.31.1")
            .expect_err("1-bit should be rejected");
        assert!(err.to_string().contains("PMETAL_MLX_LIB_DIR"));
        assert!(err.to_string().contains("1-bit"));
    }

    #[test]
    fn bundled_upstream_mlx_accepts_four_bit_quantization() {
        validate_quantization_runtime_support_for(4, "bundled-upstream", "v0.31.1")
            .expect("4-bit should be supported");
    }

    #[test]
    fn external_mlx_build_can_attempt_one_bit_quantization() {
        validate_quantization_runtime_support_for(1, "external", "v0.31.1")
            .expect("external libmlx should not be pre-rejected");
    }

    #[test]
    fn moe_switch_glu_input_matches_mlx_rank_contract() {
        let dt = Dtype::Bfloat16.as_i32();
        let x_flat = InlineArray::ones(&[3, 4], dt);
        let switch_in = moe_switch_glu_input(&x_flat);
        assert_eq!(switch_in.shape(), &[3, 1, 1, 4]);
    }

    fn dense_test_cache(offset: i32, capacity: i32) -> super::NativeCache {
        let dt = Dtype::Bfloat16.as_i32();
        super::NativeCache {
            gdn_caches: Vec::new(),
            kv_caches: vec![super::KvLayerCache {
                keys: Some(InlineArray::ones(&[1, 2, capacity, 8], dt)),
                values: Some(InlineArray::ones(&[1, 2, capacity, 8], dt)),
                offset,
                turboquant: None,
                turboquant_checkpoint: None,
                quantized_keys: None,
                quantized_values: None,
                quantized_keys_hi: None,
                quantized_values_hi: None,
                quant_config: None,
                qjl_signs: None,
                qjl_residual_norms: None,
            }],
            rope_offset: offset,
            turboquant_state: None,
        }
    }

    #[test]
    fn reserve_decode_inputs_grows_dense_kv_to_exact_target() {
        let dt = Dtype::Bfloat16.as_i32();
        let mut cache = dense_test_cache(12, 16);
        cache.reserve_decode_inputs(5, dt);

        assert_eq!(cache.kv_caches[0].keys.as_ref().unwrap().dim(2), 17);
        assert_eq!(cache.kv_caches[0].values.as_ref().unwrap().dim(2), 17);
    }

    #[test]
    fn large_generation_budget_defers_dense_kv_growth_and_preserves_prefix() {
        use pmetal_runtime::native_common::kv_cache::{
            CHUNK_TOKENS, GrowthPolicy, alloc_or_grow_kv,
        };

        let dt = Dtype::Bfloat16.as_i32();
        for offset in [12, 2 * CHUNK_TOKENS] {
            let capacity = offset.max(CHUNK_TOKENS);
            let mut cache = dense_test_cache(offset, capacity);
            let mut baseline = dense_test_cache(offset, capacity);
            baseline.reserve_with_growth_policy(32768, dt, false);
            assert_eq!(
                baseline.kv_caches[0].keys.as_ref().unwrap().dim(2),
                offset + 32768
            );
            cache.reserve_with_growth_policy(32768, dt, true);
            let layer = &mut cache.kv_caches[0];
            assert_eq!(layer.offset, offset);
            assert_eq!(layer.keys.as_ref().unwrap().dim(2), capacity);
            assert_eq!(layer.values.as_ref().unwrap().dim(2), capacity);

            // Fill the existing allocation, then request one more decode step.
            layer.offset = capacity;
            alloc_or_grow_kv(
                GrowthPolicy::AmortizedChunked,
                &mut layer.keys,
                &mut layer.values,
                1,
                2,
                layer.offset + 1,
                8,
                dt,
            );
            for buffer in [&layer.keys, &layer.values] {
                let buffer = buffer.as_ref().unwrap();
                assert_eq!(buffer.dim(2), 2 * capacity);
                let prefix = buffer.slice(&[0, 0, 0, 0], &[1, 2, capacity, 8]);
                let prefix = prefix.as_dtype(Dtype::Float32);
                prefix.eval();
                assert!(prefix.as_slice::<f32>().iter().all(|&x| x == 1.0));
            }
        }
    }

    fn quant_layer_weight(
        rows: i32,
        cols: i32,
        group_size: i32,
        bits: i32,
        mode: pmetal_runtime::QuantizedMode,
        dtype: Dtype,
    ) -> super::LayerWeight {
        let w = pmetal_runtime::compat::random::normal(&[rows, cols], dtype);
        let (packed, scales, biases) = match mode {
            pmetal_runtime::QuantizedMode::Affine => {
                let (p, s, b) = w.quantize_weights(group_size, bits);
                (p, s, Some(b))
            }
            _ => {
                let (p, s) = w.quantize_weights_mode(group_size, bits, mode);
                (p, s, None)
            }
        };
        super::LayerWeight::new(
            packed,
            Some(scales),
            biases,
            pmetal_runtime::native_weight::QuantParams {
                group_size,
                bits,
                mode,
            },
        )
    }

    #[test]
    fn compiled_quantized_attn_matches_eager_across_affine_and_mxfp4() {
        let dtype = Dtype::Bfloat16;
        let dt = dtype.as_i32();
        let n_heads = 2i32;
        let n_kv = 1i32;
        let head_dim = 64i32;
        let hidden = n_heads * head_dim; // 128

        for &(mode, group_size, gated) in &[
            (pmetal_runtime::QuantizedMode::Affine, 64, false),
            (pmetal_runtime::QuantizedMode::Affine, 64, true),
            (pmetal_runtime::QuantizedMode::Mxfp4, 32, true),
        ] {
            pmetal_runtime::compat::random::seed(11 + group_size as u64 + u64::from(gated));
            let q_rows = if gated { hidden * 2 } else { hidden };
            let q_w = quant_layer_weight(q_rows, hidden, group_size, 4, mode, dtype);
            let k_w = quant_layer_weight(n_kv * head_dim, hidden, group_size, 4, mode, dtype);
            let v_w = quant_layer_weight(n_kv * head_dim, hidden, group_size, 4, mode, dtype);
            let o_w = quant_layer_weight(hidden, hidden, group_size, 4, mode, dtype);
            let q_nw = InlineArray::ones(&[head_dim], dt);
            let k_nw = InlineArray::ones(&[head_dim], dt);
            let normed = pmetal_runtime::compat::random::normal(&[1, 1, hidden], dtype);
            let kv_offset = 5i32;
            let rope_offset = 5i32;
            let cache_len = 16i32;
            let cache_k =
                pmetal_runtime::compat::random::normal(&[1, n_kv, cache_len, head_dim], dtype);
            let cache_v =
                pmetal_runtime::compat::random::normal(&[1, n_kv, cache_len, head_dim], dtype);
            let scale = (head_dim as f32).sqrt().recip();
            let rope = pmetal_runtime::rope::RopeKernel {
                base: 10_000.0,
                scale: 1.0,
                periods: None,
                gain: None,
            };

            let (comp_out, comp_k, comp_v) = InlineArray::compiled_attn_layer_weight_fixed(
                &normed,
                &q_w,
                &k_w,
                &v_w,
                &o_w,
                &q_nw,
                &k_nw,
                &cache_k,
                &cache_v,
                kv_offset,
                rope_offset,
                n_heads,
                n_kv,
                head_dim,
                scale,
                head_dim,
                rope,
                1e-6,
                1e-6,
                gated,
            );

            // Eager per-op reference using the same LayerWeight projections.
            let qp = q_w.matmul_from(&normed);
            let (qs, gate) = if gated {
                let mut parts = qp
                    .reshape(&[1, 1, n_heads, head_dim * 2])
                    .split(&[head_dim], -1);
                let g = parts.pop().unwrap().reshape(&[1, 1, hidden]);
                (parts.pop().unwrap(), Some(g))
            } else {
                (qp.reshape(&[1, 1, n_heads, head_dim]), None)
            };
            let ks = k_w.matmul_from(&normed).reshape(&[1, 1, n_kv, head_dim]);
            let vs = v_w.matmul_from(&normed).reshape(&[1, 1, n_kv, head_dim]);
            let qs = qs
                .rms_norm(Some(&q_nw), 1e-6)
                .transpose_axes(&[0, 2, 1, 3])
                .rope(head_dim, false, rope.base, rope.scale, rope_offset);
            let ks = ks
                .rms_norm(Some(&k_nw), 1e-6)
                .transpose_axes(&[0, 2, 1, 3])
                .rope(head_dim, false, rope.base, rope.scale, rope_offset);
            let vs = vs.transpose_axes(&[0, 2, 1, 3]);
            let upd_k = cache_k.slice_set(
                &ks,
                &[0, 0, kv_offset, 0],
                &[1, n_kv, kv_offset + 1, head_dim],
            );
            let upd_v = cache_v.slice_set(
                &vs,
                &[0, 0, kv_offset, 0],
                &[1, n_kv, kv_offset + 1, head_dim],
            );
            let k_view = upd_k.slice(&[0, 0, 0, 0], &[1, n_kv, kv_offset + 1, head_dim]);
            let v_view = upd_v.slice(&[0, 0, 0, 0], &[1, n_kv, kv_offset + 1, head_dim]);
            let attn = qs
                .sdpa(&k_view, &v_view, scale, "")
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[1, 1, hidden]);
            let attn = match gate {
                Some(g) => attn.multiply(&g.sigmoid()),
                None => attn,
            };
            let eager_out = o_w.matmul_from(&attn);

            comp_out.eval();
            comp_k.eval();
            comp_v.eval();
            eager_out.eval();
            upd_k.eval();
            upd_v.eval();
            let diff = comp_out
                .as_dtype(Dtype::Float32)
                .subtract(&eager_out.as_dtype(Dtype::Float32))
                .abs()
                .max(None);
            diff.eval();
            assert!(
                diff.item_f32() <= 1e-3,
                "mode={mode:?} group_size={group_size} gated={gated}: diff={}",
                diff.item_f32()
            );
            let k_diff = comp_k
                .as_dtype(Dtype::Float32)
                .subtract(&upd_k.as_dtype(Dtype::Float32))
                .abs()
                .max(None);
            let v_diff = comp_v
                .as_dtype(Dtype::Float32)
                .subtract(&upd_v.as_dtype(Dtype::Float32))
                .abs()
                .max(None);
            k_diff.eval();
            v_diff.eval();
            assert!(
                k_diff.item_f32() <= 1e-3 && v_diff.item_f32() <= 1e-3,
                "mode={mode:?} cache mismatch: k_diff={} v_diff={}",
                k_diff.item_f32(),
                v_diff.item_f32()
            );
        }
    }

    #[test]
    fn compiled_mixed_quantized_gdn_matches_eager_replay_path() {
        pmetal_runtime::compat::random::seed(77);
        let dtype = Dtype::Bfloat16;
        let dt = dtype.as_i32();
        let (nv, nk, dk, dv, ck) = (2i32, 1i32, 64i32, 32i32, 4i32);
        let kd = nk * dk;
        let cd = kd * 2 + nv * dv; // 128 + 64 = 192
        let hidden = 128i32;

        // Mixed checkpoint layout: qkv/z/out are 4-bit Affine, while b/a stay Dense.
        let lw = super::weights::LayerWeights {
            is_linear: true,
            input_ln_w: InlineArray::ones(&[hidden], dt),
            input_ln_eps: 1e-6,
            post_ln_w: InlineArray::ones(&[hidden], dt),
            post_ln_eps: 1e-6,
            mlp_gate_w: None,
            mlp_up_w: None,
            mlp_down_w: None,
            moe_router_w: None,
            moe_gate_w: None,
            moe_up_w: None,
            moe_down_w: None,
            shared_gate_w: None,
            shared_up_w: None,
            shared_down_w: None,
            shared_expert_gate_w: None,
            moe_top_k: 0,
            moe_train_top_k: 0,
            moe_norm_topk_prob: false,
            moe_norm_rescale: false,
            is_moe_layer: false,
            attn_q_w: None,
            attn_k_w: None,
            attn_v_w: None,
            attn_o_w: None,
            attn_q_norm_w: None,
            attn_q_norm_eps: 1e-6,
            attn_k_norm_w: None,
            attn_k_norm_eps: 1e-6,
            attn_n_heads: 0,
            attn_n_kv_heads: 0,
            attn_head_dim: 0,
            attn_scale: 1.0,
            attn_rope_dims: 0,
            attn_rope_base: 10_000.0,
            attn_rope_scale: 1.0,
            attn_scaled_rope: None,
            attn_gated: false,
            gdn_qkv_w: Some(quant_layer_weight(
                cd,
                hidden,
                64,
                4,
                pmetal_runtime::QuantizedMode::Affine,
                dtype,
            )),
            gdn_z_w: Some(quant_layer_weight(
                nv * dv,
                hidden,
                64,
                4,
                pmetal_runtime::QuantizedMode::Affine,
                dtype,
            )),
            gdn_b_w: Some(super::LayerWeight::new(
                pmetal_runtime::compat::random::normal(&[nv, hidden], dtype),
                None,
                None,
                pmetal_runtime::native_weight::QuantParams::defaults_for(
                    pmetal_runtime::QuantizedMode::Affine,
                ),
            )),
            gdn_a_w: Some(super::LayerWeight::new(
                pmetal_runtime::compat::random::normal(&[nv, hidden], dtype),
                None,
                None,
                pmetal_runtime::native_weight::QuantParams::defaults_for(
                    pmetal_runtime::QuantizedMode::Affine,
                ),
            )),
            gdn_conv_w: Some(pmetal_runtime::compat::random::normal(&[cd, ck, 1], dtype)),
            gdn_q_nw: Some(InlineArray::ones(&[dk], dt)),
            gdn_k_nw: Some(InlineArray::ones(&[dk], dt)),
            gdn_a_log: Some(InlineArray::zeros(&[nv], dt)),
            gdn_dt_bias: Some(InlineArray::zeros(&[nv], dt)),
            gdn_norm_w: Some(InlineArray::ones(&[dv], dt)),
            gdn_norm_eps: 1e-6,
            gdn_out_w: Some(quant_layer_weight(
                hidden,
                nv * dv,
                64,
                4,
                pmetal_runtime::QuantizedMode::Affine,
                dtype,
            )),
            gdn_nv: nv,
            gdn_nk: nk,
            gdn_dk: dk,
            gdn_dv: dv,
            gdn_kd: kd,
            gdn_cd: cd,
            gdn_ck: ck,
            gdn_gate: super::family::GdnGateActivation::Silu,
        };

        let normed = pmetal_runtime::compat::random::normal(&[1, 1, hidden], dtype);
        let init_conv = pmetal_runtime::compat::random::normal(&[1, ck - 1, cd], dtype);
        let init_ssm = pmetal_runtime::compat::random::normal(&[1, nv, dv, dk], Dtype::Float32);

        let mut c_compiled = super::GdnCache {
            conv_state: Some(init_conv.clone()),
            ssm_state: Some(init_ssm.clone()),
        };
        let out_compiled =
            super::mlp_moe::gdn_forward_recording(&lw, &normed, &mut c_compiled, dt, None);

        let mut c_eager = super::GdnCache {
            conv_state: Some(init_conv),
            ssm_state: Some(init_ssm),
        };
        let mut replays = Vec::new();
        let out_eager = super::mlp_moe::gdn_forward_recording(
            &lw,
            &normed,
            &mut c_eager,
            dt,
            Some(&mut replays),
        );

        out_compiled.eval();
        out_eager.eval();
        let diff = out_compiled
            .as_dtype(Dtype::Float32)
            .subtract(&out_eager.as_dtype(Dtype::Float32))
            .abs()
            .max(None);
        diff.eval();
        assert!(
            diff.item_f32() <= 1e-3,
            "compiled quantized GDN diff={}",
            diff.item_f32()
        );
        let conv_comp = c_compiled.conv_state.as_ref().expect("compiled conv_state");
        let conv_eager = c_eager.conv_state.as_ref().expect("eager conv_state");
        let ssm_comp = c_compiled.ssm_state.as_ref().expect("compiled ssm_state");
        let ssm_eager = c_eager.ssm_state.as_ref().expect("eager ssm_state");
        let conv_diff = conv_comp
            .as_dtype(Dtype::Float32)
            .subtract(&conv_eager.as_dtype(Dtype::Float32))
            .abs()
            .max(None);
        let ssm_diff = ssm_comp
            .as_dtype(Dtype::Float32)
            .subtract(&ssm_eager.as_dtype(Dtype::Float32))
            .abs()
            .max(None);
        conv_diff.eval();
        ssm_diff.eval();
        assert!(
            conv_diff.item_f32() <= 1e-3 && ssm_diff.item_f32() <= 1e-3,
            "compiled quantized GDN state mismatch: conv_diff={} ssm_diff={}",
            conv_diff.item_f32(),
            ssm_diff.item_f32()
        );
    }

    fn quant_expert_stack(
        experts: i32,
        rows: i32,
        cols: i32,
        group_size: i32,
        bits: i32,
        mode: pmetal_runtime::QuantizedMode,
        dtype: Dtype,
    ) -> super::LayerWeight {
        let mut ws = Vec::with_capacity(experts as usize);
        let mut ss = Vec::with_capacity(experts as usize);
        let mut bs = Vec::with_capacity(experts as usize);
        for _ in 0..experts {
            let w = pmetal_runtime::compat::random::normal(&[rows, cols], dtype);
            match mode {
                pmetal_runtime::QuantizedMode::Affine => {
                    let (p, s, b) = w.quantize_weights(group_size, bits);
                    ws.push(p);
                    ss.push(s);
                    bs.push(b);
                }
                _ => {
                    let (p, s) = w.quantize_weights_mode(group_size, bits, mode);
                    ws.push(p);
                    ss.push(s);
                }
            }
        }
        super::LayerWeight::new(
            pmetal_runtime::compat::ops::stack(&ws),
            Some(pmetal_runtime::compat::ops::stack(&ss)),
            (!bs.is_empty()).then(|| pmetal_runtime::compat::ops::stack(&bs)),
            pmetal_runtime::native_weight::QuantParams {
                group_size,
                bits,
                mode,
            },
        )
    }

    #[test]
    fn compiled_quantized_moe_and_dense_mlp_match_eager() {
        let dtype = Dtype::Bfloat16;
        let hidden = 64i32;
        let inter = 128i32;
        let routed_hidden = 64i32;
        let experts = 4i32;
        let top_k = 2i32;

        for &(mode, group_size, with_shared) in &[
            (pmetal_runtime::QuantizedMode::Affine, 64, true),
            (pmetal_runtime::QuantizedMode::Affine, 64, false),
            (pmetal_runtime::QuantizedMode::Mxfp4, 32, true),
        ] {
            pmetal_runtime::compat::random::seed(53 + group_size as u64 + u64::from(with_shared));
            let router_w = quant_layer_weight(experts, hidden, group_size, 4, mode, dtype);
            let moe_gate_w =
                quant_expert_stack(experts, routed_hidden, hidden, group_size, 4, mode, dtype);
            let moe_up_w =
                quant_expert_stack(experts, routed_hidden, hidden, group_size, 4, mode, dtype);
            let moe_down_w =
                quant_expert_stack(experts, hidden, routed_hidden, group_size, 4, mode, dtype);
            let shared_gate = with_shared
                .then(|| quant_layer_weight(routed_hidden, hidden, group_size, 4, mode, dtype));
            let shared_up = with_shared
                .then(|| quant_layer_weight(routed_hidden, hidden, group_size, 4, mode, dtype));
            let shared_down = with_shared
                .then(|| quant_layer_weight(hidden, routed_hidden, group_size, 4, mode, dtype));
            let shared_exp_gate = with_shared.then(|| {
                super::LayerWeight::new(
                    pmetal_runtime::compat::random::normal(&[1, hidden], dtype),
                    None,
                    None,
                    pmetal_runtime::native_weight::QuantParams::defaults_for(mode),
                )
            });

            let x = pmetal_runtime::compat::random::normal(&[1, 1, hidden], dtype);
            let shared_tuple = match (&shared_gate, &shared_up, &shared_down, &shared_exp_gate) {
                (Some(g), Some(u), Some(d), Some(s)) => Some((g, u, d, s)),
                _ => None,
            };
            let comp_moe = InlineArray::compiled_moe_layer_weight_fixed(
                &x,
                &router_w,
                &moe_gate_w,
                &moe_up_w,
                &moe_down_w,
                shared_tuple,
                top_k,
                true,
            );

            // Eager reference using LayerWeight::matmul_from + gather_mm_from.
            let x_flat = x.reshape(&[1, hidden]);
            let (inds, scores) = pmetal_runtime::native_moe::route_top_k(
                &router_w.matmul_from(&x_flat),
                top_k,
                true,
                dtype.as_i32(),
            );
            let mut eager_moe = pmetal_runtime::native_moe::switch_glu(
                &x_flat,
                &moe_gate_w,
                &moe_up_w,
                &moe_down_w,
                &inds,
                &scores,
                InlineArray::fused_swiglu,
            );
            if let (Some(g), Some(u), Some(d), Some(s)) =
                (&shared_gate, &shared_up, &shared_down, &shared_exp_gate)
            {
                let sh_act =
                    InlineArray::fused_swiglu(&g.matmul_from(&x_flat), &u.matmul_from(&x_flat));
                let sh_out = d.matmul_from(&sh_act);
                let sh_scale = s.matmul_from(&x_flat).sigmoid();
                eager_moe = eager_moe.add(&sh_out.multiply(&sh_scale));
            }
            let eager_moe = eager_moe.reshape(&[1, 1, hidden]);
            comp_moe.eval();
            eager_moe.eval();
            let moe_diff = comp_moe
                .as_dtype(Dtype::Float32)
                .subtract(&eager_moe.as_dtype(Dtype::Float32))
                .abs()
                .max(None)
                .item_f32();
            assert!(
                moe_diff <= 1e-3,
                "mode={mode:?} with_shared={with_shared}: compiled quantized MoE diff={moe_diff}"
            );

            // Dense quantized MLP parity
            let gate_w = quant_layer_weight(inter, hidden, group_size, 4, mode, dtype);
            let up_w = quant_layer_weight(inter, hidden, group_size, 4, mode, dtype);
            let down_w = quant_layer_weight(hidden, inter, group_size, 4, mode, dtype);
            let comp_mlp =
                InlineArray::compiled_dense_mlp_weight_fixed(&x, &gate_w, &up_w, &down_w);
            let eager_mlp = down_w.matmul_from(&InlineArray::fused_swiglu(
                &gate_w.matmul_from(&x),
                &up_w.matmul_from(&x),
            ));
            comp_mlp.eval();
            eager_mlp.eval();
            let mlp_diff = comp_mlp
                .as_dtype(Dtype::Float32)
                .subtract(&eager_mlp.as_dtype(Dtype::Float32))
                .abs()
                .max(None)
                .item_f32();
            assert!(
                mlp_diff <= 1e-3,
                "mode={mode:?}: compiled quantized dense MLP diff={mlp_diff}"
            );

            // Multi-token compiled MoE & dense MLP parity (T=4 speculative verify / batched decode)
            let x4 = pmetal_runtime::compat::random::normal(&[1, 4, hidden], dtype);
            let comp_moe4 = InlineArray::compiled_moe_layer_weight_fixed(
                &x4,
                &router_w,
                &moe_gate_w,
                &moe_up_w,
                &moe_down_w,
                shared_tuple,
                top_k,
                true,
            );
            let x4_flat = x4.reshape(&[4, hidden]);
            let (inds4, scores4) = pmetal_runtime::native_moe::route_top_k(
                &router_w.matmul_from(&x4_flat),
                top_k,
                true,
                dtype.as_i32(),
            );
            let mut eager_moe4 = pmetal_runtime::native_moe::switch_glu(
                &x4_flat,
                &moe_gate_w,
                &moe_up_w,
                &moe_down_w,
                &inds4,
                &scores4,
                InlineArray::fused_swiglu,
            );
            if let (Some(g), Some(u), Some(d), Some(s)) =
                (&shared_gate, &shared_up, &shared_down, &shared_exp_gate)
            {
                let sh_act =
                    InlineArray::fused_swiglu(&g.matmul_from(&x4_flat), &u.matmul_from(&x4_flat));
                let sh_out = d.matmul_from(&sh_act);
                let sh_scale = s.matmul_from(&x4_flat).sigmoid();
                eager_moe4 = eager_moe4.add(&sh_out.multiply(&sh_scale));
            }
            let eager_moe4 = eager_moe4.reshape(&[1, 4, hidden]);
            comp_moe4.eval();
            eager_moe4.eval();
            let moe4_diff = comp_moe4
                .as_dtype(Dtype::Float32)
                .subtract(&eager_moe4.as_dtype(Dtype::Float32))
                .abs()
                .max(None)
                .item_f32();
            assert!(
                moe4_diff <= 2e-3,
                "mode={mode:?} with_shared={with_shared}: T=4 compiled quantized MoE diff={moe4_diff}"
            );

            let comp_mlp4 =
                InlineArray::compiled_dense_mlp_weight_fixed(&x4, &gate_w, &up_w, &down_w);
            let eager_mlp4 = down_w.matmul_from(&InlineArray::fused_swiglu(
                &gate_w.matmul_from(&x4),
                &up_w.matmul_from(&x4),
            ));
            comp_mlp4.eval();
            eager_mlp4.eval();
            let mlp4_diff = comp_mlp4
                .as_dtype(Dtype::Float32)
                .subtract(&eager_mlp4.as_dtype(Dtype::Float32))
                .abs()
                .max(None)
                .item_f32();
            assert!(
                mlp4_diff <= 2e-3,
                "mode={mode:?}: T=4 compiled quantized dense MLP diff={mlp4_diff}"
            );
        }
    }
}
