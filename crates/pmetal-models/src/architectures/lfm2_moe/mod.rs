//! Liquid AI LFM2 MoE / LFM2.5-24B-A2B hybrid short-convolution, GQA attention,
//! and sparse Mixture-of-Experts architecture (`lfm2_moe`, `Lfm2MoeForCausalLM`).
//!
//! Implements the LFM2-MoE / LFM2.5-24B-A2B family:
//! - Per-layer hybrid operator schedule (`conv`, `full_attention`, optional `sliding_attention`)
//! - Gated depthwise causal short convolution (`B, C, x`) with cached `MambaCache` decode state
//! - Grouped-query attention with QK RMSNorm and RoPE (via [`crate::common::GqaAttention`])
//! - Dense SwiGLU prefix layers (`layer_idx < num_dense_layers`) followed by sparse MoE layers
//! - Sigmoid + bias-corrected (`expert_bias` / `e_score_correction_bias`) or softmax top-k routing
//!   with runtime [`MoeRoutingOverride`] (`top_k`, `norm_rescale`, `residency_bias`)
//! - Stacked [`crate::common::switch_mlp::SwitchMlp`] routed experts + full [`crate::common::MoeOffloadable`] SSD/NVMe expert offload.

mod config;
mod layers;

pub use config::Lfm2MoeConfig;
pub use layers::{
    Lfm2MoeAttention, Lfm2MoeDecoderLayer, Lfm2MoeFeedForward, Lfm2MoeRouter, Lfm2MoeShortConv,
    Lfm2MoeSparseBlock,
};

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Exception, Module, nn, ops};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;

use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{build_lm_head, build_rms_norm, project_lm_head};
use crate::impl_causal_lm_model;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::MoeRoutingOverride;

/// Base LFM2-MoE hybrid transformer model trunk.
#[derive(Debug, Clone)]
pub struct Lfm2MoeModel {
    pub config: Lfm2MoeConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Lfm2MoeDecoderLayer>,
    pub embedding_norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(Lfm2MoeModel; embed_tokens, layers, embedding_norm);

impl Lfm2MoeModel {
    pub fn new(config: Lfm2MoeConfig) -> Result<Self, Exception> {
        config.validate()?;
        let layer_types = config.effective_layer_types();
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = layer_types
            .iter()
            .enumerate()
            .map(|(i, ty)| Lfm2MoeDecoderLayer::new(&config, i, ty))
            .collect::<Result<Vec<_>, _>>()?;
        let embedding_norm = build_rms_norm(config.hidden_size, config.norm_eps)?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            embedding_norm,
            grad_checkpoint: false,
        })
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, None, None)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, positions, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden = Module::forward(&mut self.embed_tokens, input_ids)?;
        let use_ckpt = self.grad_checkpoint && kv_cache.is_none() && mamba_cache.is_none();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_kv = kv_cache.as_deref_mut().map(|c| (c, layer_idx));
            let layer_conv = mamba_cache
                .as_deref_mut()
                .and_then(|mc| mc.get_mut(layer_idx));
            hidden = if use_ckpt && layer.self_attn.is_some() {
                checkpointed_layer(layer, &hidden, mask, positions, |l, x, m, p| {
                    l.forward_with_caches(x, m, None, None, p)
                })?
            } else {
                layer.forward_with_caches(&hidden, mask, layer_kv, layer_conv, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(layer_idx)
            {
                buf.record_hidden(layer_idx, hidden.clone());
            }
        }
        Module::forward(&mut self.embedding_norm, &hidden)
    }
}

/// Full LFM2-MoE / LFM2.5-24B-A2B causal language model.
#[derive(Debug, Clone)]
pub struct Lfm2MoeForCausalLM {
    pub model: Lfm2MoeModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Lfm2MoeForCausalLM; model, lm_head);

impl Lfm2MoeForCausalLM {
    pub fn new(config: Lfm2MoeConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Lfm2MoeModel::new(config)?;
        Ok(Self { model, lm_head })
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        let last = last_token_hidden(&hidden);
        self.lm_head_forward(&last)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_caches(
            input_ids,
            mask,
            kv_cache,
            mamba_cache,
            None,
            Some(capture),
        )?;
        self.lm_head_forward(&hidden)
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.get_head_dim() as usize,
        ))
    }

    pub fn create_mamba_cache(&self) -> MambaCache {
        MambaCache::new(self.model.config.num_hidden_layers as usize)
    }

    pub fn config(&self) -> &Lfm2MoeConfig {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    /// Replace routed expert stacks with `[1, 1, 1]` placeholders before SSD-offloaded load.
    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let Lfm2MoeFeedForward::MoE(block) = &mut layer.feed_forward {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let Lfm2MoeFeedForward::MoE(block) = &mut layer.feed_forward {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    Lfm2MoeForCausalLM,
    requires: |this| this.model.layers.iter().any(|l| matches!(
        &l.feed_forward,
        Lfm2MoeFeedForward::MoE(b) if b.switch_mlp.is_placeholder()
    )),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.feed_forward {
        Lfm2MoeFeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        Lfm2MoeFeedForward::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.model.config.num_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.feed_forward {
                    Lfm2MoeFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Lfm2MoeFeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(Lfm2MoeForCausalLM, Lfm2MoeConfig);

// ============================================================================
// Weight Sanitization & Loader
// ============================================================================

/// Canonicalize a single LFM2-MoE module or parameter key from HF/TensorFold/MLX
/// conventions into PMetal's parameter tree (`feed_forward.*`, `operator_norm`,
/// `ffn_norm`, `embedding_norm`).
fn canonicalize_lfm2_moe_key(key: &str) -> String {
    let mut k = key
        .replace(".self_attn.out_proj", ".self_attn.o_proj")
        .replace(".self_attn.q_layernorm.", ".self_attn.q_norm.")
        .replace(".self_attn.k_layernorm.", ".self_attn.k_norm.");
    if k == "model.norm.weight" {
        return "model.embedding_norm.weight".to_string();
    }
    if k.contains(".input_layernorm.") {
        k = k.replace(".input_layernorm.", ".operator_norm.");
    }
    if k.contains(".post_attention_layernorm.") {
        k = k.replace(".post_attention_layernorm.", ".ffn_norm.");
    }
    if k.contains(".mlp.") {
        k = k.replace(".mlp.", ".feed_forward.");
    }
    if k.ends_with(".feed_forward.expert_bias") {
        k = k.replace(
            ".feed_forward.expert_bias",
            ".feed_forward.gate.e_score_correction_bias",
        );
    }
    // Dense SwiGLU projection aliases (`w1` -> `gate_proj`, `w3` -> `up_proj`, `w2` -> `down_proj`).
    for (src, dst) in [
        (".feed_forward.w1.", ".feed_forward.gate_proj."),
        (".feed_forward.w3.", ".feed_forward.up_proj."),
        (".feed_forward.w2.", ".feed_forward.down_proj."),
    ] {
        if k.contains(src) {
            k = k.replace(src, dst);
        }
    }
    // Packed/quantized module name form without trailing `.weight`.
    for (src, dst) in [
        (".feed_forward.w1", ".feed_forward.gate_proj"),
        (".feed_forward.w3", ".feed_forward.up_proj"),
        (".feed_forward.w2", ".feed_forward.down_proj"),
    ] {
        if k.ends_with(src) {
            k = format!("{}{dst}", &k[..k.len() - src.len()]);
        }
    }
    k
}

/// Sanitize an LFM2-MoE checkpoint weight map:
/// - Transposes PyTorch `[C, 1, K]` depthwise conv weights into MLX `[C, K, 1]`
/// - Normalizes `w1`/`w3`/`w2`, `mlp`, `expert_bias`, and norm names
/// - Stacks per-expert `feed_forward.experts.{e}.{w1,w3,w2,gate_proj,up_proj,down_proj}`
///   and fused `feed_forward.experts.{gate_up_proj,down_proj}` into `feed_forward.switch_mlp.*`.
pub fn sanitize_lfm2_moe_weights(
    weights: HashMap<String, Array>,
    conv_kernel: i32,
) -> Result<HashMap<String, Array>, Exception> {
    let mut per_expert: HashMap<(String, String), BTreeMap<usize, Array>> = HashMap::new();
    let mut out = HashMap::with_capacity(weights.len());

    let put = |out: &mut HashMap<String, Array>, key: String, value: Array| match out
        .insert(key.clone(), value)
    {
        None => Ok(()),
        Some(_) => Err(Exception::custom(format!(
            "lfm2_moe: duplicate tensor key {key} across checkpoint layouts"
        ))),
    };

    for (raw_key, raw_val) in weights {
        let key = canonicalize_lfm2_moe_key(&raw_key);
        let value = if key.ends_with(".conv.conv.weight")
            && raw_val.ndim() == 3
            && raw_val.dim(1) == 1
            && raw_val.dim(2) == conv_kernel
            && conv_kernel != 1
        {
            raw_val.swap_axes(1, 2)
        } else {
            raw_val
        };

        if let Some(layer) = key.strip_suffix(".feed_forward.experts.gate_up_proj") {
            if value.ndim() != 3 || value.dim(1) % 2 != 0 {
                return Err(Exception::custom(format!(
                    "lfm2_moe: {key} has invalid shape {:?} for fused gate_up_proj",
                    value.shape()
                )));
            }
            let half = value.dim(1) / 2;
            let dst = format!("{layer}.feed_forward.switch_mlp");
            put(
                &mut out,
                format!("{dst}.gate_proj.weight"),
                ops::slice_axis(&value, 1, 0, half),
            )?;
            put(
                &mut out,
                format!("{dst}.up_proj.weight"),
                ops::slice_axis(&value, 1, half, 2 * half),
            )?;
            continue;
        }
        if let Some(layer) = key.strip_suffix(".feed_forward.experts.down_proj") {
            put(
                &mut out,
                format!("{layer}.feed_forward.switch_mlp.down_proj.weight"),
                value,
            )?;
            continue;
        }
        if let Some((layer, rest)) = key.split_once(".feed_forward.experts.")
            && let Some((idx_str, member)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
            && let Some(raw_proj) = member.strip_suffix(".weight")
        {
            let proj = match raw_proj {
                "w1" | "gate_proj" => Some("gate_proj"),
                "w3" | "up_proj" => Some("up_proj"),
                "w2" | "down_proj" => Some("down_proj"),
                _ => None,
            };
            if let Some(proj) = proj {
                per_expert
                    .entry((format!("{layer}.feed_forward"), proj.to_string()))
                    .or_default()
                    .insert(idx, value);
                continue;
            }
        }
        put(&mut out, key, value)?;
    }

    for ((layer, proj), by_index) in per_expert {
        let count = by_index.len();
        if let Some(missing) = (0..count).find(|e| !by_index.contains_key(e)) {
            return Err(Exception::custom(format!(
                "lfm2_moe: {layer}.experts.{missing}.{proj}.weight is missing from {count} experts"
            )));
        }
        let ordered: Vec<Array> = by_index.into_values().collect();
        put(
            &mut out,
            format!("{layer}.switch_mlp.{proj}.weight"),
            ops::stack_axis(&ordered, 0),
        )?;
    }

    Ok(out)
}

/// Load an LFM2-MoE checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_lfm2_moe_weights_with_options(
    model: &mut Lfm2MoeForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    let conv_kernel = model.config().conv_l_cache;
    // Packing is decided against checkpoint paths before sanitization.
    // Include only aliases of projections actually present in this layer.
    let mut aliases = Vec::new();
    if policy.keep_quantized {
        for (i, layer) in model.model.layers.iter().enumerate() {
            if layer.self_attn.is_some() {
                aliases.push(format!("model.layers.{i}.self_attn.out_proj"));
            }
            if matches!(layer.feed_forward, Lfm2MoeFeedForward::Dense(_)) {
                for name in ["w1", "w2", "w3"] {
                    aliases.push(format!("model.layers.{i}.feed_forward.{name}"));
                }
            }
        }
    }
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &aliases,
        |key| {
            !(skip_routed_experts
                && (key.contains(".feed_forward.experts.")
                    || key.contains(".feed_forward.switch_mlp.")
                    || key.contains(".mlp.experts.")
                    || key.contains(".mlp.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(canonicalize_lfm2_moe_key)?;
            sanitize_lfm2_moe_weights(weights, conv_kernel)
                .map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load an LFM2-MoE checkpoint under `policy`.
pub fn load_lfm2_moe_weights(
    model: &mut Lfm2MoeForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_lfm2_moe_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests;
