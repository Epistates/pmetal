//! Flint 40B-A2.5B sparse Mixture-of-Experts + GQA architecture
//! (`flint`, `FlintForCausalLM`).
//!
//! Built directly on PMetal's shared Wave 2 decoder builders:
//! - [`crate::common::GqaAttention`] with optional QK RMSNorm, QKV bias, and partial/full RoPE
//! - Dense [`crate::common::SwiGluMlp`] prefix layers (`first_k_dense_replace`, `mlp_only_layers`,
//!   `decoder_sparse_step`) + sparse routed [`crate::common::switch_mlp::SwitchMlp`] MoE layers with optional
//!   always-active shared experts
//! - Softmax or sigmoid router with runtime [`MoeRoutingOverride`] (`top_k`,
//!   `norm_rescale`, `residency_bias`)
//! - [`crate::common::PreNormDecoderLayer`] + [`run_decoder_layers`] + [`crate::common::MoeOffloadable`].

mod config;
mod layers;

pub use config::FlintConfig;
use layers::build_flint_layer;
pub use layers::{FlintAttention, FlintDecoderLayer, FlintFeedForward, FlintMoeBlock, FlintRouter};

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::KVCache;
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Exception, nn};
use pmetal_runtime::impl_module_params;

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    build_lm_head, build_rms_norm, create_kv_cache, project_lm_head, run_decoder_layers,
};
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::MoeRoutingOverride;
use crate::{impl_causal_lm_forwards, impl_causal_lm_model, impl_model_forwards};

/// Flint base transformer trunk.
#[derive(Debug, Clone)]
pub struct FlintModel {
    pub config: FlintConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<FlintDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(FlintModel; embed_tokens, layers, norm);

impl FlintModel {
    pub fn new(config: FlintConfig) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| build_flint_layer(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
        })
    }

    impl_model_forwards!();

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let h = self.embed_tokens.forward(input_ids);
        let h = run_decoder_layers(
            &mut self.layers,
            h,
            mask,
            cache,
            positions,
            self.grad_checkpoint,
            capture,
        )?;
        Ok(self.norm.forward(&h))
    }
}

/// Full Flint 40B-A2.5B causal language model.
#[derive(Debug, Clone)]
pub struct FlintForCausalLM {
    pub model: FlintModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(FlintForCausalLM; model, lm_head);

impl FlintForCausalLM {
    pub fn new(config: FlintConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = FlintModel::new(config)?;
        Ok(Self { model, lm_head })
    }

    impl_causal_lm_forwards!(lm_head_forward);

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        create_kv_cache(&self.model.config, max_seq_len)
    }

    pub fn config(&self) -> &FlintConfig {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let FlintFeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let FlintFeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    FlintForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, FlintFeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        FlintFeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        FlintFeedForward::Dense(_) => None,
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
                .filter_map(|(i, l)| match &mut l.mlp {
                    FlintFeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    FlintFeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(FlintForCausalLM, FlintConfig);

/// Canonicalize Flint checkpoint weight keys and stack routed experts.
pub fn sanitize_flint_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let remapped: HashMap<String, Array> = weights
        .into_iter()
        .map(|(k, v)| {
            let nk = if k.contains(".mlp.router.") {
                k.replace(".mlp.router.", ".mlp.gate.")
            } else {
                k
            };
            (nk, v)
        })
        .collect();
    stack_experts("flint", remapped)
}

/// Load a Flint checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_flint_weights_with_options(
    model: &mut FlintForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &[],
        |key| {
            !(skip_routed_experts
                && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(|name| {
                if name.contains(".mlp.router") {
                    name.replace(".mlp.router", ".mlp.gate")
                } else {
                    name.to_string()
                }
            })?;
            sanitize_flint_weights(weights).map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load a Flint checkpoint under `policy`.
pub fn load_flint_weights(
    model: &mut FlintForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_flint_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests;
