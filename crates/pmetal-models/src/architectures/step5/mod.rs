//! StepFun Step-5-Preview GQA + sparse MoE + optional sliding-window architecture
//! (`step5`, `Step5ForCausalLM`).
//!
//! Built cleanly on PMetal's shared Wave 2 decoder builders:
//! - [`crate::common::GqaAttention`] with optional per-layer or global `sliding_window`
//!   (`layer_types` or `sliding_window_pattern`), QK RMSNorm, and partial/full RoPE
//! - Dense [`crate::common::SwiGluMlp`] prefix layers (`first_k_dense_replace`, `moe_layers_enum`,
//!   `mlp_only_layers`) + sparse routed [`crate::common::switch_mlp::SwitchMlp`] MoE layers with optional
//!   always-active shared experts
//! - [`crate::common::PreNormDecoderLayer`] + [`run_decoder_layers`] + [`crate::common::MoeOffloadable`].

mod config;
mod layers;

pub use config::Step5Config;
use layers::build_step5_layer;
pub use layers::{Step5Attention, Step5DecoderLayer, Step5FeedForward, Step5MoeBlock, Step5Router};

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Exception, nn};
use pmetal_runtime::impl_module_params;

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{build_lm_head, build_rms_norm, project_lm_head, run_decoder_layers};
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::MoeRoutingOverride;
use crate::{impl_causal_lm_forwards, impl_causal_lm_model, impl_model_forwards};

/// Base Step-5 transformer model trunk.
#[derive(Debug, Clone)]
pub struct Step5Model {
    pub config: Step5Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Step5DecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(Step5Model; embed_tokens, layers, norm);

impl Step5Model {
    pub fn new(config: Step5Config) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| build_step5_layer(&config, i))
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

/// Full Step-5-Preview causal language model.
#[derive(Debug, Clone)]
pub struct Step5ForCausalLM {
    pub model: Step5Model,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Step5ForCausalLM; model, lm_head);

impl Step5ForCausalLM {
    pub fn new(config: Step5Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Step5Model::new(config)?;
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
        let mut cfg = KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.head_dim() as usize,
        );
        if let Some(window) = self.model.config.uniform_sliding_window() {
            cfg = cfg.with_sliding_window(window as usize);
        }
        KVCache::new(cfg)
    }

    pub fn config(&self) -> &Step5Config {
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
            if let Step5FeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let Step5FeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    Step5ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, Step5FeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        Step5FeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        Step5FeedForward::Dense(_) => None,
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
                    Step5FeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    Step5FeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(Step5ForCausalLM, Step5Config);

// ============================================================================
// Weight Sanitization & Loader
// ============================================================================

fn canonicalize_step5_key(key: &str) -> String {
    let mut k = key.to_string();
    if k.contains(".moe.") {
        k = k.replace(".moe.", ".mlp.");
    }
    if k.contains(".mlp.share_expert.") {
        k = k.replace(".mlp.share_expert.", ".mlp.shared_experts.");
    }
    k
}

/// Sanitize a Step-5 checkpoint (`moe.` -> `mlp.`, `share_expert.` -> `shared_experts.`,
/// and stack routed experts into `mlp.switch_mlp.*`).
pub fn sanitize_step5_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let remapped: HashMap<String, Array> = weights
        .into_iter()
        .map(|(k, v)| (canonicalize_step5_key(&k), v))
        .collect();
    stack_experts("step5", remapped)
}

/// Load a Step-5 checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_step5_weights_with_options(
    model: &mut Step5ForCausalLM,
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
                && (key.contains(".mlp.experts.")
                    || key.contains(".mlp.switch_mlp.")
                    || key.contains(".moe.experts.")
                    || key.contains(".moe.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(canonicalize_step5_key)?;
            sanitize_step5_weights(weights).map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load a Step-5 checkpoint under `policy`.
pub fn load_step5_weights(
    model: &mut Step5ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_step5_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests;
