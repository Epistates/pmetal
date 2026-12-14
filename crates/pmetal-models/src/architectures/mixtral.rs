//! Mixtral Sparse Mixture-of-Experts architecture.
//!
//! Implements Mixtral (`model_type = "mixtral"`, `MixtralForCausalLM`) with:
//! - GQA attention and optional sliding-window attention
//! - Sparse Mixture-of-Experts (`block_sparse_moe`) with top-k softmax routing
//! - Stacked `SwitchMlp` experts and SSD/NVMe `OffloadedExperts` support
//! - Dynamic `MoeRoutingOverride` (`top_k`, `norm_rescale`, `residency_bias`)

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, nn};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, fused_sdpa,
    rope::{RopePositions, rope_embedding},
};
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::decoder_layer::{AttentionModule, DecoderLayer, MlpModule, std_pre_norm_forward};

/// Mixtral model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixtralConfig {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden size.
    pub hidden_size: i32,
    /// Intermediate size for each expert FFN.
    pub intermediate_size: i32,
    /// Number of decoder layers.
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    pub num_attention_heads: i32,
    /// Number of key-value heads (GQA).
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Explicit head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base theta.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional sliding window attention length.
    #[serde(default)]
    pub sliding_window: Option<i32>,
    /// Number of local experts per MoE layer.
    #[serde(default = "default_num_local_experts")]
    pub num_local_experts: i32,
    /// Number of experts routed per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Tie output head to input embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Auxiliary router load-balancing coefficient.
    #[serde(default)]
    pub router_aux_loss_coef: f32,
    /// RoPE scaling metadata.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Transformers v5 RoPE parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "mixtral".to_string()
}
fn default_vocab_size() -> i32 {
    32000
}
fn default_max_position_embeddings() -> i32 {
    32768
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_num_local_experts() -> i32 {
    8
}
fn default_num_experts_per_tok() -> i32 {
    2
}

impl Default for MixtralConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: 4096,
            intermediate_size: 14336,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: Some(8),
            head_dim: None,
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            sliding_window: None,
            num_local_experts: default_num_local_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            tie_word_embeddings: false,
            router_aux_loss_coef: 0.02,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl MixtralConfig {
    /// Head dimension.
    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Number of key-value heads.
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Build rotary embedding from config.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.head_dim(),
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_parameters: self.rope_parameters.as_ref(),
                rope_theta: Some(self.rope_theta as f64),
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }
}

/// Mixtral grouped-query attention layer.
#[derive(Debug, Clone)]
pub struct MixtralAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    pub rotary: RotaryEmbedding,
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
}
impl_module_params!(MixtralAttention; q_proj, k_proj, v_proj, o_proj);

impl MixtralAttention {
    /// Construct a Mixtral attention layer.
    pub fn new(config: &MixtralConfig) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.head_dim();
        let hidden_size = config.hidden_size;
        let scale = (head_dim as f32).powf(-0.5);
        let rotary = config.rotary()?;

        let q_proj = nn::LinearBuilder::new(hidden_size, n_heads * head_dim)
            .bias(false)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden_size)
            .bias(false)
            .build()?;

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            rotary,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        })
    }

    /// Forward pass through Mixtral attention.
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];

        let q = self
            .q_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let q = rope_embedding(&q, rope_positions, &self.rotary);
        let k = rope_embedding(&k, rope_positions, &self.rotary);

        let (k, v) = if let Some((cache, layer_idx)) = cache {
            cache.update_and_fetch(layer_idx, &k, &v)?
        } else {
            (k, v)
        };

        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(if mask.is_some() {
                AttentionMaskType::None
            } else {
                AttentionMaskType::Causal
            });
        let out = fused_sdpa(&q, &k, &v, &attn_config, mask)?;
        let out = out.transpose_axes(&[0, 2, 1, 3]).reshape(&[
            batch,
            seq_len,
            self.n_heads * self.head_dim,
        ]);
        Ok(self.o_proj.forward(&out))
    }
}

impl AttentionModule for MixtralAttention {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        MixtralAttention::forward(self, x, mask, cache, positions)
    }
}

/// Mixtral router projection (`block_sparse_moe.gate.weight`).
#[derive(Debug, Clone)]
pub struct MixtralRouter {
    /// Router weight `[num_experts, hidden]`.
    pub weight: Array,
}
impl_module_params!(MixtralRouter; weight);

impl MixtralRouter {
    fn new(hidden_size: i32, num_experts: i32) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        Self {
            weight: pmetal_runtime::compat::random::uniform_range(
                -bound,
                bound,
                &[num_experts, hidden_size],
                pmetal_runtime::compat::Dtype::Float32,
            ),
        }
    }

    fn route(
        &self,
        x: &Array,
        resident_mask: Option<&Array>,
        top_k: i32,
        train_top_k: i32,
        norm_rescale: bool,
        residency_bias: f32,
    ) -> (Array, Array) {
        let logits = x.matmul(&self.weight.as_dtype(x.dtype().as_i32()).t());
        pmetal_runtime::native_moe::route_top_k_residency(
            &logits,
            resident_mask,
            top_k,
            train_top_k,
            true,
            norm_rescale,
            residency_bias,
            x.dtype().as_i32(),
        )
    }
}

/// Mixtral sparse MoE block (`block_sparse_moe`).
#[derive(Debug, Clone)]
pub struct MixtralSparseMoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub gate: MixtralRouter,
    pub switch_mlp: SwitchMlp,
}
impl_module_params!(MixtralSparseMoeBlock; gate, switch_mlp);

impl MixtralSparseMoeBlock {
    /// Construct a Mixtral sparse MoE block.
    pub fn new(config: &MixtralConfig) -> Result<Self, Exception> {
        let num_experts = config.num_local_experts;
        if config.num_experts_per_tok < 1 || config.num_experts_per_tok > num_experts {
            return Err(Exception::custom(format!(
                "mixtral config: num_experts_per_tok {} is not within 1..={num_experts}",
                config.num_experts_per_tok
            )));
        }
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_rescale: false,
            residency_bias: 0.0,
            gate: MixtralRouter::new(config.hidden_size, num_experts),
            switch_mlp: SwitchMlp::new(
                num_experts,
                config.hidden_size,
                config.intermediate_size,
                config.num_experts_per_tok as usize,
            ),
        })
    }

    /// Apply dynamic MoE routing overrides.
    pub fn set_routing_override(
        &mut self,
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        if let Some(k) = override_cfg.top_k {
            let num_experts = self.gate.weight.dim(0);
            if k <= 0 || k > num_experts {
                return Err(Exception::custom(format!(
                    "moe_top_k {k} must be within 1..={num_experts}"
                )));
            }
            self.top_k = k as usize;
            self.switch_mlp.top_k = k as usize;
        }
        self.norm_rescale = override_cfg.norm_rescale;
        self.residency_bias = override_cfg.residency_bias.max(0.0);
        Ok(())
    }

    /// Forward pass through routed Mixtral experts.
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let hidden = shape[shape.len() - 1];
        let flat = x.reshape(&[-1, hidden]);
        let resident_mask = if self.residency_bias > 0.0 {
            let layer_idx = self.switch_mlp.offload_layer_index();
            let num_experts = self.gate.weight.dim(0) as usize;
            layer_idx.and_then(|li| {
                self.switch_mlp
                    .offloaded_experts()
                    .and_then(|o| o.resident_expert_array(li, num_experts))
            })
        } else {
            None
        };
        let (indices, weights) = self.gate.route(
            &flat,
            resident_mask.as_ref(),
            self.top_k as i32,
            self.train_top_k as i32,
            self.norm_rescale,
            self.residency_bias,
        );
        let routed = self.switch_mlp.forward(&flat, &indices, &weights)?;
        Ok(routed.reshape(&shape))
    }
}

impl MlpModule for MixtralSparseMoeBlock {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        MixtralSparseMoeBlock::forward(self, x)
    }
}

/// Mixtral decoder layer.
#[derive(Debug, Clone)]
pub struct MixtralDecoderLayer {
    pub config: MixtralConfig,
    pub self_attn: MixtralAttention,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
    pub block_sparse_moe: MixtralSparseMoeBlock,
}
impl_module_params!(
    MixtralDecoderLayer;
    self_attn,
    input_layernorm,
    post_attention_layernorm,
    block_sparse_moe
);

impl MixtralDecoderLayer {
    /// Construct a Mixtral decoder layer.
    pub fn new(config: MixtralConfig) -> Result<Self, Exception> {
        let self_attn = MixtralAttention::new(&config)?;
        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let block_sparse_moe = MixtralSparseMoeBlock::new(&config)?;
        Ok(Self {
            config,
            self_attn,
            input_layernorm,
            post_attention_layernorm,
            block_sparse_moe,
        })
    }

    /// Forward pass through a decoder layer.
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        std_pre_norm_forward(
            &mut self.input_layernorm,
            &mut self.self_attn,
            &mut self.post_attention_layernorm,
            &mut self.block_sparse_moe,
            x,
            mask,
            cache,
            positions,
        )
    }
}

impl DecoderLayer for MixtralDecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        MixtralDecoderLayer::forward(self, x, mask, cache, positions)
    }
}

/// Mixtral base transformer trunk (without LM head).
#[derive(Debug, Clone)]
pub struct MixtralModel {
    pub config: MixtralConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<MixtralDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(MixtralModel; embed_tokens, layers, norm);

impl MixtralModel {
    /// Construct a Mixtral model trunk.
    pub fn new(config: MixtralConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        for _ in 0..config.num_hidden_layers {
            layers.push(MixtralDecoderLayer::new(config.clone())?);
        }
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
        })
    }

    /// Forward pass returning normalized final hidden states.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut h = self.embed_tokens.forward(input_ids);
        match cache {
            Some(cache) => {
                for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                    h = layer.forward(&h, mask, Some((cache, layer_idx)), positions)?;
                    if let Some(buf) = capture.as_deref_mut()
                        && buf.wants_hidden_for(layer_idx)
                    {
                        buf.record_hidden(layer_idx, h.clone());
                    }
                }
            }
            None => {
                let grad_checkpoint = self.grad_checkpoint;
                for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                    h = if grad_checkpoint {
                        checkpointed_layer(
                            layer,
                            &h,
                            mask,
                            positions,
                            |layer, h, mask, positions| layer.forward(h, mask, None, positions),
                        )?
                    } else {
                        layer.forward(&h, mask, None, positions)?
                    };
                    if let Some(buf) = capture.as_deref_mut()
                        && buf.wants_hidden_for(layer_idx)
                    {
                        buf.record_hidden(layer_idx, h.clone());
                    }
                }
            }
        }
        Ok(self.norm.forward(&h))
    }
}

/// Full Mixtral causal language model.
#[derive(Debug, Clone)]
pub struct MixtralForCausalLM {
    pub config: MixtralConfig,
    pub model: MixtralModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(MixtralForCausalLM; model, lm_head);

impl MixtralForCausalLM {
    /// Construct a Mixtral causal LM.
    pub fn new(config: MixtralConfig) -> Result<Self, Exception> {
        let model = MixtralModel::new(config.clone())?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                nn::LinearBuilder::new(config.hidden_size, config.vocab_size)
                    .bias(false)
                    .build()?,
            )
        };
        Ok(Self {
            config,
            model,
            lm_head,
        })
    }

    pub fn config(&self) -> &MixtralConfig {
        &self.config
    }

    pub fn has_scalar_rope(&self) -> bool {
        self.model
            .layers
            .first()
            .is_some_and(|layer| layer.self_attn.rotary.scalar().is_some())
    }

    pub fn supports_gradient_checkpointing(&self) -> bool {
        true
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            layer.block_sparse_moe.switch_mlp =
                SwitchMlp::new_placeholder(layer.block_sparse_moe.top_k);
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            layer.block_sparse_moe.set_routing_override(override_cfg)?;
        }
        Ok(())
    }

    pub fn requires_expert_offloading(&self) -> bool {
        self.model
            .layers
            .iter()
            .any(|l| l.block_sparse_moe.switch_mlp.is_placeholder())
    }

    pub fn offloaded_experts(
        &self,
    ) -> Option<&std::sync::Arc<crate::expert_offload::OffloadedExperts>> {
        self.model
            .layers
            .iter()
            .find_map(|l| l.block_sparse_moe.switch_mlp.offloaded_experts())
    }

    pub fn enable_expert_offloading(
        &mut self,
        experts_dir: &std::path::Path,
    ) -> Result<(), Exception> {
        let expected = self.config.num_local_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            None,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .map(|(i, l)| (i, &mut l.block_sparse_moe.switch_mlp)),
        )
    }

    pub fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &std::path::Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        let expected = self.config.num_local_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            Some(slab_bytes),
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .map(|(i, l)| (i, &mut l.block_sparse_moe.switch_mlp)),
        )
    }

    pub fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &std::path::Path,
        options: crate::expert_offload::ExpertOffloadOptions,
    ) -> Result<(), Exception> {
        let expected = self.config.num_local_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .map(|(i, l)| (i, &mut l.block_sparse_moe.switch_mlp)),
        )
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_capture(input_ids, mask, cache, None, None)?;
        self.project_logits(&hidden)
    }

    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, cache)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_capture(input_ids, mask, None, positions, None)?;
        self.project_logits(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        capture: &mut pmetal_cache::speculative::SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
        self.project_logits(&hidden)
    }

    pub fn forward_hidden(&mut self, hidden_states: &Array) -> Array {
        self.project_logits(hidden_states)
            .expect("mixtral logits projection")
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        if let Some(ref mut head) = self.lm_head {
            Ok(head.forward(hidden_states))
        } else {
            let embed_weight = self.model.embed_tokens.weight.value.as_ref();
            Ok(hidden_states.matmul(&embed_weight.t()))
        }
    }

    pub fn forward_last_token(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_capture(input_ids, mask, cache, None, None)?;
        self.project_logits(&last_token_hidden(&hidden))
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_last_token(input_ids, mask, cache)
    }

    pub fn eval(&self) -> Result<(), Exception> {
        pmetal_runtime::compat::ModuleParametersExt::eval(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn tiny_mixtral_config() -> MixtralConfig {
        MixtralConfig {
            model_type: "mixtral".to_string(),
            vocab_size: 128,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            sliding_window: None,
            num_local_experts: 4,
            num_experts_per_tok: 2,
            tie_word_embeddings: false,
            router_aux_loss_coef: 0.02,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    #[test]
    fn test_mixtral_config_defaults_and_parse() {
        let cfg: MixtralConfig = json5::from_str(
            r#"{
                "model_type": "mixtral",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "num_local_experts": 8,
                "num_experts_per_tok": 2
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.num_kv_heads(), 8);
        assert_eq!(cfg.num_local_experts, 8);
    }

    #[test]
    #[serial]
    fn test_mixtral_forward_shape_and_routing_override() {
        let cfg = tiny_mixtral_config();
        let mut model = MixtralForCausalLM::new(cfg.clone()).unwrap();
        model
            .set_moe_routing_override(crate::moe_routing::MoeRoutingOverride {
                top_k: Some(1),
                norm_rescale: true,
                residency_bias: 0.25,
            })
            .unwrap();
        assert_eq!(model.model.layers[0].block_sparse_moe.top_k, 1);
        assert!((model.model.layers[0].block_sparse_moe.residency_bias - 0.25).abs() < 1e-6);

        let input_ids = Array::from_slice(&[1i32, 5, 17, 23], &[1, 4]);
        let logits = model.forward(&input_ids, None, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 4, cfg.vocab_size]);
    }
}
