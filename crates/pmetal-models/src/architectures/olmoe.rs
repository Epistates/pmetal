//! OLMoE Sparse Mixture-of-Experts architecture (`model_type = "olmoe"`).
//!
//! Implements AllenAI OLMoE (`OlmoeForCausalLM`) with:
//! - Full-width Q/K RMSNorm (`q_norm` over `n_heads * head_dim`, `k_norm` over
//!   `n_kv_heads * head_dim` applied before head reshaping)
//! - Top-k softmax router with `norm_topk_prob = false` default
//! - Stacked `SwitchMlp` experts, SSD/NVMe `OffloadedExperts`, and `residency_bias` routing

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

/// OLMoE model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OlmoeConfig {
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
    /// Number of hidden layers.
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    pub num_attention_heads: i32,
    /// Number of KV attention heads.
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
    /// Number of experts per layer.
    #[serde(default = "default_num_experts")]
    pub num_experts: i32,
    /// Active experts routed per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Normalize top-k router probabilities (`false` in AllenAI OLMoE checkpoints).
    #[serde(default)]
    pub norm_topk_prob: bool,
    /// Optional QKV value clipping bound in attention.
    #[serde(default)]
    pub clip_qkv: Option<f32>,
    /// Tie output head to embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// RoPE scaling metadata.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Transformers v5 RoPE parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "olmoe".to_string()
}
fn default_vocab_size() -> i32 {
    50304
}
fn default_max_position_embeddings() -> i32 {
    4096
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_num_experts() -> i32 {
    64
}
fn default_num_experts_per_tok() -> i32 {
    8
}

impl Default for OlmoeConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: 2048,
            intermediate_size: 1024,
            num_hidden_layers: 16,
            num_attention_heads: 16,
            num_key_value_heads: Some(16),
            head_dim: None,
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            num_experts: default_num_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            norm_topk_prob: false,
            clip_qkv: None,
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl OlmoeConfig {
    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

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

/// OLMoE attention with full-width Q/K RMSNorm before head splitting.
#[derive(Debug, Clone)]
pub struct OlmoeAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    clip_qkv: Option<f32>,
    pub rotary: RotaryEmbedding,
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
}
impl_module_params!(OlmoeAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl OlmoeAttention {
    pub fn new(config: &OlmoeConfig) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.head_dim();
        let hidden_size = config.hidden_size;
        let q_width = n_heads * head_dim;
        let kv_width = n_kv_heads * head_dim;
        let scale = (head_dim as f32).powf(-0.5);
        let rotary = config.rotary()?;

        let q_proj = nn::LinearBuilder::new(hidden_size, q_width)
            .bias(false)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden_size, kv_width)
            .bias(false)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden_size, kv_width)
            .bias(false)
            .build()?;
        let o_proj = nn::LinearBuilder::new(q_width, hidden_size)
            .bias(false)
            .build()?;
        let q_norm = nn::RmsNormBuilder::new(q_width)
            .eps(config.rms_norm_eps)
            .build()?;
        let k_norm = nn::RmsNormBuilder::new(kv_width)
            .eps(config.rms_norm_eps)
            .build()?;

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            clip_qkv: config.clip_qkv,
            rotary,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        })
    }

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

        let mut q = self.q_proj.forward(x);
        let mut k = self.k_proj.forward(x);
        let mut v = self.v_proj.forward(x);
        if let Some(bound) = self.clip_qkv {
            let lo = Array::from_f32(-bound);
            let hi = Array::from_f32(bound);
            q = q.maximum(&lo).minimum(&hi);
            k = k.maximum(&lo).minimum(&hi);
            v = v.maximum(&lo).minimum(&hi);
        }

        // Full-width QK-norm before head reshaping.
        q = self
            .q_norm
            .forward(&q)
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        k = self
            .k_norm
            .forward(&k)
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = v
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

impl AttentionModule for OlmoeAttention {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        OlmoeAttention::forward(self, x, mask, cache, positions)
    }
}

/// OLMoE router matrix (`mlp.gate.weight`).
#[derive(Debug, Clone)]
pub struct OlmoeRouter {
    pub weight: Array,
}
impl_module_params!(OlmoeRouter; weight);

impl OlmoeRouter {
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

    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        x: &Array,
        resident_mask: Option<&Array>,
        top_k: i32,
        train_top_k: i32,
        norm_topk_prob: bool,
        norm_rescale: bool,
        residency_bias: f32,
    ) -> (Array, Array) {
        let logits = x.matmul(&self.weight.as_dtype(x.dtype().as_i32()).t());
        pmetal_runtime::native_moe::route_top_k_residency(
            &logits,
            resident_mask,
            top_k,
            train_top_k,
            norm_topk_prob,
            norm_rescale,
            residency_bias,
            x.dtype().as_i32(),
        )
    }
}

/// OLMoE routed MoE block (`mlp`).
#[derive(Debug, Clone)]
pub struct OlmoeMoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub gate: OlmoeRouter,
    pub switch_mlp: SwitchMlp,
}
impl_module_params!(OlmoeMoeBlock; gate, switch_mlp);

impl OlmoeMoeBlock {
    pub fn new(config: &OlmoeConfig) -> Result<Self, Exception> {
        let num_experts = config.num_experts;
        if config.num_experts_per_tok < 1 || config.num_experts_per_tok > num_experts {
            return Err(Exception::custom(format!(
                "olmoe config: num_experts_per_tok {} is not within 1..={num_experts}",
                config.num_experts_per_tok
            )));
        }
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            gate: OlmoeRouter::new(config.hidden_size, num_experts),
            switch_mlp: SwitchMlp::new(
                num_experts,
                config.hidden_size,
                config.intermediate_size,
                config.num_experts_per_tok as usize,
            ),
        })
    }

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
            self.norm_topk_prob,
            self.norm_rescale,
            self.residency_bias,
        );
        let routed = self.switch_mlp.forward(&flat, &indices, &weights)?;
        Ok(routed.reshape(&shape))
    }
}

impl MlpModule for OlmoeMoeBlock {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        OlmoeMoeBlock::forward(self, x)
    }
}

/// OLMoE decoder layer.
#[derive(Debug, Clone)]
pub struct OlmoeDecoderLayer {
    pub config: OlmoeConfig,
    pub self_attn: OlmoeAttention,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
    pub mlp: OlmoeMoeBlock,
}
impl_module_params!(
    OlmoeDecoderLayer;
    self_attn,
    input_layernorm,
    post_attention_layernorm,
    mlp
);

impl OlmoeDecoderLayer {
    pub fn new(config: OlmoeConfig) -> Result<Self, Exception> {
        let self_attn = OlmoeAttention::new(&config)?;
        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let mlp = OlmoeMoeBlock::new(&config)?;
        Ok(Self {
            config,
            self_attn,
            input_layernorm,
            post_attention_layernorm,
            mlp,
        })
    }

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
            &mut self.mlp,
            x,
            mask,
            cache,
            positions,
        )
    }
}

impl DecoderLayer for OlmoeDecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        OlmoeDecoderLayer::forward(self, x, mask, cache, positions)
    }
}

/// OLMoE base model (without LM head).
#[derive(Debug, Clone)]
pub struct OlmoeModel {
    pub config: OlmoeConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<OlmoeDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(OlmoeModel; embed_tokens, layers, norm);

impl OlmoeModel {
    pub fn new(config: OlmoeConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        for _ in 0..config.num_hidden_layers {
            layers.push(OlmoeDecoderLayer::new(config.clone())?);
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

/// Full OLMoE causal language model.
#[derive(Debug, Clone)]
pub struct OlmoeForCausalLM {
    pub config: OlmoeConfig,
    pub model: OlmoeModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(OlmoeForCausalLM; model, lm_head);

impl OlmoeForCausalLM {
    pub fn new(config: OlmoeConfig) -> Result<Self, Exception> {
        let model = OlmoeModel::new(config.clone())?;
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

    pub fn config(&self) -> &OlmoeConfig {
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
            layer.mlp.switch_mlp = SwitchMlp::new_placeholder(layer.mlp.top_k);
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            layer.mlp.set_routing_override(override_cfg)?;
        }
        Ok(())
    }

    pub fn requires_expert_offloading(&self) -> bool {
        self.model
            .layers
            .iter()
            .any(|l| l.mlp.switch_mlp.is_placeholder())
    }

    pub fn offloaded_experts(
        &self,
    ) -> Option<&std::sync::Arc<crate::expert_offload::OffloadedExperts>> {
        self.model
            .layers
            .iter()
            .find_map(|l| l.mlp.switch_mlp.offloaded_experts())
    }

    pub fn enable_expert_offloading(
        &mut self,
        experts_dir: &std::path::Path,
    ) -> Result<(), Exception> {
        let expected = self.config.num_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            None,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .map(|(i, l)| (i, &mut l.mlp.switch_mlp)),
        )
    }

    pub fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &std::path::Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        let expected = self.config.num_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload(
            experts_dir,
            Some(slab_bytes),
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .map(|(i, l)| (i, &mut l.mlp.switch_mlp)),
        )
    }

    pub fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &std::path::Path,
        options: crate::expert_offload::ExpertOffloadOptions,
    ) -> Result<(), Exception> {
        let expected = self.config.num_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            self.model
                .layers
                .iter_mut()
                .enumerate()
                .map(|(i, l)| (i, &mut l.mlp.switch_mlp)),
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
            .expect("olmoe logits projection")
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

    fn tiny_olmoe_config() -> OlmoeConfig {
        OlmoeConfig {
            model_type: "olmoe".to_string(),
            vocab_size: 128,
            hidden_size: 32,
            intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: Some(8),
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            num_experts: 8,
            num_experts_per_tok: 2,
            norm_topk_prob: false,
            clip_qkv: None,
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    #[test]
    fn test_olmoe_config_defaults_and_parse() {
        let cfg: OlmoeConfig = json5::from_str(
            r#"{
                "model_type": "olmoe",
                "hidden_size": 2048,
                "intermediate_size": 1024,
                "num_hidden_layers": 16,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "num_experts": 64,
                "num_experts_per_tok": 8
            }"#,
        )
        .unwrap();
        assert!(!cfg.norm_topk_prob);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.num_experts, 64);
    }

    #[test]
    #[serial]
    fn test_olmoe_forward_shape_and_routing_override() {
        let cfg = tiny_olmoe_config();
        let mut model = OlmoeForCausalLM::new(cfg.clone()).unwrap();
        model
            .set_moe_routing_override(crate::moe_routing::MoeRoutingOverride {
                top_k: Some(4),
                norm_rescale: true,
                residency_bias: 0.4,
            })
            .unwrap();
        assert_eq!(model.model.layers[0].mlp.top_k, 4);
        assert!((model.model.layers[0].mlp.residency_bias - 0.4).abs() < 1e-6);

        let input_ids = Array::from_slice(&[2i32, 9, 14, 31], &[1, 4]);
        let logits = model.forward(&input_ids, None, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 4, cfg.vocab_size]);
    }
}
