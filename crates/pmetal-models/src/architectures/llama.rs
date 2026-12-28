//! Llama model architecture.
//!
//! Supports Llama 2, 3, 3.1, 3.2, 3.3, and 4 variants.

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::distributed::Group;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::RotaryEmbedding;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::common::{
    BatchedGqaAttnCfg, GqaAttnParams, PreNormDecoderLayer, RopeMode, SwiGluMlp,
    batched_prenorm_layer, build_gqa_projections, build_lm_head, build_rms_norm, create_kv_cache,
    forward_batched_prenorm_lm, gqa_sdpa_forward, layers_have_scalar_rope, project_lm_head,
    shard_gqa_projections, standard_rotary_embedding, validate_gqa_projections,
};
use crate::{
    impl_attention_module, impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config,
    impl_model_forwards,
};

/// Llama model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaConfig {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    pub vocab_size: i32,
    /// Hidden dimension.
    pub hidden_size: i32,
    /// Intermediate size (MLP).
    pub intermediate_size: i32,
    /// Number of hidden layers.
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    pub num_attention_heads: i32,
    /// Number of key-value heads (for GQA).
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Head dimension (computed if not provided).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum sequence length.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMS normalization epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// RoPE scaling (`rope_type` `"llama3"` for Llama 3.1 onward), read by
    /// [`pmetal_runtime::rope`].
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// transformers v5's spelling of the same, with `rope_theta` inside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
    /// Hidden activation function.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Tie word embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn default_model_type() -> String {
    "llama".to_string()
}
fn default_max_position_embeddings() -> i32 {
    4096
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_hidden_act() -> String {
    "silu".to_string()
}

impl LlamaConfig {
    /// Get the number of KV heads (defaults to num_attention_heads if not specified).
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Get the head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// The rotary embedding `rope_scaling` / `rope_parameters` describe:
    /// Llama 3's frequency bands, or any other scaling transformers defines.
    /// Every path that rotates Q/K (inference, LoRA, QLoRA, packed training)
    /// rotates with this, so none can run unscaled RoPE by accident; an
    /// unknown `rope_type` is an error naming it.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        standard_rotary_embedding(
            self,
            self.rope_scaling.as_ref(),
            self.rope_parameters.as_ref(),
            false,
        )
    }
}

impl Default for LlamaConfig {
    fn default() -> Self {
        // Llama 3.2 1B defaults
        Self {
            model_type: "llama".to_string(),
            vocab_size: 128256,
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 16,
            num_attention_heads: 32,
            num_key_value_heads: Some(8),
            head_dim: None,
            max_position_embeddings: 131072,
            rms_norm_eps: 1e-5,
            rope_theta: 500000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: true,
        }
    }
}

/// Llama attention layer.
#[derive(Debug, Clone)]
pub struct LlamaAttention {
    /// Number of attention heads.
    pub n_heads: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// Head dimension.
    pub head_dim: i32,
    /// Attention scale factor.
    pub scale: f32,
    /// The rotary embedding, Llama 3 bands or other scaling included.
    pub rotary: RotaryEmbedding,
    /// Layer index (set during model construction).
    pub layer_id: usize,

    /// Query projection.
    pub q_proj: nn::Linear,
    /// Key projection.
    pub k_proj: nn::Linear,
    /// Value projection.
    pub v_proj: nn::Linear,
    /// Output projection.
    pub o_proj: nn::Linear,
}
impl_module_params!(LlamaAttention; q_proj, k_proj, v_proj, o_proj);

impl LlamaAttention {
    /// Create a new attention layer.
    ///
    /// # Arguments
    /// * `config` - Model configuration
    /// * `layer_id` - Layer index
    pub fn new(config: &LlamaConfig, layer_id: usize) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let scale = (head_dim as f32).sqrt().recip();
        let rotary = config.rotary()?;
        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            config.hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            false,
            false,
        )?;

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            rotary,
            layer_id,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        })
    }

    /// Forward pass through attention using fused Metal kernels.
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(x, mask, None, None)
    }

    /// Forward pass with optional KV cache for efficient generation.
    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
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
                rope: RopeMode::Embedding(&self.rotary),
                sliding_window: None,
                logit_softcap: None,
                allow_compressed: true,
                skip_compressed_in_training: true,
                apply_windowed_mask: false,
            },
            mask,
            cache,
            positions,
            |q, k| Ok((q, k)),
        )
    }
}
impl_attention_module!(LlamaAttention);

/// Llama MLP layer (SwiGLU).
pub type LlamaMLP = SwiGluMlp;

/// Llama transformer block.
pub type LlamaDecoderLayer = PreNormDecoderLayer<LlamaAttention, LlamaMLP>;

impl LlamaDecoderLayer {
    /// Create a new decoder layer.
    ///
    /// # Arguments
    /// * `config` - Model configuration
    /// * `layer_id` - Layer index
    pub fn new(config: &LlamaConfig, layer_id: usize) -> Result<Self, Exception> {
        Self::new_rms_norm(
            LlamaAttention::new(config, layer_id)?,
            LlamaMLP::new(config)?,
            config.hidden_size,
            config.rms_norm_eps,
        )
    }
}

/// Llama base model (without LM head).
#[derive(Debug, Clone)]
pub struct LlamaModel {
    /// Configuration (not a parameter).
    pub config: LlamaConfig,
    /// Token embeddings.
    pub embed_tokens: nn::Embedding,
    /// Transformer layers.
    pub layers: Vec<LlamaDecoderLayer>,
    /// Final layer norm.
    pub norm: nn::RmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
    pub(crate) stream: Option<crate::dense_stream::DenseStream>,
}
impl_module_params!(LlamaModel; embed_tokens, layers, norm);

impl LlamaModel {
    /// Create a new Llama model.
    pub fn new(config: LlamaConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;

        let layers = (0..config.num_hidden_layers)
            .map(|layer_id| LlamaDecoderLayer::new(&config, layer_id as usize))
            .collect::<Result<Vec<_>, _>>()?;

        let norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
            stream: None,
        })
    }

    /// Construct with 1-element placeholder parameters for low-peak-RAM loading.
    pub fn new_for_loading(config: LlamaConfig) -> Result<Self, Exception> {
        let embed_tokens = crate::common::placeholder_embedding();
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let scale = (head_dim as f32).sqrt().recip();
        let rotary = config.rotary()?;
        let layers = (0..config.num_hidden_layers)
            .map(|layer_id| {
                Ok(LlamaDecoderLayer {
                    self_attn: LlamaAttention {
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                        rotary: rotary.clone(),
                        layer_id: layer_id as usize,
                        q_proj: nn::Linear::placeholder(),
                        k_proj: nn::Linear::placeholder(),
                        v_proj: nn::Linear::placeholder(),
                        o_proj: nn::Linear::placeholder(),
                    },
                    mlp: SwiGluMlp::new_for_loading(),
                    input_layernorm: crate::common::placeholder_rms_norm(config.rms_norm_eps),
                    post_attention_layernorm: crate::common::placeholder_rms_norm(
                        config.rms_norm_eps,
                    ),
                })
            })
            .collect::<Result<Vec<_>, Exception>>()?;
        let norm = crate::common::placeholder_rms_norm(config.rms_norm_eps);
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
            stream: None,
        })
    }

    impl_model_forwards!();

    /// Forward pass with optional hidden-state capture for DFlash
    /// speculative decoding. `capture = None` is identical to
    /// `forward_with_cache`; otherwise the post-layer hidden state is
    /// cloned into `capture` for every layer index the caller requested.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let hidden_states = Module::forward(&mut self.embed_tokens, input_ids)?;
        // With no custom mask, gqa_sdpa_forward selects MLX causal SDPA.
        // Materializing a square f32 mask here costs 4 GiB at 32K tokens.
        let hidden_states = crate::dense_stream::run(
            self.stream.as_ref(),
            &mut self.layers,
            hidden_states,
            mask,
            cache,
            positions,
            self.grad_checkpoint,
            capture,
            None,
        )?;
        Module::forward(&mut self.norm, &hidden_states)
    }
}

/// Llama model with language modeling head.
#[derive(Debug, Clone)]
pub struct LlamaForCausalLM {
    /// Base model.
    pub model: LlamaModel,
    /// LM head (optional, may share weights with embeddings).
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(LlamaForCausalLM; model, lm_head);

impl LlamaForCausalLM {
    /// Create a new Llama model with LM head.
    pub fn new(config: LlamaConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = LlamaModel::new(config)?;
        Ok(Self { model, lm_head })
    }

    /// Construct with placeholder weights for low-peak-RAM loading.
    pub fn new_for_loading(config: LlamaConfig) -> Result<Self, Exception> {
        let lm_head = (!config.tie_word_embeddings).then(nn::Linear::placeholder);
        let model = LlamaModel::new_for_loading(config)?;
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

    /// Fused batched decode forward.
    ///
    /// Runs one `[N_active, 1]` forward across every active slot,
    /// reusing the shared `FusedBatchKVCache` for all layers. Shape
    /// contract matches [`crate::dispatcher::DynamicModel::forward_batched`].
    pub fn forward_batched_impl(
        &mut self,
        input_ids: &Array,
        active_indices: &[usize],
        cache: &mut pmetal_cache::kv_cache::FusedBatchKVCache,
    ) -> Result<Array, Exception> {
        if self.model.stream.is_some() {
            return Err(Exception::custom(
                "streamed decoders require serial inference",
            ));
        }
        let cfg = &self.model.config;
        let attn_cfg = BatchedGqaAttnCfg::for_rotary(
            cfg.num_attention_heads,
            cfg.num_kv_heads(),
            cfg.get_head_dim(),
            &self.model.layers[0].self_attn.rotary,
        )?;
        forward_batched_prenorm_lm(
            &mut self.model.embed_tokens,
            &mut self.model.layers,
            &mut self.model.norm,
            self.lm_head.as_mut(),
            input_ids,
            active_indices,
            cache,
            |layer, hidden, cache, active_indices, layer_idx| {
                batched_prenorm_layer(
                    hidden,
                    &mut layer.input_layernorm,
                    &mut layer.self_attn.q_proj,
                    &mut layer.self_attn.k_proj,
                    &mut layer.self_attn.v_proj,
                    &mut layer.self_attn.o_proj,
                    None,
                    None,
                    &mut layer.post_attention_layernorm,
                    &mut layer.mlp,
                    &attn_cfg,
                    cache,
                    active_indices,
                    layer_idx,
                )
            },
        )
    }

    /// Create a KV cache for this model.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        create_kv_cache(&self.model.config, max_seq_len)
    }

    /// Get configuration.
    pub fn config(&self) -> &LlamaConfig {
        &self.model.config
    }

    /// Shard attention and MLP projections for Megatron-style tensor parallelism.
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<(), Exception> {
        let rank = group.rank();
        let raw_world = group.size();
        let world_size = raw_world.max(1);
        let n_heads = self.model.config.num_attention_heads;
        let n_kv_heads = self.model.config.num_kv_heads();
        if n_heads % world_size != 0 || n_kv_heads % world_size != 0 {
            return Err(Exception::custom(format!(
                "LlamaForCausalLM: tensor-parallel world size {world_size} must divide num_attention_heads ({n_heads}) and num_kv_heads ({n_kv_heads})"
            )));
        }
        for layer in &self.model.layers {
            validate_gqa_projections(
                rank,
                raw_world,
                &layer.self_attn.q_proj,
                &layer.self_attn.k_proj,
                Some(&layer.self_attn.v_proj),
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
                Some(&mut layer.self_attn.v_proj),
                &mut layer.self_attn.o_proj,
                &mut layer.self_attn.n_heads,
                &mut layer.self_attn.n_kv_heads,
            )?;
            layer.mlp.shard_for_tensor_parallel(group.clone())?;
        }
        self.model.config.num_attention_heads /= world_size;
        self.model.config.num_key_value_heads = Some(n_kv_heads / world_size);
        Ok(())
    }

    /// Whether RoPE is a scalar base and position scale (plain or linear),
    /// which the fused batched decode path carries; Llama 3 bands are not.
    pub fn has_scalar_rope(&self) -> bool {
        layers_have_scalar_rope(&self.model.layers, |l| &l.self_attn.rotary)
    }
}

impl_model_config!(LlamaConfig {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
impl_causal_lm_model!(LlamaForCausalLM, LlamaConfig);

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn small_config() -> LlamaConfig {
        LlamaConfig {
            vocab_size: 1000,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: None,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            ..Default::default()
        }
    }

    /// Canary: `LlamaDecoderLayer` must work through the shared
    /// [`crate::decoder_layer::DecoderLayer`] trait — not just via its
    /// inherent `forward_with_cache`. Dispatching through `dyn DecoderLayer`
    /// proves the trait impl is live and the trait object is object-safe
    /// (which is what generation code relies on).
    #[test]
    #[serial]
    fn test_llama_decoder_layer_dispatches_via_trait() {
        use crate::decoder_layer::DecoderLayer;

        let config = small_config();
        let mut layer = LlamaDecoderLayer::new(&config, 0).unwrap();

        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let via_trait = {
            let dyn_layer: &mut dyn DecoderLayer = &mut layer;
            dyn_layer.forward(&x, None).unwrap()
        };
        assert_eq!(via_trait.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn implicit_causal_attention_matches_explicit_mask_and_honors_custom_masks() {
        let mut model = LlamaForCausalLM::new(small_config()).unwrap();
        let ids = Array::from_slice(&[1_i32, 2, 3, 4, 5], &[1, 5]);
        let causal = crate::architectures::utils::create_causal_mask(5).unwrap();
        let implicit = model.forward(&ids, None).unwrap();
        let explicit = model.forward(&ids, Some(&causal)).unwrap();
        implicit.eval().unwrap();
        explicit.eval().unwrap();
        for (a, b) in implicit
            .as_slice::<f32>()
            .iter()
            .zip(explicit.as_slice::<f32>())
        {
            assert!((a - b).abs() <= 1e-4 + 1e-4 * b.abs());
        }

        // An all-zero additive mask allows the first token to see the future.
        let full = Array::from_slice(&[0.0_f32; 25], &[5, 5]);
        let unmasked = model.forward(&ids, Some(&full)).unwrap();
        unmasked.eval().unwrap();
        assert!(
            implicit.as_slice::<f32>()[..1000]
                .iter()
                .zip(&unmasked.as_slice::<f32>()[..1000])
                .any(|(a, b)| (a - b).abs() > 1e-4)
        );
    }

    #[test]
    #[serial]
    fn test_llama_causal_lm() {
        let config = small_config();
        let mut model = LlamaForCausalLM::new(config).unwrap();

        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]); // [batch, seq, vocab]
        let vals = logits.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }
}
