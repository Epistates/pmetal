//! Mistral model architecture.
//!
//! Supports Mistral 7B and Mixtral (MoE) variants.
//!
//! Key differences from Llama:
//! - Sliding Window Attention (SWA) for efficient long-context handling
//! - Different default configurations
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::RotaryEmbedding;
use serde::{Deserialize, Serialize};

use crate::common::{
    BatchedGqaAttnCfg, GqaAttnParams, PreNormDecoderLayer, RopeMode, SwiGluMlp,
    batched_prenorm_layer, build_gqa_projections, build_lm_head, build_rms_norm, create_kv_cache,
    forward_batched_prenorm_lm, gqa_sdpa_forward, layers_have_scalar_rope, project_lm_head,
    resolve_causal_mask, standard_rotary_embedding,
};
use crate::{
    impl_attention_module, impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config,
    impl_model_forwards,
};

/// Mistral model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MistralConfig {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Intermediate size (MLP).
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of hidden layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    #[serde(default = "default_num_attention_heads")]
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
    /// Sliding window size for attention.
    #[serde(default = "default_sliding_window")]
    pub sliding_window: Option<i32>,
    /// RMS normalization epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// RoPE scaling, read by [`pmetal_runtime::rope`].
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
    /// Optional per-head QK RMSNorm (Ministral 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_qk_norm: Option<bool>,
    /// Optional per-layer attention type (`"sliding_attention"` / `"full_attention"`, Ministral 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_types: Option<Vec<String>>,
    /// Optional image placeholder token id (Mistral 3 / Pixtral).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_token_index: Option<i32>,
    /// Optional patch spatial merge factor (Mistral 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_merge_size: Option<i32>,
    /// Optional Pixtral vision encoder config (Mistral 3 / Pixtral).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_config: Option<super::pixtral_vision::PixtralVisionConfig>,
}

fn default_model_type() -> String {
    "mistral".to_string()
}
fn default_vocab_size() -> i32 {
    32000
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    14336
}
fn default_num_hidden_layers() -> i32 {
    32
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_max_position_embeddings() -> i32 {
    32768
}
fn default_sliding_window() -> Option<i32> {
    Some(4096) // Mistral uses 4096 token sliding window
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

impl MistralConfig {
    /// The rotary embedding `rope_scaling` / `rope_parameters` describe; an
    /// unknown `rope_type` is an error naming it.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        standard_rotary_embedding(
            self,
            self.rope_scaling.as_ref(),
            self.rope_parameters.as_ref(),
            false,
        )
    }

    /// Get the number of KV heads (defaults to 8 for GQA if not specified).
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(8)
    }

    /// Get the head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Sliding window for a given decoder layer, honouring `layer_types` on Ministral 3.
    pub fn sliding_window_for(&self, layer_idx: usize) -> Option<i32> {
        if let Some(ref types) = self.layer_types
            && let Some(t) = types.get(layer_idx)
        {
            return if t == "sliding_attention" {
                self.sliding_window
            } else {
                None
            };
        }
        self.sliding_window
    }

    /// Whether any decoder layer uses sliding-window attention.
    pub fn has_sliding_window(&self) -> bool {
        (0..self.num_hidden_layers.max(0) as usize).any(|i| self.sliding_window_for(i).is_some())
    }
}

impl Default for MistralConfig {
    fn default() -> Self {
        // Mistral 7B defaults
        Self {
            model_type: "mistral".to_string(),
            vocab_size: 32000,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: Some(8), // GQA with 8 KV heads
            head_dim: None,
            max_position_embeddings: 32768,
            sliding_window: Some(4096),
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: false,
            use_qk_norm: None,
            layer_types: None,
            image_token_index: None,
            spatial_merge_size: None,
            vision_config: None,
        }
    }
}

/// Mistral attention layer with sliding window and optional Ministral 3 QK-norm.
#[derive(Debug, Clone)]
pub struct MistralAttention {
    /// Number of attention heads.
    pub n_heads: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// Head dimension.
    pub head_dim: i32,
    /// Attention scale factor.
    pub scale: f32,
    /// Sliding window size (None for full attention).
    pub sliding_window: Option<i32>,
    /// The rotary embedding, scaling included.
    pub rotary: RotaryEmbedding,

    /// Query projection.
    pub q_proj: nn::Linear,
    /// Key projection.
    pub k_proj: nn::Linear,
    /// Value projection.
    pub v_proj: nn::Linear,
    /// Output projection.
    pub o_proj: nn::Linear,
    /// Optional per-head query RMSNorm (Ministral 3).
    pub q_norm: Option<nn::RmsNorm>,
    /// Optional per-head key RMSNorm (Ministral 3).
    pub k_norm: Option<nn::RmsNorm>,
}
impl_module_params!(MistralAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl MistralAttention {
    /// Create a new attention layer.
    pub fn new(config: &MistralConfig) -> Result<Self, Exception> {
        Self::new_for_layer(config, 0)
    }

    /// Create a new attention layer honoring per-layer `layer_types`.
    pub fn new_for_layer(config: &MistralConfig, layer_idx: usize) -> Result<Self, Exception> {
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
        let (q_norm, k_norm) = if config.use_qk_norm.unwrap_or(false) {
            (
                Some(build_rms_norm(head_dim, config.rms_norm_eps)?),
                Some(build_rms_norm(head_dim, config.rms_norm_eps)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            sliding_window: config.sliding_window_for(layer_idx),
            rotary,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        })
    }

    /// Forward pass through attention with optional sliding window using fused kernels.
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(x, mask, None, None)
    }

    /// Forward pass with optional KV cache.
    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let q_norm = &mut self.q_norm;
        let k_norm = &mut self.k_norm;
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
                sliding_window: self.sliding_window,
                logit_softcap: None,
                allow_compressed: true,
                skip_compressed_in_training: false,
                apply_windowed_mask: true,
            },
            mask,
            cache,
            positions,
            |q, k| {
                let q = match q_norm {
                    Some(n) => Module::forward(n, &q)?,
                    None => q,
                };
                let k = match k_norm {
                    Some(n) => Module::forward(n, &k)?,
                    None => k,
                };
                Ok((q, k))
            },
        )
    }
}
impl_attention_module!(MistralAttention);

/// Mistral MLP layer (SwiGLU).
pub type MistralMLP = SwiGluMlp;

/// Mistral transformer block.
pub type MistralDecoderLayer = PreNormDecoderLayer<MistralAttention, MistralMLP>;

impl MistralDecoderLayer {
    /// Create a new decoder layer.
    pub fn new(config: &MistralConfig) -> Result<Self, Exception> {
        Self::new_for_layer(config, 0)
    }

    /// Create a new decoder layer for `layer_idx`.
    pub fn new_for_layer(config: &MistralConfig, layer_idx: usize) -> Result<Self, Exception> {
        Self::new_rms_norm(
            MistralAttention::new_for_layer(config, layer_idx)?,
            MistralMLP::new(config)?,
            config.hidden_size,
            config.rms_norm_eps,
        )
    }
}

/// Mistral base model (without LM head).
#[derive(Debug, Clone)]
pub struct MistralModel {
    /// Configuration (not a parameter).
    pub config: MistralConfig,
    /// Token embeddings.
    pub embed_tokens: nn::Embedding,
    /// Transformer layers.
    pub layers: Vec<MistralDecoderLayer>,
    /// Final layer norm.
    pub norm: nn::RmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
    pub(crate) stream: Option<crate::dense_stream::DenseStream>,
}
impl_module_params!(MistralModel; embed_tokens, layers, norm);

impl MistralModel {
    /// Create a new Mistral model.
    pub fn new(config: MistralConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;

        let layers = (0..config.num_hidden_layers)
            .map(|i| MistralDecoderLayer::new_for_layer(&config, i as usize))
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
    pub fn new_for_loading(config: MistralConfig) -> Result<Self, Exception> {
        let embed_tokens = crate::common::placeholder_embedding();
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let scale = (head_dim as f32).sqrt().recip();
        let rotary = config.rotary()?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| {
                let (q_norm, k_norm) = if config.use_qk_norm.unwrap_or(false) {
                    (
                        Some(crate::common::placeholder_rms_norm(config.rms_norm_eps)),
                        Some(crate::common::placeholder_rms_norm(config.rms_norm_eps)),
                    )
                } else {
                    (None, None)
                };
                MistralDecoderLayer {
                    self_attn: MistralAttention {
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                        sliding_window: config.sliding_window_for(i as usize),
                        rotary: rotary.clone(),
                        q_proj: nn::Linear::placeholder(),
                        k_proj: nn::Linear::placeholder(),
                        v_proj: nn::Linear::placeholder(),
                        o_proj: nn::Linear::placeholder(),
                        q_norm,
                        k_norm,
                    },
                    mlp: SwiGluMlp::new_for_loading(),
                    input_layernorm: crate::common::placeholder_rms_norm(config.rms_norm_eps),
                    post_attention_layernorm: crate::common::placeholder_rms_norm(
                        config.rms_norm_eps,
                    ),
                }
            })
            .collect();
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
    /// speculative decoding. When `capture` is `None` this is the same
    /// path as `forward_with_cache`.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let hidden_states = Module::forward(&mut self.embed_tokens, input_ids)?;
        // Only build a full causal mask when sliding-window attention is disabled.
        let causal_mask = resolve_causal_mask(
            mask.is_some(),
            cache.is_some(),
            !self.config.has_sliding_window(),
            input_ids.dim(1),
        )?;
        let effective_mask = causal_mask.as_ref().or(mask);
        self.forward_with_embeddings(hidden_states, effective_mask, cache, positions, capture)
    }

    /// Run decoder layers on pre-merged embeddings (used by Mistral 3 / Pixtral).
    pub fn forward_with_embeddings(
        &mut self,
        hidden_states: Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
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

/// Mistral model with language modeling head (and optional Pixtral vision tower
/// for Mistral 3 / Ministral 3 / Pixtral checkpoints).
#[derive(Debug, Clone)]
pub struct MistralForCausalLM {
    /// Base model.
    pub model: MistralModel,
    /// LM head (optional, may share weights with embeddings).
    pub lm_head: Option<nn::Linear>,
    /// Optional Pixtral vision tower (`vision_tower.*`).
    pub vision_tower: Option<Box<super::pixtral_vision::PixtralVisionModel>>,
    /// Optional Mistral 3 patch-merge multimodal projector (`multi_modal_projector.*`).
    pub multi_modal_projector: Option<Box<super::pixtral_vision::Mistral3MultiModalProjector>>,
}
impl_module_params!(MistralForCausalLM; model, lm_head, vision_tower, multi_modal_projector);

impl MistralForCausalLM {
    /// Create a new Mistral model with LM head.
    pub fn new(config: MistralConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let (vision_tower, multi_modal_projector) = if let Some(ref vcfg) = config.vision_config {
            let mut vcfg = vcfg.clone();
            if let Some(m) = config.spatial_merge_size {
                vcfg.spatial_merge_size = m;
            }
            let merge = vcfg.spatial_merge_size;
            let tower = super::pixtral_vision::PixtralVisionModel::new(vcfg.clone())?;
            let projector = super::pixtral_vision::Mistral3MultiModalProjector::new(
                vcfg.hidden_size,
                config.hidden_size,
                merge,
                config.rms_norm_eps,
            )?;
            (Some(Box::new(tower)), Some(Box::new(projector)))
        } else {
            (None, None)
        };
        let model = MistralModel::new(config)?;
        Ok(Self {
            model,
            lm_head,
            vision_tower,
            multi_modal_projector,
        })
    }

    /// Construct with placeholder weights for low-peak-RAM loading.
    pub fn new_for_loading(config: MistralConfig) -> Result<Self, Exception> {
        let lm_head = (!config.tie_word_embeddings).then(nn::Linear::placeholder);
        let model = MistralModel::new_for_loading(config)?;
        Ok(Self {
            model,
            lm_head,
            vision_tower: None,
            multi_modal_projector: None,
        })
    }

    /// Whether a Pixtral vision tower and Mistral 3 projector are attached.
    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some() && self.multi_modal_projector.is_some()
    }

    /// Attach a Pixtral vision tower and Mistral 3 projector after text load.
    pub fn attach_vision(
        &mut self,
        vision_config: super::pixtral_vision::PixtralVisionConfig,
    ) -> Result<(), Exception> {
        let merge = vision_config.spatial_merge_size;
        let v_hidden = vision_config.hidden_size;
        let tower = super::pixtral_vision::PixtralVisionModel::new(vision_config)?;
        let projector = super::pixtral_vision::Mistral3MultiModalProjector::new(
            v_hidden,
            self.model.config.hidden_size,
            merge,
            self.model.config.rms_norm_eps,
        )?;
        self.vision_tower = Some(Box::new(tower));
        self.multi_modal_projector = Some(Box::new(projector));
        Ok(())
    }

    /// Multimodal forward pass for Mistral 3 / Pixtral supporting variable
    /// aspect-ratio images.
    pub fn forward_with_images(
        &mut self,
        input_ids: &Array,
        images: &[Array],
        image_token_id: i32,
    ) -> Result<Array, Exception> {
        let tower = self.vision_tower.as_mut().ok_or_else(|| {
            Exception::custom("MistralForCausalLM: no PixtralVisionModel attached")
        })?;
        let projector = self.multi_modal_projector.as_mut().ok_or_else(|| {
            Exception::custom("MistralForCausalLM: no Mistral3MultiModalProjector attached")
        })?;
        let (feats, grids) = tower.forward_images(images)?;
        let projected = projector.forward_images(&feats, &grids)?;
        let text_embeds = Module::forward(&mut self.model.embed_tokens, input_ids)?;
        let merged = super::llama4_vision::merge_image_features(
            &text_embeds,
            input_ids,
            &projected,
            image_token_id,
        )?;
        let causal_mask = resolve_causal_mask(
            false,
            false,
            !self.model.config.has_sliding_window(),
            input_ids.dim(1),
        )?;
        let hidden = self
            .model
            .forward_with_embeddings(merged, causal_mask.as_ref(), None, None, None)?;
        self.lm_head_forward(&hidden)
    }

    impl_causal_lm_forwards!(lm_head_forward);

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    /// Fused batched-decode forward. Shape contract matches
    /// [`crate::dispatcher::DynamicModel::forward_batched`]. Callers
    /// must ensure sliding-window attention is disabled — the fused
    /// dispatcher gates on [`crate::dispatcher::DynamicModel::supports_fused_batched`].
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
                    layer.self_attn.q_norm.as_mut(),
                    layer.self_attn.k_norm.as_mut(),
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
    pub fn config(&self) -> &MistralConfig {
        &self.model.config
    }

    /// Whether RoPE is a scalar base and position scale, which the fused
    /// batched decode path carries.
    pub fn has_scalar_rope(&self) -> bool {
        layers_have_scalar_rope(&self.model.layers, |l| &l.self_attn.rotary)
    }
}

impl_model_config!(MistralConfig {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
impl_causal_lm_model!(MistralForCausalLM, MistralConfig);

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn small_config() -> MistralConfig {
        MistralConfig {
            vocab_size: 1000,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            max_position_embeddings: 512,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            sliding_window: None,
            ..Default::default()
        }
    }

    #[test]
    fn test_mistral_config_defaults() {
        let config = MistralConfig::default();
        assert_eq!(config.model_type, "mistral");
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_hidden_layers, 32);
        assert_eq!(config.num_kv_heads(), 8); // GQA
    }

    #[test]
    #[serial]
    fn test_mistral_attention_with_sliding_window() {
        let mut config = small_config();
        config.sliding_window = Some(2);

        let mut attn = MistralAttention::new(&config).unwrap();

        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = attn.forward(&x, None).unwrap();
        output.eval().unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
        let vals = output.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    #[serial]
    fn test_mistral_causal_lm() {
        let config = small_config();
        let mut model = MistralForCausalLM::new(config.clone()).unwrap();

        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, config.vocab_size]); // [batch, seq, vocab]
        let vals = logits.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    #[serial]
    fn test_mistral_kv_cache() {
        let config = small_config();
        let mut model = MistralForCausalLM::new(config).unwrap();

        // Create cache
        let mut cache = model.create_cache(32);

        // First forward (prompt)
        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model
            .forward_with_cache(&input_ids, None, Some(&mut cache))
            .unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]);

        // Second forward (incremental) matches uncached recompute on the final token.
        let next_token = pmetal_runtime::compat::Array::from_slice(&[5_i32], &[1, 1]);
        let cached = model
            .forward_with_cache(&next_token, None, Some(&mut cache))
            .unwrap();
        cached.eval().unwrap();

        let full = model
            .forward(
                &pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4, 5], &[1, 5]),
                None,
            )
            .unwrap();
        full.eval().unwrap();
        let full_last = full.as_slice::<f32>()[4 * 1000..5 * 1000].to_vec();
        let cached_vals = cached.as_slice::<f32>().to_vec();
        assert_eq!(cached_vals.len(), 1000);
        let diff = cached_vals
            .iter()
            .zip(&full_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff < 1e-4, "mistral cached decode diff={diff}");
    }

    #[test]
    #[serial]
    fn test_ministral3_qk_norm_and_per_layer_swa() {
        let config = MistralConfig {
            model_type: "ministral3".to_string(),
            sliding_window: Some(3),
            use_qk_norm: Some(true),
            layer_types: Some(vec![
                "sliding_attention".to_string(),
                "full_attention".to_string(),
            ]),
            ..small_config()
        };
        let mut model = MistralForCausalLM::new(config).unwrap();
        assert_eq!(model.model.layers[0].self_attn.sliding_window, Some(3));
        assert_eq!(model.model.layers[1].self_attn.sliding_window, None);
        assert!(model.model.layers[0].self_attn.q_norm.is_some());
        assert!(model.model.layers[0].self_attn.k_norm.is_some());

        let ids = Array::from_slice(&[1_i32, 2, 3, 4, 5], &[1, 5]);
        let logits = model.forward(&ids, None).unwrap();
        logits.eval().unwrap();
        assert_eq!(logits.shape(), &[1, 5, 1000]);
        assert!(logits.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }

    #[test]
    #[serial]
    fn test_mistral3_pixtral_variable_aspect_ratio_vlm_forward() {
        use super::super::pixtral_vision::PixtralVisionConfig;
        use pmetal_runtime::compat::Dtype;
        let vision_cfg = PixtralVisionConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 4, // head_dim = 8 (% 4 == 0)
            num_channels: 3,
            image_size: 32,
            patch_size: 4,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            spatial_merge_size: 2,
        };
        let config = MistralConfig {
            model_type: "mistral3".to_string(),
            image_token_index: Some(999),
            spatial_merge_size: Some(2),
            vision_config: Some(vision_cfg),
            ..small_config()
        };
        let mut model = MistralForCausalLM::new(config).unwrap();
        assert!(model.has_vision());

        // Variable aspect-ratio images: 8x16 (2x4 patches -> 1x2 merged = 2) and 16x8 (4x2 -> 2x1 = 2).
        let img1 = pmetal_runtime::compat::random::normal(&[1, 3, 8, 16], Dtype::Float32);
        let img2 = pmetal_runtime::compat::random::normal(&[1, 3, 16, 8], Dtype::Float32);
        let input_ids =
            Array::from_slice(&[1_i32, 999, 999, 2, 999, 999, 3], &[1, 7]);
        let logits = model
            .forward_with_images(&input_ids, &[img1, img2], 999)
            .unwrap();
        logits.eval().unwrap();
        assert_eq!(logits.shape(), &[1, 7, 1000]);
        assert!(logits.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }
}
