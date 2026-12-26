//! Qwen3 model architecture.
//!
//! Implementation of the Qwen3 architecture (standard dense transformer)
//! optimized for Apple Silicon.
//!
//! Key differences from Qwen2:
//! - RMSNorm applied to Q and K before RoPE (q_norm, k_norm)
//! - No bias in attention projections
//! - Per-layer sliding window configuration via `layer_types`

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, Param, nn};
use pmetal_runtime::distributed::Group;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::RotaryEmbedding;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::common::{
    BatchedGqaAttnCfg, GqaAttnParams, RopeMode, SwiGluMlp, batched_prenorm_layer,
    build_gqa_projections, build_lm_head, forward_batched_prenorm_lm, gqa_sdpa_forward,
    layers_have_scalar_rope, parse_mrope_section, project_lm_head, shard_gqa_projections,
    standard_rotary_embedding, validate_gqa_projections,
};
use crate::decoder_layer::std_pre_norm_forward;
use crate::traits::ModelConfig;
use crate::{
    impl_attention_module, impl_causal_lm_forwards, impl_causal_lm_model, impl_decoder_layer,
    impl_model_config,
};

fn zero_linear(out_dims: i32, in_dims: i32, bias: bool) -> nn::Linear {
    nn::Linear::from_weight(
        Array::zeros_f32(&[out_dims, in_dims]),
        bias.then(|| Array::zeros_f32(&[out_dims])),
    )
}

fn zero_embedding(embedding_count: i32, dimensions: i32) -> nn::Embedding {
    nn::Embedding {
        weight: Param::new(Array::zeros_f32(&[embedding_count, dimensions])),
        neftune_alpha: None,
        quant: None,
    }
}

fn placeholder_linear(bias: bool) -> Result<nn::Linear, Exception> {
    Ok(zero_linear(1, 1, bias))
}

fn placeholder_embedding() -> Result<nn::Embedding, Exception> {
    Ok(zero_embedding(1, 1))
}

fn placeholder_rms_norm(eps: f32) -> Result<nn::RmsNorm, Exception> {
    Ok(nn::RmsNorm {
        weight: Param::new(Array::ones_f32(&[1])),
        eps,
    })
}

/// Qwen3 model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3Config {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    pub hidden_size: i32,
    /// Intermediate size for MLP.
    pub intermediate_size: i32,
    /// Number of hidden layers.
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    pub num_attention_heads: i32,
    /// Number of key-value heads (for GQA).
    pub num_key_value_heads: Option<i32>,
    /// Head dimension.
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMS norm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE theta base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Whether to use sliding window attention.
    #[serde(default)]
    pub use_sliding_window: bool,
    /// Sliding window size.
    pub sliding_window: Option<i32>,
    /// Max number of layers using sliding window.
    pub max_window_layers: Option<i32>,
    /// Layer types (e.g., "dense", "sliding_window").
    pub layer_types: Option<Vec<String>>,
    /// Tie word embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Hidden activation function.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// RoPE scaling (YaRN, `factor` 4 over 32768, on the Qwen3 card), read
    /// by [`pmetal_runtime::rope`].
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// transformers v5's spelling of the same, with `rope_theta` inside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "qwen3".to_string()
}
fn default_vocab_size() -> i32 {
    151936
}
fn default_max_position_embeddings() -> i32 {
    32768
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_head_dim() -> i32 {
    128
}
fn default_hidden_act() -> String {
    "silu".to_string()
}

impl_model_config!(Qwen3Config {
    num_kv_heads: |s| s.num_key_value_heads.unwrap_or(s.num_attention_heads),
    head_dim: |s| s.head_dim,
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

impl Qwen3Config {
    /// Get the head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
    }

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

    /// Get GQA group count.
    pub fn num_groups(&self) -> i32 {
        self.num_attention_heads / self.num_kv_heads()
    }

    /// Whether layer `layer_idx` attends within the sliding window, as
    /// `transformers` decides it: only with `use_sliding_window`, by
    /// `layer_types` (`"sliding_attention"`) or, without it, for the layers
    /// from `max_window_layers` (28 by default) up.
    pub fn use_sliding_window_at(&self, layer_idx: usize) -> bool {
        crate::common::layer_is_sliding(
            self.use_sliding_window,
            self.sliding_window,
            self.max_window_layers,
            self.layer_types.as_deref(),
            layer_idx,
        )
    }
}

impl Default for Qwen3Config {
    fn default() -> Self {
        // Qwen3-0.6B defaults
        Self {
            model_type: "qwen3".to_string(),
            vocab_size: 151936,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: Some(8),
            head_dim: 128,
            max_position_embeddings: 32768,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            use_sliding_window: false,
            sliding_window: None,
            max_window_layers: None,
            layer_types: None,
            tie_word_embeddings: true,
            hidden_act: "silu".to_string(),
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

/// Qwen3 MLP.
pub type Qwen3MLP = SwiGluMlp;

#[cfg(test)]
fn qwen3_mlp_zeroed(config: &Qwen3Config) -> Qwen3MLP {
    SwiGluMlp {
        gate_proj: zero_linear(config.intermediate_size, config.hidden_size, false),
        up_proj: zero_linear(config.intermediate_size, config.hidden_size, false),
        down_proj: zero_linear(config.hidden_size, config.intermediate_size, false),
    }
}

/// Qwen3 Attention with Q/K RMSNorm before RoPE.
#[derive(Debug, Clone)]
pub struct Qwen3Attention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    /// Q normalization (Qwen3-specific: RMSNorm over head_dim before RoPE).
    pub q_norm: nn::RmsNorm,
    /// K normalization (Qwen3-specific: RMSNorm over head_dim before RoPE).
    pub k_norm: nn::RmsNorm,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    /// The rotary embedding, YaRN or other scaling included.
    pub rotary: RotaryEmbedding,
    /// Optional 3-D multimodal M-RoPE `(section, interleaved)`.
    pub mrope: Option<([usize; 3], bool)>,
    pub use_sliding_window: bool,
    pub sliding_window: Option<i32>,
}
impl_module_params!(Qwen3Attention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl Qwen3Attention {
    pub fn new(config: &Qwen3Config, use_sliding_window: bool) -> Result<Self, Exception> {
        let head_dim = config.get_head_dim();
        let n_kv_heads = config.num_kv_heads();

        // Parse rope_scaling from config
        let rotary = config.rotary()?;

        // Qwen3 uses no bias in attention projections
        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            config.hidden_size,
            config.num_attention_heads,
            n_kv_heads,
            head_dim,
            false,
            false,
        )?;

        // Per-head RMSNorm over head_dim (Qwen3-specific)
        let q_norm = nn::RmsNormBuilder::new(head_dim)
            .eps(config.rms_norm_eps)
            .build()?;
        let k_norm = nn::RmsNormBuilder::new(head_dim)
            .eps(config.rms_norm_eps)
            .build()?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            n_heads: config.num_attention_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rotary,
            mrope: parse_mrope_section(
                config.rope_scaling.as_ref(),
                config.rope_parameters.as_ref(),
            ),
            use_sliding_window,
            sliding_window: config.sliding_window,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_zeroed(
        config: &Qwen3Config,
        use_sliding_window: bool,
    ) -> Result<Self, Exception> {
        let head_dim = config.get_head_dim();
        let n_kv_heads = config.num_kv_heads();
        let rotary = config.rotary()?;

        Ok(Self {
            q_proj: zero_linear(
                config.num_attention_heads * head_dim,
                config.hidden_size,
                false,
            ),
            k_proj: zero_linear(n_kv_heads * head_dim, config.hidden_size, false),
            v_proj: zero_linear(n_kv_heads * head_dim, config.hidden_size, false),
            o_proj: zero_linear(
                config.hidden_size,
                config.num_attention_heads * head_dim,
                false,
            ),
            q_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            k_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            n_heads: config.num_attention_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rotary,
            mrope: parse_mrope_section(
                config.rope_scaling.as_ref(),
                config.rope_parameters.as_ref(),
            ),
            use_sliding_window,
            sliding_window: config.sliding_window,
        })
    }

    pub(crate) fn new_for_loading(
        config: &Qwen3Config,
        use_sliding_window: bool,
    ) -> Result<Self, Exception> {
        let head_dim = config.get_head_dim();
        let n_kv_heads = config.num_kv_heads();
        let rotary = config.rotary()?;

        Ok(Self {
            q_proj: placeholder_linear(false)?,
            k_proj: placeholder_linear(false)?,
            v_proj: placeholder_linear(false)?,
            o_proj: placeholder_linear(false)?,
            q_norm: placeholder_rms_norm(config.rms_norm_eps)?,
            k_norm: placeholder_rms_norm(config.rms_norm_eps)?,
            n_heads: config.num_attention_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rotary,
            mrope: parse_mrope_section(
                config.rope_scaling.as_ref(),
                config.rope_parameters.as_ref(),
            ),
            use_sliding_window,
            sliding_window: config.sliding_window,
        })
    }

    pub fn forward(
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
                rope: match self.mrope {
                    Some((section, interleaved)) => RopeMode::MRope {
                        rope: &self.rotary,
                        section,
                        interleaved,
                    },
                    None => RopeMode::Embedding(&self.rotary),
                },
                sliding_window: self.sliding_window.filter(|_| self.use_sliding_window),
                logit_softcap: None,
                allow_compressed: true,
                skip_compressed_in_training: false,
                apply_windowed_mask: true,
            },
            mask,
            cache,
            positions,
            |q, k| Ok((q_norm.forward(&q)?, k_norm.forward(&k)?)),
        )
    }
}
impl_attention_module!(Qwen3Attention, forward);

/// Qwen3 Layer.
#[derive(Debug, Clone)]
pub struct Qwen3Layer {
    pub input_layernorm: nn::RmsNorm,
    pub self_attn: Qwen3Attention,
    pub post_attention_layernorm: nn::RmsNorm,
    pub mlp: Qwen3MLP,
}
impl_module_params!(Qwen3Layer; input_layernorm, self_attn, post_attention_layernorm, mlp);

impl Qwen3Layer {
    pub fn new(config: &Qwen3Config, use_sliding_window: bool) -> Result<Self, Exception> {
        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let self_attn = Qwen3Attention::new(config, use_sliding_window)?;

        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let mlp = Qwen3MLP::new(config)?;

        Ok(Self {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_zeroed(
        config: &Qwen3Config,
        use_sliding_window: bool,
    ) -> Result<Self, Exception> {
        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let self_attn = Qwen3Attention::new_zeroed(config, use_sliding_window)?;
        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let mlp = qwen3_mlp_zeroed(config);

        Ok(Self {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    pub(crate) fn new_for_loading(
        config: &Qwen3Config,
        use_sliding_window: bool,
    ) -> Result<Self, Exception> {
        let input_layernorm = placeholder_rms_norm(config.rms_norm_eps)?;

        let self_attn = Qwen3Attention::new_for_loading(config, use_sliding_window)?;

        let post_attention_layernorm = placeholder_rms_norm(config.rms_norm_eps)?;

        let mlp = Qwen3MLP::new_for_loading();

        Ok(Self {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    /// Forward pass without cache (inference convenience wrapper).
    pub fn forward_no_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward(x, mask, None, None)
    }

    /// Forward pass with optional KV cache.
    ///
    /// Delegates to the shared pre-norm skeleton —
    /// see `crate::decoder_layer::std_pre_norm_forward`.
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

impl_decoder_layer!(Qwen3Layer, forward);

/// Qwen3 Model.
#[derive(Debug, Clone)]
pub struct Qwen3Model {
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<Qwen3Layer>,
    pub norm: nn::RmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
    pub(crate) stream: Option<crate::dense_stream::DenseStream>,
}
impl_module_params!(Qwen3Model; embed_tokens, layers, norm);

impl Qwen3Model {
    pub fn new(config: &Qwen3Config) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| {
                let use_sliding = config.use_sliding_window_at(i);
                Qwen3Layer::new(config, use_sliding)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
            stream: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_zeroed(config: &Qwen3Config) -> Result<Self, Exception> {
        let embed_tokens = zero_embedding(config.vocab_size, config.hidden_size);
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| {
                let use_sliding = config.use_sliding_window_at(i);
                Qwen3Layer::new_zeroed(config, use_sliding)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
            stream: None,
        })
    }

    pub(crate) fn new_for_loading(config: &Qwen3Config) -> Result<Self, Exception> {
        let embed_tokens = placeholder_embedding()?;

        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| {
                let use_sliding = config.use_sliding_window_at(i);
                Qwen3Layer::new_for_loading(config, use_sliding)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let norm = placeholder_rms_norm(config.rms_norm_eps)?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
            stream: None,
        })
    }

    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, cache, None, None)
    }

    /// Forward pass with optional KV cache (alias of [`Self::forward`]).
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, cache, None, None)
    }

    /// Forward pass with one rotary position per token, `[seq_len]`.
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, None, positions, None)
    }

    /// Forward pass with optional hidden-state capture for speculative
    /// decoding. Passing `capture = None` reproduces `forward` exactly.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let h = self.embed_tokens.forward(input_ids);
        self.forward_embeddings_with_capture(h, mask, cache, positions, capture, None)
    }

    /// Cached forward from pre-computed embeddings `[B, T, hidden]`, with optional
    /// DeepStack residual injection `(media_mask, deepstack_features)`.
    pub fn forward_embeddings_with_capture(
        &mut self,
        embeddings: Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
        deepstack: Option<(&Array, &[Array])>,
    ) -> Result<Array, Exception> {
        let h = crate::dense_stream::run(
            self.stream.as_ref(),
            &mut self.layers,
            embeddings,
            mask,
            cache,
            positions,
            self.grad_checkpoint,
            capture,
            deepstack,
        )?;
        Ok(self.norm.forward(&h))
    }
}

/// Qwen3 for Causal LM.
#[derive(Debug, Clone)]
pub struct Qwen3ForCausalLM {
    pub model: Qwen3Model,
    /// None when `tie_word_embeddings` is true (uses embed_tokens transposed).
    pub lm_head: Option<nn::Linear>,
    pub config: Qwen3Config,
}
impl_module_params!(Qwen3ForCausalLM; model, lm_head);

impl Qwen3ForCausalLM {
    /// Whether RoPE is a scalar base and position scale, which the fused
    /// batched decode path carries; YaRN is not.
    pub fn has_scalar_rope(&self) -> bool {
        layers_have_scalar_rope(&self.model.layers, |l| &l.self_attn.rotary)
    }

    /// Get configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    pub fn new(config: Qwen3Config) -> Result<Self, Exception> {
        let model = Qwen3Model::new(&config)?;
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        Ok(Self {
            model,
            lm_head,
            config,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_zeroed(config: Qwen3Config) -> Result<Self, Exception> {
        let model = Qwen3Model::new_zeroed(&config)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(zero_linear(config.vocab_size, config.hidden_size, false))
        };
        Ok(Self {
            model,
            lm_head,
            config,
        })
    }

    pub(crate) fn new_for_loading(config: Qwen3Config) -> Result<Self, Exception> {
        let model = Qwen3Model::new_for_loading(&config)?;

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(placeholder_linear(false)?)
        };
        Ok(Self {
            model,
            lm_head,
            config,
        })
    }

    fn lm_head_forward(&mut self, h: &Array) -> Result<Array, Exception> {
        project_lm_head(self.lm_head.as_mut(), &self.model.embed_tokens, h)
    }

    impl_causal_lm_forwards!(lm_head_forward);

    /// Embed token IDs via `embed_tokens` (`[B, L, hidden]`).
    pub fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        Module::forward(&mut self.model.embed_tokens, input_ids)
    }

    /// Multimodal forward from merged input embeddings, returning last-position logits `[B, 1, vocab]`.
    pub fn forward_embeddings_last(
        &mut self,
        embeddings: &Array,
        positions: Option<&Array>,
        cache: Option<&mut KVCache>,
        deepstack: Option<(&Array, &[Array])>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_embeddings_with_capture(
            embeddings.clone(),
            None,
            cache,
            positions,
            None,
            deepstack,
        )?;
        let last = pmetal_runtime::decode::last_token_hidden(&hidden);
        self.lm_head_forward(&last)
    }

    /// Fused batched-decode forward with per-head qk-norm. Callers must
    /// ensure no layer uses sliding-window attention; the dispatcher
    /// gates via `supports_fused_batched`.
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
        let cfg = &self.config;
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
                    Some(&mut layer.self_attn.q_norm),
                    Some(&mut layer.self_attn.k_norm),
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

    /// Shard attention and MLP projections for Megatron-style tensor parallelism.
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<(), Exception> {
        let rank = group.rank();
        let raw_world = group.size();
        let world_size = raw_world.max(1);
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_kv_heads();
        if n_heads % world_size != 0 || n_kv_heads % world_size != 0 {
            return Err(Exception::custom(format!(
                "Qwen3ForCausalLM: tensor-parallel world size {world_size} must divide num_attention_heads ({n_heads}) and num_kv_heads ({n_kv_heads})"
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
        self.config.num_attention_heads /= world_size;
        self.config.num_key_value_heads = Some(n_kv_heads / world_size);
        Ok(())
    }
}

impl_causal_lm_model!(Qwen3ForCausalLM, Qwen3Config);

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn tiny_config() -> Qwen3Config {
        Qwen3Config {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            head_dim: 16,
            vocab_size: 100,
            ..Default::default()
        }
    }

    // --- Sliding window logic (pure CPU, no GPU) ---

    #[test]
    fn test_sliding_window_layer_types() {
        let mut config = tiny_config();
        config.use_sliding_window = true;
        config.sliding_window = Some(8);
        config.layer_types = Some(vec![
            "full_attention".to_string(),
            "sliding_attention".to_string(),
            "full_attention".to_string(),
            "sliding_attention".to_string(),
        ]);

        assert!(!config.use_sliding_window_at(0), "layer 0 should be dense");
        assert!(config.use_sliding_window_at(1), "layer 1 should be sliding");
        assert!(!config.use_sliding_window_at(2), "layer 2 should be dense");
        assert!(config.use_sliding_window_at(3), "layer 3 should be sliding");

        // The reference drops the window unless `use_sliding_window` is set,
        // whatever the layer types say.
        config.use_sliding_window = false;
        assert!(!config.use_sliding_window_at(1));
    }

    #[test]
    fn test_sliding_window_max_layers() {
        let mut config = tiny_config();
        config.use_sliding_window = true;
        config.sliding_window = Some(8);
        config.max_window_layers = Some(2);

        // Layers below max_window_layers should NOT use sliding window
        assert!(
            !config.use_sliding_window_at(0),
            "layer 0 < max_window_layers, should be dense"
        );
        assert!(
            !config.use_sliding_window_at(1),
            "layer 1 < max_window_layers, should be dense"
        );
        // Layers at or above max_window_layers SHOULD use sliding window
        assert!(
            config.use_sliding_window_at(2),
            "layer 2 >= max_window_layers, should be sliding"
        );
        assert!(
            config.use_sliding_window_at(3),
            "layer 3 >= max_window_layers, should be sliding"
        );

        // With no `max_window_layers` the reference's default of 28 applies.
        config.max_window_layers = None;
        assert!(!config.use_sliding_window_at(3));
        assert!(config.use_sliding_window_at(28));
    }

    #[test]
    fn test_sliding_window_default() {
        let config = tiny_config();
        // Default config has use_sliding_window=false and no layer_types/max_window_layers
        assert!(!config.use_sliding_window_at(0));
        assert!(!config.use_sliding_window_at(1));
        assert!(!config.use_sliding_window_at(10));
    }

    // --- Forward shape tests (GPU-backed via MLX) ---

    #[test]
    #[serial]
    fn test_qwen3_causal_lm_forward_shape() {
        let config = tiny_config();
        let vocab_size = config.vocab_size;
        let mut model = Qwen3ForCausalLM::new(config).unwrap();

        let input_ids = Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, vocab_size]);
        let vals = logits.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    #[serial]
    fn test_qwen3_zeroed_causal_lm_forward_shape() {
        let config = tiny_config();
        let vocab_size = config.vocab_size;
        let mut model = Qwen3ForCausalLM::new_zeroed(config).unwrap();

        let input_ids = Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, vocab_size]);
        assert!(logits.as_slice::<f32>().iter().all(|&v| v == 0.0));
    }

    #[test]
    #[serial]
    fn test_qwen3_forward_with_capture_matches_baseline() {
        // `forward_with_capture` must be bit-identical to `forward_with_cache`
        // on the logit path, and must populate the requested layer indices.
        let config = tiny_config();
        let hidden_size = config.hidden_size;
        let num_layers = config.num_hidden_layers as usize;
        let vocab_size = config.vocab_size;

        let mut model_baseline = Qwen3ForCausalLM::new_zeroed(config.clone()).unwrap();
        let mut model_capture = Qwen3ForCausalLM::new_zeroed(config).unwrap();

        let input_ids = Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);

        let baseline_logits = model_baseline
            .forward_with_cache(&input_ids, None, None)
            .unwrap();

        // Request hidden states for layer 0 and the final layer
        let mut capture =
            pmetal_cache::speculative::SpecCapture::with_layers(vec![0, num_layers - 1]);
        let captured_logits = model_capture
            .forward_with_capture(&input_ids, None, None, &mut capture)
            .unwrap();

        assert_eq!(baseline_logits.shape(), &[1, 4, vocab_size]);
        assert_eq!(captured_logits.shape(), &[1, 4, vocab_size]);

        let mut base_eval = baseline_logits.clone();
        let mut cap_eval = captured_logits.clone();
        base_eval.eval();
        cap_eval.eval();
        let base_vec = base_eval
            .to_f32_vec(base_eval.size())
            .expect("baseline logits to vec");
        let cap_vec = cap_eval
            .to_f32_vec(cap_eval.size())
            .expect("capture logits to vec");
        let max_diff = base_vec
            .iter()
            .zip(cap_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "capture path must be bit-identical to baseline, got max_diff={max_diff}"
        );

        // Both tapped layers should be present with shape [B, T, hidden].
        assert_eq!(capture.hidden_states.len(), 2);
        for idx in [0usize, num_layers - 1] {
            let h = capture
                .hidden_states
                .get(&idx)
                .unwrap_or_else(|| panic!("layer {idx} not captured"));
            assert_eq!(h.shape(), &[1, 4, hidden_size]);
        }
    }

    // --- tie_word_embeddings ---

    #[test]
    #[serial]
    fn test_tie_word_embeddings_true() {
        let mut config = tiny_config();
        config.tie_word_embeddings = true;
        let model = Qwen3ForCausalLM::new(config).unwrap();

        assert!(
            model.lm_head.is_none(),
            "lm_head should be None when tie_word_embeddings=true"
        );
    }

    #[test]
    #[serial]
    fn test_tie_word_embeddings_false() {
        let mut config = tiny_config();
        config.tie_word_embeddings = false;
        let model = Qwen3ForCausalLM::new(config).unwrap();

        assert!(
            model.lm_head.is_some(),
            "lm_head should be Some when tie_word_embeddings=false"
        );
    }

    // --- ModelConfig trait ---

    #[test]
    fn test_model_config_trait() {
        let config = tiny_config();

        assert_eq!(config.model_type(), "qwen3");
        assert_eq!(config.vocab_size(), 100);
        assert_eq!(config.hidden_size(), 32);
        assert_eq!(config.num_hidden_layers(), 2);
        assert_eq!(config.num_attention_heads(), 2);
        assert_eq!(config.num_kv_heads(), 1);
        assert_eq!(config.head_dim(), 16);
        assert_eq!(config.intermediate_size(), 64);
        assert_eq!(config.norm_eps(), 1e-6_f32);
        assert_eq!(config.rope_theta(), 1_000_000.0_f32);
        assert!(config.tie_word_embeddings());
    }
}
