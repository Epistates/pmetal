//! Qwen2 model architecture.
//!
//! Supports Qwen2 0.5B, 1.5B, 7B, 14B, 32B, and 72B variants.
//! Qwen2 is architecturally similar to Llama but with key differences:
//! - `head_dim` is derived, not fixed (see [`Qwen2Config::get_head_dim`])
//! - Higher RoPE theta (1,000,000)
//! - No RoPE scaling support
//! - Optional sliding window attention (usually disabled)

use crate::common::{
    BatchedGqaAttnCfg, GqaAttnParams, PreNormDecoderLayer, RopeMode, SwiGluMlp,
    batched_prenorm_layer, build_gqa_projections, build_lm_head, build_rms_norm,
    forward_batched_prenorm_lm, gqa_sdpa_forward, layers_have_scalar_rope, parse_mrope_section,
    project_lm_head, standard_rotary_embedding,
};
use crate::traits::ModelConfig;
use crate::{
    impl_attention_module, impl_causal_lm_forwards, impl_model_config, impl_model_forwards,
};
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::RotaryEmbedding;
use serde::{Deserialize, Serialize};

/// Qwen2 model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen2Config {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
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
    /// Head dimension, when the checkpoint states one.
    ///
    /// Most Qwen2 checkpoints omit it (or ship an explicit `null`) and mean
    /// `hidden_size / num_attention_heads`, which is what `transformers` reads.
    /// It is *not* always 128: Qwen2.5-0.5B is 896/14 = 64, and defaulting to
    /// 128 there builds q/k/v projections of the wrong width, so every
    /// attention op throws and the residual stream carries a broadcast
    /// placeholder instead. Read it through [`Qwen2Config::get_head_dim`].
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum sequence length.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMS normalization epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency (much higher for Qwen2).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Hidden activation function.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Tie word embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Sliding window attention size (None = disabled).
    #[serde(default)]
    pub sliding_window: Option<i32>,
    /// Use sliding window attention.
    #[serde(default)]
    pub use_sliding_window: bool,
    /// Layers below this index attend globally even with `use_sliding_window`
    /// (`transformers`' default is 28).
    #[serde(default)]
    pub max_window_layers: Option<i32>,
    /// Attention type per layer, `"sliding_attention"` or `"full_attention"`;
    /// derived from `max_window_layers` when absent.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Attention dropout (unused in inference).
    #[serde(default)]
    pub attention_dropout: f32,
    /// RoPE scaling (YaRN on the Qwen2.5 cards), read by
    /// [`pmetal_runtime::rope`].
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// transformers v5's spelling of the same, with `rope_theta` inside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "qwen2".to_string()
}
fn default_vocab_size() -> i32 {
    152064
}
fn default_max_position_embeddings() -> i32 {
    131072 // 128K context
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0 // Much higher than Llama's 10000.0
}
fn default_hidden_act() -> String {
    "silu".to_string()
}

impl_model_config!(Qwen2Config {
    num_kv_heads: |s| s.num_key_value_heads.unwrap_or(s.num_attention_heads),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

impl Qwen2Config {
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

    /// The head dimension the checkpoint states, else the derived one.
    ///
    /// Mirrors `transformers`' `getattr(config, "head_dim", hidden_size //
    /// num_attention_heads)`.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Get GQA group count.
    pub fn num_groups(&self) -> i32 {
        self.num_attention_heads / self.num_kv_heads()
    }
}

impl Default for Qwen2Config {
    fn default() -> Self {
        // Qwen2-1.5B defaults
        Self {
            model_type: "qwen2".to_string(),
            vocab_size: 152064,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_hidden_layers: 28,
            num_attention_heads: 12,
            num_key_value_heads: Some(2),
            head_dim: Some(128),
            max_position_embeddings: 131072,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: true,
            sliding_window: None,
            use_sliding_window: false,
            max_window_layers: None,
            layer_types: None,
            attention_dropout: 0.0,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

/// Qwen2 1.5B configuration.
impl Qwen2Config {
    /// Whether layer `layer_idx` attends within the sliding window.
    pub fn use_sliding_window_at(&self, layer_idx: usize) -> bool {
        crate::common::layer_is_sliding(
            self.use_sliding_window,
            self.sliding_window,
            self.max_window_layers,
            self.layer_types.as_deref(),
            layer_idx,
        )
    }

    /// Create Qwen2-0.5B configuration.
    pub fn qwen2_0_5b() -> Self {
        Self {
            hidden_size: 896,
            intermediate_size: 4864,
            num_hidden_layers: 24,
            num_attention_heads: 14,
            num_key_value_heads: Some(2),
            head_dim: Some(64),
            ..Default::default()
        }
    }

    /// Create Qwen2-1.5B configuration.
    pub fn qwen2_1_5b() -> Self {
        Self::default()
    }

    /// Create Qwen2-7B configuration.
    pub fn qwen2_7b() -> Self {
        Self {
            hidden_size: 3584,
            intermediate_size: 18944,
            num_hidden_layers: 28,
            num_attention_heads: 28,
            num_key_value_heads: Some(4),
            ..Default::default()
        }
    }

    /// Create Qwen2-14B configuration.
    pub fn qwen2_14b() -> Self {
        Self {
            hidden_size: 5120,
            intermediate_size: 13824,
            num_hidden_layers: 40,
            num_attention_heads: 40,
            num_key_value_heads: Some(8),
            ..Default::default()
        }
    }

    /// Create Qwen2-72B configuration.
    pub fn qwen2_72b() -> Self {
        Self {
            hidden_size: 8192,
            intermediate_size: 29568,
            num_hidden_layers: 80,
            num_attention_heads: 64,
            num_key_value_heads: Some(8),
            rms_norm_eps: 1e-5, // Slightly different for 72B
            ..Default::default()
        }
    }
}

/// Qwen2 attention layer.
#[derive(Debug, Clone)]
pub struct Qwen2Attention {
    /// Number of attention heads.
    pub n_heads: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// Head dimension (always 128).
    pub head_dim: i32,
    /// Attention scale factor.
    pub scale: f32,
    /// The rotary embedding, scaling included.
    pub rotary: RotaryEmbedding,
    /// Optional 3-D multimodal M-RoPE `(section, interleaved)`.
    pub mrope: Option<([usize; 3], bool)>,
    /// Whether to use sliding window attention.
    pub use_sliding_window: bool,
    /// Sliding window size.
    pub sliding_window: Option<i32>,

    /// Query projection.
    pub q_proj: nn::Linear,
    /// Key projection.
    pub k_proj: nn::Linear,
    /// Value projection.
    pub v_proj: nn::Linear,
    /// Output projection.
    pub o_proj: nn::Linear,
}
impl_module_params!(Qwen2Attention; q_proj, k_proj, v_proj, o_proj);

impl Qwen2Attention {
    /// Create a new attention layer.
    pub fn new(config: &Qwen2Config, layer_idx: usize) -> Result<Self, Exception> {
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
            true,
            false,
        )?;

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            rotary,
            mrope: parse_mrope_section(
                config.rope_scaling.as_ref(),
                config.rope_parameters.as_ref(),
            ),
            use_sliding_window: config.use_sliding_window_at(layer_idx),
            sliding_window: config.sliding_window,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        })
    }

    /// Forward pass through attention using fused kernels.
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
            |q, k| Ok((q, k)),
        )
    }
}
impl_attention_module!(Qwen2Attention);

/// Qwen2 MLP layer (SwiGLU).
pub type Qwen2MLP = SwiGluMlp;

/// Qwen2 transformer block.
pub type Qwen2DecoderLayer = PreNormDecoderLayer<Qwen2Attention, Qwen2MLP>;

impl Qwen2DecoderLayer {
    /// Create a new decoder layer.
    pub fn new(config: &Qwen2Config, layer_idx: usize) -> Result<Self, Exception> {
        Self::new_rms_norm(
            Qwen2Attention::new(config, layer_idx)?,
            Qwen2MLP::new(config)?,
            config.hidden_size,
            config.rms_norm_eps,
        )
    }
}

/// Qwen2 base model (without LM head).
#[derive(Debug, Clone)]
pub struct Qwen2Model {
    /// Configuration (not a parameter).
    pub config: Qwen2Config,
    /// Token embeddings.
    pub embed_tokens: nn::Embedding,
    /// Transformer layers.
    pub layers: Vec<Qwen2DecoderLayer>,
    /// Final layer norm.
    pub norm: nn::RmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
    pub(crate) stream: Option<crate::dense_stream::DenseStream>,
}
impl_module_params!(Qwen2Model; embed_tokens, layers, norm);

impl Qwen2Model {
    /// Create a new Qwen2 model.
    pub fn new(config: Qwen2Config) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;

        let layers = (0..config.num_hidden_layers)
            .map(|i| Qwen2DecoderLayer::new(&config, i as usize))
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
    pub fn new_for_loading(config: Qwen2Config) -> Result<Self, Exception> {
        let embed_tokens = crate::common::placeholder_embedding();
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let scale = (head_dim as f32).sqrt().recip();
        let rotary = config.rotary()?;
        let mrope = parse_mrope_section(
            config.rope_scaling.as_ref(),
            config.rope_parameters.as_ref(),
        );
        let layers = (0..config.num_hidden_layers)
            .map(|i| Qwen2DecoderLayer {
                self_attn: Qwen2Attention {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                    rotary: rotary.clone(),
                    mrope,
                    use_sliding_window: config.use_sliding_window_at(i as usize),
                    sliding_window: config.sliding_window,
                    q_proj: nn::Linear::from_weight(
                        Array::zeros_f32(&[1, 1]),
                        Some(Array::zeros_f32(&[1])),
                    ),
                    k_proj: nn::Linear::from_weight(
                        Array::zeros_f32(&[1, 1]),
                        Some(Array::zeros_f32(&[1])),
                    ),
                    v_proj: nn::Linear::from_weight(
                        Array::zeros_f32(&[1, 1]),
                        Some(Array::zeros_f32(&[1])),
                    ),
                    o_proj: nn::Linear::placeholder(),
                },
                mlp: SwiGluMlp::new_for_loading(),
                input_layernorm: crate::common::placeholder_rms_norm(config.rms_norm_eps),
                post_attention_layernorm: crate::common::placeholder_rms_norm(config.rms_norm_eps),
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
    /// speculative decoding. Matches `forward_with_cache` exactly when
    /// `capture` is `None`.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let hidden_states = Module::forward(&mut self.embed_tokens, input_ids)?;
        self.forward_embeddings_with_capture(hidden_states, mask, cache, positions, capture, None)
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
        let hidden_states = crate::dense_stream::run(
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
        Module::forward(&mut self.norm, &hidden_states)
    }
}

/// Qwen2 model with language modeling head.
#[derive(Debug, Clone)]
pub struct Qwen2ForCausalLM {
    /// Base model.
    pub model: Qwen2Model,
    /// LM head (optional, may share weights with embeddings).
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(Qwen2ForCausalLM; model, lm_head);

impl Qwen2ForCausalLM {
    /// Create a new Qwen2 model with LM head.
    pub fn new(config: Qwen2Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = Qwen2Model::new(config)?;
        Ok(Self { model, lm_head })
    }

    /// Construct with placeholder weights for low-peak-RAM loading.
    pub fn new_for_loading(config: Qwen2Config) -> Result<Self, Exception> {
        let lm_head = (!config.tie_word_embeddings).then(nn::Linear::placeholder);
        let model = Qwen2Model::new_for_loading(config)?;
        Ok(Self { model, lm_head })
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

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    /// Fused batched-decode forward (sliding-window must be disabled —
    /// dispatcher gates via `supports_fused_batched`).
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

    /// Get configuration.
    pub fn config(&self) -> &Qwen2Config {
        &self.model.config
    }

    /// Whether RoPE is a scalar base and position scale, which the fused
    /// batched decode path carries.
    pub fn has_scalar_rope(&self) -> bool {
        layers_have_scalar_rope(&self.model.layers, |l| &l.self_attn.rotary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn small_config() -> Qwen2Config {
        Qwen2Config {
            vocab_size: 1000,
            hidden_size: 128, // Must be divisible by head_dim * heads
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 2, // 2 heads * 64 head_dim = 128
            num_key_value_heads: Some(1),
            head_dim: Some(64), // Smaller for testing
            max_position_embeddings: 512,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            ..Default::default()
        }
    }

    #[test]
    fn test_qwen2_config_defaults() {
        let config = Qwen2Config::default();
        assert_eq!(config.model_type, "qwen2");
        assert_eq!(config.head_dim, Some(128));
        assert_eq!(config.rope_theta, 1_000_000.0);
        assert_eq!(config.vocab_size, 152064);
    }

    /// A checkpoint that states no `head_dim` derives it, and one that states
    /// `null` is the same case — a released `Qwen2.5-0.5B-Instruct` ships
    /// `"head_dim": null` and means 896/14 = 64, not the 128 this config used
    /// to assume for every Qwen2.
    #[test]
    fn head_dim_is_derived_when_the_config_does_not_state_one() {
        for spelling in [
            r#"{"hidden_size":896,"intermediate_size":4864,"num_hidden_layers":24,"num_attention_heads":14}"#,
            r#"{"hidden_size":896,"intermediate_size":4864,"num_hidden_layers":24,"num_attention_heads":14,"head_dim":null}"#,
        ] {
            let config: Qwen2Config = serde_json::from_str(spelling).expect("parses");
            assert_eq!(config.head_dim, None);
            assert_eq!(config.get_head_dim(), 64, "for {spelling}");
        }

        let stated: Qwen2Config = serde_json::from_str(
            r#"{"hidden_size":896,"intermediate_size":4864,"num_hidden_layers":24,"num_attention_heads":14,"head_dim":128}"#,
        )
        .expect("parses");
        assert_eq!(stated.get_head_dim(), 128, "a stated head_dim still wins");
    }

    #[test]
    fn test_qwen2_presets() {
        let config_7b = Qwen2Config::qwen2_7b();
        assert_eq!(config_7b.hidden_size, 3584);
        assert_eq!(config_7b.num_attention_heads, 28);
        assert_eq!(config_7b.num_key_value_heads, Some(4));

        let config_72b = Qwen2Config::qwen2_72b();
        assert_eq!(config_72b.hidden_size, 8192);
        assert_eq!(config_72b.num_hidden_layers, 80);
    }

    #[test]
    #[serial]
    fn test_qwen2_causal_lm() {
        let config = small_config();
        let mut model = Qwen2ForCausalLM::new(config).unwrap();

        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]); // [batch, seq, vocab]
        let vals = logits.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_qwen2_gqa_groups() {
        let config = Qwen2Config::qwen2_7b();
        assert_eq!(config.num_groups(), 7); // 28 heads / 4 kv_heads = 7 groups
    }
}
