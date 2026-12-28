//! Phi model architecture (Phi-3, Phi-3.5, Phi-4).
//!
//! Phi models are compact, high-quality language models from Microsoft.
//! Key features:
//! - SuRoPE (Scaled Uniform RoPE) for extended context
//! - Partial RoPE (applied to subset of head dimensions)
//! - Uses SwiGLU or GELU activation
//! - QKV bias in attention
//!
//! ## Supported Models
//!
//! - `phi-3-mini-4k-instruct` (3.8B, 4K context)
//! - `phi-3-mini-128k-instruct` (3.8B, 128K context)
//! - `phi-3-small-8k-instruct` (7B, 8K context)
//! - `phi-3-medium-4k-instruct` (14B, 4K context)
//! - `phi-3.5-mini-instruct` (3.8B, 128K context)
//! - `phi-4` (14B, 16K context)
use crate::architectures::utils::{Activation, resolve_activation};
use crate::common::{
    BatchedGqaAttnCfg, GqaAttnParams, PreNormDecoderLayer, RopeMode, batched_prenorm_layer,
    build_gqa_projections, build_lm_head, create_kv_cache, forward_batched_prenorm_lm,
    gqa_sdpa_forward, layers_have_scalar_rope, project_lm_head, resolve_causal_mask,
    run_decoder_layers,
};
use crate::decoder_layer::{MlpModule, NormModule};
use crate::{
    impl_attention_module, impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config,
    impl_model_forwards,
};
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::nn::{Embedding, Linear};
use pmetal_runtime::compat::{Array, Exception, Param, nn};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};

/// Phi model configuration.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", default)]
pub struct PhiConfig {
    /// Model type identifier.
    pub model_type: String,
    /// Vocabulary size.
    pub vocab_size: i32,
    /// Hidden dimension.
    pub hidden_size: i32,
    /// Intermediate (FFN) dimension.
    pub intermediate_size: i32,
    /// Number of hidden layers.
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    pub num_attention_heads: i32,
    /// Number of key-value heads (for GQA).
    pub num_key_value_heads: i32,
    /// Maximum sequence length.
    pub max_position_embeddings: i32,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Partial RoPE dimension (how much of head_dim uses RoPE).
    pub partial_rotary_factor: f32,
    /// RMS norm epsilon.
    pub rms_norm_eps: f32,
    /// Whether to use QKV bias.
    pub qkv_bias: bool,
    /// Activation function type.
    pub hidden_act: PhiActivation,
    /// Sliding window attention size (None for full attention).
    pub sliding_window: Option<i32>,
    /// Layer norm type.
    pub layer_norm_type: LayerNormType,
    /// Original max position embeddings (for RoPE scaling). As in
    /// transformers' `Phi3Config`, it wins over the one inside `rope_scaling`.
    pub original_max_position_embeddings: Option<i32>,
    /// RoPE scaling (`longrope`, legacy `su`, for the 128K releases), read
    /// by [`pmetal_runtime::rope`].
    pub rope_scaling: Option<serde_json::Value>,
    /// Tie word embeddings.
    pub tie_word_embeddings: bool,
}

// Keep the derived field mapping and normalize checkpoint dialects once,
// including direct SDK and training deserialization outside the dispatcher.
impl serde::Serialize for PhiConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for PhiConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        use serde_json::Value;
        let mut obj: serde_json::Map<String, Value> =
            serde::Deserialize::deserialize(deserializer)?;
        if obj.get("num_key_value_heads").is_none_or(Value::is_null) {
            obj.remove("num_key_value_heads");
            if let Some(heads) = obj.get("num_attention_heads").cloned() {
                obj.insert("num_key_value_heads".into(), heads);
            }
        }
        // Phi3Config gives a non-empty legacy rope_scaling priority over
        // rope_parameters and takes theta and the rotary fraction from the
        // chosen dictionary before falling back to top-level values.
        let scaling = obj
            .remove("rope_scaling")
            .filter(|v| !v.is_null() && !v.as_object().is_some_and(|o| o.is_empty()));
        if let Some(mut rope) = scaling
            .or_else(|| obj.remove("rope_parameters"))
            .filter(|v| !v.is_null())
        {
            let params = rope
                .as_object_mut()
                .ok_or_else(|| D::Error::custom("Phi rotary parameters must be an object"))?;
            for key in ["rope_theta", "partial_rotary_factor"] {
                if let Some(value) = params.get(key).filter(|v| !v.is_null()) {
                    obj.insert(key.into(), value.clone());
                }
            }
            // Older Phi releases called LongRoPE "su" or "yarn".
            if matches!(
                params
                    .get("rope_type")
                    .or_else(|| params.get("type"))
                    .and_then(Value::as_str),
                Some("su" | "yarn")
            ) {
                params.insert("rope_type".into(), Value::from("longrope"));
            }
            obj.insert("rope_scaling".into(), rope);
        }
        if obj.get("partial_rotary_factor").is_some_and(Value::is_null) {
            obj.remove("partial_rotary_factor");
        }
        let config = Self::deserialize(Value::Object(obj)).map_err(D::Error::custom)?;
        if config.num_attention_heads <= 0
            || config.num_key_value_heads <= 0
            || config.hidden_size <= 0
            || config.hidden_size % config.num_attention_heads != 0
            || config.num_attention_heads % config.num_key_value_heads != 0
        {
            return Err(D::Error::custom(
                "Phi requires positive, divisible hidden_size, num_attention_heads and num_key_value_heads",
            ));
        }
        Ok(config)
    }
}

/// Activation function type for Phi models.
///
/// The GELU spellings map to HuggingFace's `ACT2FN` entries, which are three
/// distinct functions — see [`resolve_activation`]. Phi-2's released config
/// says `"gelu_new"` (the tanh approximation), so that spelling has to
/// deserialize; before this was aliased, loading a stock Phi-2 `config.json`
/// failed outright on an unknown variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum PhiActivation {
    /// SwiGLU activation (Phi-3).
    #[default]
    #[serde(rename = "silu", alias = "swiglu")]
    SwiGLU,
    /// Tanh-approximated GELU (Phi-2's `"gelu_new"`).
    #[serde(
        rename = "gelu_new",
        alias = "gelu_approx",
        alias = "gelu_pytorch_tanh",
        alias = "gelu_fast"
    )]
    GeluApprox,
    /// Exact (erf) GELU.
    #[serde(rename = "gelu")]
    GeluExact,
}

impl PhiActivation {
    /// The `ACT2FN` name this variant corresponds to.
    pub fn act_name(self) -> &'static str {
        match self {
            Self::SwiGLU => "silu",
            Self::GeluApprox => "gelu_new",
            Self::GeluExact => "gelu",
        }
    }

    /// The pointwise function this variant applies.
    ///
    /// For [`PhiActivation::SwiGLU`] this is the gate activation, which the
    /// gated MLP applies to half the projection rather than all of it. Shared
    /// with the LoRA and QLoRA MLPs so all three agree on what a config's
    /// activation string means.
    pub fn act_fn(self) -> Activation {
        resolve_activation(self.act_name()).expect("act_name is always supported")
    }
}

/// Layer normalization type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum LayerNormType {
    /// RMS LayerNorm (default for Phi-3+).
    #[default]
    #[serde(rename = "rms_norm")]
    RmsNorm,
    /// Standard LayerNorm.
    #[serde(rename = "layer_norm")]
    LayerNorm,
}

impl Default for PhiConfig {
    fn default() -> Self {
        Self::phi3_mini()
    }
}

impl PhiConfig {
    /// Phi-3-mini configuration (3.8B, 4K context).
    ///
    /// Also the `Default`, and therefore the value every field a Phi config
    /// omits falls back to — `PhiConfig` is `#[serde(default)]`.
    /// `partial_rotary_factor` is the one that matters: Phi-3 is *full* rotary
    /// and `microsoft/Phi-3-mini-4k-instruct` omits `partial_rotary_factor`,
    /// so this default is what gets used. `transformers` reads the same
    /// absent field as `1.0` (`configuration_phi3.py` setdefault), and 0.5 here
    /// rotated half of every 96-wide head. Configs that state a value still
    /// win: Phi-4-mini says 0.75, Phi-2 says 0.4.
    pub fn phi3_mini() -> Self {
        Self {
            model_type: "phi3".to_string(),
            vocab_size: 32064,
            hidden_size: 3072,
            intermediate_size: 8192,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            max_position_embeddings: 4096,
            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            rms_norm_eps: 1e-5,
            qkv_bias: false,
            hidden_act: PhiActivation::SwiGLU,
            sliding_window: None,
            layer_norm_type: LayerNormType::RmsNorm,
            original_max_position_embeddings: None,
            rope_scaling: None,
            tie_word_embeddings: false,
        }
    }

    /// Get head dimension.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    /// Get RoPE dimension (partial).
    pub fn rope_dim(&self) -> i32 {
        ((self.head_dim() as f32) * self.partial_rotary_factor) as i32
    }

    /// The partial rotary embedding `rope_scaling` describes (LongRoPE for
    /// the 128K releases); an unknown `rope_type` is an error naming it.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.head_dim(),
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_theta: Some(self.rope_theta as f64),
                partial_rotary_factor: Some(self.partial_rotary_factor as f64),
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                original_max_position_embeddings: self
                    .original_max_position_embeddings
                    .map(f64::from),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }
}

/// RMS LayerNorm for Phi.
#[derive(Debug, Clone)]
pub struct PhiRMSNorm {
    pub weight: Param<Array>,
    pub eps: f32,
}
impl_module_params!(PhiRMSNorm; weight);

impl PhiRMSNorm {
    /// Create a new RMS LayerNorm.
    pub fn new(hidden_size: i32, eps: f32) -> Self {
        let weight = Param::new(Array::ones_f32(&[hidden_size]));
        Self { weight, eps }
    }
}

impl PhiRMSNorm {
    /// Forward pass for RMS LayerNorm (fused Metal `fast::rms_norm`).
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        Ok(pmetal_runtime::compat::fast::rms_norm(
            x,
            self.weight.as_ref(),
            self.eps,
        ))
    }
}

impl NormModule for PhiRMSNorm {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        PhiRMSNorm::forward(self, x)
    }
}

/// Phi attention with partial RoPE (and optional SuRoPE for 128K context models).
#[derive(Debug, Clone)]
pub struct PhiAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    /// The partial rotary embedding, LongRoPE included (Phi-3 128K, Phi-3.5,
    /// Phi-4-mini): its short or long table by how far a forward reaches,
    /// and its attention factor on the rotated channels only.
    pub rotary: RotaryEmbedding,
    /// Optional sliding window size from `config.sliding_window`.
    pub sliding_window: Option<i32>,
}
impl_module_params!(PhiAttention; q_proj, k_proj, v_proj, o_proj);

impl PhiAttention {
    /// Create a new Phi attention layer.
    pub fn new(config: &PhiConfig) -> Result<Self, Exception> {
        let head_dim = config.head_dim();
        let rotary = config.rotary()?;
        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
            config.qkv_bias,
            false,
        )?;
        let scale = 1.0 / (head_dim as f32).sqrt();

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads: config.num_attention_heads,
            n_kv_heads: config.num_key_value_heads,
            head_dim,
            scale,
            rotary,
            sliding_window: config.sliding_window,
        })
    }

    /// Forward pass.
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
                rope: RopeMode::Embedding(&self.rotary),
                sliding_window: self.sliding_window,
                logit_softcap: None,
                allow_compressed: true,
                skip_compressed_in_training: false,
                apply_windowed_mask: self.sliding_window.is_some(),
            },
            mask,
            cache,
            positions,
            |q, k| Ok((q, k)),
        )
    }
}
impl_attention_module!(PhiAttention);

/// Phi MLP with SwiGLU or GELU.
#[derive(Debug, Clone)]
pub struct PhiMLP {
    pub gate_up_proj: Linear,
    pub down_proj: Linear,
    pub activation: PhiActivation,
    pub intermediate_size: i32,
}
impl_module_params!(PhiMLP; gate_up_proj, down_proj);

impl PhiMLP {
    /// Create a new Phi MLP.
    pub fn new(config: &PhiConfig) -> Result<Self, Exception> {
        // For SwiGLU, gate_up_proj projects to 2x intermediate_size (gate + up)
        let proj_size = match config.hidden_act {
            PhiActivation::SwiGLU => config.intermediate_size * 2,
            _ => config.intermediate_size,
        };

        let gate_up_proj = nn::LinearBuilder::new(config.hidden_size, proj_size)
            .bias(false)
            .build()?;
        let down_proj = nn::LinearBuilder::new(config.intermediate_size, config.hidden_size)
            .bias(false)
            .build()?;

        Ok(Self {
            gate_up_proj,
            down_proj,
            activation: config.hidden_act,
            intermediate_size: config.intermediate_size,
        })
    }
}

impl PhiMLP {
    /// Forward pass through MLP.
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let hidden = self.gate_up_proj.forward(x);

        let activated = match self.activation {
            PhiActivation::SwiGLU => {
                // Split into gate and up projections
                let gate =
                    pmetal_runtime::compat::ops::slice_last_to(&hidden, self.intermediate_size);
                let up =
                    pmetal_runtime::compat::ops::slice_last_from(&hidden, self.intermediate_size);
                // SwiGLU: silu(gate) * up
                let gate_activated = pmetal_runtime::compat::ops::sigmoid(&gate).multiply(&gate);
                gate_activated.multiply(&up)
            }
            // `ACT2FN[hidden_act]` — `"gelu_new"` is the tanh approximation and
            // `"gelu"` the exact erf definition. They are not interchangeable.
            PhiActivation::GeluApprox | PhiActivation::GeluExact => {
                (self.activation.act_fn())(&hidden)
            }
        };

        Ok(self.down_proj.forward(&activated))
    }
}

impl MlpModule for PhiMLP {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        PhiMLP::forward(self, x)
    }
}

/// Phi decoder layer.
pub type PhiDecoderLayer = PreNormDecoderLayer<PhiAttention, PhiMLP, PhiRMSNorm>;

impl PhiDecoderLayer {
    /// Create a new decoder layer.
    pub fn new(config: &PhiConfig) -> Result<Self, Exception> {
        Ok(Self {
            self_attn: PhiAttention::new(config)?,
            mlp: PhiMLP::new(config)?,
            input_layernorm: PhiRMSNorm::new(config.hidden_size, config.rms_norm_eps),
            post_attention_layernorm: PhiRMSNorm::new(config.hidden_size, config.rms_norm_eps),
        })
    }
}

/// Phi base model.
#[derive(Debug, Clone)]
pub struct PhiModel {
    pub embed_tokens: Embedding,
    pub layers: Vec<PhiDecoderLayer>,
    pub norm: PhiRMSNorm,
    pub config: PhiConfig,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
}
impl_module_params!(PhiModel; embed_tokens, layers, norm);

impl PhiModel {
    /// Create a new Phi model.
    pub fn new(config: PhiConfig) -> Result<Self, Exception> {
        let embed_tokens = Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers)
            .map(|_| PhiDecoderLayer::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = PhiRMSNorm::new(config.hidden_size, config.rms_norm_eps);

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            config,
            grad_checkpoint: false,
        })
    }

    /// Construct with 1-element placeholder parameters for low-peak-RAM loading.
    pub fn new_for_loading(config: PhiConfig) -> Result<Self, Exception> {
        let embed_tokens = crate::common::placeholder_embedding();
        let head_dim = config.head_dim();
        let rotary = config.rotary()?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let placeholder_phi_norm = |eps: f32| PhiRMSNorm {
            weight: pmetal_runtime::compat::Param::new(Array::ones_f32(&[1])),
            eps,
        };
        let qkv_ph = || {
            Linear::from_weight(
                Array::zeros_f32(&[1, 1]),
                config.qkv_bias.then(|| Array::zeros_f32(&[1])),
            )
        };
        let layers = (0..config.num_hidden_layers)
            .map(|_| PhiDecoderLayer {
                self_attn: PhiAttention {
                    q_proj: qkv_ph(),
                    k_proj: qkv_ph(),
                    v_proj: qkv_ph(),
                    o_proj: Linear::placeholder(),
                    n_heads: config.num_attention_heads,
                    n_kv_heads: config.num_key_value_heads,
                    head_dim,
                    scale,
                    rotary: rotary.clone(),
                    sliding_window: config.sliding_window,
                },
                mlp: PhiMLP {
                    gate_up_proj: Linear::placeholder(),
                    down_proj: Linear::placeholder(),
                    activation: config.hidden_act,
                    intermediate_size: config.intermediate_size,
                },
                input_layernorm: placeholder_phi_norm(config.rms_norm_eps),
                post_attention_layernorm: placeholder_phi_norm(config.rms_norm_eps),
            })
            .collect();
        let norm = placeholder_phi_norm(config.rms_norm_eps);
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            config,
            grad_checkpoint: false,
        })
    }

    impl_model_forwards!();

    /// Forward pass with optional hidden-state capture for DFlash
    /// speculative decoding. Identical to `forward_with_cache` when
    /// `capture` is `None`.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let hidden = self.embed_tokens.forward(input_ids);
        let causal_mask =
            resolve_causal_mask(mask.is_some(), cache.is_some(), true, input_ids.dim(1))?;
        let effective_mask = causal_mask.as_ref().or(mask);
        let hidden = run_decoder_layers(
            &mut self.layers,
            hidden,
            effective_mask,
            cache,
            positions,
            self.grad_checkpoint,
            capture,
        )?;
        self.norm.forward(&hidden)
    }
}

/// Phi for causal language modeling.
#[derive(Debug, Clone)]
pub struct PhiForCausalLM {
    pub model: PhiModel,
    /// `None` when the config ties word embeddings, because a tied checkpoint
    /// ships no `lm_head.weight` at all. Holding an unconditional `Linear` here
    /// left Phi-4-mini's head at its random init — the trunk was bit-identical
    /// across seeds while every one of its 3.2M logits moved.
    pub lm_head: Option<Linear>,
}
impl_module_params!(PhiForCausalLM; model, lm_head);

impl PhiForCausalLM {
    /// Create a new Phi causal LM.
    pub fn new(config: PhiConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = PhiModel::new(config)?;
        Ok(Self { model, lm_head })
    }

    /// Construct with placeholder weights for low-peak-RAM loading.
    pub fn new_for_loading(config: PhiConfig) -> Result<Self, Exception> {
        let lm_head = (!config.tie_word_embeddings).then(Linear::placeholder);
        let model = PhiModel::new_for_loading(config)?;
        Ok(Self { model, lm_head })
    }

    /// Project trunk hidden states to logits, through the tied embedding when
    /// the checkpoint carries no separate head.
    ///
    /// Public because the DFlash decoder projects its own draft hidden states
    /// and would otherwise repeat the tied-head branch — the omission this
    /// method exists to prevent.
    pub fn project_logits(&mut self, hidden: &Array) -> Result<Array, Exception> {
        project_lm_head(self.lm_head.as_mut(), &self.model.embed_tokens, hidden)
    }

    impl_causal_lm_forwards!(project_logits);

    /// Create a KV cache for this model.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        create_kv_cache(&self.model.config, max_seq_len)
    }

    /// Get configuration.
    pub fn config(&self) -> &PhiConfig {
        &self.model.config
    }

    /// Whether RoPE is a scalar base and position scale, which the fused
    /// batched decode path carries; LongRoPE is not.
    pub fn has_scalar_rope(&self) -> bool {
        layers_have_scalar_rope(&self.model.layers, |l| &l.self_attn.rotary)
    }

    /// Fused batched-decode forward.
    ///
    /// Runs one `[N_active, 1]` forward across every active slot against a
    /// shared [`pmetal_cache::kv_cache::FusedBatchKVCache`]. Phi uses partial
    /// RoPE (`partial_rotary_factor < 1.0`); routed through
    /// [`crate::common::BatchedGqaAttnCfg::with_rope_dims`].
    ///
    /// LongRoPE configs take the serial fallback: the fused config carries a
    /// single `rope_base`, not a per-dim freq array. Gated by
    /// [`crate::dispatcher::DynamicModel::supports_fused_batched`].
    pub fn forward_batched_impl(
        &mut self,
        input_ids: &Array,
        active_indices: &[usize],
        cache: &mut pmetal_cache::kv_cache::FusedBatchKVCache,
    ) -> Result<Array, Exception> {
        let cfg = &self.model.config;
        let attn_cfg = BatchedGqaAttnCfg::for_rotary(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim(),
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
}

impl_model_config!(PhiConfig {
    num_kv_heads: |s| s.num_key_value_heads,
    head_dim: |s| s.head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});
impl_causal_lm_model!(PhiForCausalLM, PhiConfig);

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    /// A LongRoPE Phi config: `head_dim` 32, full rotary, pretraining length
    /// 128 stretched to 512, as the fixture's transformers config has it.
    fn longrope_config(short_factor: Vec<f32>, long_factor: Vec<f32>) -> PhiConfig {
        PhiConfig {
            hidden_size: 64,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            max_position_embeddings: 512,
            original_max_position_embeddings: Some(128),
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            rope_scaling: Some(serde_json::json!({
                "type": "longrope", "short_factor": short_factor, "long_factor": long_factor
            })),
            ..PhiConfig::default()
        }
    }

    /// Phi-3 LongRoPE through `PhiConfig::rotary` against the authoritative
    /// HuggingFace `transformers` oracle (`ROPE_INIT_FUNCTIONS["longrope"]` +
    /// `models.phi3.apply_rotary_pos_emb`): the per-dimension
    /// `long_factor`-scaled frequencies, and the attention factor
    /// `sqrt(1 + ln(512/128) / ln(128))` on the rotated channels, once.
    ///
    /// The fixture rotates positions 0..6 with the long table (the reference
    /// asks for `seq_len = 129`), so the config here carries the fixture's
    /// `long_factor` as both tables; which table a reach picks is pinned
    /// below and in `pmetal_runtime::rope`.
    ///
    /// Fixture: transformers 5.10.0.dev0 (torch 2.12), `Phi3Config` with
    /// `head_dim` 32, rotating a fixed input; the mscale is folded into
    /// `cos`/`sin` there and value-scaled here, which rotation's linearity
    /// makes identical.
    #[test]
    #[serial]
    fn phi_longrope_matches_transformers_oracle() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("tests/fixtures/phi_surope_reference.safetensors");
        let shard = crate::loader::load_safetensors_file(&path).expect("load surope fixture");
        let x = shard.get("x").expect("x").clone();
        let y_ref = shard.get("y").expect("y").clone();
        let mut long_factor_arr = shard.get("long_factor").expect("long_factor").clone();
        let long_factor = long_factor_arr.to_f32_vec(16).expect("long_factor vec");

        let rotary = longrope_config(long_factor.clone(), long_factor)
            .rotary()
            .expect("longrope parses");
        assert!(
            (rotary.attention_factor() - 1.133_893).abs() < 1e-5,
            "attention factor {}",
            rotary.attention_factor()
        );
        let mut y_rust = rotary.apply(&x, 0);
        y_rust.eval().unwrap();
        pmetal_runtime::check_unobserved_error().expect("bridge");

        let got = y_rust.to_f32_vec(384).expect("rust vec");
        let mut y_ref_eval = y_ref;
        y_ref_eval.eval().unwrap();
        let want = y_ref_eval.to_f32_vec(384).expect("ref vec");
        let max_abs = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs < 1e-5,
            "LongRoPE output diverges from transformers by {max_abs}"
        );
    }

    /// LongRoPE picks its table by how far a forward reaches, not
    /// unconditionally: Phi-4-mini's `original_max_position_embeddings` is
    /// 4096, so an ordinary prompt rotates with `short_factor`. pmetal once
    /// used `long_factor` for everything, a real-weight divergence at position
    /// 22 of a 640-token run. And a scaling Phi cannot run is refused by name.
    #[test]
    fn longrope_switches_tables_at_the_pretraining_length() {
        let long: Vec<f32> = (0..16).map(|i| 1.0 + 0.5 * i as f32).collect();
        let rotary = longrope_config(vec![1.0; 16], long).rotary().unwrap();
        let short = rotary.inverse_frequencies(0);
        assert!((short[4] - 10000.0_f32.powf(-8.0 / 32.0)).abs() < 1e-6);
        assert_eq!(rotary.inverse_frequencies(128), short, "exactly 128 tokens");
        let long = rotary.inverse_frequencies(129);
        assert!((long[4] / short[4] - 1.0 / 3.0).abs() < 1e-5, "129 tokens");

        let mut config = longrope_config(vec![1.0; 16], vec![1.0; 16]);
        config.rope_scaling = Some(serde_json::json!({"type": "xpos", "factor": 2.0}));
        let err = config.rotary().unwrap_err().to_string();
        assert!(err.contains("xpos"), "{err}");
    }

    #[test]
    fn phi_config_resolves_head_defaults_and_modern_rope_parameters() {
        let json = serde_json::json!({
            "model_type": "phi3", "hidden_size": 3072, "num_attention_heads": 24,
            "num_key_value_heads": null, "partial_rotary_factor": null,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.75, "rope_theta": 250000}
        });
        let config: PhiConfig = json5::from_str(&json.to_string()).unwrap();
        assert_eq!(config.num_key_value_heads, 24);
        assert_eq!(config.rope_dim(), 96);
        assert_eq!(config.rotary().unwrap().dims(), 96);
        assert_eq!(config.rope_theta, 250000.0);
        let round_trip: PhiConfig =
            serde_json::from_value(serde_json::to_value(config).unwrap()).unwrap();
        assert_eq!(round_trip.rope_dim(), 96);
        let config: PhiConfig =
            serde_json::from_str(r#"{"num_attention_heads":24,"partial_rotary_factor":null}"#)
                .unwrap();
        assert_eq!((config.num_key_value_heads, config.rope_dim()), (24, 128));
        assert!(serde_json::from_str::<PhiConfig>(r#"{"num_attention_heads":0}"#).is_err());
    }

    #[test]
    fn phi_legacy_scaling_wins_and_yarn_uses_longrope_tables() {
        let config: PhiConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
            "original_max_position_embeddings": 4096, "max_position_embeddings": 131072,
            "rope_parameters":{"partial_rotary_factor":0.5},
            "rope_scaling":{"type":"yarn","short_factor":[1,1,1,1],"long_factor":[2,2,2,2]}
        }))
        .unwrap();
        assert_eq!(config.rope_dim(), 8);
        assert!(matches!(
            config.rotary().unwrap().rotary().scaling,
            pmetal_runtime::rope::RopeScaling::LongRope(_)
        ));
    }

    #[test]
    fn test_phi3_mini_config_is_full_rotary() {
        let mini = PhiConfig::phi3_mini();
        assert_eq!(mini.hidden_size, 3072);
        assert_eq!(mini.num_hidden_layers, 32);
        assert_eq!(mini.head_dim(), 96);
        // Full rotary. `microsoft/Phi-3-mini-4k-instruct` omits
        // `partial_rotary_factor` and `transformers` reads that as
        // 1.0, so the whole 96-wide head rotates. This asserted 48 while the
        // preset claimed 0.5, which is what halved RoPE on every real Phi-3
        // checkpoint pmetal loaded.
        assert_eq!(mini.rope_dim(), 96);
    }

    #[test]
    #[serial]
    fn test_phi_mlp_swiglu() {
        let config = PhiConfig {
            hidden_size: 64,
            intermediate_size: 128,
            hidden_act: PhiActivation::SwiGLU,
            ..PhiConfig::phi3_mini()
        };

        let mut mlp = PhiMLP::new(&config).unwrap();
        let x = pmetal_runtime::compat::random::normal(
            &[2, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );

        let out = mlp.forward(&x).unwrap();
        out.eval().unwrap();

        assert_eq!(out.shape(), &[2, 4, 64]);
        let vals = out.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    #[serial]
    fn test_phi_causal_lm() {
        let config = PhiConfig {
            vocab_size: 1000,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            partial_rotary_factor: 0.5,
            ..PhiConfig::phi3_mini()
        };

        let mut model = PhiForCausalLM::new(config.clone()).unwrap();
        let input_ids = Array::from_slice(&[1i32, 2, 3, 4, 5, 6, 7, 8], &[2, 4]);

        let logits = model.forward(&input_ids, None).unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[2, 4, config.vocab_size]);
        let vals = logits.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_partial_rope() {
        let config = PhiConfig {
            hidden_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            partial_rotary_factor: 0.5,
            ..PhiConfig::phi3_mini()
        };

        assert_eq!(config.head_dim(), 16);
        assert_eq!(config.rope_dim(), 8); // 50% of head_dim
    }

    #[test]
    #[serial]
    fn test_phi_kv_cache() {
        let config = PhiConfig {
            vocab_size: 1000,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            partial_rotary_factor: 0.5,
            ..PhiConfig::phi3_mini()
        };

        let mut model = PhiForCausalLM::new(config).unwrap();

        // Create cache
        let mut cache = model.create_cache(32);

        // First forward (prompt)
        let input_ids = Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model
            .forward_with_cache(&input_ids, None, Some(&mut cache))
            .unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]);

        // Second forward (incremental) matches uncached recompute on final token.
        let next_token = Array::from_slice(&[5_i32], &[1, 1]);
        let cached = model
            .forward_with_cache(&next_token, None, Some(&mut cache))
            .unwrap();
        cached.eval().unwrap();

        let full = model
            .forward(&Array::from_slice(&[1_i32, 2, 3, 4, 5], &[1, 5]), None)
            .unwrap();
        full.eval().unwrap();
        let full_last = &full.as_slice::<f32>()[4 * 1000..5 * 1000];
        let diff = cached
            .as_slice::<f32>()
            .iter()
            .zip(full_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff < 1e-4, "phi cached decode diff={diff}");
    }
}
