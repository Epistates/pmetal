//! Gemma and Gemma2 model architectures.
//!
//! Supports Gemma 2B, 7B and Gemma2 2B, 9B, 27B variants.
//! Key differences from Llama:
//! - GemmaRMSNorm: output = x * (1 + weight) instead of x * weight
//! - GeGLU instead of SwiGLU (uses GELU instead of SiLU)
//! - Embedding scaling by sqrt(hidden_size)
//! - Gemma2: Attention logit softcapping, sliding window, extra normalization
use pmetal_runtime::compat::{Array, Dtype, Exception, Module, Param, nn};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig, fused_sdpa,
    rope::{RopePositions, rope_embedding},
};
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::windowed_mask;
use crate::decoder_layer::{
    AttentionModule, DecoderLayer, MlpModule, NormModule, std_pre_norm_forward,
};
use crate::traits::{CausalLMModel, ModelConfig};

/// Gemma model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GemmaConfig {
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
    /// Head dimension.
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
    /// Hidden activation function.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Attention logit softcapping (Gemma2 only).
    #[serde(default)]
    pub attn_logit_softcapping: Option<f32>,
    /// Final logit softcapping applied to LM-head output (Gemma2 only):
    /// `tanh(logits / cap) * cap`. HF Gemma-2 ships `30.0`; absent on
    /// Gemma v1 / v3 / v4.
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    /// Query pre-attention scalar (Gemma2 only).
    #[serde(default)]
    pub query_pre_attn_scalar: Option<i32>,
    /// Sliding window size for local attention (Gemma2 only).
    #[serde(default)]
    pub sliding_window: Option<i32>,
    /// RoPE base for the *local* (sliding-window) layers, Gemma 3 onward.
    ///
    /// Gemma 3 runs two RoPE bases: `rope_theta` (1e6 on the released
    /// checkpoints) on the full-attention layers and this one (1e4) on the
    /// sliding ones. Applying the global base everywhere gets 5 layers in 6
    /// wrong. Absent on Gemma 1 and 2, which have a single base.
    #[serde(default)]
    pub rope_local_base_freq: Option<f32>,
    /// Period of the local/global attention alternation, Gemma 3 onward.
    ///
    /// `transformers` derives `layer_types[i] = "sliding_attention" if
    /// (i + 1) % sliding_window_pattern else "full_attention"`, so with the
    /// released value of 6 every sixth layer (index 5, 11, …) is global.
    #[serde(default = "default_sliding_window_pattern")]
    pub sliding_window_pattern: i32,
    /// Whether this is a Gemma2 model.
    #[serde(default)]
    pub is_gemma2: bool,
    /// Whether this is a Gemma3 model.
    ///
    /// Gemma3 uses a different sliding window pattern from Gemma2:
    /// every 6th layer (0-indexed: 5, 11, 17, …) uses global (full causal)
    /// attention, while all other layers use local sliding-window attention.
    /// This is set automatically when `model_type == "gemma3"` is detected.
    #[serde(default)]
    pub is_gemma3: bool,
    /// RoPE scaling (Gemma 3's `linear` on its global layers), read by
    /// [`pmetal_runtime::rope`].
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// transformers v5's spelling: one dict, or Gemma 3's pair keyed
    /// `full_attention` / `sliding_attention`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "gemma".to_string()
}
fn default_vocab_size() -> i32 {
    256000
}
fn default_max_position_embeddings() -> i32 {
    8192
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_sliding_window_pattern() -> i32 {
    6
}
fn default_hidden_act() -> String {
    "gelu".to_string()
}

impl GemmaConfig {
    /// Get the number of KV heads (defaults to num_attention_heads if not specified).
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Get the head dimension.
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// The rotary embedding of a global (`local = false`) or sliding-window
    /// layer; an unknown `rope_type` is an error naming it.
    ///
    /// Gemma 3 scales only its global layers: transformers' `Gemma3Config`
    /// moves `rope_scaling` into `rope_parameters["full_attention"]` and
    /// runs `sliding_attention` as plain RoPE at `rope_local_base_freq`.
    /// Gemma 1 and 2 have one rotation for every layer.
    pub fn rotary(&self, local: bool) -> Result<RotaryEmbedding, Exception> {
        let nested = |key: &str| {
            self.rope_parameters
                .as_ref()
                .and_then(|p| p.get(key))
                .filter(|v| v.is_object())
        };
        let is_nested = nested("full_attention").is_some() || nested("sliding_attention").is_some();
        let (rope_scaling, rope_parameters, theta) = match (self.is_gemma3, local) {
            (true, true) => (
                None,
                nested("sliding_attention"),
                self.rope_local_base_freq.unwrap_or(self.rope_theta),
            ),
            (true, false) if is_nested => (
                self.rope_scaling.as_ref(),
                nested("full_attention"),
                self.rope_theta,
            ),
            _ => (
                self.rope_scaling.as_ref(),
                self.rope_parameters.as_ref(),
                self.rope_theta,
            ),
        };
        crate::common::rotary_embedding(
            &self.model_type,
            self.get_head_dim(),
            RopeConfig {
                rope_scaling,
                rope_parameters,
                rope_theta: Some(theta as f64),
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }

    /// Get the embedding scaling factor.
    pub fn embedding_scale(&self) -> f32 {
        (self.hidden_size as f32).sqrt()
    }

    /// Get attention scale, considering query_pre_attn_scalar for Gemma2.
    pub fn attention_scale(&self) -> f32 {
        if let Some(scalar) = self.query_pre_attn_scalar {
            (scalar as f32).sqrt().recip()
        } else {
            (self.get_head_dim() as f32).sqrt().recip()
        }
    }

    /// Whether any decoder layer uses sliding-window rather than full attention.
    ///
    /// Gemma 1 is uniformly causal; Gemma 2 alternates and Gemma 3 makes every
    /// layer local except one in `sliding_window_pattern`. When layers disagree
    /// the trunk cannot hand them a single shared mask — see
    /// [`GemmaModel::forward_with_capture`].
    pub fn has_local_layers(&self) -> bool {
        self.sliding_window.is_some() && (self.is_gemma2 || self.is_gemma3)
    }
}

impl Default for GemmaConfig {
    fn default() -> Self {
        // Gemma 2B defaults
        Self {
            model_type: "gemma".to_string(),
            vocab_size: 256000,
            hidden_size: 2048,
            intermediate_size: 16384,
            num_hidden_layers: 18,
            num_attention_heads: 8,
            num_key_value_heads: Some(1),
            head_dim: Some(256),
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            hidden_act: "gelu".to_string(),
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            query_pre_attn_scalar: None,
            sliding_window: None,
            rope_local_base_freq: None,
            sliding_window_pattern: default_sliding_window_pattern(),
            is_gemma2: false,
            is_gemma3: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl GemmaConfig {
    /// Create Gemma 2B configuration.
    pub fn gemma_2b() -> Self {
        Self::default()
    }

    /// Create Gemma 7B configuration.
    pub fn gemma_7b() -> Self {
        Self {
            hidden_size: 3072,
            intermediate_size: 24576,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: Some(16), // MHA for 7B
            head_dim: Some(256),
            ..Default::default()
        }
    }

    /// Create Gemma2 2B configuration.
    pub fn gemma2_2b() -> Self {
        Self {
            model_type: "gemma2".to_string(),
            hidden_size: 2304,
            intermediate_size: 9216,
            num_hidden_layers: 26,
            num_attention_heads: 8,
            num_key_value_heads: Some(4),
            head_dim: Some(256),
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            query_pre_attn_scalar: Some(256),
            sliding_window: Some(4096),
            is_gemma2: true,
            ..Default::default()
        }
    }

    /// Create Gemma2 9B configuration.
    pub fn gemma2_9b() -> Self {
        Self {
            model_type: "gemma2".to_string(),
            hidden_size: 3584,
            intermediate_size: 14336,
            num_hidden_layers: 42,
            num_attention_heads: 16,
            num_key_value_heads: Some(8),
            head_dim: Some(256),
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            query_pre_attn_scalar: Some(256),
            sliding_window: Some(4096),
            is_gemma2: true,
            ..Default::default()
        }
    }

    /// Create Gemma2 27B configuration.
    pub fn gemma2_27b() -> Self {
        Self {
            model_type: "gemma2".to_string(),
            hidden_size: 4608,
            intermediate_size: 36864,
            num_hidden_layers: 46,
            num_attention_heads: 32,
            num_key_value_heads: Some(16),
            head_dim: Some(128),
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            query_pre_attn_scalar: Some(144),
            sliding_window: Some(4096),
            is_gemma2: true,
            ..Default::default()
        }
    }
}

/// Gemma-style RMSNorm with +1 offset.
///
/// Unlike standard RMSNorm (x * weight), Gemma uses:
/// output = x * (1 + weight)
#[derive(Debug, Clone)]
pub struct GemmaRmsNorm {
    /// Weight parameter.
    pub weight: Param<Array>,
    /// Epsilon for numerical stability.
    pub eps: f32,
}
impl_module_params!(GemmaRmsNorm; weight);

impl GemmaRmsNorm {
    /// Create a new GemmaRmsNorm layer.
    pub fn new(hidden_size: i32, eps: f32) -> Result<Self, Exception> {
        // Initialize weights to zeros (will become 1 after +1 offset)
        let weight = pmetal_runtime::compat::ops::zeros(&[hidden_size], Dtype::Float32);

        Ok(Self {
            weight: Param::new(weight),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// The whole norm runs in fp32 and only the result is cast back, which is
    /// what `Gemma3RMSNorm.forward` does (`self._norm(x.float())`, then
    /// `* (1.0 + self.weight.float())`, then `.type_as(x)`). It is not
    /// incidental: `(1 + w)` with `w` near zero loses most of its significance
    /// in bf16, and a Gemma block runs four of these plus QK-norm, so computing
    /// in the input dtype drifts measurably over a deep stack.
    pub fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let in_dtype = x.dtype_raw();
        let f32_dtype = Dtype::Float32.as_i32();
        let x32 = x.as_dtype(f32_dtype);

        let mean_sq = x32.multiply(&x32).mean_axis(-1, true);
        let rms = mean_sq.add_scalar(self.eps).sqrt();
        let normed = x32.divide(&rms);

        // output = normed * (1 + weight)
        let scale = self.weight.as_ref().as_dtype(f32_dtype).add_scalar(1.0);
        Ok(normed.multiply(&scale).as_dtype(in_dtype))
    }
}

impl NormModule for GemmaRmsNorm {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        // Underlying forward takes `&self`; the NormModule trait is `&mut`
        // to match nn::RmsNorm's training-mode API. Coerce down.
        GemmaRmsNorm::forward(&*self, x)
    }
}

/// GELU activation with tanh approximation.
///
/// Gemma's `hidden_act` is `gelu_pytorch_tanh`, and transformers overrides even
/// a plain `"gelu"` to the tanh variant for this family, so every spelling
/// lands here.
///
/// This used to expand `tanh` by hand as `(exp(2x) - 1) / (exp(2x) + 1)`, which
/// overflows to `inf/inf = NaN` for gate pre-activations above ~10.5 — well
/// inside the range a real MLP produces. [`nn::gelu_tanh_approximate`] uses the
/// `tanh` primitive, which saturates instead.
fn gelu_tanh(x: &Array) -> Array {
    nn::gelu_tanh_approximate(x)
}

/// Gemma attention layer.
#[derive(Debug, Clone)]
pub struct GemmaAttention {
    /// Number of attention heads.
    pub n_heads: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// Head dimension.
    pub head_dim: i32,
    /// Attention scale factor.
    pub scale: f32,
    /// Attention logit softcapping (Gemma2).
    pub logit_softcapping: Option<f32>,
    /// The rotary embedding: Gemma 3's local base on its sliding-window
    /// layers, the global base and any scaling otherwise.
    pub rotary: RotaryEmbedding,
    /// Layer index (for Gemma2 alternating sliding window).
    pub layer_idx: usize,
    /// Whether this layer uses local (sliding window) attention (Gemma2: even layers).
    pub is_local_attention: bool,
    /// Sliding window size (Gemma2 only).
    pub sliding_window: Option<i32>,

    /// Query projection.
    pub q_proj: nn::Linear,
    /// Key projection.
    pub k_proj: nn::Linear,
    /// Value projection.
    pub v_proj: nn::Linear,
    /// Output projection.
    pub o_proj: nn::Linear,
    /// Per-head query norm, Gemma 3 onward (`self_attn.q_norm.weight`).
    ///
    /// Gemma 3 normalizes queries and keys over the head dimension between the
    /// head reshape and RoPE. Gemma 1 and 2 ship no such tensor, so these stay
    /// `None` there and the checkpoint has nothing to leave unclaimed.
    pub q_norm: Option<GemmaRmsNorm>,
    /// Per-head key norm, Gemma 3 onward (`self_attn.k_norm.weight`).
    pub k_norm: Option<GemmaRmsNorm>,
}
impl_module_params!(GemmaAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl GemmaAttention {
    /// Create a new attention layer.
    pub fn new(config: &GemmaConfig, layer_idx: usize) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let scale = config.attention_scale();

        // Gemma2: even layers use sliding window, odd layers use full causal.
        // Gemma3: every `sliding_window_pattern`-th layer (5, 11, 17, …) uses
        //         global causal attention, all others local sliding-window.
        let is_local_attention = if config.is_gemma3 {
            (layer_idx as i32 + 1) % config.sliding_window_pattern != 0
        } else {
            config.is_gemma2 && (layer_idx % 2 == 0)
        };

        // Gemma 3 runs a second, much smaller RoPE base on its local layers,
        // unscaled.
        let rotary = config.rotary(is_local_attention)?;

        let q_proj = nn::LinearBuilder::new(config.hidden_size, n_heads * head_dim)
            .bias(false)
            .build()?;
        let k_proj = nn::LinearBuilder::new(config.hidden_size, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let v_proj = nn::LinearBuilder::new(config.hidden_size, n_kv_heads * head_dim)
            .bias(false)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, config.hidden_size)
            .bias(false)
            .build()?;

        // Gemma 3's QK-norm normalizes over the head dimension, so these are
        // sized `head_dim`, not `hidden_size`.
        let (q_norm, k_norm) = if config.is_gemma3 {
            (
                Some(GemmaRmsNorm::new(head_dim, config.rms_norm_eps)?),
                Some(GemmaRmsNorm::new(head_dim, config.rms_norm_eps)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            logit_softcapping: config.attn_logit_softcapping,
            rotary,
            layer_idx,
            is_local_attention,
            sliding_window: config.sliding_window,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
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
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let mut cache = cache;

        // Project to Q, K, V
        let queries = Module::forward(&mut self.q_proj, x)?;
        let keys = Module::forward(&mut self.k_proj, x)?;
        let values = Module::forward(&mut self.v_proj, x)?;

        // Reshape for multi-head attention: [B, L, heads, head_dim] -> [B, heads, L, head_dim]
        let queries = queries
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let keys = keys
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let values = values
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        // Gemma 3 QK-norm, after the head reshape and before RoPE — the order
        // `modeling_gemma3.py` uses. Normalizing after RoPE would rescale the
        // rotated pairs and lose the angle.
        let queries = match &self.q_norm {
            Some(norm) => norm.forward(&queries)?,
            None => queries,
        };
        let keys = match &self.k_norm {
            Some(norm) => norm.forward(&keys)?,
            None => keys,
        };

        // Apply RoPE
        // Explicit positions win over the cache offset: a packed batch has no
        // cache, and a cached decode has no explicit positions.
        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let queries = rope_embedding(&queries, rope_positions, &self.rotary);
        let keys = rope_embedding(&keys, rope_positions, &self.rotary);

        // Build fused attention config with optional softcapping
        // Gemma2: even layers use sliding window, odd layers use full causal
        let mask_type = if mask.is_some() {
            AttentionMaskType::None // Custom mask provided
        } else if self.is_local_attention {
            if let Some(window) = self.sliding_window {
                AttentionMaskType::SlidingWindow(window)
            } else {
                AttentionMaskType::Causal
            }
        } else {
            AttentionMaskType::Causal
        };
        let mut attn_config =
            FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
                .with_scale(self.scale)
                .with_mask_type(mask_type);

        // Add logit softcapping if configured (Gemma2)
        if let Some(cap) = self.logit_softcapping {
            attn_config = attn_config.with_logit_softcapping(cap);
        }

        if mask.is_none() {
            if let Some((cache_ref, layer_idx)) = cache.as_mut() {
                if let Some(output) = (*cache_ref).try_compressed_attention(
                    *layer_idx,
                    &queries,
                    &keys,
                    &values,
                    &attn_config,
                )? {
                    let output = output
                        .transpose_axes(&[0, 2, 1, 3])
                        .reshape(&[batch, seq_len, -1]);
                    return Module::forward(&mut self.o_proj, &output);
                }
            }
        }

        // Handle KV cache update
        let (keys, values) = if let Some((cache, layer_idx)) = cache {
            cache.update_and_fetch(layer_idx, &keys, &values)?
        } else {
            (keys, values)
        };

        // A caller's mask (packed sequences' block-diagonal one) says which
        // sequence a token belongs to, not how far back a local layer reaches.
        let window = self.sliding_window.filter(|_| self.is_local_attention);
        let windowed = windowed_mask(mask, window, seq_len, keys.dim(2))?;
        let mask = windowed.as_ref().or(mask);

        // Fused SDPA with optional softcapping
        let output = fused_sdpa(&queries, &keys, &values, &attn_config, mask)?;

        // Reshape back: [B, heads, L, head_dim] -> [B, L, hidden]
        let output = output
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, -1]);

        Module::forward(&mut self.o_proj, &output)
    }
}

/// Gemma MLP layer (GeGLU).
#[derive(Debug, Clone)]
pub struct GemmaMLP {
    /// Gate projection.
    pub gate_proj: nn::Linear,
    /// Up projection.
    pub up_proj: nn::Linear,
    /// Down projection.
    pub down_proj: nn::Linear,
    /// Hidden activation function name.
    hidden_act: String,
}
impl_module_params!(GemmaMLP; gate_proj, up_proj, down_proj);

impl GemmaMLP {
    /// Create a new MLP layer.
    pub fn new(config: &GemmaConfig) -> Result<Self, Exception> {
        let gate_proj = nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
            .bias(false)
            .build()?;
        let up_proj = nn::LinearBuilder::new(config.hidden_size, config.intermediate_size)
            .bias(false)
            .build()?;
        let down_proj = nn::LinearBuilder::new(config.intermediate_size, config.hidden_size)
            .bias(false)
            .build()?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            hidden_act: config.hidden_act.clone(),
        })
    }

    /// Apply the configured activation function.
    fn apply_activation(&self, x: &Array) -> Array {
        match self.hidden_act.as_str() {
            "gelu" | "gelu_pytorch_tanh" | "gelu_tanh" => gelu_tanh(x),
            "silu" | "swish" => pmetal_runtime::compat::nn::silu(x),
            "relu" => pmetal_runtime::compat::nn::relu(x),
            _ => gelu_tanh(x), // Default to gelu_tanh for Gemma
        }
    }

    /// Forward pass with configurable activation (GeGLU/SwiGLU/ReGLU).
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = Module::forward(&mut self.gate_proj, x)?;
        let gate = self.apply_activation(&gate);
        let up = Module::forward(&mut self.up_proj, x)?;
        let hidden = gate.multiply(&up);
        Module::forward(&mut self.down_proj, &hidden)
    }
}

impl MlpModule for GemmaMLP {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        GemmaMLP::forward(self, x)
    }
}

/// Gemma decoder layer.
#[derive(Debug, Clone)]
pub struct GemmaDecoderLayer {
    /// Self-attention layer.
    pub self_attn: GemmaAttention,
    /// MLP layer.
    pub mlp: GemmaMLP,
    /// Input layer norm.
    pub input_layernorm: GemmaRmsNorm,
    /// Post-attention layer norm.
    pub post_attention_layernorm: GemmaRmsNorm,
}
impl_module_params!(GemmaDecoderLayer; self_attn, mlp, input_layernorm, post_attention_layernorm);

impl GemmaDecoderLayer {
    /// Create a new decoder layer.
    pub fn new(config: &GemmaConfig, layer_idx: usize) -> Result<Self, Exception> {
        let self_attn = GemmaAttention::new(config, layer_idx)?;

        let mlp = GemmaMLP::new(config)?;

        let input_layernorm = GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;
        let post_attention_layernorm = GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    /// Forward pass.
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(x, mask, None, None)
    }

    /// Forward pass with optional KV cache.
    ///
    /// Delegates to the shared pre-norm skeleton —
    /// see `crate::decoder_layer::std_pre_norm_forward`. Plugs in with
    /// the Gemma-specific norm via `NormModule for GemmaRmsNorm`.
    pub fn forward_with_cache(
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

impl AttentionModule for GemmaAttention {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        GemmaAttention::forward_with_cache(self, x, mask, cache, positions)
    }
}

impl DecoderLayer for GemmaDecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        GemmaDecoderLayer::forward_with_cache(self, x, mask, cache, positions)
    }
}

/// Gemma2 decoder layer with extra normalization.
#[derive(Debug, Clone)]
pub struct Gemma2DecoderLayer {
    /// Self-attention layer.
    pub self_attn: GemmaAttention,
    /// MLP layer.
    pub mlp: GemmaMLP,
    /// Input layer norm.
    pub input_layernorm: GemmaRmsNorm,
    /// Post-attention layer norm.
    pub post_attention_layernorm: GemmaRmsNorm,
    /// Pre-feedforward layer norm (Gemma2 specific).
    pub pre_feedforward_layernorm: GemmaRmsNorm,
    /// Post-feedforward layer norm (Gemma2 specific).
    pub post_feedforward_layernorm: GemmaRmsNorm,
}
impl_module_params!(Gemma2DecoderLayer; self_attn, mlp, input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm);

impl Gemma2DecoderLayer {
    /// Create a new Gemma2 decoder layer.
    pub fn new(config: &GemmaConfig, layer_idx: usize) -> Result<Self, Exception> {
        let self_attn = GemmaAttention::new(config, layer_idx)?;

        let mlp = GemmaMLP::new(config)?;

        let input_layernorm = GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;
        let post_attention_layernorm = GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;
        let pre_feedforward_layernorm = GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;
        let post_feedforward_layernorm =
            GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
        })
    }

    /// Forward pass with extra normalization.
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(x, mask, None, None)
    }

    /// Forward pass with optional KV cache.
    ///
    /// Gemma2 uses the 4-norm peri-norm pattern (pre-attn, post-attn,
    /// pre-ffn, post-ffn), which doesn't fit
    /// `crate::decoder_layer::std_pre_norm_forward`'s two-norm skeleton.
    /// The hand-rolled body stays; the `DecoderLayer` trait impl is what
    /// lets generation code dispatch uniformly alongside the
    /// std-skeleton archs.
    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        // Pre-norm + attention
        let normed = self.input_layernorm.forward(x)?;
        let attn_out = self
            .self_attn
            .forward_with_cache(&normed, mask, cache, positions)?;
        let attn_out = self.post_attention_layernorm.forward(&attn_out)?;
        let h = x.add(&attn_out);

        // Pre-norm + MLP + post-norm + residual
        let normed = self.pre_feedforward_layernorm.forward(&h)?;
        let mlp_out = self.mlp.forward(&normed)?;
        let mlp_out = self.post_feedforward_layernorm.forward(&mlp_out)?;
        Ok(h.add(&mlp_out))
    }
}

impl DecoderLayer for Gemma2DecoderLayer {
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        Gemma2DecoderLayer::forward_with_cache(self, x, mask, cache, positions)
    }
}

/// Gemma transformer layers container.
#[derive(Debug, Clone)]
pub struct GemmaLayers {
    pub gemma1: Option<Vec<GemmaDecoderLayer>>,
    pub gemma2: Option<Vec<Gemma2DecoderLayer>>,
}
impl_module_params!(GemmaLayers; gemma1, gemma2);

/// Gemma base model (without LM head).
#[derive(Debug, Clone)]
pub struct GemmaModel {
    /// Configuration.
    pub config: GemmaConfig,
    /// Token embeddings.
    pub embed_tokens: nn::Embedding,
    /// Transformer layers.
    pub layers: GemmaLayers,
    /// Final layer norm.
    pub norm: GemmaRmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
}
impl_module_params!(GemmaModel; embed_tokens, layers, norm);

impl GemmaModel {
    /// Create a new Gemma model.
    pub fn new(config: GemmaConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;

        // Gemma3 uses Gemma2-style layers (pre/post FFN norms), same as Gemma2.
        let use_gemma2_layers = config.is_gemma2 || config.is_gemma3;

        let layers = if use_gemma2_layers {
            GemmaLayers {
                gemma1: None,
                gemma2: Some(
                    (0..config.num_hidden_layers)
                        .map(|i| Gemma2DecoderLayer::new(&config, i as usize))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            }
        } else {
            GemmaLayers {
                gemma1: Some(
                    (0..config.num_hidden_layers)
                        .map(|i| GemmaDecoderLayer::new(&config, i as usize))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                gemma2: None,
            }
        };

        let norm = GemmaRmsNorm::new(config.hidden_size, config.rms_norm_eps)?;

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
        })
    }

    /// Forward pass.
    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None)
    }

    /// Forward pass with optional KV cache.
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, cache, None, None)
    }

    /// Forward pass with one rotary position per token, `[seq_len]`.
    ///
    /// Packed training concatenates several sequences into one row, so the
    /// positions have to restart at each boundary instead of running through
    /// it. The block-diagonal mask keeps the content apart; this keeps the
    /// positions apart.
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_capture(input_ids, mask, None, positions, None)
    }

    /// Forward pass with optional hidden-state capture for DFlash
    /// speculative decoding. Identical to `forward_with_cache` when
    /// `capture` is `None`. Applies the Gemma embedding scale before the
    /// layer loop and mirrors the gemma1/gemma2 branching.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        // Get embeddings and scale. `mul_scalar` casts the scalar to the
        // embedding dtype first, which is load-bearing rather than tidy:
        // `transformers` writes `embed_scale.to(self.weight.dtype)`, so on a
        // bf16 checkpoint √1152 = 33.941 is rounded to 34.0 before it ever
        // multiplies. Keeping f32 precision here is a 0.17% scale error that
        // RMSNorm cannot absorb, because the residual then adds an unscaled
        // branch to a differently-scaled one.
        let mut hidden_states = Module::forward(&mut self.embed_tokens, input_ids)?;
        hidden_states = hidden_states.mul_scalar(self.config.embedding_scale());

        // Create causal mask if not provided and not using cache — but only
        // when every layer wants the same one.
        //
        // Gemma 2 and Gemma 3 interleave sliding-window layers with global
        // ones, and `GemmaAttention` falls back to `AttentionMaskType::None`
        // whenever a mask is handed down. So a blanket causal mask silently
        // un-windows every local layer. That is invisible until the sequence
        // passes the window, because below it causal and sliding are the same
        // mask: it cost Gemma 3 nothing up to token 511 and grew to a 731x
        // divergence by token 637.
        let mask_owned;
        let mask = if mask.is_none() && cache.is_none() && !self.config.has_local_layers() {
            let seq_len = input_ids.dim(1);
            mask_owned = create_causal_mask(seq_len)?;
            Some(&mask_owned)
        } else {
            mask
        };

        // Pass through transformer layers — gemma1 and gemma2 keep their
        // layer vecs in separate Option slots, so we mirror the branching
        // here.
        // Hoisted: the branches below borrow `self.layers` mutably.
        let grad_checkpoint = self.grad_checkpoint;
        if let Some(ref mut layers) = self.layers.gemma1 {
            for (idx, layer) in layers.iter_mut().enumerate() {
                let c = cache.as_deref_mut().map(|c| (c, idx));
                // A cache means generation, which has no backward pass for the
                // recompute to pay for.
                hidden_states = if grad_checkpoint && c.is_none() {
                    checkpointed_layer(
                        layer,
                        &hidden_states,
                        mask,
                        positions,
                        |layer, h, mask, positions| {
                            layer.forward_with_cache(h, mask, None, positions)
                        },
                    )?
                } else {
                    layer.forward_with_cache(&hidden_states, mask, c, positions)?
                };
                if let Some(buf) = capture.as_deref_mut()
                    && buf.wants_hidden_for(idx)
                {
                    buf.record_hidden(idx, hidden_states.clone());
                }
            }
        } else if let Some(ref mut layers) = self.layers.gemma2 {
            for (idx, layer) in layers.iter_mut().enumerate() {
                let c = cache.as_deref_mut().map(|c| (c, idx));
                hidden_states = if grad_checkpoint && c.is_none() {
                    checkpointed_layer(
                        layer,
                        &hidden_states,
                        mask,
                        positions,
                        |layer, h, mask, positions| {
                            layer.forward_with_cache(h, mask, None, positions)
                        },
                    )?
                } else {
                    layer.forward_with_cache(&hidden_states, mask, c, positions)?
                };
                if let Some(buf) = capture.as_deref_mut()
                    && buf.wants_hidden_for(idx)
                {
                    buf.record_hidden(idx, hidden_states.clone());
                }
            }
        }

        // Final norm
        self.norm.forward(&hidden_states)
    }
}

/// Gemma model with language modeling head.
#[derive(Debug, Clone)]
pub struct GemmaForCausalLM {
    /// Base model.
    pub model: GemmaModel,
    // Note: LM head is tied to embedding weights. Gemma always ties embeddings.
}
impl_module_params!(GemmaForCausalLM; model);

impl GemmaForCausalLM {
    /// Create a new Gemma model with LM head.
    pub fn new(config: GemmaConfig) -> Result<Self, Exception> {
        let model = GemmaModel::new(config)?;
        Ok(Self { model })
    }

    /// Forward pass producing logits.
    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None)
    }

    /// Apply the tied LM head, then Gemma2's final logit softcapping
    /// (`tanh(logits / cap) * cap`) when configured. No-op for Gemma v1/v3/v4.
    fn lm_head(&self, hidden_states: &Array) -> Array {
        // Gemma always ties embeddings.
        let logits = self.model.embed_tokens.as_linear(hidden_states);
        match self.model.config.final_logit_softcapping {
            Some(cap) if cap != 0.0 => pmetal_runtime::nn::softcap(&logits, cap),
            _ => logits,
        }
    }

    /// Forward pass with optional KV cache.
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden_states = self.model.forward_with_cache(input_ids, mask, cache)?;
        Ok(self.lm_head(&hidden_states))
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning the last
    /// position's logits, `[B, 1, vocab]`: the tied head and its softcap run on
    /// one hidden state per sequence instead of every prompt token's, for a
    /// caller that samples from the last position alone (a prefill, a decode
    /// step).
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden_states = self.model.forward_with_cache(input_ids, mask, cache)?;
        Ok(self.lm_head(&last_token_hidden(&hidden_states)))
    }

    /// Forward pass with one rotary position per token; see
    /// `forward_with_positions` on the inner model.
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden_states = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        Ok(self.lm_head(&hidden_states))
    }

    /// Forward pass that records hidden states into a DFlash capture
    /// buffer at every tapped layer index.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        capture: &mut pmetal_cache::speculative::SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden_states =
            self.model
                .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
        Ok(self.lm_head(&hidden_states))
    }

    /// Create a KV cache for this model.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        use pmetal_cache::kv_cache::KVCacheConfig;
        let config = &self.model.config;
        KVCache::new(KVCacheConfig::new(
            config.num_hidden_layers as usize,
            max_seq_len,
            config.num_kv_heads() as usize,
            config.get_head_dim() as usize,
        ))
    }

    /// Get configuration.
    pub fn config(&self) -> &GemmaConfig {
        &self.model.config
    }

    /// Whether every layer's RoPE is a scalar base and position scale,
    /// which the fused batched decode path carries.
    pub fn has_scalar_rope(&self) -> bool {
        let layers = &self.model.layers;
        match (layers.gemma1.as_ref(), layers.gemma2.as_ref()) {
            (Some(l), _) => l.iter().all(|l| l.self_attn.rotary.scalar().is_some()),
            (_, Some(l)) => l.iter().all(|l| l.self_attn.rotary.scalar().is_some()),
            _ => false,
        }
    }

    /// Fused batched decode forward.
    ///
    /// Gemma1 only — Gemma2/3's 4-norm peri-norm pattern (with
    /// pre/post FFN norms and attn logit softcap on different code
    /// paths) doesn't fit the standard `batched_prenorm_layer` skeleton
    /// and stays on the serial path. The dispatcher gate
    /// (`supports_fused_batched`) enforces this by rejecting
    /// `is_gemma2 || is_gemma3 || sliding_window || logit_softcap`.
    ///
    /// The Gemma embedding scale (`hidden^0.5`) is applied identically
    /// to the serial path so logits come out in matching numerical
    /// space; tied embeddings are projected via `embed_tokens.as_linear`.
    pub fn forward_batched_impl(
        &mut self,
        input_ids: &Array,
        active_indices: &[usize],
        cache: &mut pmetal_cache::kv_cache::FusedBatchKVCache,
    ) -> Result<Array, Exception> {
        use crate::common::{BatchedGqaAttnCfg, batched_perinorm_layer, batched_prenorm_layer};

        let cfg = &self.model.config;
        let head_dim = cfg.get_head_dim();

        // Cast-then-multiply, as in `GemmaModel::forward_with_cache` above.
        let mut hidden = Module::forward(&mut self.model.embed_tokens, input_ids)?;
        hidden = hidden.mul_scalar(cfg.embedding_scale());

        if let Some(layers) = self.model.layers.gemma1.as_mut() {
            // Gemma1: standard pre-norm, no softcap, no per-layer sliding.
            let attn_cfg = BatchedGqaAttnCfg::for_rotary(
                cfg.num_attention_heads,
                cfg.num_kv_heads(),
                head_dim,
                &layers[0].self_attn.rotary,
            )?
            .with_scale(cfg.attention_scale());

            for (layer_idx, layer) in layers.iter_mut().enumerate() {
                hidden = batched_prenorm_layer(
                    &hidden,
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
                )?;
            }
        } else if let Some(layers) = self.model.layers.gemma2.as_mut() {
            // Gemma2 / Gemma3: 4-norm peri-norm, optional softcap, per-layer
            // sliding-window override (Gemma2 even layers; Gemma3 layers
            // where (idx+1) % 6 != 0).
            let mut base_cfg = BatchedGqaAttnCfg::for_rotary(
                cfg.num_attention_heads,
                cfg.num_kv_heads(),
                head_dim,
                &layers[0].self_attn.rotary,
            )?
            .with_scale(cfg.attention_scale());
            if let Some(cap) = cfg.attn_logit_softcapping {
                base_cfg = base_cfg.with_logit_softcap(cap);
            }
            let sliding = cfg.sliding_window;

            // Pre-collect per-layer sliding flags so the layer-iter loop
            // below can borrow each layer mutably without re-borrowing
            // the model's shared config.
            let local_flags: Vec<bool> = (0..layers.len())
                .map(|i| layers[i].self_attn.is_local_attention)
                .collect();

            for (layer_idx, layer) in layers.iter_mut().enumerate() {
                let attn_cfg = match (local_flags[layer_idx], sliding) {
                    (true, Some(window)) => base_cfg.with_sliding_window(window),
                    _ => base_cfg,
                };
                hidden = batched_perinorm_layer(
                    &hidden,
                    &mut layer.input_layernorm,
                    &mut layer.self_attn.q_proj,
                    &mut layer.self_attn.k_proj,
                    &mut layer.self_attn.v_proj,
                    &mut layer.self_attn.o_proj,
                    None,
                    None,
                    &mut layer.post_attention_layernorm,
                    &mut layer.pre_feedforward_layernorm,
                    &mut layer.post_feedforward_layernorm,
                    &mut layer.mlp,
                    &attn_cfg,
                    cache,
                    active_indices,
                    layer_idx,
                )?;
            }
        } else {
            return Err(Exception::custom(
                "forward_batched_impl: GemmaLayers had neither gemma1 nor gemma2 populated",
            ));
        }
        let hidden = self.model.norm.forward(&hidden)?;
        Ok(self.lm_head(&hidden))
    }
}

// Trait implementations
impl ModelConfig for GemmaConfig {
    fn model_type(&self) -> &str {
        &self.model_type
    }
    fn vocab_size(&self) -> i32 {
        self.vocab_size
    }
    fn hidden_size(&self) -> i32 {
        self.hidden_size
    }
    fn num_hidden_layers(&self) -> i32 {
        self.num_hidden_layers
    }
    fn num_attention_heads(&self) -> i32 {
        self.num_attention_heads
    }
    fn num_kv_heads(&self) -> i32 {
        self.num_kv_heads()
    }
    fn head_dim(&self) -> i32 {
        self.get_head_dim()
    }
    fn intermediate_size(&self) -> i32 {
        self.intermediate_size
    }
    fn max_position_embeddings(&self) -> i32 {
        self.max_position_embeddings
    }
    fn norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }
    fn rope_theta(&self) -> f32 {
        self.rope_theta
    }
    fn tie_word_embeddings(&self) -> bool {
        true
    }
}

impl CausalLMModel for GemmaForCausalLM {
    type Config = GemmaConfig;

    fn new(config: Self::Config) -> Result<Self, Exception> {
        Self::new(config)
    }

    fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        Self::forward(self, input_ids, mask)
    }

    fn config(&self) -> &Self::Config {
        Self::config(self)
    }

    fn eval(&self) -> Result<(), Exception> {
        pmetal_runtime::compat::ModuleParametersExt::eval(self)
    }
}

/// Re-export the shared causal mask utility.
use super::utils::create_causal_mask;

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn small_config() -> GemmaConfig {
        GemmaConfig {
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
            ..Default::default()
        }
    }

    /// Gemma 3 scales only its global layers, as transformers'
    /// `Gemma3Config` moves `rope_scaling` into `full_attention`: the 4B-and-up
    /// releases ship `linear` factor 8, and the sliding layers keep plain RoPE
    /// at `rope_local_base_freq`. pmetal used to scale every layer.
    #[test]
    fn gemma3_scales_global_layers_only() {
        let config = GemmaConfig {
            model_type: "gemma3".into(),
            is_gemma3: true,
            rope_theta: 1_000_000.0,
            rope_local_base_freq: Some(10_000.0),
            rope_scaling: Some(serde_json::json!({"rope_type": "linear", "factor": 8.0})),
            ..small_config()
        };
        assert_eq!(
            config.rotary(false).unwrap().scalar(),
            Some((1_000_000.0, 0.125))
        );
        assert_eq!(config.rotary(true).unwrap().scalar(), Some((10_000.0, 1.0)));

        // transformers v5's nested spelling reads the same way.
        let nested = GemmaConfig {
            rope_scaling: None,
            rope_parameters: Some(serde_json::json!({
                "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1e6},
                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}
            })),
            ..config.clone()
        };
        assert_eq!(nested.rotary(false).unwrap().scalar(), Some((1e6, 0.125)));
        assert_eq!(nested.rotary(true).unwrap().scalar(), Some((1e4, 1.0)));

        // Gemma 2 has one rotation for every layer.
        let gemma2 = GemmaConfig {
            model_type: "gemma2".into(),
            is_gemma3: false,
            is_gemma2: true,
            ..config
        };
        assert_eq!(gemma2.rotary(true).unwrap().scalar(), Some((1e6, 0.125)));
    }

    /// A bf16 model's activations and logits stay bf16 for every generation:
    /// the embedding scale, the norms, the attention softcap and the final
    /// logit softcap each carry a constant that promotes to f32 if it is built
    /// as an f32 array, and the f32 logits of a 256k vocabulary are the
    /// largest tensor in a training step.
    #[test]
    #[serial]
    fn bf16_model_stays_bf16() {
        use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
        let bf16 = Dtype::Bfloat16.as_i32();
        let gemma2 = GemmaConfig {
            model_type: "gemma2".into(),
            is_gemma2: true,
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            query_pre_attn_scalar: Some(16),
            sliding_window: Some(4),
            ..small_config()
        };
        let gemma3 = GemmaConfig {
            model_type: "gemma3".into(),
            is_gemma3: true,
            sliding_window: Some(4),
            sliding_window_pattern: 2,
            rope_local_base_freq: Some(10_000.0),
            ..small_config()
        };
        for (label, config) in [
            ("gemma", small_config()),
            ("gemma2", gemma2),
            ("gemma3", gemma3),
        ] {
            let mut model = GemmaForCausalLM::new(config).unwrap();
            for (_, p) in model.flatten_params_mut() {
                let w = random::uniform_range(-0.3, 0.3, p.shape(), Dtype::Float32);
                *p = w.as_dtype(bf16);
            }
            let ids = Array::from_slice(&[1_i32, 2, 3, 4, 5, 6], &[1, 6]);
            let hidden = model.model.forward(&ids, None).unwrap();
            let logits = model.forward(&ids, None).unwrap();
            pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
            assert_eq!(hidden.dtype_raw(), bf16, "{label}: trunk output dtype");
            assert_eq!(logits.dtype_raw(), bf16, "{label}: logits dtype");
        }
    }

    /// Cached decode far past the sliding window gives the logits of the
    /// whole sequence run at once: prefill in two passes, then one token at a
    /// time, for Gemma 2 (alternating layers) and Gemma 3 (five local layers
    /// in six, a second RoPE base on those).
    #[test]
    #[serial]
    fn cached_decode_past_the_window_matches_the_full_forward() {
        use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
        let gemma2 = GemmaConfig {
            model_type: "gemma2".into(),
            is_gemma2: true,
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            query_pre_attn_scalar: Some(16),
            sliding_window: Some(4),
            ..small_config()
        };
        let gemma3 = GemmaConfig {
            model_type: "gemma3".into(),
            is_gemma3: true,
            num_hidden_layers: 3,
            sliding_window: Some(4),
            sliding_window_pattern: 3,
            rope_theta: 1_000_000.0,
            rope_local_base_freq: Some(10_000.0),
            ..small_config()
        };
        for (label, config) in [("gemma2", gemma2), ("gemma3", gemma3)] {
            random::seed(3);
            let mut model = GemmaForCausalLM::new(config).unwrap();
            for (_, p) in model.flatten_params_mut() {
                *p = random::uniform_range(-0.5, 0.5, p.shape(), Dtype::Float32);
            }
            let tokens: Vec<i32> = (0..24).map(|i| (i * 37 + 11) % 1000).collect();
            let all = Array::from_slice(&tokens, &[1, 24]);
            let mut want = model.forward(&all, None).unwrap();
            let want = want.to_f32_vec(24 * 1000).unwrap();

            let mut cache = model.create_cache(32);
            let mut got = Vec::new();
            for (start, stop) in [(0, 9), (9, 11)]
                .into_iter()
                .chain((11..24).map(|i| (i, i + 1)))
            {
                let ids = Array::from_slice(&tokens[start..stop], &[1, (stop - start) as i32]);
                let mut logits = model
                    .forward_with_cache(&ids, None, Some(&mut cache))
                    .unwrap();
                got.extend(logits.to_f32_vec((stop - start) * 1000).unwrap());
            }
            pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
            assert_eq!(got.len(), want.len());
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) });
            assert!(worst < 1e-3, "{label}: cached decode is off by {worst}");
        }
    }

    /// Two sequences packed into one row, under the block-diagonal causal mask
    /// packed training builds, give each sequence what it gets alone: the
    /// mask keeps them apart, the positions restart, and a local layer still
    /// sees only its window. The mask alone is a causal one, so a layer that
    /// took it as the whole story would attend past its window inside every
    /// sequence longer than the window.
    #[test]
    #[serial]
    fn packed_sequences_keep_their_sliding_window() {
        use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
        let gemma2 = GemmaConfig {
            model_type: "gemma2".into(),
            is_gemma2: true,
            attn_logit_softcapping: Some(50.0),
            final_logit_softcapping: Some(30.0),
            query_pre_attn_scalar: Some(16),
            sliding_window: Some(4),
            ..small_config()
        };
        let gemma3 = GemmaConfig {
            model_type: "gemma3".into(),
            is_gemma3: true,
            num_hidden_layers: 3,
            sliding_window: Some(4),
            sliding_window_pattern: 3,
            rope_theta: 1_000_000.0,
            rope_local_base_freq: Some(10_000.0),
            ..small_config()
        };
        let (first, second) = (7usize, 9usize);
        let n = first + second;
        // Block-diagonal causal, additive.
        let mut mask = vec![f32::NEG_INFINITY; n * n];
        for (start, len) in [(0, first), (first, second)] {
            for i in 0..len {
                for j in 0..=i {
                    mask[(start + i) * n + start + j] = 0.0;
                }
            }
        }
        let mask = Array::from_f32_slice(&mask, &[1, 1, n as i32, n as i32]);
        let positions: Vec<i32> = (0..first as i32).chain(0..second as i32).collect();
        let positions = Array::from_slice(&positions, &[n as i32]);
        let tokens: Vec<i32> = (0..n as i32).map(|i| (i * 53 + 5) % 1000).collect();

        for (label, config) in [("gemma2", gemma2), ("gemma3", gemma3)] {
            random::seed(5);
            let mut model = GemmaForCausalLM::new(config).unwrap();
            for (_, p) in model.flatten_params_mut() {
                *p = random::uniform_range(-0.5, 0.5, p.shape(), Dtype::Float32);
            }
            let packed = Array::from_slice(&tokens, &[1, n as i32]);
            let mut packed_logits = model
                .forward_with_positions(&packed, Some(&mask), Some(&positions))
                .unwrap();
            let packed_logits = packed_logits.to_f32_vec(n * 1000).unwrap();

            let mut worst = 0.0f32;
            for (start, len) in [(0, first), (first, second)] {
                let alone = Array::from_slice(&tokens[start..start + len], &[1, len as i32]);
                let mut alone_logits = model.forward(&alone, None).unwrap();
                let alone_logits = alone_logits.to_f32_vec(len * 1000).unwrap();
                let packed_rows = &packed_logits[start * 1000..(start + len) * 1000];
                for (g, w) in packed_rows.iter().zip(&alone_logits) {
                    let d = (g - w).abs();
                    assert!(!d.is_nan(), "{label}: NaN");
                    worst = worst.max(d);
                }
            }
            pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
            assert!(worst < 1e-3, "{label}: a packed sequence is off by {worst}");
        }
    }

    #[test]
    fn test_gemma_config_defaults() {
        let config = GemmaConfig::default();
        assert_eq!(config.model_type, "gemma");
        assert_eq!(config.vocab_size, 256000);
        assert_eq!(config.hidden_act, "gelu");
    }

    #[test]
    fn test_gemma_presets() {
        let config_7b = GemmaConfig::gemma_7b();
        assert_eq!(config_7b.hidden_size, 3072);
        assert_eq!(config_7b.num_hidden_layers, 28);

        let config_2_9b = GemmaConfig::gemma2_9b();
        assert!(config_2_9b.is_gemma2);
        assert!(config_2_9b.attn_logit_softcapping.is_some());
    }

    #[test]
    #[serial]
    fn test_gemma_rms_norm() {
        let norm = GemmaRmsNorm::new(64, 1e-6).unwrap();
        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = norm.forward(&x).unwrap();
        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_gelu_tanh() {
        // Includes inputs past the point where the old hand-expanded
        // `(exp(2x) - 1) / (exp(2x) + 1)` overflowed to NaN (~10.5). GELU
        // saturates to the identity there, so these must come back finite and
        // equal to x.
        let xs = [-1.0f32, 0.0, 1.0, 2.0, 10.5, 20.0, 50.0];
        let x = pmetal_runtime::compat::Array::from_slice(&xs, &[xs.len() as i32]);
        let mut output = gelu_tanh(&x);
        output.eval().unwrap();
        let got = output.to_f32_vec(xs.len()).expect("to_f32_vec");

        assert!(
            got.iter().all(|v| v.is_finite()),
            "gelu_tanh produced non-finite values: {got:?}"
        );
        for (i, x) in xs.iter().enumerate().filter(|(_, x)| **x >= 10.0) {
            assert_eq!(got[i], *x, "gelu_tanh({x}) should saturate to the identity");
        }
        assert_eq!(got[1], 0.0, "gelu_tanh(0) should be 0");
    }

    #[test]
    #[serial]
    fn test_gemma_attention() {
        let config = small_config();
        let mut attn = GemmaAttention::new(&config, 0).unwrap();

        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = attn.forward(&x, None).unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_gemma_mlp() {
        let config = small_config();
        let mut mlp = GemmaMLP::new(&config).unwrap();

        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = mlp.forward(&x).unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_gemma_decoder_layer() {
        let config = small_config();
        let mut layer = GemmaDecoderLayer::new(&config, 0).unwrap();

        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = layer.forward(&x, None).unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_gemma_model() {
        let config = small_config();
        let mut model = GemmaModel::new(config).unwrap();

        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let output = model.forward(&input_ids, None).unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_gemma_causal_lm() {
        let config = small_config();
        let mut model = GemmaForCausalLM::new(config).unwrap();

        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]); // [batch, seq, vocab]
    }

    #[test]
    #[serial]
    fn test_gemma2_decoder_layer() {
        let mut config = small_config();
        config.is_gemma2 = true;
        config.attn_logit_softcapping = Some(50.0);
        config.query_pre_attn_scalar = Some(256);

        let mut layer = Gemma2DecoderLayer::new(&config, 0).unwrap();

        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = layer.forward(&x, None).unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_attention_logit_softcapping() {
        let mut config = small_config();
        config.attn_logit_softcapping = Some(50.0);

        let mut attn = GemmaAttention::new(&config, 0).unwrap();
        let x = pmetal_runtime::compat::random::normal(
            &[1, 4, 64],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let output = attn.forward(&x, None).unwrap();

        assert_eq!(output.shape(), &[1, 4, 64]);
    }

    #[test]
    #[serial]
    fn test_gemma_kv_cache() {
        let config = small_config();
        let mut model = GemmaForCausalLM::new(config).unwrap();

        // Create cache
        let mut cache = model.create_cache(32);

        // First forward (prompt)
        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model
            .forward_with_cache(&input_ids, None, Some(&mut cache))
            .unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]);

        // Second forward (incremental)
        let next_token = pmetal_runtime::compat::Array::from_slice(&[5_i32], &[1, 1]);
        let logits = model
            .forward_with_cache(&next_token, None, Some(&mut cache))
            .unwrap();
        logits.eval().unwrap();

        assert_eq!(logits.shape(), &[1, 1, 1000]);
    }

    #[test]
    #[serial]
    fn test_gemma2_model() {
        let mut config = small_config();
        config.is_gemma2 = true;
        config.attn_logit_softcapping = Some(50.0);
        config.query_pre_attn_scalar = Some(256);

        let mut model = GemmaForCausalLM::new(config).unwrap();

        let input_ids = pmetal_runtime::compat::Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
        let logits = model.forward(&input_ids, None).unwrap();

        assert_eq!(logits.shape(), &[1, 4, 1000]);
    }
}
