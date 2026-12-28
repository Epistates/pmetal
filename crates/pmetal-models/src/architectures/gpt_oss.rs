//! GPT-OSS model architecture (OpenAI's first open-weight models).
//!
//! Implements GPT-OSS with:
//! - Mixture of Experts (MoE) with a biased top-4 router (softmax over the
//!   chosen logits)
//! - Alternating sliding window (128) and full attention patterns
//! - SwiGLU activation with clamping (limit=7.0)
//! - Grouped Multi-Query Attention (GQA, group size 8)
//! - YaRN RoPE scaling for 128K context
//! - MXFP4 quantization support for MoE weights
//! - Per-expert bias in MoE GEMMs
//!
//! ## Model Variants
//!
//! | Model | Total Params | Active Params | Layers | Experts |
//! |-------|-------------|---------------|--------|---------|
//! | gpt-oss-20b | 21B | 3.6B | 24 | 32 |
//! | gpt-oss-120b | 117B | 5.1B | 36 | 128 |
//!
//! ## Key Features
//!
//! - Configurable reasoning effort (low/medium/high)
//! - Tool use optimization
//! - Apache 2.0 license
use pmetal_runtime::compat::{Array, Exception, ModuleParametersExt, Param, nn, ops};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;

use crate::checkpointing::checkpointed_layer;
use crate::common::windowed_mask;
use crate::fp8_utils::dequantize_fp8_weight_for_compute;
use pmetal_native_models::gpt_oss_native::{GptOssExperts, glu, route_logits};
use pmetal_runtime::native_weight::LayerWeight;

/// gpt-oss's GLU slope, `gate · σ(1.702 · gate)`.
const SWIGLU_ALPHA: f32 = 1.702;
use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::nn::{
    AttentionMaskType, FusedAttentionConfig,
    rope::{RopePositions, rope_embedding},
    sink_sdpa,
};
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

/// Attention layer type for GPT-OSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AttentionType {
    /// Sliding window attention (128 tokens).
    SlidingAttention,
    /// Full context attention.
    #[default]
    FullAttention,
}

/// GPT-OSS model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GptOssConfig {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Intermediate size for MLP.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of hidden layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of key-value heads (for GQA).
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: i32,
    /// Head dimension.
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// Initial context length before extension.
    #[serde(default = "default_initial_context_length")]
    pub initial_context_length: i32,
    /// RMS normalization epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// RoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    /// Whether to use attention bias.
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    /// Attention dropout rate.
    #[serde(default)]
    pub attention_dropout: f32,
    /// Tie word embeddings.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Number of local experts.
    #[serde(default = "default_num_local_experts")]
    pub num_local_experts: i32,
    /// Number of experts per token (top-k).
    #[serde(default = "default_experts_per_token")]
    pub experts_per_token: i32,
    /// Also available as num_experts_per_tok for compatibility.
    #[serde(default)]
    pub num_experts_per_tok: Option<i32>,
    /// Router auxiliary loss coefficient.
    #[serde(default = "default_router_aux_loss_coef")]
    pub router_aux_loss_coef: f32,
    /// Output router logits.
    #[serde(default)]
    pub output_router_logits: bool,
    /// Sliding window size.
    #[serde(default = "default_sliding_window")]
    pub sliding_window: i32,
    /// Layer types (alternating sliding_attention and full_attention).
    #[serde(default)]
    pub layer_types: Vec<AttentionType>,
    /// SwiGLU activation limit (clamp value).
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    /// Hidden activation function.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// End of sequence token ID.
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: i32,
    /// Pad token ID.
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: i32,
}

/// RoPE scaling configuration (YaRN).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeScalingConfig {
    /// Scaling type (typically "yarn").
    pub rope_type: String,
    /// Scaling factor.
    #[serde(default = "default_rope_factor")]
    pub factor: f32,
    /// Original max position embeddings.
    #[serde(default = "default_original_max_position")]
    pub original_max_position_embeddings: i32,
    /// Beta fast for YaRN.
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f32,
    /// Beta slow for YaRN.
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f32,
    /// Whether YaRN's correction range is rounded to whole frequencies.
    /// gpt-oss ships `false`; absent means transformers' default, `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncate: Option<bool>,
}

// Default functions
fn default_model_type() -> String {
    "gpt_oss".to_string()
}
fn default_vocab_size() -> i32 {
    201088
}
fn default_hidden_size() -> i32 {
    2880
}
fn default_intermediate_size() -> i32 {
    2880
}
fn default_num_hidden_layers() -> i32 {
    24
}
fn default_num_attention_heads() -> i32 {
    64
}
fn default_num_key_value_heads() -> i32 {
    8
}
fn default_head_dim() -> i32 {
    64
}
fn default_max_position_embeddings() -> i32 {
    131072
}
fn default_initial_context_length() -> i32 {
    4096
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    150000.0
}
fn default_true() -> bool {
    true
}
fn default_num_local_experts() -> i32 {
    32
}
fn default_experts_per_token() -> i32 {
    4
}
fn default_router_aux_loss_coef() -> f32 {
    0.9
}
fn default_sliding_window() -> i32 {
    128
}
fn default_swiglu_limit() -> f32 {
    7.0
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_eos_token_id() -> i32 {
    200002
}
fn default_pad_token_id() -> i32 {
    199999
}
fn default_rope_factor() -> f32 {
    32.0
}
fn default_original_max_position() -> i32 {
    4096
}
fn default_beta_fast() -> f32 {
    32.0
}
fn default_beta_slow() -> f32 {
    1.0
}

impl GptOssConfig {
    /// Get the number of experts per token.
    pub fn num_experts_per_tok(&self) -> i32 {
        self.num_experts_per_tok.unwrap_or(self.experts_per_token)
    }

    /// Get the attention type for a given layer.
    pub fn attention_type_at(&self, layer_idx: usize) -> AttentionType {
        if !self.layer_types.is_empty() && layer_idx < self.layer_types.len() {
            self.layer_types[layer_idx]
        } else {
            // Default: alternate sliding and full
            if layer_idx % 2 == 0 {
                AttentionType::SlidingAttention
            } else {
                AttentionType::FullAttention
            }
        }
    }

    /// Get YaRN RoPE factor if configured.
    pub fn rope_factor(&self) -> f32 {
        self.rope_scaling.as_ref().map(|s| s.factor).unwrap_or(1.0)
    }

    /// The rotary embedding `rope_scaling` describes: YaRN with gpt-oss's
    /// `truncate: false` and the attention factor `0.1 ln(factor) + 1` on q
    /// and k. A config with no rope dict at all gets the one transformers'
    /// `GptOssConfig` fills in (YaRN, factor 32 over 4096, `truncate: false`);
    /// an unknown `rope_type` is an error naming it.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        let rope_scaling = match &self.rope_scaling {
            Some(rs) => serde_json::to_value(rs)
                .map_err(|e| Exception::custom(format!("gpt_oss rope_scaling: {e}")))?,
            None => pmetal_native_models::gpt_oss_native::default_rope_scaling(),
        };
        crate::common::rotary_embedding(
            &self.model_type,
            self.head_dim,
            RopeConfig {
                rope_scaling: Some(&rope_scaling),
                rope_theta: Some(self.rope_theta as f64),
                max_position_embeddings: Some(self.max_position_embeddings as f64),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }

    /// Get the effective max position embeddings considering RoPE scaling.
    pub fn effective_max_position(&self) -> i32 {
        let base = self
            .rope_scaling
            .as_ref()
            .map(|s| s.original_max_position_embeddings)
            .unwrap_or(self.initial_context_length);
        (base as f32 * self.rope_factor()) as i32
    }

    /// Create config for GPT-OSS-20B.
    pub fn gpt_oss_20b() -> Self {
        Self {
            model_type: "gpt_oss".to_string(),
            vocab_size: 201088,
            hidden_size: 2880,
            intermediate_size: 2880,
            num_hidden_layers: 24,
            num_attention_heads: 64,
            num_key_value_heads: 8,
            head_dim: 64,
            max_position_embeddings: 131072,
            initial_context_length: 4096,
            rms_norm_eps: 1e-5,
            rope_theta: 150000.0,
            rope_scaling: Some(RopeScalingConfig {
                rope_type: "yarn".to_string(),
                factor: 32.0,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                truncate: Some(false),
            }),
            attention_bias: true,
            attention_dropout: 0.0,
            tie_word_embeddings: false,
            num_local_experts: 32,
            experts_per_token: 4,
            num_experts_per_tok: Some(4),
            router_aux_loss_coef: 0.9,
            output_router_logits: false,
            sliding_window: 128,
            layer_types: vec![], // Will alternate by default
            swiglu_limit: 7.0,
            hidden_act: "silu".to_string(),
            eos_token_id: 200002,
            pad_token_id: 199999,
        }
    }

    /// Create config for GPT-OSS-120B.
    pub fn gpt_oss_120b() -> Self {
        let mut config = Self::gpt_oss_20b();
        config.num_hidden_layers = 36;
        config.num_local_experts = 128;
        config
    }
}

impl Default for GptOssConfig {
    fn default() -> Self {
        Self::gpt_oss_20b()
    }
}

/// GPT-OSS attention with alternating sliding/full patterns and GQA.
#[derive(Debug, Clone)]
pub struct GptOssAttention {
    /// Number of attention heads.
    n_heads: i32,
    /// Number of KV heads.
    n_kv_heads: i32,
    /// Head dimension.
    head_dim: i32,
    /// Attention scale.
    scale: f32,
    /// Sliding window size (for sliding attention layers).
    sliding_window: i32,
    /// Attention type for this layer.
    attention_type: AttentionType,
    /// Query projection.
    pub q_proj: nn::Linear,
    /// Key projection.
    pub k_proj: nn::Linear,
    /// Value projection.
    pub v_proj: nn::Linear,
    /// Output projection.
    pub o_proj: nn::Linear,
    /// Per-head attention sink logits `[n_heads]`. Each joins its head's softmax
    /// denominator as a valueless virtual key (GPT-OSS); loaded from the
    /// checkpoint's `self_attn.sinks`, zero-initialised otherwise.
    pub sinks: Param<Array>,
    /// The rotary embedding (YaRN on every released gpt-oss).
    rotary: RotaryEmbedding,
}
impl_module_params!(GptOssAttention; q_proj, k_proj, v_proj, o_proj, sinks);

impl GptOssAttention {
    /// Create a new attention layer.
    pub fn new(config: GptOssConfig, layer_idx: usize) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let hidden_size = config.hidden_size;
        let scale = (head_dim as f32).powf(-0.5);
        let attention_type = config.attention_type_at(layer_idx);
        let rotary = config.rotary()?;

        // GPT-OSS uses attention bias
        let use_bias = config.attention_bias;

        let q_proj = nn::LinearBuilder::new(hidden_size, n_heads * head_dim)
            .bias(use_bias)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
            .bias(use_bias)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden_size, n_kv_heads * head_dim)
            .bias(use_bias)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden_size)
            .bias(use_bias)
            .build()?;

        Ok(Self {
            sliding_window: config.sliding_window,
            attention_type,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            sinks: Param::new(Array::zeros_f32(&[n_heads])),
            rotary,
        })
    }

    /// Forward pass through attention.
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

        // Project Q, K, V
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        // Reshape to [batch, seq, heads, head_dim]
        let q = q.reshape(&[batch, seq_len, self.n_heads, self.head_dim]);
        let k = k.reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim]);
        let v = v.reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim]);

        // Transpose to [batch, heads, seq, head_dim]
        let q = q.transpose_axes(&[0, 2, 1, 3]);
        let k = k.transpose_axes(&[0, 2, 1, 3]);
        let v = v.transpose_axes(&[0, 2, 1, 3]);

        // RoPE: YaRN's frequencies and attention factor (real gpt-oss is
        // factor 32, `truncate: false`), split-half.
        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, layer)| c.rope_offset_for(*layer)),
        );
        let q = rope_embedding(&q, rope_positions, &self.rotary);
        let k = rope_embedding(&k, rope_positions, &self.rotary);

        // Configure attention based on layer type
        let mask_type = match self.attention_type {
            AttentionType::SlidingAttention => {
                AttentionMaskType::SlidingWindow(self.sliding_window)
            }
            AttentionType::FullAttention => {
                if mask.is_some() {
                    AttentionMaskType::None
                } else {
                    AttentionMaskType::Causal
                }
            }
        };

        let attn_config = FusedAttentionConfig::new(self.n_heads, self.n_kv_heads, self.head_dim)
            .with_scale(self.scale)
            .with_mask_type(mask_type);

        // Update cache if provided.
        let (k, v) = if let Some((cache, layer_idx)) = cache {
            cache.update_and_fetch(layer_idx, &k, &v)?
        } else {
            (k, v)
        };

        // A caller's mask (packed sequences' block-diagonal one) says which
        // sequence a token belongs to, not how far back a sliding layer reaches.
        let window = matches!(self.attention_type, AttentionType::SlidingAttention)
            .then_some(self.sliding_window);
        let windowed = windowed_mask(mask, window, seq_len, k.dim(2))?;
        let mask = windowed.as_ref().or(mask);

        // GPT-OSS attention has learned per-head sinks, which the fused/
        // TurboQuant SDPA kernels can't express — always take the sink-aware
        // eager path so the softmax denominator stays correct.
        let output = sink_sdpa(&q, &k, &v, &attn_config, mask, self.sinks.as_ref())?;

        // Transpose back and project
        let output = output.transpose_axes(&[0, 2, 1, 3]);
        let output = output.reshape(&[batch, seq_len, self.n_heads * self.head_dim]);

        Ok(self.o_proj.forward(&output))
    }
}

/// SwiGLU MLP with clamping for GPT-OSS.
#[derive(Debug, Clone)]
pub struct GptOssMLP {
    /// SwiGLU limit (clamp value).
    swiglu_limit: f32,
    /// Gate projection.
    pub gate_proj: nn::Linear,
    /// Up projection.
    pub up_proj: nn::Linear,
    /// Down projection.
    pub down_proj: nn::Linear,
}
impl_module_params!(GptOssMLP; gate_proj, up_proj, down_proj);

impl GptOssMLP {
    /// Create a new MLP.
    pub fn new(
        hidden_size: i32,
        intermediate_size: i32,
        swiglu_limit: f32,
    ) -> Result<Self, Exception> {
        // GPT-OSS uses bias in MLP
        let gate_proj = nn::LinearBuilder::new(hidden_size, intermediate_size)
            .bias(true)
            .build()?;
        let up_proj = nn::LinearBuilder::new(hidden_size, intermediate_size)
            .bias(true)
            .build()?;
        let down_proj = nn::LinearBuilder::new(intermediate_size, hidden_size)
            .bias(true)
            .build()?;

        Ok(Self {
            swiglu_limit,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Forward pass through MLP with SwiGLU and clamping.
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);

        let clamped = clamp_swiglu_hidden(&gate, &up, self.swiglu_limit)?;

        Ok(self.down_proj.forward(&clamped))
    }
}

/// GPT-OSS clamped SwiGLU — matches HF `modeling_gpt_oss`.
///
/// ```text
///   x_glu    = clip(gate, max=limit)              // gate: upper clamp only
///   x_linear = clip(up,  -limit, limit)           // up:   symmetric clamp
///   out      = (x_glu * sigmoid(alpha * x_glu)) * (x_linear + 1)
/// ```
///
/// where `alpha = 1.702` makes `x*sigmoid(1.702*x)` a QuickGELU approximation,
/// and the `+1` on the up branch is the identity-shift the model trains
/// deviations against. The clamps bound the two *inputs* (asymmetrically), not
/// the product — this keeps activations in range for MXFP4 inference.
///
/// The one implementation is [`glu`], the native engine's.
fn clamp_swiglu_hidden(gate: &Array, up: &Array, limit: f32) -> Result<Array, Exception> {
    Ok(glu(gate, up, SWIGLU_ALPHA, limit))
}

/// GPT-OSS expert MLP with bias and SwiGLU clamping.
#[derive(Debug, Clone)]
pub struct GptOssMoEExpert {
    /// SwiGLU limit (clamp value).
    swiglu_limit: f32,
    /// Gate projection.
    pub gate_proj: nn::Linear,
    /// Up projection.
    pub up_proj: nn::Linear,
    /// Down projection.
    pub down_proj: nn::Linear,
}
impl_module_params!(GptOssMoEExpert; gate_proj, up_proj, down_proj);

impl GptOssMoEExpert {
    /// Create a new expert.
    pub fn new(
        hidden_size: i32,
        intermediate_size: i32,
        swiglu_limit: f32,
    ) -> Result<Self, Exception> {
        Ok(Self {
            swiglu_limit,
            gate_proj: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(true)
                .build()?,
            up_proj: nn::LinearBuilder::new(hidden_size, intermediate_size)
                .bias(true)
                .build()?,
            down_proj: nn::LinearBuilder::new(intermediate_size, hidden_size)
                .bias(true)
                .build()?,
        })
    }

    /// Forward pass through a single expert.
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let clamped = clamp_swiglu_hidden(&gate, &up, self.swiglu_limit)?;
        Ok(self.down_proj.forward(&clamped))
    }
}

/// The per-expert weights and biases of a [`GptOssMoE`] stacked over a leading
/// expert axis, as the gather matmuls read them, and the identity of every
/// handle they were built from (a replaced weight makes them stale).
#[derive(Debug, Clone)]
struct StackedExperts {
    experts: GptOssExperts,
    signature: Vec<usize>,
}

/// GPT-OSS MoE block: a biased top-k router with a softmax over the chosen
/// logits, and clamped-GLU experts with biases.
#[derive(Debug, Clone)]
pub struct GptOssMoE {
    /// Top-k experts per token.
    top_k: usize,
    /// Router auxiliary loss coefficient.
    router_aux_loss_coef: f32,
    /// Gate projection (routes to experts).
    gate: nn::Linear,
    /// Expert MLPs.
    experts: Vec<GptOssMoEExpert>,
    /// SwiGLU limit for clamping.
    swiglu_limit: f32,
    /// `experts` stacked, built on first use and rebuilt when a weight is
    /// replaced.
    stacked: Option<StackedExperts>,
    /// The experts as a checkpoint ships them fused (the release's MXFP4,
    /// kept packed, or transformers' dense `gate_up_proj`), frozen, in place
    /// of `experts`. See [`GptOssMoE::set_fused_experts`].
    fused: Option<GptOssExperts>,
}
impl_module_params!(GptOssMoE; gate, experts);

impl GptOssMoE {
    /// Create a new MoE block.
    pub fn new(
        hidden_size: i32,
        intermediate_size: i32,
        num_experts: i32,
        experts_per_token: i32,
        swiglu_limit: f32,
        router_aux_loss_coef: f32,
    ) -> Result<Self, Exception> {
        // GPT-OSS router carries a bias (HF `GptOssTopKRouter`): top-k is
        // taken over `logits + bias`.
        let gate = nn::LinearBuilder::new(hidden_size, num_experts)
            .bias(true)
            .build()?;
        let experts = (0..num_experts as usize)
            .map(|_| GptOssMoEExpert::new(hidden_size, intermediate_size, swiglu_limit))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            top_k: experts_per_token as usize,
            router_aux_loss_coef,
            gate,
            experts,
            swiglu_limit,
            stacked: None,
            fused: None,
        })
    }

    /// Run the experts a checkpoint ships fused, the way both engines read
    /// them ([`GptOssExperts::from_checkpoint`]), in place of the per-expert
    /// `Linear`s, which are dropped. The release's MXFP4 experts stay packed.
    /// They are frozen (not parameters), and a loss's gradient passes through
    /// them to everything below.
    pub fn set_fused_experts(&mut self, experts: GptOssExperts) {
        self.experts.clear();
        self.stacked = None;
        self.fused = Some(experts);
    }

    /// The fused experts, when [`Self::set_fused_experts`] installed them.
    pub fn fused_experts(&self) -> Option<&GptOssExperts> {
        self.fused.as_ref()
    }

    fn current_signature(&self) -> Vec<usize> {
        // Use `Array::id()` (MLX array_desc pointer) as a stable change-
        // detection key. It is valid on unevaluated lazy arrays, unlike
        // `data_ptr()` which segfaults when the buffer has not been
        // materialised.
        let bias_id = |linear: &nn::Linear| {
            linear
                .bias
                .as_ref()
                .as_ref()
                .map(|bias| bias.id())
                .unwrap_or(0)
        };
        let mut signature = Vec::with_capacity(self.experts.len() * 6);
        for expert in &self.experts {
            for linear in [&expert.gate_proj, &expert.up_proj, &expert.down_proj] {
                signature.push(linear.weight.as_ref().id());
                signature.push(bias_id(linear));
            }
        }
        signature
    }

    /// The per-expert `Linear`s as one [`GptOssExperts`]: weights transposed
    /// to `[E, in, out]`, biases `[E, out]` (zero where an expert has none).
    fn stack_expert_weights(&self) -> Result<GptOssExperts, Exception> {
        let weights = |linear: fn(&GptOssMoEExpert) -> &nn::Linear| -> Result<Array, Exception> {
            let transposed = self
                .experts
                .iter()
                .map(|expert| {
                    dequantize_fp8_weight_for_compute(linear(expert).weight.as_ref()).map(|w| w.t())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ops::stack_axis(&transposed, 0))
        };
        let biases = |linear: fn(&GptOssMoEExpert) -> &nn::Linear| -> Array {
            let per_expert: Vec<Array> = self
                .experts
                .iter()
                .map(|expert| {
                    let linear = linear(expert);
                    linear
                        .bias
                        .as_ref()
                        .map(|b| b.as_ref().clone())
                        .unwrap_or_else(|| Array::zeros_f32(&[linear.weight.as_ref().dim(0)]))
                })
                .collect();
            ops::stack_axis(&per_expert, 0)
        };
        Ok(GptOssExperts {
            gate: LayerWeight::Dense(weights(|e| &e.gate_proj)?),
            up: LayerWeight::Dense(weights(|e| &e.up_proj)?),
            down: LayerWeight::Dense(weights(|e| &e.down_proj)?),
            gate_bias: biases(|e| &e.gate_proj),
            up_bias: biases(|e| &e.up_proj),
            down_bias: biases(|e| &e.down_proj),
        })
    }

    fn needs_direct_dispatch(&self) -> bool {
        self.fused.is_none()
            && (pmetal_runtime::nn::training::is_training()
                || self.experts.iter().any(|e| {
                    [&e.gate_proj, &e.up_proj, &e.down_proj]
                        .iter()
                        .any(|l| l.adapter.is_some() || l.quant.is_some() || l.qat.is_some())
                }))
    }

    fn ensure_stacked(&mut self) -> Result<(), Exception> {
        if self.needs_direct_dispatch() {
            return Ok(());
        }
        let signature = self.current_signature();
        let needs_refresh = self
            .stacked
            .as_ref()
            .is_none_or(|stacked| stacked.signature != signature);

        if needs_refresh {
            let experts = self.stack_expert_weights()?;
            for weight in [&experts.gate, &experts.up, &experts.down] {
                if let LayerWeight::Dense(w) = weight {
                    w.eval();
                }
            }
            for bias in [&experts.gate_bias, &experts.up_bias, &experts.down_bias] {
                bias.eval();
            }
            self.stacked = Some(StackedExperts { experts, signature });
        }

        Ok(())
    }

    /// Eagerly build or refresh the stacked expert cache.
    pub fn init_stacked_moe(&mut self) -> Result<(), Exception> {
        if self.fused.is_some() {
            return Ok(());
        }
        self.ensure_stacked()
    }

    /// Whether the experts run from packed weights (the release's MXFP4, or an
    /// MLX-quantized checkpoint's).
    pub fn experts_packed(&self) -> bool {
        self.fused.as_ref().is_some_and(GptOssExperts::is_packed)
    }

    /// Whether the stacked expert cache is populated.
    pub fn has_stacked_moe(&self) -> bool {
        self.stacked.is_some()
    }

    /// The router: top-k over `gate(x)` (with its bias) and a softmax over the
    /// chosen logits, [`route_logits`], the native engine's.
    fn route_topk(&self, hidden_flat: &Array) -> (Array, Array) {
        route_logits(&self.gate.forward(hidden_flat), self.top_k as i32)
    }

    /// Adapter-aware, quantized-safe, and autograd-safe per-expert dispatch.
    ///
    /// Routes through `nn::Linear::forward` on each active expert so LoRA/DoRA
    /// adapters, QLoRA quantized weights, QAT fake-quant, and full fine-tuning
    /// gradients are never bypassed by raw `linear.weight.as_ref()` stacking.
    /// Router weights stay differentiable MLX arrays (only integer indices are
    /// read to group active tokens per expert).
    fn forward_per_expert(&mut self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let batch_seq: i32 = shape[..shape.len() - 1].iter().product();
        let hidden_size = shape[shape.len() - 1];
        let hidden_flat = x.reshape(&[batch_seq, hidden_size]);
        let (top_indices, normalized_weights) = self.route_topk(&hidden_flat);
        let weights_flat = normalized_weights
            .as_dtype(hidden_flat.dtype().as_i32())
            .reshape(&[-1]);

        top_indices.eval();
        let expert_indices: Vec<i32> = top_indices.as_slice().to_vec();
        let mut assignments: Vec<Vec<(i32, i32)>> = vec![Vec::new(); self.experts.len()];
        for token_idx in 0..batch_seq as usize {
            for slot in 0..self.top_k {
                let flat_idx = token_idx * self.top_k + slot;
                let expert_id = expert_indices[flat_idx] as usize;
                if expert_id < self.experts.len() {
                    assignments[expert_id].push((token_idx as i32, flat_idx as i32));
                }
            }
        }

        let mut output = pmetal_runtime::compat::ops::zeros_dtype(
            &[batch_seq, hidden_size],
            hidden_flat.dtype(),
        );
        for (expert_idx, expert_assignments) in assignments.iter().enumerate() {
            if expert_assignments.is_empty() {
                continue;
            }
            let token_indices: Vec<i32> = expert_assignments.iter().map(|&(t, _)| t).collect();
            let slot_indices: Vec<i32> = expert_assignments.iter().map(|&(_, s)| s).collect();

            let idx_array = Array::from_slice(&token_indices, &[token_indices.len() as i32]);
            let slot_array = Array::from_slice(&slot_indices, &[slot_indices.len() as i32]);
            let expert_input = hidden_flat.take_axis(&idx_array, 0);
            let weight_array = weights_flat
                .take_axis(&slot_array, 0)
                .reshape(&[token_indices.len() as i32, 1]);
            let expert_out = self.experts[expert_idx].forward(&expert_input)?;
            let weighted = expert_out.multiply(&weight_array);
            let updates = weighted.reshape(&[token_indices.len() as i32, 1, hidden_size]);
            output = pmetal_runtime::compat::indexing::scatter_add_single(
                &output, &idx_array, &updates, 0,
            );
        }

        let mut output_shape = shape;
        let last_dim = output_shape.len() - 1;
        output_shape[last_dim] = hidden_size;
        Ok(output.reshape(&output_shape))
    }

    #[cfg(test)]
    fn forward_reference(&mut self, x: &Array) -> Result<Array, Exception> {
        self.forward_per_expert(x)
    }

    /// Forward pass through MoE.
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let _ = self.router_aux_loss_coef;
        if self.needs_direct_dispatch() {
            return self.forward_per_expert(x);
        }
        if self.fused.is_none() {
            self.ensure_stacked()?;
        }
        let experts = match (&self.fused, &self.stacked) {
            (Some(fused), _) => fused,
            (None, Some(stacked)) => &stacked.experts,
            (None, None) => return self.forward_per_expert(x),
        };

        let shape = x.shape().to_vec();
        let hidden_size = shape[shape.len() - 1];
        let hidden_flat = x.reshape(&[-1, hidden_size]);
        let (top_indices, weights) = self.route_topk(&hidden_flat);
        let out = experts.forward(
            &hidden_flat,
            &top_indices,
            &weights.as_dtype(hidden_flat.dtype().as_i32()),
            SWIGLU_ALPHA,
            self.swiglu_limit,
        );
        pmetal_runtime::check_unobserved_error()
            .map_err(|e| Exception::custom(format!("gpt_oss: experts: {e}")))?;
        Ok(out.reshape(&shape))
    }
}

impl crate::decoder_layer::MlpModule for GptOssMoE {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        GptOssMoE::forward(self, x)
    }
}

/// GPT-OSS decoder layer.
#[derive(Debug, Clone)]
pub struct GptOssDecoderLayer {
    /// Self-attention.
    pub self_attn: GptOssAttention,
    /// MoE or dense MLP.
    pub mlp: GptOssMoE,
    /// Input layer norm.
    pub input_layernorm: nn::RmsNorm,
    /// Post-attention layer norm.
    pub post_attention_layernorm: nn::RmsNorm,
}
impl_module_params!(GptOssDecoderLayer; self_attn, mlp, input_layernorm, post_attention_layernorm);

impl GptOssDecoderLayer {
    /// Create a new decoder layer.
    pub fn new(config: GptOssConfig, layer_idx: usize) -> Result<Self, Exception> {
        let self_attn = GptOssAttention::new(config.clone(), layer_idx)?;

        let mlp = GptOssMoE::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok(),
            config.swiglu_limit,
            config.router_aux_loss_coef,
        )?;

        let input_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let post_attention_layernorm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    /// Forward pass through decoder layer.
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        // Pre-norm attention
        let residual = x;
        let hidden = self.input_layernorm.forward(x);
        let hidden = self.self_attn.forward(&hidden, mask, cache, positions)?;
        let hidden = residual.add(&hidden);

        // Pre-norm MLP
        let residual = &hidden;
        let hidden = self.post_attention_layernorm.forward(&hidden);
        let hidden = self.mlp.forward(&hidden)?;
        Ok(residual.add(&hidden))
    }

    /// Eagerly build the stacked expert cache for this layer's MoE block.
    pub fn init_stacked_moe(&mut self) -> Result<(), Exception> {
        self.mlp.init_stacked_moe()
    }
}

/// GPT-OSS model.
#[derive(Debug, Clone)]
pub struct GptOssModel {
    /// Configuration.
    config: GptOssConfig,
    /// Token embeddings.
    pub embed_tokens: nn::Embedding,
    /// Decoder layers.
    pub layers: Vec<GptOssDecoderLayer>,
    /// Final layer norm.
    pub norm: nn::RmsNorm,
    /// Recompute each layer's activations during the backward pass instead of
    /// holding them. Training only; see `crate::checkpointing`.
    pub grad_checkpoint: bool,
}
impl_module_params!(GptOssModel; embed_tokens, layers, norm);

impl GptOssModel {
    /// Create a new GPT-OSS model.
    pub fn new(config: GptOssConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;

        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| GptOssDecoderLayer::new(config.clone(), i))
            .collect::<Result<Vec<_>, _>>()?;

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

    /// Forward pass through the model.
    pub fn forward(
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
    /// speculative decoding.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut pmetal_cache::speculative::SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden = self.embed_tokens.forward(input_ids);

        match cache {
            Some(cache) => {
                for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                    hidden = layer.forward(&hidden, mask, Some((cache, layer_idx)), positions)?;
                    if let Some(buf) = capture.as_deref_mut()
                        && buf.wants_hidden_for(layer_idx)
                    {
                        buf.record_hidden(layer_idx, hidden.clone());
                    }
                }
            }
            None => {
                // Hoisted: the loop below borrows `self.layers` mutably.
                let grad_checkpoint = self.grad_checkpoint;
                for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                    hidden = if grad_checkpoint {
                        checkpointed_layer(
                            layer,
                            &hidden,
                            mask,
                            positions,
                            |layer, h, mask, positions| layer.forward(h, mask, None, positions),
                        )?
                    } else {
                        layer.forward(&hidden, mask, None, positions)?
                    };
                    if let Some(buf) = capture.as_deref_mut()
                        && buf.wants_hidden_for(layer_idx)
                    {
                        buf.record_hidden(layer_idx, hidden.clone());
                    }
                }
            }
        }

        Ok(self.norm.forward(&hidden))
    }

    /// Eagerly build stacked expert caches for all decoder layers.
    pub fn init_stacked_moe(&mut self) -> Result<(), Exception> {
        for layer in &mut self.layers {
            layer.init_stacked_moe()?;
        }
        Ok(())
    }

    /// Get the configuration.
    pub fn config(&self) -> &GptOssConfig {
        &self.config
    }
}

/// A layer's experts from the layout MLX conversions ship: one stacked tensor
/// per projection under `prefix` (`gate_proj.weight`, ...), each with its bias.
/// A projection `packed` holds stays packed; one too narrow for a quantization
/// group is dense beside the others.
fn stacked_experts(
    raw: &mut std::collections::HashMap<String, Array>,
    packed: &mut crate::loader::PackedLinears,
    prefix: &str,
) -> Result<GptOssExperts, Exception> {
    let missing = |key: &str| Exception::custom(format!("gpt_oss: missing weight key: {key}"));
    let mut projection = |name: &str| -> Result<LayerWeight, Exception> {
        let module = format!("{prefix}.{name}_proj");
        if let Some(words) = packed.take(&module) {
            return Ok(words.into_layer_weight());
        }
        let key = format!("{module}.weight");
        let weight = raw.remove(&key).ok_or_else(|| missing(&key))?;
        Ok(LayerWeight::Dense(weight.transpose_axes(&[0, 2, 1])))
    };
    let (gate, up, down) = (projection("gate")?, projection("up")?, projection("down")?);
    let mut bias = |name: &str| {
        let key = format!("{prefix}.{name}_proj.bias");
        raw.remove(&key).ok_or_else(|| missing(&key))
    };
    Ok(GptOssExperts {
        gate,
        up,
        down,
        gate_bias: bias("gate")?,
        up_bias: bias("up")?,
        down_bias: bias("down")?,
    })
}

/// GPT-OSS for causal language modeling.
#[derive(Debug, Clone)]
pub struct GptOssForCausalLM {
    /// Base model.
    pub model: GptOssModel,
    /// Language model head; `None` when `tie_word_embeddings` ties it to the
    /// token embedding.
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(GptOssForCausalLM; model, lm_head);

impl GptOssForCausalLM {
    /// Create a new GPT-OSS for causal LM.
    pub fn new(config: GptOssConfig) -> Result<Self, Exception> {
        let model = GptOssModel::new(config.clone())?;

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                nn::LinearBuilder::new(config.hidden_size, config.vocab_size)
                    .bias(false)
                    .build()?,
            )
        };

        Ok(Self { model, lm_head })
    }

    /// Project hidden states to vocabulary logits, through the LM head when
    /// the checkpoint has one and the tied embedding otherwise.
    pub fn lm_head_forward(&self, hidden: &Array) -> Array {
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(hidden),
            None => self.model.embed_tokens.as_linear(hidden),
        }
    }

    /// Forward pass returning logits, with an optional KV cache.
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward(input_ids, mask, cache)?;
        Ok(self.lm_head_forward(&hidden))
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning the last
    /// position's logits, `[B, 1, vocab]`: the LM head runs on one hidden state
    /// per sequence instead of every prompt token's, for a caller that samples
    /// from the last position alone (a prefill, a decode step).
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward(input_ids, mask, cache)?;
        Ok(self.lm_head_forward(&last_token_hidden(&hidden)))
    }

    /// [`forward_with_cache`](Self::forward_with_cache) under the name the
    /// cacheless callers know it by.
    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, cache)
    }

    /// Forward pass with one rotary position per token; see
    /// [`GptOssModel::forward_with_positions`].
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        Ok(self.lm_head_forward(&hidden))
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
        let hidden =
            self.model
                .forward_with_capture(input_ids, mask, cache, None, Some(capture))?;
        Ok(self.lm_head_forward(&hidden))
    }

    /// Eagerly build stacked expert caches for all MoE layers.
    pub fn init_stacked_moe(&mut self) -> Result<(), Exception> {
        self.model.init_stacked_moe()
    }

    /// Load a checkpoint whose experts are fused as transformers and the
    /// release store them (`mlp.experts.gate_up_proj[_blocks]`), returning
    /// `false`, with nothing loaded, when the experts are per-expert `Linear`s.
    ///
    /// The experts go to [`GptOssMoE::set_fused_experts`], read the way the
    /// native engine reads them (the release's MXFP4 stays packed); the
    /// router's `mlp.router.*` loads into `mlp.gate`, everything else by
    /// name. A tensor nothing reads is an error naming it.
    pub fn load_fused_checkpoint(
        &mut self,
        model_dir: &std::path::Path,
    ) -> Result<bool, Exception> {
        self.load_fused_checkpoint_with(model_dir, false)
    }

    /// [`load_fused_checkpoint`](Self::load_fused_checkpoint), which also reads
    /// the layout MLX conversions ship: the experts stacked one tensor per
    /// projection (`mlp.experts.{gate,up,down}_proj.weight` and their
    /// biases), dense or quantized.
    ///
    /// With `keep_quantized`, an MLX-quantized checkpoint's experts, projections
    /// and embedding table stay packed; otherwise they are unpacked to dense.
    pub fn load_fused_checkpoint_with(
        &mut self,
        model_dir: &std::path::Path,
        keep_quantized: bool,
    ) -> Result<bool, Exception> {
        use crate::loader::PackedLinears;
        use pmetal_runtime::native_loader::{discover_safetensors_shards, load_shards_into_map};
        let shards = discover_safetensors_shards(model_dir).map_err(Exception::from)?;
        let mut raw = load_shards_into_map(&shards, model_dir).map_err(Exception::from)?;
        let fused = raw.keys().any(|k| k.contains(".mlp.experts.gate_up_proj"));
        let stacked = raw
            .keys()
            .any(|k| k.contains(".mlp.experts.gate_proj.") && !k.contains(".mlp.experts.0."));
        if !fused && !stacked {
            return Ok(false);
        }

        // An MLX-quantized checkpoint: the packed modules come out first (the
        // router under its checkpoint name, `mlp.router`), and what is left
        // is unpacked to dense.
        let mut packed = PackedLinears::default();
        if raw.keys().any(|k| k.ends_with(".scales")) {
            if keep_quantized {
                let mut paths = crate::loader::packable_paths(self);
                let routers: Vec<String> = paths
                    .iter()
                    .filter_map(|p| p.strip_suffix(".mlp.gate"))
                    .map(|layer| format!("{layer}.mlp.router"))
                    .collect();
                paths.extend(routers);
                for layer in 0..self.model.layers.len() {
                    for projection in ["gate_proj", "up_proj", "down_proj"] {
                        paths.push(format!("model.layers.{layer}.mlp.experts.{projection}"));
                    }
                }
                packed = crate::loader::lift_packed_mlx(&mut raw, model_dir, &paths)
                    .map_err(|e| Exception::custom(e.to_string()))?;
            }
            let unpacked = crate::loader::unpack_mlx_quantized_weights(model_dir, &mut raw)
                .map_err(|e| Exception::custom(e.to_string()))?;
            if keep_quantized {
                crate::loader::report_unpacked(&unpacked);
            }
        }

        let zero = Array::from_f32(0.0);
        for (i, layer) in self.model.layers.iter_mut().enumerate() {
            let prefix = format!("model.layers.{i}.mlp.experts");
            let experts = if stacked {
                stacked_experts(&mut raw, &mut packed, &prefix)?
            } else {
                GptOssExperts::from_checkpoint(&raw, &prefix).map_err(Exception::from)?
            }
            .copy_fresh(&zero);
            raw.retain(|k, _| !k.starts_with(&format!("{prefix}.")));
            layer.mlp.set_fused_experts(experts);
        }
        if self.model.config.tie_word_embeddings {
            raw.remove("lm_head.weight");
        }
        let mut params = self.flatten_params_mut();
        let mut unread = Vec::new();
        for (key, value) in raw {
            let key = key.replace(".mlp.router.", ".mlp.gate.");
            match params.get_mut(key.as_str()) {
                Some(param) => **param = value,
                None => unread.push(key),
            }
        }
        drop(params);
        if !unread.is_empty() {
            unread.sort();
            return Err(Exception::custom(format!(
                "gpt_oss: checkpoint tensors nothing reads: {unread:?}"
            )));
        }
        if !packed.is_empty() {
            packed
                .rename(|module| module.replace(".mlp.router", ".mlp.gate"))
                .map_err(|e| Exception::custom(e.to_string()))?;
            let count = packed
                .install(self)
                .map_err(|e| Exception::custom(e.to_string()))?;
            tracing::info!("{count} projections and tables stay packed");
        }
        Ok(true)
    }

    /// Get the configuration.
    pub fn config(&self) -> &GptOssConfig {
        self.model.config()
    }

    /// Get the vocabulary size.
    pub fn vocab_size(&self) -> i32 {
        self.model.config.vocab_size
    }

    // NOTE: GPT-OSS deliberately has no `forward_batched_impl`. Its attention
    // uses learned per-head sinks + YARN per-dim RoPE frequencies, neither of
    // which the shared scalar `BatchedGqaAttnCfg` / `fused_sdpa` block can
    // express. `dispatcher::supports_fused_batched` returns `false`, so
    // continuous-batching decode takes the correct serial path
    // (`GptOssAttention::forward`). A future fused sink kernel can restore this.
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn test_config_defaults() {
        let config = GptOssConfig::default();
        assert_eq!(config.hidden_size, 2880);
        assert_eq!(config.num_hidden_layers, 24);
        assert_eq!(config.num_local_experts, 32);
        assert_eq!(config.experts_per_token, 4);
        assert_eq!(config.sliding_window, 128);
        assert_eq!(config.swiglu_limit, 7.0);
    }

    #[test]
    fn clamp_swiglu_matches_gpt_oss_reference_formula() {
        // GPT-OSS clamped SwiGLU — spec of record: HF `modeling_gpt_oss`
        // (`gate.clamp(max=limit)`, `up.clamp(-limit,limit)`,
        //  `glu = gate*sigmoid(1.702*gate)`, `out = (up+1)*glu`). Values chosen
        // so the previous buggy `clip(silu(gate)*up, ±limit)` form gives a very
        // different answer:
        // gate>limit exercises the one-sided clamp; up<0 the +1 shift.
        let limit = 7.0_f32;
        let gate = Array::from_slice(&[8.0_f32, -3.0, 1.0], &[3]);
        let up = Array::from_slice(&[-9.0_f32, 2.0, 0.5], &[3]);

        let mut out = clamp_swiglu_hidden(&gate, &up, limit).expect("swiglu");
        let got = out.to_f32_vec(3).expect("vec");

        let alpha = 1.702_f64;
        let g = [8.0_f64, -3.0, 1.0];
        let u = [-9.0_f64, 2.0, 0.5];
        let lim = 7.0_f64;
        for i in 0..3 {
            let x_glu = g[i].min(lim); // upper clamp only
            let x_lin = u[i].clamp(-lim, lim); // symmetric clamp
            let sig = 1.0 / (1.0 + (-(alpha * x_glu)).exp());
            let expected = (x_glu * sig) * (x_lin + 1.0);
            assert!(
                (got[i] as f64 - expected).abs() < 1e-4,
                "swiglu[{i}] = {} expected {expected} (gpt-oss clamped QuickGELU)",
                got[i]
            );
        }
    }

    #[test]
    fn router_topk_uses_softmax_over_raw_logits() {
        // Spec of record: HF `GptOssTopKRouter` — top-k over
        // RAW router logits, then softmax over the selected logits. The previous
        // pmetal path used sigmoid + L1-normalization, which gives different
        // weights. One token, 4 experts; top-2 selects experts 3 (4.0) & 1 (2.0).
        let logits = Array::from_slice(&[1.0_f32, 2.0, 0.5, 4.0], &[1, 4]);
        let (indices, mut weights) = route_logits(&logits, 2);
        let mut idx = indices.as_type::<f32>();
        let inds: Vec<i32> = idx
            .to_f32_vec(2)
            .expect("idx vec")
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let w = weights.to_f32_vec(2).expect("w vec");

        // softmax over selected logits {4.0, 2.0}: order-independent, sums to 1.
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "weights must sum to 1, got {sum}");
        let denom = (4.0_f64).exp() + (2.0_f64).exp();
        for (slot, &expert) in inds.iter().enumerate() {
            let want = if expert == 3 {
                ((4.0_f64).exp() / denom) as f32
            } else if expert == 1 {
                ((2.0_f64).exp() / denom) as f32
            } else {
                panic!("unexpected top-2 expert {expert} (want 1 and 3)");
            };
            assert!(
                (w[slot] - want).abs() < 1e-4,
                "expert {expert} weight {} != softmax {want}",
                w[slot]
            );
        }
    }

    #[test]
    fn test_attention_type_alternating() {
        let config = GptOssConfig::default();
        assert_eq!(config.attention_type_at(0), AttentionType::SlidingAttention);
        assert_eq!(config.attention_type_at(1), AttentionType::FullAttention);
        assert_eq!(config.attention_type_at(2), AttentionType::SlidingAttention);
        assert_eq!(config.attention_type_at(3), AttentionType::FullAttention);
    }

    /// gpt-oss ships `truncate: false`, which the YaRN helper this replaced
    /// ignored (it always rounded the correction range): 9 of the 32
    /// frequencies move, by up to 43%. The typed config has to carry it to the shared parser,
    /// and a config with no rope dict gets transformers' gpt-oss default.
    #[test]
    fn gpt_oss_yarn_keeps_truncate_false() {
        use pmetal_runtime::rope::{RopeConfig, RopeScaling, Rotary};

        let released = serde_json::json!({
            "head_dim": 64, "rope_theta": 150000, "max_position_embeddings": 131072,
            "rope_scaling": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 32.0,
                "original_max_position_embeddings": 4096, "rope_type": "yarn", "truncate": false}
        });
        let want = Rotary::from_config(64, RopeConfig::from_json(&released), 1e4, 1.0).unwrap();
        let RopeScaling::Yarn(yarn) = &want.scaling else {
            panic!("yarn")
        };
        assert!(!yarn.truncate);

        let preset = GptOssConfig::gpt_oss_20b().rotary().unwrap();
        assert_eq!(preset.rotary(), &want);
        let bare = GptOssConfig {
            rope_scaling: None,
            ..GptOssConfig::gpt_oss_20b()
        };
        assert_eq!(bare.rotary().unwrap().rotary(), &want);
        assert!((preset.attention_factor() as f64 - (0.1 * 32f64.ln() + 1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_gpt_oss_120b_config() {
        let config = GptOssConfig::gpt_oss_120b();
        assert_eq!(config.num_hidden_layers, 36);
        assert_eq!(config.num_local_experts, 128);
    }

    fn tiny_gpt_oss_config() -> GptOssConfig {
        GptOssConfig {
            hidden_size: 32,
            intermediate_size: 48,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 1,
            head_dim: 8,
            vocab_size: 64,
            num_local_experts: 4,
            experts_per_token: 2,
            num_experts_per_tok: Some(2),
            sliding_window: 16,
            ..GptOssConfig::default()
        }
    }

    #[test]
    #[serial_test::serial]
    fn local_verify_cache_matches_full_history_after_rejection() {
        let mut c = tiny_gpt_oss_config();
        c.sliding_window = 2;
        crate::dispatcher::check_local_verify_cache(crate::DynamicModel::GptOss(
            GptOssForCausalLM::new(c).unwrap(),
        ));
    }

    #[test]
    #[serial]
    fn test_gpt_oss_moe_forward_shape() {
        let config = tiny_gpt_oss_config();
        let mut moe = GptOssMoE::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok(),
            config.swiglu_limit,
            config.router_aux_loss_coef,
        )
        .unwrap();
        let x = pmetal_runtime::compat::random::normal(
            &[2, 5, config.hidden_size],
            pmetal_runtime::compat::Dtype::Float32,
        );
        let out = moe.forward(&x).unwrap();
        out.eval().unwrap();
        assert_eq!(out.shape(), &[2, 5, config.hidden_size]);
        assert!(moe.has_stacked_moe());
        let vals = out.as_slice::<f32>().to_vec();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    #[serial]
    fn test_gpt_oss_moe_stacked_matches_reference() {
        let config = tiny_gpt_oss_config();
        let mut moe = GptOssMoE::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok(),
            config.swiglu_limit,
            config.router_aux_loss_coef,
        )
        .unwrap();
        // 80 tokens x 2 experts: past the point where the dispatch groups the
        // (token, expert) pairs by expert.
        let x = pmetal_runtime::compat::random::uniform_range(
            -1.0,
            1.0,
            &[2, 40, config.hidden_size],
            pmetal_runtime::compat::Dtype::Float32,
        );

        let reference = moe.forward_reference(&x).unwrap();
        let fast = moe.forward(&x).unwrap();
        reference.eval().unwrap();
        fast.eval().unwrap();

        let max_diff = fast
            .subtract(&reference)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap();
        max_diff.eval().unwrap();
        assert!(
            max_diff.item::<f32>() < 1e-4,
            "gpt-oss stacked MoE drifted from reference"
        );
    }

    #[test]
    #[serial]
    fn test_gpt_oss_moe_cache_refreshes_after_weight_change() {
        let config = tiny_gpt_oss_config();
        let mut moe = GptOssMoE::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok(),
            config.swiglu_limit,
            config.router_aux_loss_coef,
        )
        .unwrap();
        let x = pmetal_runtime::compat::random::uniform_range(
            -1.0,
            1.0,
            &[1, 4, config.hidden_size],
            pmetal_runtime::compat::Dtype::Float32,
        );

        let _ = moe.forward(&x).unwrap();
        moe.experts[0].gate_proj.weight =
            pmetal_runtime::compat::module::Param::new(Array::zeros_f32(&[
                config.intermediate_size,
                config.hidden_size,
            ]));

        let reference = moe.forward_reference(&x).unwrap();
        let fast = moe.forward(&x).unwrap();
        reference.eval().unwrap();
        fast.eval().unwrap();

        let max_diff = fast
            .subtract(&reference)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap();
        max_diff.eval().unwrap();
        assert!(
            max_diff.item::<f32>() < 1e-4,
            "gpt-oss stacked cache failed to refresh after weight change"
        );
    }

    /// A config that ties the head to the embedding builds no head, and the
    /// logits are the hidden states against the embedding table.
    #[test]
    #[serial]
    fn test_gpt_oss_tied_head_projects_through_the_embedding() {
        let mut model = GptOssForCausalLM::new(GptOssConfig {
            tie_word_embeddings: true,
            ..tiny_gpt_oss_config()
        })
        .unwrap();
        assert!(model.lm_head.is_none());
        let ids = Array::from_slice(&[1i32, 2, 3], &[1, 3]);
        let hidden = model.model.forward(&ids, None, None).unwrap();
        let want = hidden.matmul(&model.model.embed_tokens.weight.value.t());
        let got = model.forward(&ids, None, None).unwrap();
        let diff = got.subtract(&want).abs().max(None);
        diff.eval();
        assert!(diff.item::<f32>() < 1e-5);
    }

    #[test]
    #[serial]
    fn test_gpt_oss_full_model_init_stacked_moe_preserves_forward() {
        let config = tiny_gpt_oss_config();
        let mut model = GptOssForCausalLM::new(config.clone()).unwrap();
        let input_ids = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);

        let reference = model.forward(&input_ids, None, None).unwrap();
        model.init_stacked_moe().unwrap();
        let fast = model.forward(&input_ids, None, None).unwrap();
        reference.eval().unwrap();
        fast.eval().unwrap();

        let max_diff = fast
            .subtract(&reference)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap();
        max_diff.eval().unwrap();
        assert!(
            max_diff.item::<f32>() < 1e-4,
            "gpt-oss full model drifted after stacked init"
        );
    }

    #[test]
    #[serial]
    fn test_gpt_oss_moe_quantized_and_training_bypass_raw_stack() {
        let config = tiny_gpt_oss_config();
        let mut moe = GptOssMoE::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok(),
            config.swiglu_limit,
            config.router_aux_loss_coef,
        )
        .unwrap();
        let x = pmetal_runtime::compat::random::uniform_range(
            -1.0,
            1.0,
            &[1, 4, config.hidden_size],
            pmetal_runtime::compat::Dtype::Float32,
        );
        // Quantize one expert projection — `forward` must take adapter/quant-safe
        // per-expert dispatch instead of stacking raw packed weights.
        moe.experts[0]
            .gate_proj
            .quantize(pmetal_runtime::native_weight::QuantParams {
                group_size: 32,
                bits: 8,
                mode: pmetal_runtime::QuantizedMode::Affine,
            })
            .unwrap();
        assert!(moe.needs_direct_dispatch());
        let out = moe.forward(&x).unwrap();
        out.eval().unwrap();
        assert!(!moe.has_stacked_moe());
        assert_eq!(out.shape(), &[1, 4, config.hidden_size]);
        assert!(out.as_slice::<f32>().iter().all(|v| v.is_finite()));

        // Training mode must also bypass cached stacked weights.
        let mut train_moe = GptOssMoE::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok(),
            config.swiglu_limit,
            config.router_aux_loss_coef,
        )
        .unwrap();
        let tout = pmetal_runtime::nn::training::with_training_mode(|| {
            assert!(train_moe.needs_direct_dispatch());
            train_moe.forward(&x)
        })
        .unwrap();
        tout.eval().unwrap();
        assert!(!train_moe.has_stacked_moe());
    }
}
