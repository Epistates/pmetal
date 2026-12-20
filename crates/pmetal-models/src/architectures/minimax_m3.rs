//! MiniMax-M3 / MiniMax-M3.1-Flash hybrid lightning-attention + GQA + sparse MoE
//! architecture (`minimax_m3`, `MiniMaxM3ForCausalLM`).
//!
//! Implements the MiniMax-M3.1-Flash text decoder:
//! - Hybrid per-layer attention schedule (`"lightning_attention"` and `"full_attention"`,
//!   parsed from `layer_types`, `attn_type_list` (`0 = lightning`, `1 = full`), or
//!   `lightning_interval`)
//! - Causal chunked Lightning Attention with per-head exponential decay slopes,
//!   per-head QK RMSNorm, SiLU feature maps, output RMSNorm, sigmoid output gate
//!   (`g_proj`), and `MambaCache` recurrent state for O(1) incremental decode
//! - Standard GQA full-attention layers with QK RMSNorm and partial/full RoPE
//!   (via [`GqaAttention`])
//! - Sparse routed [`SwitchMlp`] MoE + optional shared experts + dense prefix layers,
//!   with runtime [`MoeRoutingOverride`] and full [`crate::common::MoeOffloadable`] support.

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache, MambaCacheEntry};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters, Param,
    VisitLinears, nn, ops,
};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    GqaAttention, GqaAttentionConfig, SwiGluMlp, build_gqa_projections, build_lm_head,
    build_rms_norm, build_rms_norm_pair, project_lm_head,
};
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::{MoeRoutingOverride, topk_normalize_residency};
use crate::{impl_causal_lm_model, impl_model_config};

const LIGHTNING_CHUNK_SIZE: usize = 64;

/// MiniMax-M3 / MiniMax-M3.1-Flash model configuration (`model_type: "minimax_m3"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniMaxM3Config {
    /// Model type identifier (`"minimax_m3"`, `"minimax_m3_flash"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Dense MLP intermediate size.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Routed expert intermediate size (defaults to `intermediate_size`).
    #[serde(default)]
    pub moe_intermediate_size: Option<i32>,
    /// Number of transformer layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of key/value attention heads.
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Attention head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated by RoPE on full-attention layers.
    #[serde(default = "default_partial_rotary_factor", alias = "rotary_pct")]
    pub partial_rotary_factor: f32,
    /// Whether attention projections carry additive biases.
    #[serde(default)]
    pub attention_bias: bool,
    /// Apply per-head Q/K RMSNorm (default `true` in MiniMax-M3.1-Flash).
    #[serde(default = "default_true", alias = "qk_norm")]
    pub use_qk_norm: bool,
    /// Explicit per-layer attention schedule (`"lightning_attention"` or `"full_attention"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Alternative MiniMax HF schedule (`0` = lightning attention, `1` = full softmax attention).
    #[serde(default)]
    pub attn_type_list: Option<Vec<i32>>,
    /// Default full-attention interval when neither `layer_types` nor `attn_type_list` is provided
    /// (`8` = 7 lightning layers followed by 1 full-attention layer).
    #[serde(default = "default_lightning_interval")]
    pub lightning_interval: i32,
    /// Total routed experts per sparse layer.
    #[serde(
        default = "default_num_local_experts",
        alias = "num_experts",
        alias = "n_routed_experts"
    )]
    pub num_local_experts: i32,
    /// Active routed experts selected per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Number of always-active shared experts (`0` disables shared experts).
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: i32,
    /// Number of leading dense layers before sparse MoE layers begin.
    #[serde(default)]
    pub first_k_dense_replace: i32,
    /// Explicit dense-only layer indices.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Renormalize top-k routing probabilities to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Multiplier applied to routed expert outputs.
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    /// Router activation (`"sigmoid"` or `"softmax"`).
    #[serde(default = "default_router_activation")]
    pub router_activation: String,
    /// Whether router carries a load-balancing bias buffer (`e_score_correction_bias`).
    #[serde(default)]
    pub use_expert_bias: bool,
    /// Whether `lm_head` shares weights with `model.embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Optional RoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional transformers v5 `rope_parameters`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
}

fn default_model_type() -> String {
    "minimax_m3".to_string()
}
fn default_vocab_size() -> i32 {
    200_064
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    9216
}
fn default_num_hidden_layers() -> i32 {
    48
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_max_position_embeddings() -> i32 {
    262_144
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_partial_rotary_factor() -> f32 {
    0.5
}
fn default_lightning_interval() -> i32 {
    8
}
fn default_num_local_experts() -> i32 {
    64
}
fn default_num_experts_per_tok() -> i32 {
    4
}
fn default_n_shared_experts() -> i32 {
    1
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_router_activation() -> String {
    "sigmoid".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for MiniMaxM3Config {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            moe_intermediate_size: Some(1536),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            attention_bias: false,
            use_qk_norm: true,
            layer_types: None,
            attn_type_list: None,
            lightning_interval: default_lightning_interval(),
            num_local_experts: default_num_local_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            n_shared_experts: default_n_shared_experts(),
            first_k_dense_replace: 0,
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: default_routed_scaling_factor(),
            router_activation: default_router_activation(),
            use_expert_bias: false,
            tie_word_embeddings: false,
            rope_scaling: None,
            rope_parameters: None,
        }
    }
}

impl MiniMaxM3Config {
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn get_moe_intermediate_size(&self) -> i32 {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn rotary_dim(&self) -> i32 {
        let factor = if self.partial_rotary_factor <= 0.0 || self.partial_rotary_factor > 1.0 {
            1.0
        } else {
            self.partial_rotary_factor
        };
        let dim = ((self.get_head_dim() as f32) * factor).round() as i32;
        (dim & !1).max(2)
    }

    /// Resolve the per-layer attention schedule (`"lightning_attention"` or `"full_attention"`).
    pub fn effective_layer_types(&self) -> Vec<String> {
        if let Some(ref types) = self.layer_types {
            return types.clone();
        }
        if let Some(ref list) = self.attn_type_list {
            return list
                .iter()
                .map(|&code| {
                    if code == 0 {
                        "lightning_attention".to_string()
                    } else {
                        "full_attention".to_string()
                    }
                })
                .collect();
        }
        let interval = self.lightning_interval.max(1);
        (0..self.num_hidden_layers.max(0))
            .map(|i| {
                if (i + 1) % interval == 0 {
                    "full_attention".to_string()
                } else {
                    "lightning_attention".to_string()
                }
            })
            .collect()
    }

    /// Whether any decoder layer uses recurrent lightning attention.
    pub fn has_lightning_layers(&self) -> bool {
        self.effective_layer_types()
            .iter()
            .any(|ty| ty == "lightning_attention")
    }

    /// Whether `layer_idx` uses sparse MoE instead of dense MLP.
    pub fn use_moe_at(&self, layer_idx: usize) -> bool {
        let idx = layer_idx as i32;
        self.num_local_experts > 0
            && idx >= self.first_k_dense_replace
            && !self.mlp_only_layers.contains(&idx)
    }

    pub fn validate(&self) -> Result<(), Exception> {
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "minimax_m3: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(format!(
                "minimax_m3: num_attention_heads must be > 0, got {}",
                self.num_attention_heads
            )));
        }
        let kv_heads = self.num_kv_heads();
        if kv_heads <= 0 || self.num_attention_heads % kv_heads != 0 {
            return Err(Exception::custom(format!(
                "minimax_m3: num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({kv_heads})",
                self.num_attention_heads
            )));
        }
        if !matches!(self.router_activation.as_str(), "sigmoid" | "softmax") {
            return Err(Exception::custom(format!(
                "minimax_m3: unsupported router_activation {:?} (expected \"sigmoid\" or \"softmax\")",
                self.router_activation
            )));
        }
        let types = self.effective_layer_types();
        if types.len() != self.num_hidden_layers as usize {
            return Err(Exception::custom(format!(
                "minimax_m3: layer_types length {} does not match num_hidden_layers {}",
                types.len(),
                self.num_hidden_layers
            )));
        }
        for ty in &types {
            if !matches!(ty.as_str(), "lightning_attention" | "full_attention") {
                return Err(Exception::custom(format!(
                    "minimax_m3: unsupported layer_type {ty:?}"
                )));
            }
        }
        let has_moe = (0..self.num_hidden_layers as usize).any(|i| self.use_moe_at(i));
        if has_moe
            && (self.num_experts_per_tok < 1 || self.num_experts_per_tok > self.num_local_experts)
        {
            return Err(Exception::custom(format!(
                "minimax_m3: num_experts_per_tok {} must be within 1..={}",
                self.num_experts_per_tok, self.num_local_experts
            )));
        }
        Ok(())
    }

    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.rotary_dim(),
            RopeConfig {
                rope_scaling: self.rope_scaling.as_ref(),
                rope_parameters: self.rope_parameters.as_ref(),
                rope_theta: Some(f64::from(self.rope_theta)),
                max_position_embeddings: Some(f64::from(self.max_position_embeddings)),
                ..RopeConfig::default()
            },
            1.0,
            false,
        )
    }
}

impl_model_config!(MiniMaxM3Config {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

// ============================================================================
// Lightning Attention & Hybrid Attention Enum
// ============================================================================

/// Causal Lightning Attention with per-head geometric decay, QK RMSNorm, SiLU
/// feature map, per-head output RMSNorm, and sigmoid output gate (`g_proj`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3LightningAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub g_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub q_norm: Option<nn::RmsNorm>,
    pub k_norm: Option<nn::RmsNorm>,
    pub norm: nn::RmsNorm,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub slopes: Vec<f32>,
}
impl_module_params!(
    MiniMaxM3LightningAttention;
    q_proj,
    k_proj,
    v_proj,
    g_proj,
    o_proj,
    q_norm,
    k_norm,
    norm
);

impl MiniMaxM3LightningAttention {
    pub fn new(config: &MiniMaxM3Config, layer_idx: usize) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let hidden = config.hidden_size;

        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            config.attention_bias,
            config.attention_bias,
        )?;
        let g_proj = nn::LinearBuilder::new(hidden, n_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let (q_norm, k_norm) = if config.use_qk_norm {
            let (qn, kn) = build_rms_norm_pair(head_dim, config.rms_norm_eps)?;
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };
        let norm = build_rms_norm(head_dim, config.rms_norm_eps)?;

        let num_layers = config.num_hidden_layers.max(1) as f64;
        let layer_factor = 1.0 - (layer_idx as f64) / num_layers + 1e-5;
        let slopes: Vec<f32> = (0..n_heads as usize)
            .map(|h| {
                let base = 2.0_f64.powf(-8.0 * ((h + 1) as f64) / (n_heads as f64));
                (base * layer_factor) as f32
            })
            .collect();

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            g_proj,
            o_proj,
            q_norm,
            k_norm,
            norm,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
            slopes,
        })
    }

    fn expand_kv_heads(&self, t: Array, batch: i32, seq_len: i32) -> Array {
        if self.n_kv_heads == self.n_heads {
            return t;
        }
        let repeat = self.n_heads / self.n_kv_heads;
        t.expand_dims(2)
            .broadcast_to(&[batch, self.n_kv_heads, repeat, seq_len, self.head_dim])
            .reshape(&[batch, self.n_heads, seq_len, self.head_dim])
    }

    pub fn forward(
        &mut self,
        x: &Array,
        ssm_entry: Option<&mut MambaCacheEntry>,
    ) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let seq_len = x.dim(1);
        if seq_len == 0 {
            return Ok(ops::zeros(&[batch, 0, x.dim(2)], x.dtype()));
        }
        let in_dtype = x.dtype_raw();
        let f32_dtype = Dtype::Float32.as_i32();

        let mut q = Module::forward(&mut self.q_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
        ]);
        let mut k = Module::forward(&mut self.k_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_kv_heads,
            self.head_dim,
        ]);
        let v = Module::forward(&mut self.v_proj, x)?
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q);
        }
        if let Some(ref kn) = self.k_norm {
            k = kn.forward(&k);
        }

        let q = q.transpose_axes(&[0, 2, 1, 3]);
        let k = self.expand_kv_heads(k.transpose_axes(&[0, 2, 1, 3]), batch, seq_len);
        let v = self.expand_kv_heads(v, batch, seq_len);

        let q_f32 = nn::silu(&q)
            .as_dtype(f32_dtype)
            .multiply(&Array::from_f32(self.scale));
        let k_f32 = nn::silu(&k).as_dtype(f32_dtype);
        let v_f32 = v.as_dtype(f32_dtype);

        let mut state = match ssm_entry.as_ref().and_then(|e| e.ssm_state.as_ref()) {
            Some(prev) => prev.as_dtype(f32_dtype),
            None => ops::zeros(
                &[batch, self.n_heads, self.head_dim, self.head_dim],
                Dtype::Float32,
            ),
        };

        let attn_out_f32 = if seq_len == 1 {
            let decay_1_vals: Vec<f32> = self.slopes.iter().map(|&s| (-s).exp()).collect();
            let decay_1 = Array::from_f32_slice(&decay_1_vals, &[1, self.n_heads, 1, 1]);
            let kv = k_f32.swap_axes(-1, -2).matmul(&v_f32);
            state = state.multiply(&decay_1).add(&kv);
            q_f32.matmul(&state)
        } else {
            let seq_usize = seq_len as usize;
            let n_heads_usize = self.n_heads as usize;
            let mut chunk_outs = Vec::with_capacity(seq_usize.div_ceil(LIGHTNING_CHUNK_SIZE));

            let mut start = 0usize;
            while start < seq_usize {
                let end = (start + LIGHTNING_CHUNK_SIZE).min(seq_usize);
                let c = end - start;
                let qc = ops::slice_axis(&q_f32, 2, start as i32, end as i32);
                let kc = ops::slice_axis(&k_f32, 2, start as i32, end as i32);
                let vc = ops::slice_axis(&v_f32, 2, start as i32, end as i32);

                let mut decay_mat_vals = vec![0.0f32; n_heads_usize * c * c];
                let mut q_decay_vals = vec![0.0f32; n_heads_usize * c];
                let mut k_decay_vals = vec![0.0f32; n_heads_usize * c];
                let mut chunk_decay_vals = vec![0.0f32; n_heads_usize];

                for (h, &slope) in self.slopes.iter().enumerate() {
                    chunk_decay_vals[h] = (-slope * (c as f32)).exp();
                    let h_mat = h * c * c;
                    let h_vec = h * c;
                    for i in 0..c {
                        q_decay_vals[h_vec + i] = (-slope * ((i + 1) as f32)).exp();
                        k_decay_vals[h_vec + i] = (-slope * ((c - 1 - i) as f32)).exp();
                        for j in 0..=i {
                            decay_mat_vals[h_mat + i * c + j] = (-slope * ((i - j) as f32)).exp();
                        }
                    }
                }

                let decay_mat =
                    Array::from_f32_slice(&decay_mat_vals, &[1, self.n_heads, c as i32, c as i32]);
                let q_decay = Array::from_f32_slice(&q_decay_vals, &[1, self.n_heads, c as i32, 1]);
                let k_decay = Array::from_f32_slice(&k_decay_vals, &[1, self.n_heads, c as i32, 1]);
                let chunk_decay =
                    Array::from_f32_slice(&chunk_decay_vals, &[1, self.n_heads, 1, 1]);

                let intra = qc
                    .matmul(&kc.swap_axes(-1, -2))
                    .multiply(&decay_mat)
                    .matmul(&vc);
                let inter = qc.multiply(&q_decay).matmul(&state);
                chunk_outs.push(intra.add(&inter));

                let kv = kc.multiply(&k_decay).swap_axes(-1, -2).matmul(&vc);
                state = state.multiply(&chunk_decay).add(&kv);

                start = end;
            }

            if chunk_outs.len() == 1 {
                chunk_outs
                    .pop()
                    .ok_or_else(|| Exception::custom("minimax_m3: missing lightning chunk"))?
            } else {
                let refs: Vec<&Array> = chunk_outs.iter().collect();
                ops::concatenate_axis(&refs, 2)
            }
        };

        if let Some(entry) = ssm_entry {
            entry.ssm_state = Some(state);
        }

        let attn_out = self
            .norm
            .forward(&attn_out_f32.as_dtype(in_dtype))
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, self.n_heads * self.head_dim]);
        let gate = nn::sigmoid(&Module::forward(&mut self.g_proj, x)?).as_dtype(in_dtype);
        Module::forward(&mut self.o_proj, &attn_out.multiply(&gate))
    }
}

/// Hybrid attention operator for a MiniMax-M3 layer.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3Attention {
    Lightning(MiniMaxM3LightningAttention),
    Full(GqaAttention),
}

impl VisitLinears for MiniMaxM3Attention {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Lightning(a) => a.visit_linears_mut(prefix, f),
            Self::Full(a) => a.visit_linears_mut(prefix, f),
        }
    }
}

impl ModuleParameters for MiniMaxM3Attention {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Lightning(a) => a.num_parameters(),
            Self::Full(a) => a.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Lightning(a) => a.parameters(),
            Self::Full(a) => a.parameters(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Lightning(a) => a.trainable_parameters(),
            Self::Full(a) => a.trainable_parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Lightning(a) => a.parameters_mut(),
            Self::Full(a) => a.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Lightning(a) => a.freeze_parameters(recursive),
            Self::Full(a) => a.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Lightning(a) => a.unfreeze_parameters(recursive),
            Self::Full(a) => a.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Lightning(a) => a.all_frozen(),
            Self::Full(a) => a.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Lightning(a) => a.any_frozen(),
            Self::Full(a) => a.any_frozen(),
        }
    }
}

// ============================================================================
// MoE Feed-Forward
// ============================================================================

/// MiniMax-M3 sparse MoE router (`mlp.gate.weight`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3Router {
    pub weight: Array,
    pub e_score_correction_bias: Param<Option<Array>>,
    pub use_sigmoid: bool,
}
impl_module_params!(MiniMaxM3Router; weight, e_score_correction_bias);

impl MiniMaxM3Router {
    pub fn new(hidden_size: i32, num_experts: i32, use_sigmoid: bool, use_bias: bool) -> Self {
        let bound = (hidden_size as f32).sqrt().recip();
        let weight = pmetal_runtime::compat::random::uniform_range(
            -bound,
            bound,
            &[num_experts, hidden_size],
            Dtype::Float32,
        );
        let mut e_score_correction_bias =
            Param::new(use_bias.then(|| Array::zeros_f32(&[num_experts])));
        e_score_correction_bias.freeze();
        Self {
            weight,
            e_score_correction_bias,
            use_sigmoid,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        x_flat: &Array,
        resident_mask: Option<&Array>,
        top_k: i32,
        train_top_k: i32,
        norm_topk_prob: bool,
        norm_rescale: bool,
        residency_bias: f32,
    ) -> Result<(Array, Array), Exception> {
        let out_dtype = x_flat.dtype_raw();
        let f32_dtype = Dtype::Float32.as_i32();
        let logits = x_flat
            .as_dtype(f32_dtype)
            .matmul(&self.weight.as_dtype(f32_dtype).t());
        if self.use_sigmoid {
            let scores = nn::sigmoid(&logits);
            let selection = match &self.e_score_correction_bias.value {
                Some(b) => scores.add(&b.as_dtype(f32_dtype)),
                None => scores.clone(),
            };
            let (inds, weights) = if residency_bias > 0.0 && resident_mask.is_some() {
                topk_normalize_residency(
                    &scores,
                    Some(&selection),
                    resident_mask,
                    top_k,
                    train_top_k,
                    norm_topk_prob,
                    norm_rescale,
                    residency_bias,
                )?
            } else {
                let (inds, weights) = pmetal_runtime::native_moe::top_k_scores_residency(
                    &scores,
                    &selection,
                    top_k,
                    train_top_k,
                    norm_topk_prob,
                    norm_rescale,
                );
                (inds.as_type::<i32>(), weights)
            };
            Ok((inds, weights.as_dtype(out_dtype)))
        } else {
            Ok(pmetal_runtime::native_moe::route_top_k_residency(
                &logits,
                resident_mask,
                top_k,
                train_top_k,
                norm_topk_prob,
                norm_rescale,
                residency_bias,
                out_dtype,
            ))
        }
    }
}

/// MiniMax-M3 sparse MoE block (`mlp.gate`, `mlp.switch_mlp`, optional `mlp.shared_experts`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3MoeBlock {
    pub top_k: usize,
    pub train_top_k: usize,
    pub norm_topk_prob: bool,
    pub norm_rescale: bool,
    pub residency_bias: f32,
    pub routed_scaling_factor: f32,
    pub gate: MiniMaxM3Router,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<SwiGluMlp>,
}
impl_module_params!(MiniMaxM3MoeBlock; gate, switch_mlp, shared_experts);

impl MiniMaxM3MoeBlock {
    pub fn new(config: &MiniMaxM3Config) -> Result<Self, Exception> {
        let num_experts = config.num_local_experts;
        let shared_experts = if config.n_shared_experts > 0 {
            Some(SwiGluMlp::new_dims(
                config.hidden_size,
                config.get_moe_intermediate_size() * config.n_shared_experts,
                false,
            )?)
        } else {
            None
        };
        Ok(Self {
            top_k: config.num_experts_per_tok as usize,
            train_top_k: config.num_experts_per_tok as usize,
            norm_topk_prob: config.norm_topk_prob,
            norm_rescale: false,
            residency_bias: 0.0,
            routed_scaling_factor: config.routed_scaling_factor,
            gate: MiniMaxM3Router::new(
                config.hidden_size,
                num_experts,
                config.router_activation == "sigmoid",
                config.use_expert_bias,
            ),
            switch_mlp: SwitchMlp::new(
                num_experts,
                config.hidden_size,
                config.get_moe_intermediate_size(),
                config.num_experts_per_tok as usize,
            ),
            shared_experts,
        })
    }

    pub fn set_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        if let Some(k) = override_cfg.top_k {
            let num_experts = self.gate.weight.dim(0);
            if k <= 0 || k > num_experts {
                return Err(Exception::custom(format!(
                    "minimax_m3: moe_top_k {k} must be within 1..={num_experts}"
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
        let hidden = *shape
            .last()
            .ok_or_else(|| Exception::custom("minimax_m3: empty input shape"))?;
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
        )?;
        let mut routed = self
            .switch_mlp
            .forward(&flat, &indices, &weights)?
            .reshape(&shape);
        if (self.routed_scaling_factor - 1.0).abs() > 1e-6 {
            let scale = Array::from_f32(self.routed_scaling_factor).as_dtype(routed.dtype_raw());
            routed = routed.multiply(&scale);
        }
        if let Some(ref mut shared) = self.shared_experts {
            routed = routed.add(&shared.forward(x)?);
        }
        Ok(routed)
    }
}

/// Per-layer MiniMax-M3 feed-forward block.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3FeedForward {
    Dense(SwiGluMlp),
    MoE(MiniMaxM3MoeBlock),
}

impl VisitLinears for MiniMaxM3FeedForward {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Dense(m) => m.visit_linears_mut(prefix, f),
            Self::MoE(m) => m.visit_linears_mut(prefix, f),
        }
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        match self {
            Self::Dense(m) => m.visit_experts_mut(prefix, top_k, f),
            Self::MoE(m) => m.visit_experts_mut(prefix, top_k, f),
        }
    }
}

impl ModuleParameters for MiniMaxM3FeedForward {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Dense(m) => m.num_parameters(),
            Self::MoE(m) => m.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.parameters(),
            Self::MoE(m) => m.parameters(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.trainable_parameters(),
            Self::MoE(m) => m.trainable_parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::MoE(m) => m.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Dense(m) => m.freeze_parameters(recursive),
            Self::MoE(m) => m.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Dense(m) => m.unfreeze_parameters(recursive),
            Self::MoE(m) => m.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.all_frozen(),
            Self::MoE(m) => m.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.any_frozen(),
            Self::MoE(m) => m.any_frozen(),
        }
    }
}

impl MiniMaxM3FeedForward {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

// ============================================================================
// Decoder Layer, Model & Causal LM
// ============================================================================

/// MiniMax-M3 hybrid decoder layer.
#[derive(Debug, Clone)]
pub struct MiniMaxM3DecoderLayer {
    pub self_attn: MiniMaxM3Attention,
    pub mlp: MiniMaxM3FeedForward,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
}
impl_module_params!(
    MiniMaxM3DecoderLayer;
    self_attn,
    mlp,
    input_layernorm,
    post_attention_layernorm
);

impl MiniMaxM3DecoderLayer {
    pub fn new(
        config: &MiniMaxM3Config,
        layer_idx: usize,
        layer_type: &str,
    ) -> Result<Self, Exception> {
        let self_attn = match layer_type {
            "lightning_attention" => {
                MiniMaxM3Attention::Lightning(MiniMaxM3LightningAttention::new(config, layer_idx)?)
            }
            "full_attention" => MiniMaxM3Attention::Full(
                GqaAttentionConfig::new(
                    config.hidden_size,
                    config.num_attention_heads,
                    config.num_kv_heads(),
                    config.get_head_dim(),
                )
                .with_qkv_bias(config.attention_bias)
                .with_o_bias(config.attention_bias)
                .with_qk_norm(config.use_qk_norm, config.rms_norm_eps)
                .build(config.rotary()?)?,
            ),
            other => {
                return Err(Exception::custom(format!(
                    "minimax_m3: unknown layer_type {other:?}"
                )));
            }
        };
        let mlp = if config.use_moe_at(layer_idx) {
            MiniMaxM3FeedForward::MoE(MiniMaxM3MoeBlock::new(config)?)
        } else {
            MiniMaxM3FeedForward::Dense(SwiGluMlp::new_dims(
                config.hidden_size,
                config.intermediate_size,
                false,
            )?)
        };
        let (input_layernorm, post_attention_layernorm) =
            build_rms_norm_pair(config.hidden_size, config.rms_norm_eps)?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    pub fn forward_with_caches(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        kv_cache: Option<(&mut KVCache, usize)>,
        ssm_entry: Option<&mut MambaCacheEntry>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = match &mut self.self_attn {
            MiniMaxM3Attention::Lightning(attn) => attn.forward(&normed, ssm_entry)?,
            MiniMaxM3Attention::Full(attn) => {
                attn.forward_with_cache(&normed, mask, kv_cache, positions)?
            }
        };
        let h = x.add(&attn_out);
        let post = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&post)?;
        Ok(h.add(&mlp_out))
    }
}

/// Base MiniMax-M3 hybrid transformer model trunk.
#[derive(Debug, Clone)]
pub struct MiniMaxM3Model {
    pub config: MiniMaxM3Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<MiniMaxM3DecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(MiniMaxM3Model; embed_tokens, layers, norm);

impl MiniMaxM3Model {
    pub fn new(config: MiniMaxM3Config) -> Result<Self, Exception> {
        config.validate()?;
        let layer_types = config.effective_layer_types();
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = layer_types
            .iter()
            .enumerate()
            .map(|(i, ty)| MiniMaxM3DecoderLayer::new(&config, i, ty))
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

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, None, None)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, positions, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden = Module::forward(&mut self.embed_tokens, input_ids)?;
        let use_ckpt = self.grad_checkpoint && kv_cache.is_none() && mamba_cache.is_none();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_kv = kv_cache.as_deref_mut().map(|c| (c, layer_idx));
            let layer_ssm = mamba_cache
                .as_deref_mut()
                .and_then(|mc| mc.get_mut(layer_idx));
            hidden = if use_ckpt && matches!(layer.self_attn, MiniMaxM3Attention::Full(_)) {
                checkpointed_layer(layer, &hidden, mask, positions, |l, x, m, p| {
                    l.forward_with_caches(x, m, None, None, p)
                })?
            } else {
                layer.forward_with_caches(&hidden, mask, layer_kv, layer_ssm, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(layer_idx)
            {
                buf.record_hidden(layer_idx, hidden.clone());
            }
        }
        Module::forward(&mut self.norm, &hidden)
    }
}

/// Full MiniMax-M3 / MiniMax-M3.1-Flash causal language model.
#[derive(Debug, Clone)]
pub struct MiniMaxM3ForCausalLM {
    pub model: MiniMaxM3Model,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(MiniMaxM3ForCausalLM; model, lm_head);

impl MiniMaxM3ForCausalLM {
    pub fn new(config: MiniMaxM3Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = MiniMaxM3Model::new(config)?;
        Ok(Self { model, lm_head })
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_hybrid_cache(input_ids, mask, None, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        if cache.is_some() && self.model.config.has_lightning_layers() {
            return Err(Exception::custom(
                "MiniMax-M3 hybrid lightning-attention model requires both KVCache and \
                 MambaCache; use forward_with_hybrid_cache with create_cache() and \
                 create_mamba_cache().",
            ));
        }
        self.forward_with_hybrid_cache(input_ids, mask, cache, None)
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        if cache.is_some() && self.model.config.has_lightning_layers() {
            return Err(Exception::custom(
                "MiniMax-M3 hybrid lightning-attention model requires both KVCache and \
                 MambaCache; use forward_with_hybrid_cache_last.",
            ));
        }
        self.forward_with_hybrid_cache_last(input_ids, mask, cache, None)
    }

    pub fn forward_with_hybrid_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_hybrid_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        let last = last_token_hidden(&hidden);
        self.lm_head_forward(&last)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_caches(
            input_ids,
            mask,
            kv_cache,
            mamba_cache,
            None,
            Some(capture),
        )?;
        self.lm_head_forward(&hidden)
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.get_head_dim() as usize,
        ))
    }

    /// Create the recurrent lightning-attention state cache (`None` when all layers are full attention).
    pub fn create_mamba_cache(&self) -> Option<MambaCache> {
        self.model
            .config
            .has_lightning_layers()
            .then(|| MambaCache::new(self.model.config.num_hidden_layers as usize))
    }

    pub fn config(&self) -> &MiniMaxM3Config {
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
            if let MiniMaxM3FeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let MiniMaxM3FeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    MiniMaxM3ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, MiniMaxM3FeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        MiniMaxM3FeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        MiniMaxM3FeedForward::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.model.config.num_local_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    MiniMaxM3FeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    MiniMaxM3FeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(MiniMaxM3ForCausalLM, MiniMaxM3Config);

// ============================================================================
// Weight Sanitization & Loader
// ============================================================================

fn canonicalize_minimax_m3_key(key: &str) -> String {
    let mut k = key.to_string();
    if k.contains(".block_sparse_moe.") {
        k = k.replace(".block_sparse_moe.", ".mlp.");
    }
    if k.contains(".self_attn.out_proj.") {
        k = k.replace(".self_attn.out_proj.", ".self_attn.o_proj.");
    } else if k.ends_with(".self_attn.out_proj") {
        k = format!(
            "{}.self_attn.o_proj",
            &k[..k.len() - ".self_attn.out_proj".len()]
        );
    }
    k
}

/// Sanitize a MiniMax-M3 checkpoint (`block_sparse_moe` -> `mlp`, `out_proj` -> `o_proj`,
/// per-expert `w1`/`w2`/`w3` or `{gate,up,down}_proj` -> stacked `mlp.switch_mlp.*`).
pub fn sanitize_minimax_m3_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let mut remapped = HashMap::with_capacity(weights.len());
    for (k, v) in weights {
        let mut nk = canonicalize_minimax_m3_key(&k);
        if nk.contains(".mlp.experts.") {
            for (src, dst) in [
                (".w1.weight", ".gate_proj.weight"),
                (".w3.weight", ".up_proj.weight"),
                (".w2.weight", ".down_proj.weight"),
            ] {
                if nk.ends_with(src) {
                    nk = format!("{}{dst}", &nk[..nk.len() - src.len()]);
                    break;
                }
            }
        }
        remapped.insert(nk, v);
    }
    stack_experts("minimax_m3", remapped)
}

/// Load a MiniMax-M3 checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_minimax_m3_weights_with_options(
    model: &mut MiniMaxM3ForCausalLM,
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
                    || key.contains(".block_sparse_moe.experts.")
                    || key.contains(".block_sparse_moe.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(canonicalize_minimax_m3_key);
            sanitize_minimax_m3_weights(weights).map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load a MiniMax-M3 checkpoint under `policy`.
pub fn load_minimax_m3_weights(
    model: &mut MiniMaxM3ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_minimax_m3_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_minimax_m3_config() -> MiniMaxM3Config {
        MiniMaxM3Config {
            model_type: "minimax_m3".to_string(),
            vocab_size: 48,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: Some(16),
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.5,
            attention_bias: false,
            use_qk_norm: true,
            layer_types: Some(vec![
                "lightning_attention".to_string(),
                "full_attention".to_string(),
                "lightning_attention".to_string(),
            ]),
            attn_type_list: None,
            lightning_interval: 8,
            num_local_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            first_k_dense_replace: 1,
            mlp_only_layers: Vec::new(),
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            router_activation: "sigmoid".to_string(),
            use_expert_bias: true,
            tie_word_embeddings: true,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    #[test]
    fn parses_minimax_m3_flash_config_with_attn_type_list() {
        let json = r#"{
            "architectures": ["MiniMaxM3ForCausalLM"],
            "model_type": "minimax_m3",
            "vocab_size": 200064,
            "hidden_size": 4096,
            "intermediate_size": 9216,
            "moe_intermediate_size": 1536,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "attn_type_list": [0, 0, 0, 1],
            "num_local_experts": 64,
            "num_experts_per_tok": 4,
            "use_qk_norm": true,
            "rotary_pct": 0.5
        }"#;
        let cfg: MiniMaxM3Config = json5::from_str(json).unwrap();
        cfg.validate().unwrap();
        assert!(cfg.has_lightning_layers());
        assert_eq!(
            cfg.effective_layer_types(),
            vec![
                "lightning_attention",
                "lightning_attention",
                "lightning_attention",
                "full_attention"
            ]
        );
        assert_eq!(cfg.rotary_dim(), 64);
    }

    #[test]
    #[serial_test::serial]
    fn minimax_m3_hybrid_lightning_and_full_cached_decode_matches_uncached() {
        let cfg = tiny_minimax_m3_config();
        let mut model = MiniMaxM3ForCausalLM::new(cfg.clone()).unwrap();
        model.eval().unwrap();

        let ids = Array::from_i32_slice(&[1, 4, 8, 12, 16]).reshape(&[1, 5]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();

        let mut kv = model.create_cache(16);
        let mut mamba = model
            .create_mamba_cache()
            .expect("hybrid needs mamba cache");
        let prefill = Array::from_i32_slice(&[1, 4, 8]).reshape(&[1, 3]);
        let _ = model
            .forward_with_hybrid_cache(&prefill, None, Some(&mut kv), Some(&mut mamba))
            .unwrap();
        let step4 = model
            .forward_with_hybrid_cache_last(
                &Array::from_i32_slice(&[12]).reshape(&[1, 1]),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        let step5 = model
            .forward_with_hybrid_cache_last(
                &Array::from_i32_slice(&[16]).reshape(&[1, 1]),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .unwrap();
        step4.eval();
        step5.eval();

        let vocab = cfg.vocab_size as usize;
        let want = &full.as_slice::<f32>()[4 * vocab..5 * vocab];
        let got = step5.as_slice::<f32>();
        let max_diff = want
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "MiniMax-M3 cached vs uncached diff {max_diff}"
        );
    }

    #[test]
    #[serial_test::serial]
    fn minimax_m3_sanitize_and_placeholder_offload() {
        let mut raw = HashMap::new();
        raw.insert(
            "model.layers.1.self_attn.out_proj.weight".to_string(),
            Array::ones_f32(&[16, 32]),
        );
        for e in 0..2 {
            raw.insert(
                format!("model.layers.1.block_sparse_moe.experts.{e}.w1.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.block_sparse_moe.experts.{e}.w3.weight"),
                Array::ones_f32(&[16, 16]),
            );
            raw.insert(
                format!("model.layers.1.block_sparse_moe.experts.{e}.w2.weight"),
                Array::ones_f32(&[16, 16]),
            );
        }
        let clean = sanitize_minimax_m3_weights(raw).unwrap();
        assert!(clean.contains_key("model.layers.1.self_attn.o_proj.weight"));
        assert_eq!(
            clean["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape(),
            &[2, 16, 16]
        );

        let mut model = MiniMaxM3ForCausalLM::new(tiny_minimax_m3_config()).unwrap();
        assert!(!model.requires_expert_offloading());
        model.use_placeholder_experts();
        assert!(model.requires_expert_offloading());
    }
}
