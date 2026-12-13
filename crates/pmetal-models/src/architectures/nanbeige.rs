//! Nanbeige looped decoder model architecture (`nanbeige`, `NanbeigeForCausalLM`).
//!
//! Implements Nanbeige 4.x (e.g., `Nanbeige/Nanbeige4.3-3B`), a Llama-style
//! pre-norm GQA decoder whose `num_hidden_layers` physical layers are executed
//! `effective_num_loops()` times sequentially. Each `(loop_idx, layer_idx)` step
//! addresses its own KV cache slot `loop_idx * num_hidden_layers + layer_idx`,
//! while sharing the underlying layer weights across loops.

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::rope::{RopeConfig, RotaryEmbedding};
use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::{
    GqaAttnParams, PreNormDecoderLayer, RopeMode, SwiGluMlp, build_gqa_projections, build_lm_head,
    gqa_sdpa_forward, project_lm_head, resolve_causal_mask,
};
use crate::{
    impl_attention_module, impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config,
    impl_model_forwards,
};

/// Nanbeige model configuration (`model_type: "nanbeige"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NanbeigeConfig {
    /// Model type identifier.
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Intermediate MLP dimension.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    /// Number of physical transformer layers.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Number of key/value heads (defaults to `num_attention_heads`).
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Per-head dimension (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Hidden activation function (must be `"silu"`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Maximum position embeddings.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional RoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional transformers v5 `rope_parameters` configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<serde_json::Value>,
    /// Whether attention projections use bias.
    #[serde(default)]
    pub attention_bias: bool,
    /// Whether output LM head shares embedding weights.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Number of sequential passes through the physical decoder layers.
    #[serde(default = "default_num_loops")]
    pub num_loops: i32,
    /// Optional per-intermediate-loop loss weights; when non-empty, the effective
    /// loop count is `loop_loss_weights.len() + 1`, matching `modeling_nanbeige.py`.
    #[serde(default)]
    pub loop_loss_weights: Vec<f32>,
    /// When `true`, apply `model.norm` only after the final loop rather than at
    /// the end of every loop.
    #[serde(default)]
    pub skip_loop_final_norm: bool,
}

fn default_model_type() -> String {
    "nanbeige".to_string()
}
fn default_vocab_size() -> i32 {
    32000
}
fn default_hidden_size() -> i32 {
    4096
}
fn default_intermediate_size() -> i32 {
    11008
}
fn default_num_hidden_layers() -> i32 {
    32
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_max_position_embeddings() -> i32 {
    2048
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_num_loops() -> i32 {
    1
}

impl NanbeigeConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), Exception> {
        if self.hidden_act != "silu" {
            return Err(Exception::custom(format!(
                "Nanbeige: unsupported hidden_act {:?} (expected \"silu\")",
                self.hidden_act
            )));
        }
        if self.num_hidden_layers <= 0 {
            return Err(Exception::custom(format!(
                "Nanbeige: num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        if self.num_attention_heads <= 0 {
            return Err(Exception::custom(format!(
                "Nanbeige: num_attention_heads must be > 0, got {}",
                self.num_attention_heads
            )));
        }
        Ok(())
    }

    /// Number of key/value heads (defaults to `num_attention_heads`).
    pub fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Per-head dimension (uses explicit `head_dim` when present).
    pub fn get_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Effective number of sequential passes over the physical layers.
    pub fn effective_num_loops(&self) -> usize {
        if !self.loop_loss_weights.is_empty() {
            self.loop_loss_weights.len() + 1
        } else {
            self.num_loops.max(1) as usize
        }
    }

    /// Total logical KV cache layers (`effective_num_loops * num_hidden_layers`).
    pub fn total_cache_layers(&self) -> usize {
        self.effective_num_loops() * (self.num_hidden_layers.max(0) as usize)
    }

    /// Build rotary embedding from `rope_scaling` / `rope_parameters` / `rope_theta`.
    pub fn rotary(&self) -> Result<RotaryEmbedding, Exception> {
        crate::common::rotary_embedding(
            &self.model_type,
            self.get_head_dim(),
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

impl Default for NanbeigeConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: 166144,
            hidden_size: 3072,
            intermediate_size: 10752,
            num_hidden_layers: 22,
            num_attention_heads: 48,
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            hidden_act: default_hidden_act(),
            max_position_embeddings: 524288,
            rms_norm_eps: 1e-5,
            rope_theta: 120_000_000.0,
            rope_scaling: None,
            rope_parameters: None,
            attention_bias: false,
            tie_word_embeddings: false,
            num_loops: 2,
            loop_loss_weights: Vec::new(),
            skip_loop_final_norm: false,
        }
    }
}

impl_model_config!(NanbeigeConfig {
    num_kv_heads: |s| s.num_kv_heads(),
    head_dim: |s| s.get_head_dim(),
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s.rope_theta,
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

/// Nanbeige self-attention layer.
#[derive(Debug, Clone)]
pub struct NanbeigeAttention {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rotary: RotaryEmbedding,
    pub layer_id: usize,
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
}
impl_module_params!(NanbeigeAttention; q_proj, k_proj, v_proj, o_proj);

impl NanbeigeAttention {
    /// Create a new Nanbeige attention layer.
    pub fn new(config: &NanbeigeConfig, layer_id: usize) -> Result<Self, Exception> {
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
            config.attention_bias,
            config.attention_bias,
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

    /// Forward pass with optional KV cache (keyed by logical loop-layer index).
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
impl_attention_module!(NanbeigeAttention);

/// Nanbeige SwiGLU MLP layer.
pub type NanbeigeMLP = SwiGluMlp;

/// Nanbeige pre-norm decoder layer.
pub type NanbeigeDecoderLayer = PreNormDecoderLayer<NanbeigeAttention, NanbeigeMLP>;

impl NanbeigeDecoderLayer {
    /// Create a new Nanbeige physical decoder layer.
    pub fn new(config: &NanbeigeConfig, layer_id: usize) -> Result<Self, Exception> {
        Ok(Self {
            self_attn: NanbeigeAttention::new(config, layer_id)?,
            mlp: NanbeigeMLP::new(config)?,
            input_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            post_attention_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
        })
    }
}

/// Nanbeige base transformer model (looped across `effective_num_loops` passes).
#[derive(Debug, Clone)]
pub struct NanbeigeModel {
    pub config: NanbeigeConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<NanbeigeDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(NanbeigeModel; embed_tokens, layers, norm);

impl NanbeigeModel {
    /// Create a new Nanbeige model.
    pub fn new(config: NanbeigeConfig) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers)
            .map(|layer_id| NanbeigeDecoderLayer::new(&config, layer_id as usize))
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

    impl_model_forwards!();

    /// Forward pass with looped decoder execution and optional DFlash capture.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let mut hidden_states = Module::forward(&mut self.embed_tokens, input_ids)?;
        let causal_mask =
            resolve_causal_mask(mask.is_some(), cache.is_some(), true, input_ids.dim(1))?;
        let effective_mask = causal_mask.as_ref().or(mask);

        let num_loops = self.config.effective_num_loops();
        let num_physical = self.layers.len();
        let use_ckpt = self.grad_checkpoint && cache.is_none();

        for loop_idx in 0..num_loops {
            for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                let cache_layer_idx = loop_idx * num_physical + layer_idx;
                let layer_cache = cache.as_deref_mut().map(|c| (c, cache_layer_idx));
                hidden_states = if use_ckpt {
                    checkpointed_layer(
                        layer,
                        &hidden_states,
                        effective_mask,
                        positions,
                        |l, x, m, p| l.forward_with_cache(x, m, None, p),
                    )?
                } else {
                    layer.forward_with_cache(
                        &hidden_states,
                        effective_mask,
                        layer_cache,
                        positions,
                    )?
                };
                if let Some(buf) = capture.as_deref_mut()
                    && buf.wants_hidden_for(cache_layer_idx)
                {
                    buf.record_hidden(cache_layer_idx, hidden_states.clone());
                }
            }
            if !self.config.skip_loop_final_norm {
                hidden_states = Module::forward(&mut self.norm, &hidden_states)?;
            }
        }

        if self.config.skip_loop_final_norm {
            hidden_states = Module::forward(&mut self.norm, &hidden_states)?;
        }

        Ok(hidden_states)
    }
}

/// Nanbeige causal language model.
#[derive(Debug, Clone)]
pub struct NanbeigeForCausalLM {
    pub model: NanbeigeModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(NanbeigeForCausalLM; model, lm_head);

impl NanbeigeForCausalLM {
    /// Create a new Nanbeige causal LM.
    pub fn new(config: NanbeigeConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = NanbeigeModel::new(config)?;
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

    /// Forward pass returning un-normalized decoder hidden states (`[B, L, H]`).
    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.model.forward_with_cache(input_ids, mask, cache)
    }

    /// Project decoder hidden states to vocabulary logits (`[B, L, V]`).
    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    /// Create a KV cache sized for all `effective_num_loops * num_hidden_layers`
    /// logical layer steps.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(KVCacheConfig::new(
            self.model.config.total_cache_layers(),
            max_seq_len,
            self.model.config.num_kv_heads() as usize,
            self.model.config.get_head_dim() as usize,
        ))
    }

    /// Get configuration.
    pub fn config(&self) -> &NanbeigeConfig {
        &self.model.config
    }

    /// Enable gradient checkpointing for memory-efficient training.
    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    /// Disable gradient checkpointing.
    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }
}

impl_causal_lm_model!(NanbeigeForCausalLM, NanbeigeConfig);

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny_nanbeige_config(num_loops: i32, skip_loop_final_norm: bool) -> NanbeigeConfig {
        NanbeigeConfig {
            model_type: "nanbeige".to_string(),
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            hidden_act: "silu".to_string(),
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            attention_bias: false,
            tie_word_embeddings: false,
            num_loops,
            loop_loss_weights: Vec::new(),
            skip_loop_final_norm,
        }
    }

    #[test]
    fn parses_real_nanbeige_43_3b_config() {
        let json = r#"{
          "architectures": ["NanbeigeForCausalLM"],
          "attention_bias": false,
          "attention_dropout": 0.0,
          "bos_token_id": 166100,
          "eos_token_id": 166101,
          "head_dim": 128,
          "hidden_act": "silu",
          "hidden_size": 3072,
          "initializer_range": 0.02,
          "intermediate_size": 10752,
          "kv_channels": 128,
          "loop_loss_weights": [],
          "max_position_embeddings": 524288,
          "model_type": "nanbeige",
          "num_attention_heads": 48,
          "num_hidden_layers": 22,
          "num_key_value_heads": 8,
          "num_loops": 2,
          "rms_norm_eps": 1e-05,
          "rope_scaling": null,
          "rope_theta": 120000000,
          "skip_loop_final_norm": false,
          "tie_word_embeddings": false,
          "vocab_size": 166144
        }"#;
        let cfg: NanbeigeConfig = json5::from_str(json).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.get_head_dim(), 128);
        assert_eq!(cfg.num_kv_heads(), 8);
        assert_eq!(cfg.effective_num_loops(), 2);
        assert_eq!(cfg.total_cache_layers(), 44);
    }

    #[test]
    fn looped_cached_decode_matches_uncached_forward() {
        for skip_loop_final_norm in [false, true] {
            let cfg = tiny_nanbeige_config(2, skip_loop_final_norm);
            let mut model = NanbeigeForCausalLM::new(cfg).unwrap();
            model.eval().unwrap();

            let full_ids = Array::from_i32_slice(&[1, 5, 9, 13, 17]).reshape(&[1, 5]);
            let full_logits = model.forward(&full_ids, None).unwrap();
            full_logits.eval();

            let mut cache = model.create_cache(16);
            let prefill_ids = Array::from_i32_slice(&[1, 5, 9]).reshape(&[1, 3]);
            let _ = model
                .forward_with_cache(&prefill_ids, None, Some(&mut cache))
                .unwrap();

            let step4 = model
                .forward_with_cache_last(
                    &Array::from_i32_slice(&[13]).reshape(&[1, 1]),
                    None,
                    Some(&mut cache),
                )
                .unwrap();
            let step5 = model
                .forward_with_cache_last(
                    &Array::from_i32_slice(&[17]).reshape(&[1, 1]),
                    None,
                    Some(&mut cache),
                )
                .unwrap();
            step4.eval();
            step5.eval();

            assert_eq!(cache.config().num_layers, 4);
            assert_eq!(cache.seq_len(), 5);

            let full_data = full_logits.as_slice::<f32>();
            let vocab = 32usize;
            let last_uncached = &full_data[4 * vocab..5 * vocab];
            let last_cached = step5.as_slice::<f32>();
            let max_diff = last_uncached
                .iter()
                .zip(last_cached.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "skip_loop_final_norm={skip_loop_final_norm}: cached vs uncached diff {max_diff}"
            );
        }
    }

    #[test]
    fn two_loops_differ_from_single_loop_and_populate_all_slots() {
        let cfg1 = tiny_nanbeige_config(1, false);
        let mut model1 = NanbeigeForCausalLM::new(cfg1).unwrap();
        let mut model2 = model1.clone();
        model2.model.config.num_loops = 2;

        let ids = Array::from_i32_slice(&[2, 4, 6]).reshape(&[1, 3]);
        let mut c1 = model1.create_cache(8);
        let mut c2 = model2.create_cache(8);
        let out1 = model1
            .forward_with_cache(&ids, None, Some(&mut c1))
            .unwrap();
        let out2 = model2
            .forward_with_cache(&ids, None, Some(&mut c2))
            .unwrap();
        out1.eval();
        out2.eval();

        assert_eq!(c1.config().num_layers, 2);
        assert_eq!(c2.config().num_layers, 4);
        assert_eq!(c2.rope_offset_for(3), 3);

        let diff = out1
            .as_slice::<f32>()
            .iter()
            .zip(out2.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff > 1e-4, "2-loop output unexpectedly matched 1-loop");
    }
}
