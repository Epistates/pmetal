//! Qwen3DSpark draft model with Markov chain head (`architectures: ["Qwen3DSparkModel"]`).
//!
//! Used by `ACE-Music/ACE-Music-V1-Flash` (`drafter/`) alongside the looped
//! Qwen3.5 target model:
//!
//! - 5 bidirectional full-attention Qwen3 layers (`hidden_size = 2048`,
//!   `num_attention_heads = 8`, `num_key_value_heads = 2`, `head_dim = 256`,
//!   `rope_theta = 10_000_000.0`, `block_size = 8`, `logits_start = 0`).
//! - `fc` (`5 * hidden -> hidden`) + `hidden_norm` projecting concatenated
//!   target hidden taps at `target_layer_ids` (selected by loop depth via
//!   `target_layer_ids_by_depth`).
//! - Rank-256 `VanillaMarkov` head (`markov_head.markov_w1`, `markov_head.markov_w2`)
//!   adding `w2(w1[prev_token])` bias per block position so drafted tokens are
//!   conditioned sequentially without rerunning the transformer backbone.

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, ModuleParametersExt, Param, VisitLinears, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::native_weight::QuantParams;
use serde::{Deserialize, Serialize};

use super::dflash_draft::{
    DFlashDecoderLayer, DFlashDraftConfig, DFlashExtras, make_context_cache,
};
use crate::loader::load_safetensors_file;

/// Configuration for [`Qwen3DSparkDraftModel`] (`drafter/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3DSparkConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    pub vocab_size: i32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: i32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_block_size")]
    pub block_size: i32,
    pub mask_token_id: i32,
    #[serde(default = "default_markov_rank")]
    pub markov_rank: i32,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub target_layer_ids_by_depth: HashMap<String, Vec<usize>>,
}

fn default_model_type() -> String {
    "qwen3".to_string()
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_max_pos() -> i32 {
    262_144
}
fn default_block_size() -> i32 {
    8
}
fn default_markov_rank() -> i32 {
    256
}

impl Qwen3DSparkConfig {
    /// Load from `drafter/config.json`.
    pub fn from_file(path: &Path) -> Result<Self, Exception> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Exception::custom(format!("read {}: {e}", path.display())))?;
        serde_json::from_str(&raw)
            .map_err(|e| Exception::custom(format!("parse {}: {e}", path.display())))
    }

    /// Resolve target layer indices for a given loop depth (`1`, `2`, or `3`).
    pub fn target_layers_for_depth(&self, depth: usize) -> Vec<usize> {
        if let Some(taps) = self.target_layer_ids_by_depth.get(&depth.to_string())
            && !taps.is_empty()
        {
            return taps.clone();
        }
        self.target_layer_ids.clone()
    }

    /// RoPE base frequency (`rope_theta` or `rope_parameters.rope_theta`).
    pub fn rope_theta(&self) -> f32 {
        self.rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|p| p.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
                    .map(|v| v as f32)
            })
            .unwrap_or(10_000_000.0)
    }

    /// Build a [`DFlashDraftConfig`] for reusing [`DFlashDecoderLayer`].
    pub fn to_dflash_config(&self, depth: usize) -> DFlashDraftConfig {
        let taps = self.target_layers_for_depth(depth);
        DFlashDraftConfig {
            architectures: self.architectures.clone(),
            model_type: self.model_type.clone(),
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            intermediate_size: self.intermediate_size,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            rms_norm_eps: self.rms_norm_eps,
            vocab_size: self.vocab_size,
            max_position_embeddings: self.max_position_embeddings,
            rope_theta: Some(self.rope_theta()),
            head_dim: self.head_dim,
            tie_word_embeddings: false,
            attention_bias: self.attention_bias,
            rope_scaling: None,
            rope_parameters: self.rope_parameters.clone(),
            block_size: self.block_size,
            layer_types: None,
            sliding_window: None,
            is_causal: Some(false),
            dflash_config: DFlashExtras {
                target_layer_ids: taps.into_iter().map(|i| i as i32).collect(),
                mask_token_id: self.mask_token_id,
                block_size: Some(self.block_size),
                ..Default::default()
            },
        }
    }
}

/// Rank-256 Markov bias head (`markov_w1` indexed by previous target token,
/// `markov_w2` projecting to the active vocabulary).
#[derive(Debug)]
pub struct VanillaMarkovHead {
    pub markov_w1: nn::Embedding,
    pub markov_w2: nn::Linear,
    /// Optional row-subsetted `markov_w2` for stage-restricted vocabularies.
    pub restricted_w2: Option<nn::Linear>,
}
impl_module_params!(VanillaMarkovHead; markov_w1, markov_w2);

impl VanillaMarkovHead {
    pub fn new(vocab_size: i32, rank: i32) -> Result<Self, Exception> {
        Ok(Self {
            markov_w1: nn::Embedding::new(vocab_size, rank)?,
            markov_w2: nn::LinearBuilder::new(rank, vocab_size)
                .bias(false)
                .build()?,
            restricted_w2: None,
        })
    }

    /// Compute logit bias `[batch, out_vocab]` given the previous target token ID `[batch]`.
    pub fn step_bias(&mut self, prev_token_ids: &Array) -> Result<Array, Exception> {
        let emb = self.markov_w1.forward(prev_token_ids);
        if let Some(ref mut sub) = self.restricted_w2 {
            Ok(sub.forward(&emb))
        } else {
            Ok(self.markov_w2.forward(&emb))
        }
    }

    /// Restrict `markov_w2` output rows to `ids` (sorted target token IDs).
    pub fn set_allowed_rows(&mut self, ids: &[i32]) {
        let idx = Array::from_i32_slice(ids);
        let sub_w = self.markov_w2.weight.value.take_axis(&idx, 0);
        sub_w.eval();
        let mut linear =
            nn::LinearBuilder::new(self.markov_w2.weight.value.dim(1), ids.len() as i32)
                .bias(false)
                .build()
                .expect("LinearBuilder");
        linear.weight = Param::new(sub_w);
        self.restricted_w2 = Some(linear);
    }

    /// Clear row restriction on `markov_w2`.
    pub fn clear_allowed_rows(&mut self) {
        self.restricted_w2 = None;
    }
}

/// Qwen3DSpark drafter model (`Qwen3DSparkModel`).
#[derive(Debug)]
pub struct Qwen3DSparkDraftModel {
    pub config: Qwen3DSparkConfig,
    pub dflash_config: DFlashDraftConfig,
    pub target_layers: Vec<usize>,
    pub layers: Vec<DFlashDecoderLayer>,
    pub fc: nn::Linear,
    pub hidden_norm: nn::RmsNorm,
    pub norm: nn::RmsNorm,
    pub markov_head: VanillaMarkovHead,
    /// Active `block_size` (8). Anchor sits at slot 0, and slot `0..block_size`
    /// all predict draft tokens (`logits_start = 0`).
    pub block_size: usize,
}
impl_module_params!(Qwen3DSparkDraftModel; layers, fc, hidden_norm, norm, markov_head);

impl Qwen3DSparkDraftModel {
    /// Load a `Qwen3DSparkModel` from a `drafter/` directory for a given loop depth.
    pub fn load(
        drafter_dir: &Path,
        loop_depth: usize,
        quant: Option<QuantParams>,
    ) -> Result<Self, Exception> {
        let config = Qwen3DSparkConfig::from_file(&drafter_dir.join("config.json"))?;
        let dflash_config = config.to_dflash_config(loop_depth);
        dflash_config.validate()?;
        let target_layers = config.target_layers_for_depth(loop_depth);
        if target_layers.is_empty() {
            return Err(Exception::custom(
                "Qwen3DSpark requires non-empty target_layer_ids",
            ));
        }

        let layers = (0..config.num_hidden_layers as usize)
            .map(|layer| DFlashDecoderLayer::new(&dflash_config, layer))
            .collect::<Result<Vec<_>, _>>()?;
        let fc = nn::LinearBuilder::new(
            target_layers.len() as i32 * config.hidden_size,
            config.hidden_size,
        )
        .bias(false)
        .build()?;
        let hidden_norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let markov_head = VanillaMarkovHead::new(config.vocab_size, config.markov_rank)?;
        let block_size = config.block_size as usize;

        let mut model = Self {
            config,
            dflash_config,
            target_layers,
            layers,
            fc,
            hidden_norm,
            norm,
            markov_head,
            block_size,
        };

        let weights_path = drafter_dir.join("model.safetensors");
        let weights = load_safetensors_file(&weights_path)
            .map_err(|e| Exception::custom(format!("load {}: {e}", weights_path.display())))?;
        model.load_weights(&weights)?;

        if let Some(params) = quant {
            model.quantize_backbone(params)?;
        }
        model.eval()?;
        Ok(model)
    }

    fn load_weights(&mut self, weights: &HashMap<String, Array>) -> Result<(), Exception> {
        let get = |key: &str| -> Result<Array, Exception> {
            weights
                .get(key)
                .cloned()
                .ok_or_else(|| Exception::custom(format!("Qwen3DSpark missing weight `{key}`")))
        };

        self.fc.weight = Param::new(get("fc.weight")?);
        self.hidden_norm.weight = Param::new(get("hidden_norm.weight")?);
        self.norm.weight = Param::new(get("norm.weight")?);
        self.markov_head.markov_w1.weight = Param::new(get("markov_head.markov_w1.weight")?);
        self.markov_head.markov_w2.weight = Param::new(get("markov_head.markov_w2.weight")?);

        for (i, layer) in self.layers.iter_mut().enumerate() {
            let p = format!("layers.{i}.");
            layer.input_layernorm.weight = Param::new(get(&format!("{p}input_layernorm.weight"))?);
            layer.post_attention_layernorm.weight =
                Param::new(get(&format!("{p}post_attention_layernorm.weight"))?);
            layer.self_attn.q_norm.weight =
                Param::new(get(&format!("{p}self_attn.q_norm.weight"))?);
            layer.self_attn.k_norm.weight =
                Param::new(get(&format!("{p}self_attn.k_norm.weight"))?);
            layer.self_attn.q_proj.weight =
                Param::new(get(&format!("{p}self_attn.q_proj.weight"))?);
            layer.self_attn.k_proj.weight =
                Param::new(get(&format!("{p}self_attn.k_proj.weight"))?);
            layer.self_attn.v_proj.weight =
                Param::new(get(&format!("{p}self_attn.v_proj.weight"))?);
            layer.self_attn.o_proj.weight =
                Param::new(get(&format!("{p}self_attn.o_proj.weight"))?);
            layer.mlp.gate_proj.weight = Param::new(get(&format!("{p}mlp.gate_proj.weight"))?);
            layer.mlp.up_proj.weight = Param::new(get(&format!("{p}mlp.up_proj.weight"))?);
            layer.mlp.down_proj.weight = Param::new(get(&format!("{p}mlp.down_proj.weight"))?);
        }
        Ok(())
    }

    /// Quantize `fc` and the 5 attention/MLP layers (`markov_head` stays bf16).
    pub fn quantize_backbone(&mut self, params: QuantParams) -> Result<(), Exception> {
        let mut result = Ok(());
        VisitLinears::visit_linears_mut(&mut self.fc, "fc", &mut |_, linear| {
            if result.is_ok() {
                result = linear.quantize(params);
            }
        });
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("layers.{i}");
            VisitLinears::visit_linears_mut(layer, &prefix, &mut |_, linear| {
                if result.is_ok() {
                    result = linear.quantize(params);
                }
            });
        }
        result
    }

    /// Build fresh context caches for one sequence up to `context` tokens.
    pub fn make_cache(&self, context: usize) -> Vec<KVCache> {
        make_context_cache(&self.dflash_config, context)
    }

    /// Run the drafter backbone over `block_embedding` (`[B, block_size, hidden]`),
    /// appending `target_hidden` (`[B, new_ctx, taps * hidden]`) into `cache`.
    ///
    /// Returns normalized final hidden states `[B, block_size, hidden]`.
    pub fn forward_block(
        &mut self,
        block_embedding: &Array,
        target_hidden: &Array,
        cache: &mut [KVCache],
    ) -> Result<Array, Exception> {
        let fused = if target_hidden.dim(1) > 0 {
            self.hidden_norm.forward(&self.fc.forward(target_hidden))
        } else {
            ops::zeros(
                &[block_embedding.dim(0), 0, self.config.hidden_size],
                block_embedding.dtype(),
            )
        };
        let mut hidden = block_embedding.clone();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            hidden = layer.forward(&hidden, &fused, cache.get_mut(i))?;
        }
        Ok(self.norm.forward(&hidden))
    }

    /// Restrict `markov_w2` to a stage vocabulary (`ids`), or clear restriction when `None`.
    pub fn set_stage_vocab(&mut self, ids: Option<&[i32]>) {
        match ids {
            Some(ids) => self.markov_head.set_allowed_rows(ids),
            None => self.markov_head.clear_allowed_rows(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::Dtype;

    #[test]
    fn config_resolves_target_layers_by_depth() {
        let json = r#"{
            "architectures": ["Qwen3DSparkModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 5,
            "intermediate_size": 6144,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 280845,
            "block_size": 8,
            "mask_token_id": 248077,
            "markov_rank": 256,
            "target_layer_ids": [1, 6, 23, 26, 29],
            "target_layer_ids_by_depth": {
                "1": [1, 6, 15, 18, 21],
                "2": [1, 6, 23, 26, 29],
                "3": [1, 6, 31, 34, 37]
            }
        }"#;
        let cfg: Qwen3DSparkConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.target_layers_for_depth(1), vec![1, 6, 15, 18, 21]);
        assert_eq!(cfg.target_layers_for_depth(2), vec![1, 6, 23, 26, 29]);
        assert_eq!(cfg.target_layers_for_depth(3), vec![1, 6, 31, 34, 37]);
        let df = cfg.to_dflash_config(3);
        assert_eq!(df.target_layer_ids(), vec![1, 6, 31, 34, 37]);
        assert_eq!(df.block_size(), 8);
        assert!(!df.layer_is_causal(0));
    }

    #[test]
    fn markov_head_row_restriction_matches_full_slice() {
        let mut head = VanillaMarkovHead::new(8, 4).unwrap();
        let prev = Array::from_i32_slice(&[3]);
        let full = head.step_bias(&prev).unwrap();
        full.eval();
        let full_v = full
            .as_dtype(Dtype::Float32.as_i32())
            .to_f32_vec(8)
            .unwrap();

        head.set_allowed_rows(&[1, 5, 7]);
        let sub = head.step_bias(&prev).unwrap();
        sub.eval();
        let sub_v = sub.as_dtype(Dtype::Float32.as_i32()).to_f32_vec(3).unwrap();
        assert!((sub_v[0] - full_v[1]).abs() < 1e-5);
        assert!((sub_v[1] - full_v[5]).abs() < 1e-5);
        assert!((sub_v[2] - full_v[7]).abs() < 1e-5);
    }
}
