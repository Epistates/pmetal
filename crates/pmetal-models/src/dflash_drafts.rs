//! Both generations of DFlash draft model behind one interface: telling them
//! apart, loading them strictly, and drafting a block.
//!
//! A checkpoint is DFlash 2 when its `config.json` declares the
//! `DFlash2DraftModel` architecture, as the reference implementation decides;
//! anything else with a `dflash_config` is the first generation. Both draft
//! the same way from the caller's side: embed the block `[anchor, mask, ...]`
//! with the target's embedding, hand over the target's tapped hidden states
//! for the context decided since the last draft, and lend the target's LM
//! head. The first generation guesses each position's argmax; DFlash 2 walks
//! its candidate selector.

use std::path::Path;

use pmetal_cache::kv_cache::KVCache;
use pmetal_runtime::compat::{Array, Exception, ModuleParametersExt, ops};
use pmetal_runtime::native_weight::QuantParams;

use crate::architectures::dflash_draft::{
    DFlashDraftConfig, DFlashDraftModel, LoadReport, make_context_cache,
};
use crate::architectures::dflash2_draft::DFlash2DraftModel;
use crate::architectures::qwen3_dspark::{Qwen3DSparkConfig, Qwen3DSparkDraftModel};

/// A DFlash draft model of either generation (including `Qwen3DSparkModel`).
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per loaded drafter; the size difference is irrelevant next to its weights"
)]
#[non_exhaustive]
pub enum DFlashDraft {
    /// `DFlashDraftModel`: per-position argmax.
    V1(DFlashDraftModel),
    /// `DFlash2DraftModel`: dynamic convolutions and a candidate selector.
    V2(DFlash2DraftModel),
    /// `Qwen3DSparkModel`: block-diffusion backbone + sequential `VanillaMarkovHead`.
    DSpark(Qwen3DSparkDraftModel),
}

impl From<DFlashDraftModel> for DFlashDraft {
    fn from(model: DFlashDraftModel) -> Self {
        Self::V1(model)
    }
}

impl From<DFlash2DraftModel> for DFlashDraft {
    fn from(model: DFlash2DraftModel) -> Self {
        Self::V2(model)
    }
}

impl From<Qwen3DSparkDraftModel> for DFlashDraft {
    fn from(model: Qwen3DSparkDraftModel) -> Self {
        Self::DSpark(model)
    }
}

impl DFlashDraft {
    pub fn config(&self) -> &DFlashDraftConfig {
        match self {
            Self::V1(m) => &m.config,
            Self::V2(m) => &m.config,
            Self::DSpark(m) => &m.dflash_config,
        }
    }

    /// Whether this is a DFlash 2 draft.
    pub fn is_dflash2(&self) -> bool {
        matches!(self, Self::V2(_))
    }

    /// Whether this is a `Qwen3DSparkModel` draft.
    pub fn is_dspark(&self) -> bool {
        matches!(self, Self::DSpark(_))
    }

    /// Tokens per drafted block, the anchor included.
    pub fn block_size(&self) -> usize {
        self.config().block_size() as usize
    }

    /// Token id filling the block's guessed positions.
    pub fn mask_token_id(&self) -> i32 {
        self.config().dflash_config.mask_token_id
    }

    /// Target layers whose output the draft reads, in the order it
    /// concatenates them.
    pub fn target_layer_ids(&self) -> Vec<usize> {
        self.config().target_layer_ids()
    }

    pub fn num_layers(&self) -> usize {
        self.config().num_hidden_layers as usize
    }

    /// A KV cache per layer holding the context, with room for `context`
    /// positions (a sliding layer keeps its window).
    pub fn make_cache(&self, context: usize) -> Vec<KVCache> {
        make_context_cache(self.config(), context)
    }

    /// Pack every projection for MLX's quantized matmul.
    pub fn quantize(&mut self, params: QuantParams) -> Result<(), Exception> {
        match self {
            Self::V1(m) => m.quantize(params),
            Self::V2(m) => m.quantize(params),
            Self::DSpark(m) => m.quantize_backbone(params),
        }
    }

    /// The block's embedding as the draft takes it: the target's, scaled by
    /// the config's `input_embedding_scale`.
    fn scale_embedding(&self, embedding: &Array) -> Array {
        let scale = self.config().input_embedding_scale();
        if scale == 1.0 {
            embedding.clone()
        } else {
            embedding.multiply(&Array::from_f32(scale).as_dtype(embedding.dtype().as_i32()))
        }
    }

    /// Guess the `guesses` tokens after the block's anchor, `[1, guesses]`
    /// (lazy, unsigned ids).
    ///
    /// `block_embedding` `[1, L, hidden]` is the target's embedding of the
    /// block `[anchor, mask, ...]` and `anchor` its first token;
    /// `target_hidden` `[1, T, taps * hidden]` holds the target's tapped
    /// states for the `T` context positions decided since the last draft,
    /// which join `cache`; `lm_head` is the target's LM head. `guesses` is at
    /// most `L - 1`.
    pub fn propose(
        &mut self,
        block_embedding: &Array,
        anchor: i32,
        target_hidden: &Array,
        cache: &mut [KVCache],
        lm_head: &mut dyn FnMut(&Array) -> Result<Array, Exception>,
        guesses: usize,
    ) -> Result<Array, Exception> {
        let block = block_embedding.dim(1);
        let guesses = guesses as i32;
        if guesses < 1 || guesses >= block {
            return Err(Exception::custom(format!(
                "DFlash draft: {guesses} guesses from a block of {block}"
            )));
        }
        let embedding = self.scale_embedding(block_embedding);
        match self {
            Self::V1(model) => {
                let logits = v1_logits(model, &embedding, target_hidden, cache, lm_head, guesses)?;
                Ok(ops::argmax_axis(&logits, -1))
            }
            Self::V2(model) => {
                let anchor = Array::from_slice(&[anchor], &[1]);
                let path = model.propose(&embedding, &anchor, target_hidden, cache, lm_head)?;
                Ok(path.slice(&[0, 0], &[1, guesses]))
            }
            Self::DSpark(model) => dspark_propose(
                model,
                &embedding,
                anchor,
                target_hidden,
                cache,
                lm_head,
                guesses,
            ),
        }
    }

    /// The first generation's logits for the `guesses` positions after the
    /// anchor, `[1, guesses, vocab]`, which a tree verify branches on. `None`
    /// for DFlash 2 and DSpark, whose guesses depend on a sequential path selector
    /// or Markov transition chain rather than independent per-position logits.
    pub fn guess_logits(
        &mut self,
        block_embedding: &Array,
        target_hidden: &Array,
        cache: &mut [KVCache],
        lm_head: &mut dyn FnMut(&Array) -> Result<Array, Exception>,
        guesses: usize,
    ) -> Result<Option<Array>, Exception> {
        let embedding = self.scale_embedding(block_embedding);
        match self {
            Self::V1(model) => v1_logits(
                model,
                &embedding,
                target_hidden,
                cache,
                lm_head,
                guesses as i32,
            )
            .map(Some),
            Self::V2(_) | Self::DSpark(_) => Ok(None),
        }
    }
}

fn dspark_propose(
    model: &mut Qwen3DSparkDraftModel,
    embedding: &Array,
    anchor: i32,
    target_hidden: &Array,
    cache: &mut [KVCache],
    lm_head: &mut dyn FnMut(&Array) -> Result<Array, Exception>,
    guesses: i32,
) -> Result<Array, Exception> {
    let hidden = model.forward_block(embedding, target_hidden, cache)?;
    let dim = hidden.dim(2);
    let suffix = hidden.slice(&[0, 1, 0], &[1, 1 + guesses, dim]);
    let base_logits = model.dflash_config.scale_logits(lm_head(&suffix)?);
    let vocab = base_logits.dim(2);
    let mut prev = anchor;
    let mut tokens = Vec::with_capacity(guesses as usize);
    for slot in 0..guesses {
        let slot_logits = base_logits
            .slice(&[0, slot, 0], &[1, slot + 1, vocab])
            .squeeze_axes(&[1]);
        let prev_arr = Array::from_slice(&[prev], &[1]);
        let bias = model.markov_head.step_bias(&prev_arr)?;
        let combined = slot_logits.add(&bias);
        let tok_arr = ops::argmax_axis(&combined, -1);
        tok_arr.eval();
        let tok = tok_arr.item_u32() as i32;
        tokens.push(tok);
        prev = tok;
    }
    Ok(Array::from_slice(&tokens, &[1, guesses]))
}

fn v1_logits(
    model: &mut DFlashDraftModel,
    embedding: &Array,
    target_hidden: &Array,
    cache: &mut [KVCache],
    lm_head: &mut dyn FnMut(&Array) -> Result<Array, Exception>,
    guesses: i32,
) -> Result<Array, Exception> {
    let hidden = model.draft_block(embedding, target_hidden, cache)?;
    let dim = hidden.dim(2);
    let suffix = hidden.slice(&[0, 1, 0], &[1, 1 + guesses, dim]);
    Ok(model.config.scale_logits(lm_head(&suffix)?))
}

/// Parse the draft config in `dir`.
pub fn read_dflash_config(dir: &Path) -> Result<DFlashDraftConfig, Exception> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| {
        Exception::custom(format!(
            "DFlash draft: failed to read {}: {e}",
            path.display()
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|e| {
        Exception::custom(format!(
            "DFlash draft: failed to parse {}: {e}",
            path.display()
        ))
    })
}

/// Quantization mode applied to a DFlash draft after loading.
///
/// DFlash speedup is sensitive to draft quality — 4-bit weight quantization
/// alone drops acceptance rates. `Fp8` keeps ±240 range which covers every
/// Linear layer in the upstream Qwen3-DFlash checkpoints and shaves ~50%
/// off draft memory vs BF16 with minimal acceptance-rate regression.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DFlashDraftQuant {
    /// Keep weights at their loaded dtype (typically BF16).
    #[default]
    None,
    /// Quantize every `.weight` tensor to FP8 (E4M3) in-place via
    /// [`crate::fp8_utils::quantize_model_linears`]. Leaves biases and
    /// normalisation scales alone.
    Fp8,
}

/// Load a first-generation DFlash draft model from a local directory.
///
/// Equivalent to
/// [`load_dflash_draft_from_dir_quantized`]`(dir, DFlashDraftQuant::None)`.
pub fn load_dflash_draft_from_dir(
    model_dir: impl AsRef<Path>,
) -> Result<(DFlashDraftModel, LoadReport), Exception> {
    load_dflash_draft_from_dir_quantized(model_dir, DFlashDraftQuant::None)
}

/// Load a first-generation DFlash draft model from a local directory with an
/// optional post-load weight quantization pass: the concrete model, which
/// training takes, and a [`LoadReport`] saying which parameter tensors were
/// assigned (it does not insist that all were; [`load_dflash_draft`] does).
///
/// Expects:
/// * `config.json` with the `DFlashDraftConfig` schema (including the
///   `dflash_config.target_layer_ids` / `mask_token_id` fields).
/// * One or more `*.safetensors` files whose weight names follow the
///   upstream naming described in [`DFlashDraftModel::load_weights`].
pub fn load_dflash_draft_from_dir_quantized(
    model_dir: impl AsRef<Path>,
    quant: DFlashDraftQuant,
) -> Result<(DFlashDraftModel, LoadReport), Exception> {
    let dir = model_dir.as_ref();
    let config = read_dflash_config(dir)?;
    if config.is_dflash2() {
        return Err(Exception::custom(format!(
            "DFlash draft {} is DFlash 2; load it with dflash_drafts::load_dflash_draft",
            dir.display()
        )));
    }
    let mut draft = DFlashDraftModel::new(config)?;
    let weights = crate::loader::load_weights(dir)
        .map_err(|e| Exception::custom(format!("DFlash draft: weight load failed: {e}")))?;
    let report = draft.load_weights(&weights)?;
    if quant == DFlashDraftQuant::Fp8 {
        crate::fp8_utils::quantize_model_linears(&mut draft)?;
    }
    Ok((draft, report))
}

/// Load the DFlash draft in `dir`, either generation, then optionally
/// quantize it.
///
/// Strict: every checkpoint tensor must fill a parameter and every parameter
/// be filled, or loading fails naming the difference.
pub fn load_dflash_draft(dir: &Path, quant: DFlashDraftQuant) -> Result<DFlashDraft, Exception> {
    let raw_cfg = std::fs::read_to_string(dir.join("config.json")).map_err(|e| {
        Exception::custom(format!(
            "DFlash draft: failed to read {}: {e}",
            dir.join("config.json").display()
        ))
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw_cfg).map_err(|e| {
        Exception::custom(format!(
            "DFlash draft: failed to parse {}: {e}",
            dir.join("config.json").display()
        ))
    })?;
    let is_dspark = val
        .get("architectures")
        .and_then(|v| v.as_array())
        .is_some_and(|archs| {
            archs
                .iter()
                .filter_map(|a| a.as_str())
                .any(|a| a.eq_ignore_ascii_case("Qwen3DSparkModel"))
        });
    if is_dspark {
        let spark_cfg = Qwen3DSparkConfig::from_file(&dir.join("config.json"))?;
        let default_depth = spark_cfg
            .target_layer_ids_by_depth
            .keys()
            .filter_map(|k| k.parse::<usize>().ok())
            .max()
            .unwrap_or(1);
        let mut model = Qwen3DSparkDraftModel::load(dir, default_depth, None)?;
        if quant == DFlashDraftQuant::Fp8 {
            crate::fp8_utils::quantize_model_linears(&mut model)?;
        }
        return Ok(DFlashDraft::DSpark(model));
    }
    let config: DFlashDraftConfig = serde_json::from_value(val).map_err(|e| {
        Exception::custom(format!(
            "DFlash draft: failed to parse {}: {e}",
            dir.join("config.json").display()
        ))
    })?;
    if config.is_dflash2() {
        let weights = crate::loader::load_weights(dir)
            .map_err(|e| Exception::custom(format!("DFlash draft: weight load failed: {e}")))?;
        let mut model = DFlash2DraftModel::new(config)?;
        model.load_weights(&weights)?;
        if quant == DFlashDraftQuant::Fp8 {
            crate::fp8_utils::quantize_model_linears(&mut model)?;
        }
        return Ok(DFlashDraft::V2(model));
    }
    let (model, report) = load_dflash_draft_from_dir_quantized(dir, quant)?;
    let expected = model.flatten_params().len();
    if report.loaded != expected || !report.skipped.is_empty() {
        return Err(Exception::custom(format!(
            "DFlash draft {}: filled {} of {expected} parameters; unrecognised: {:?}",
            dir.display(),
            report.loaded,
            report.skipped
        )));
    }
    Ok(DFlashDraft::V1(model))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dspark_draft_detection_and_propose_shape() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = serde_json::json!({
            "architectures": ["Qwen3DSparkModel"],
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": 32,
            "block_size": 4,
            "mask_token_id": 31,
            "markov_rank": 4,
            "target_layer_ids": [0, 1]
        });
        std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
        assert!(crate::dflash_drafter::is_dflash_draft(dir.path()));

        let dspark_cfg = Qwen3DSparkConfig::from_file(&dir.path().join("config.json")).unwrap();
        let dflash_cfg = dspark_cfg.to_dflash_config(1);
        let layers = vec![
            crate::architectures::dflash_draft::DFlashDecoderLayer::new(&dflash_cfg, 0).unwrap(),
        ];
        let model = Qwen3DSparkDraftModel {
            config: dspark_cfg,
            dflash_config: dflash_cfg,
            target_layers: vec![0, 1],
            layers,
            fc: pmetal_runtime::compat::nn::LinearBuilder::new(32, 16)
                .bias(false)
                .build()
                .unwrap(),
            hidden_norm: pmetal_runtime::compat::nn::RmsNormBuilder::new(16)
                .eps(1e-6)
                .build()
                .unwrap(),
            norm: pmetal_runtime::compat::nn::RmsNormBuilder::new(16)
                .eps(1e-6)
                .build()
                .unwrap(),
            markov_head: crate::architectures::qwen3_dspark::VanillaMarkovHead::new(32, 4).unwrap(),
            block_size: 4,
        };
        let mut draft = DFlashDraft::from(model);
        assert!(draft.is_dspark());
        let mut cache = draft.make_cache(16);
        let block_emb =
            pmetal_runtime::compat::ops::zeros(&[1, 4, 16], pmetal_runtime::compat::Dtype::Float32);
        let target_h =
            pmetal_runtime::compat::ops::zeros(&[1, 2, 32], pmetal_runtime::compat::Dtype::Float32);
        let mut lm_head = |_h: &Array| {
            Ok(pmetal_runtime::compat::ops::zeros(
                &[1, 3, 32],
                pmetal_runtime::compat::Dtype::Float32,
            ))
        };
        let out = draft
            .propose(&block_emb, 1, &target_h, &mut cache, &mut lm_head, 3)
            .unwrap();
        out.eval();
        assert_eq!(out.shape(), &[1, 3]);
    }
}
