//! Qwen3-ASR's thinker: the audio encoder and the Qwen3 language model that
//! reads its output in place of the prompt's audio placeholders.
//!
//! Parameter paths follow the checkpoint (`thinker.audio_tower.layers.0.fc1.
//! weight`, `thinker.model.layers.0.self_attn.q_proj.weight`, ...), so a
//! release loads with the strict loader, its convolution weights moved to
//! MLX's layout first.

use super::config::Qwen3AsrConfig;
use super::encoder::{AudioEncoder, conv_weight_from_torch};
use crate::error::{Result, SpeechError};
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_models::architectures::qwen3::Qwen3Layer;
use pmetal_models::loader::{LoadPolicy, assign_weights, load_generic_weights_with};
use pmetal_models::traits::ModelConfig;
use pmetal_runtime::compat::{Array, Dtype, nn, ops};
use pmetal_runtime::impl_module_params;
use std::collections::HashMap;
use std::path::Path;

/// The language model.
#[derive(Debug)]
pub(crate) struct TextModel {
    pub(crate) embed_tokens: nn::Embedding,
    pub(crate) layers: Vec<Qwen3Layer>,
    pub(crate) norm: nn::RmsNorm,
}
impl_module_params!(TextModel; embed_tokens, layers, norm);

/// The encoder, the language model, and its head (absent when tied to the
/// embedding).
#[derive(Debug)]
pub(crate) struct Thinker {
    pub(crate) audio_tower: AudioEncoder,
    pub(crate) model: TextModel,
    pub(crate) lm_head: Option<nn::Linear>,
}
impl_module_params!(Thinker; audio_tower, model, lm_head);

/// The whole checkpoint.
#[derive(Debug)]
pub(crate) struct Qwen3AsrWeights {
    pub(crate) thinker: Thinker,
}
impl_module_params!(Qwen3AsrWeights; thinker);

impl Qwen3AsrWeights {
    fn new(config: &Qwen3AsrConfig) -> Result<Self> {
        let t = &config.thinker_config.text_config;
        let decoder = config.decoder();
        let head_size = config.thinker_config.classify_num.unwrap_or(t.vocab_size);
        let lm_head = (!t.tie_word_embeddings || config.thinker_config.classify_num.is_some())
            .then(|| {
                nn::LinearBuilder::new(t.hidden_size, head_size)
                    .bias(false)
                    .build()
            })
            .transpose()?;
        Ok(Self {
            thinker: Thinker {
                audio_tower: AudioEncoder::new(&config.thinker_config.audio_config)?,
                model: TextModel {
                    embed_tokens: nn::Embedding::new(t.vocab_size, t.hidden_size)?,
                    layers: (0..t.num_hidden_layers)
                        .map(|_| Qwen3Layer::new(&decoder, false))
                        .collect::<std::result::Result<_, _>>()?,
                    norm: nn::RmsNormBuilder::new(t.hidden_size)
                        .eps(t.rms_norm_eps)
                        .build()?,
                },
                lm_head,
            },
        })
    }

    /// Build the model from `config` and a checkpoint's tensors, strictly.
    ///
    /// Both layouts load: the official release's (`thinker.`-prefixed names,
    /// PyTorch's `[out, in, kh, kw]` convolutions) and the MLX conversion's
    /// (no prefix, `[out, kh, kw, in]`). A checkpoint whose head is tied to
    /// the embedding may still carry a copy of it, which is dropped.
    pub(crate) fn from_tensors(
        config: &Qwen3AsrConfig,
        tensors: HashMap<String, Array>,
    ) -> Result<Self> {
        let mut tensors: HashMap<String, Array> = tensors
            .into_iter()
            .map(|(key, value)| match key.starts_with("thinker.") {
                true => (key, value),
                false => (format!("thinker.{key}"), value),
            })
            .collect();
        let hidden = config.thinker_config.audio_config.downsample_hidden_size;
        for (name, input) in [("conv2d1", 1), ("conv2d2", hidden), ("conv2d3", hidden)] {
            let key = format!("thinker.audio_tower.{name}.weight");
            let weight = tensors
                .get(&key)
                .ok_or_else(|| SpeechError::Load(format!("the checkpoint has no `{key}`")))?;
            let shape = weight.shape().to_vec();
            let moved = match shape.as_slice() {
                [_, _, _, i] if *i == input => continue,
                [_, i, _, _] if *i == input => conv_weight_from_torch(weight),
                _ => {
                    return Err(SpeechError::Load(format!(
                        "`{key}` has shape {shape:?}, which holds no convolution over {input} channels"
                    )));
                }
            };
            tensors.insert(key, moved);
        }
        if config.thinker_config.classify_num.is_none()
            && config.thinker_config.text_config.tie_word_embeddings
        {
            tensors.remove("thinker.lm_head.weight");
        }
        let mut weights = Self::new(config)?;
        assign_weights(&mut weights, tensors, &LoadPolicy::strict())?;
        Ok(weights)
    }

    /// Load an MLX conversion whose language model is quantized, keeping its
    /// projections and embedding packed: decoding reads the packed words, a
    /// half (8-bit) or a quarter (4-bit) of the bytes. The conversion's names
    /// drop the `thinker.` prefix, which the loader restores, and its
    /// convolutions are already in MLX's layout.
    pub(crate) fn from_quantized_dir(config: &Qwen3AsrConfig, dir: &Path) -> Result<Self> {
        let mut weights = Self::new(config)?;
        load_generic_weights_with(
            &mut weights,
            dir,
            &LoadPolicy::strict().keeping_quantized(true),
        )?;
        Ok(weights)
    }

    /// The dtype the language model computes in, which its final norm keeps
    /// (a packed embedding's weight is `uint32`).
    pub(crate) fn dtype(&self) -> Dtype {
        self.thinker.model.norm.weight.value.dtype()
    }
}

impl Thinker {
    /// The embeddings of token ids: `[1, n, hidden]`.
    pub(crate) fn embed_ids(&self, ids: &[u32]) -> Array {
        let ids: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        self.model
            .embed_tokens
            .forward(&Array::from_i32_slice(&ids).reshape(&[1, -1]))
    }

    /// The prompt's embeddings `[1, n, hidden]`, with `audio` (`[k, hidden]`)
    /// in place of the `k` audio placeholders, which must be contiguous.
    pub(crate) fn prompt_embeds(
        &self,
        ids: &[u32],
        audio_token: u32,
        audio: &Array,
    ) -> Result<Array> {
        let first = ids.iter().position(|&t| t == audio_token);
        let count = ids.iter().filter(|&&t| t == audio_token).count();
        let embed = |part: &[u32]| {
            let part: Vec<i32> = part.iter().map(|&t| t as i32).collect();
            self.model
                .embed_tokens
                .forward(&Array::from_i32_slice(&part).reshape(&[1, -1]))
        };
        let Some(first) = first else {
            return Ok(embed(ids));
        };
        if count != audio.dim(0) as usize
            || ids[first..first + count].iter().any(|&t| t != audio_token)
        {
            return Err(SpeechError::Request(format!(
                "the prompt has {count} audio placeholders for {} audio embeddings",
                audio.dim(0)
            )));
        }
        let dtype = self.model.norm.weight.value.dtype();
        let audio = audio.as_dtype(dtype).reshape(&[1, count as i32, -1]);
        let before = embed(&ids[..first]);
        let after = embed(&ids[first + count..]);
        Ok(ops::concatenate_axis(&[&before, &audio, &after], 1))
    }

    /// A cache for the language model.
    pub(crate) fn new_cache(
        &self,
        config: &Qwen3AsrConfig,
        capacity: usize,
        dtype: Dtype,
    ) -> KVCache {
        let decoder = config.decoder();
        KVCache::new(
            KVCacheConfig::new(
                decoder.num_hidden_layers as usize,
                capacity,
                decoder.num_kv_heads() as usize,
                decoder.get_head_dim() as usize,
            )
            .with_dtype(dtype),
        )
    }

    /// Run `embeds` (`[b, n, hidden]`) after what `cache` holds, at RoPE
    /// `positions` (`[n]`; by default those after the cache's) under an
    /// additive `mask` (by default causal); the normed hidden states
    /// `[b, n, hidden]`.
    pub(crate) fn hidden(
        &mut self,
        embeds: &Array,
        cache: &mut KVCache,
        positions: Option<&Array>,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let mut h = embeds.clone();
        for (i, layer) in self.model.layers.iter_mut().enumerate() {
            h = layer.forward(&h, mask, Some((cache, i)), positions)?;
        }
        Ok(self.model.norm.forward(&h))
    }

    /// Every position's normed hidden state of `embeds` (`[b, n, hidden]`),
    /// causally and with no cache: a whole sequence, as training reads it.
    pub(crate) fn hidden_states(&mut self, embeds: &Array) -> Result<Array> {
        let mut h = embeds.clone();
        for layer in &mut self.model.layers {
            h = layer.forward(&h, None, None, None)?;
        }
        Ok(self.model.norm.forward(&h))
    }

    fn head(&self, hidden: &Array) -> Array {
        match &self.lm_head {
            Some(head) => head.forward(hidden),
            None => self.model.embed_tokens.as_linear(hidden),
        }
    }

    /// The head's output for hidden states `[1, n, hidden]`: `[n, head]`.
    pub(crate) fn logits(&self, hidden: &Array) -> Array {
        self.head(hidden).reshape(&[hidden.dim(1), -1])
    }

    /// The head's output for each row's last position of `hidden`
    /// (`[b, n, hidden]`): `[b, head]`.
    pub(crate) fn last_logits(&self, hidden: &Array) -> Array {
        let (b, n, d) = (hidden.dim(0), hidden.dim(1), hidden.dim(2));
        self.head(&hidden.slice(&[0, n - 1, 0], &[b, n, d]))
            .reshape(&[b, -1])
    }

    /// The logits of each row's last position of `embeds`, run after what
    /// `cache` holds under `mask` (by default causal): `[b, head]`.
    pub(crate) fn step(
        &mut self,
        embeds: &Array,
        cache: &mut KVCache,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let h = self.hidden(embeds, cache, None, mask)?;
        Ok(self.last_logits(&h))
    }

    /// The embeddings of generated tokens held on the GPU, one a row
    /// (`[b]`): `[b, 1, hidden]`.
    pub(crate) fn embed_token(&self, tokens: &Array) -> Array {
        self.model.embed_tokens.forward(&tokens.reshape(&[-1, 1]))
    }
}
