//! The Qwen3-TTS talker and code predictor, as modules over pmetal's Qwen3
//! decoder layers.
//!
//! Parameter paths follow the checkpoint (`talker.model.layers.0.self_attn.
//! q_proj.weight`, ...), so a release loads with the strict loader as is.

use super::config::{Qwen3TtsConfig, TtsModelKind};
use super::speaker::SpeakerEncoder;
use crate::error::{Result, SpeechError};
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_models::architectures::qwen3::Qwen3Layer;
use pmetal_models::traits::ModelConfig;
use pmetal_runtime::compat::{Array, Dtype, nn};
use pmetal_runtime::impl_module_params;

fn linear(input: i32, output: i32, bias: bool) -> Result<nn::Linear> {
    Ok(nn::LinearBuilder::new(input, output).bias(bias).build()?)
}

fn rms_norm(dims: i32, eps: f32) -> Result<nn::RmsNorm> {
    Ok(nn::RmsNormBuilder::new(dims).eps(eps).build()?)
}

/// The talker's decoder: codec and text embeddings, Qwen3 layers, final norm.
#[derive(Debug)]
pub(crate) struct TalkerModel {
    pub(crate) layers: Vec<Qwen3Layer>,
    pub(crate) norm: nn::RmsNorm,
    pub(crate) codec_embedding: nn::Embedding,
    pub(crate) text_embedding: nn::Embedding,
}
impl_module_params!(TalkerModel; layers, norm, codec_embedding, text_embedding);

/// Text embeddings to the talker's width: `fc2(silu(fc1(x)))`.
#[derive(Debug)]
pub(crate) struct TextProjection {
    pub(crate) linear_fc1: nn::Linear,
    pub(crate) linear_fc2: nn::Linear,
}
impl_module_params!(TextProjection; linear_fc1, linear_fc2);

impl TextProjection {
    pub(crate) fn forward(&self, x: &Array) -> Array {
        self.linear_fc2.forward(&self.linear_fc1.forward(x).silu())
    }
}

/// The code predictor's decoder.
#[derive(Debug)]
pub(crate) struct PredictorModel {
    pub(crate) layers: Vec<Qwen3Layer>,
    pub(crate) norm: nn::RmsNorm,
    /// Embeds codebooks `1..num_code_groups` at the talker's width.
    pub(crate) codec_embedding: Vec<nn::Embedding>,
}
impl_module_params!(PredictorModel; layers, norm, codec_embedding);

/// Predicts a frame's codebooks after the first.
#[derive(Debug)]
pub(crate) struct CodePredictor {
    pub(crate) model: PredictorModel,
    /// One head per predicted codebook.
    pub(crate) lm_head: Vec<nn::Linear>,
    /// The talker's width to the predictor's, absent when they're equal.
    pub(crate) small_to_mtp_projection: Option<nn::Linear>,
}
impl_module_params!(CodePredictor; model, lm_head, small_to_mtp_projection);

/// The talker: text and codec embeddings in, the first codebook's logits out.
#[derive(Debug)]
pub(crate) struct Talker {
    pub(crate) model: TalkerModel,
    pub(crate) text_projection: TextProjection,
    pub(crate) codec_head: nn::Linear,
    pub(crate) code_predictor: CodePredictor,
}
impl_module_params!(Talker; model, text_projection, codec_head, code_predictor);

/// The whole checkpoint: the talker, and a Base model's speaker encoder.
#[derive(Debug)]
pub(crate) struct Qwen3TtsWeights {
    pub(crate) talker: Talker,
    pub(crate) speaker_encoder: Option<SpeakerEncoder>,
}
impl_module_params!(Qwen3TtsWeights; talker, speaker_encoder);

impl Qwen3TtsWeights {
    pub(crate) fn new(config: &Qwen3TtsConfig) -> Result<Self> {
        let t = &config.talker_config;
        let p = &t.code_predictor_config;
        let talker_decoder = config.talker_decoder();
        let predictor_decoder = config.predictor_decoder();
        let groups = t.num_code_groups - 1;
        Ok(Self {
            talker: Talker {
                model: TalkerModel {
                    layers: (0..t.num_hidden_layers)
                        .map(|_| Qwen3Layer::new(&talker_decoder, false))
                        .collect::<std::result::Result<_, _>>()?,
                    norm: rms_norm(t.hidden_size, t.rms_norm_eps)?,
                    codec_embedding: nn::Embedding::new(t.vocab_size, t.hidden_size)?,
                    text_embedding: nn::Embedding::new(t.text_vocab_size, t.text_hidden_size)?,
                },
                text_projection: TextProjection {
                    linear_fc1: linear(t.text_hidden_size, t.text_hidden_size, true)?,
                    linear_fc2: linear(t.text_hidden_size, t.hidden_size, true)?,
                },
                codec_head: linear(t.hidden_size, t.vocab_size, false)?,
                code_predictor: CodePredictor::new(&predictor_decoder, p, t.hidden_size, groups)?,
            },
            speaker_encoder: match (config.kind()?, &config.speaker_encoder_config) {
                (TtsModelKind::Base, Some(encoder)) => Some(SpeakerEncoder::new(encoder)?),
                (TtsModelKind::Base, None) => {
                    return Err(SpeechError::Config(
                        "a Base model's config has no speaker_encoder_config".into(),
                    ));
                }
                _ => None,
            },
        })
    }
}

/// `[1, n]` token ids.
fn ids_array(ids: &[u32]) -> Array {
    let ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    Array::from_i32_slice(&ids).reshape(&[1, -1])
}

/// One KV cache for a decoder of `config`'s shape.
fn cache_for(layers: i32, kv_heads: i32, head_dim: i32, capacity: usize, dtype: Dtype) -> KVCache {
    KVCache::new(
        KVCacheConfig::new(
            layers as usize,
            capacity,
            kv_heads as usize,
            head_dim as usize,
        )
        .with_dtype(dtype),
    )
}

/// The forward passes generation needs, over the loaded weights.
impl Talker {
    /// Text token ids to the talker's width: `[1, n, hidden]`.
    pub(crate) fn embed_text(&self, ids: &[u32]) -> Array {
        self.text_projection
            .forward(&self.model.text_embedding.forward(&ids_array(ids)))
    }

    /// Codec token ids (first codebook or control tokens): `[1, n, hidden]`.
    pub(crate) fn embed_codec(&self, ids: &[u32]) -> Array {
        self.model.codec_embedding.forward(&ids_array(ids))
    }

    /// Whole frames of codes (`[frames][groups]`) as the talker reads them:
    /// each frame the sum of its codebooks' embeddings, `[1, frames, hidden]`.
    pub(crate) fn embed_frames(&self, frames: &[Vec<u32>]) -> Result<Array> {
        let groups = frames.first().map_or(0, Vec::len);
        let column = |g: usize| -> Vec<i32> { frames.iter().map(|f| f[g] as i32).collect() };
        let ids = |g: usize| Array::from_i32_slice(&column(g)).reshape(&[1, -1]);
        let mut sum = self.model.codec_embedding.forward(&ids(0));
        for g in 1..groups {
            let table = self
                .code_predictor
                .model
                .codec_embedding
                .get(g - 1)
                .ok_or_else(|| {
                    SpeechError::Config(format!(
                        "the code predictor has no embedding for codebook {g}"
                    ))
                })?;
            sum = sum.add(&table.forward(&ids(g)));
        }
        Ok(sum)
    }

    /// The first codebook's embedding of tokens held on the GPU, one a row
    /// (`[b]` or `[b, 1]`): `[b, 1, hidden]`.
    pub(crate) fn embed_codec_token(&self, token: &Array) -> Array {
        self.model.codec_embedding.forward(&token.reshape(&[-1, 1]))
    }

    /// A fresh cache for the talker.
    pub(crate) fn new_cache(
        &self,
        config: &Qwen3TtsConfig,
        capacity: usize,
        dtype: Dtype,
    ) -> KVCache {
        let decoder = config.talker_decoder();
        cache_for(
            decoder.num_hidden_layers,
            decoder.num_kv_heads(),
            decoder.get_head_dim(),
            capacity,
            dtype,
        )
    }

    /// Run `embeds` (`[b, n, hidden]`) through the decoder after what
    /// `cache` holds. Returns each row's last normed hidden state `[b, 1,
    /// hidden]` and its first-codebook logits `[b, vocab]`.
    pub(crate) fn step(&mut self, embeds: &Array, cache: &mut KVCache) -> Result<(Array, Array)> {
        self.step_with(embeds, cache, None, None)
    }

    /// [`step`](Self::step) at RoPE `positions` (`[n]`; by default those
    /// after the cache's) under an additive `mask` (by default causal).
    pub(crate) fn step_with(
        &mut self,
        embeds: &Array,
        cache: &mut KVCache,
        positions: Option<&Array>,
        mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let mut h = embeds.clone();
        for (i, layer) in self.model.layers.iter_mut().enumerate() {
            h = layer.forward(&h, mask, Some((cache, i)), positions)?;
        }
        let (b, n) = (h.dim(0), h.dim(1));
        let last = h.slice(&[0, n - 1, 0], &[b, n, h.dim(2)]);
        let hidden = self.model.norm.forward(&last);
        let logits = self.codec_head.forward(&hidden).reshape(&[b, -1]);
        Ok((hidden, logits))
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

    /// The logits of every position of `embeds` from an empty cache, for the
    /// parity check of the prompt: `[n, vocab]`.
    #[cfg(test)]
    pub(crate) fn prefill_logits(&mut self, embeds: &Array, cache: &mut KVCache) -> Result<Array> {
        let mut h = embeds.clone();
        for (i, layer) in self.model.layers.iter_mut().enumerate() {
            h = layer.forward(&h, None, Some((cache, i)), None)?;
        }
        let h = self.model.norm.forward(&h);
        Ok(self.codec_head.forward(&h).reshape(&[h.dim(1), -1]))
    }
}

impl CodePredictor {
    /// Build a multi-codebook predictor attached to a talker of width
    /// `talker_hidden` predicting `groups` residual codebooks (`1..num_code_groups`).
    pub(crate) fn new(
        predictor_decoder: &pmetal_models::architectures::qwen3::Qwen3Config,
        config: &super::config::CodePredictorConfig,
        talker_hidden: i32,
        groups: i32,
    ) -> Result<Self> {
        Ok(Self {
            model: PredictorModel {
                layers: (0..config.num_hidden_layers)
                    .map(|_| Qwen3Layer::new(predictor_decoder, false))
                    .collect::<std::result::Result<_, _>>()?,
                norm: rms_norm(config.hidden_size, config.rms_norm_eps)?,
                codec_embedding: (0..groups)
                    .map(|_| nn::Embedding::new(config.vocab_size, talker_hidden))
                    .collect::<std::result::Result<_, _>>()?,
            },
            lm_head: (0..groups)
                .map(|_| linear(config.hidden_size, config.vocab_size, false))
                .collect::<Result<_>>()?,
            small_to_mtp_projection: (config.hidden_size != talker_hidden)
                .then(|| linear(talker_hidden, config.hidden_size, true))
                .transpose()?,
        })
    }

    /// A fresh cache for one frame from a decoder shape and codebook count.
    pub(crate) fn new_cache_for(
        decoder: &pmetal_models::architectures::qwen3::Qwen3Config,
        num_code_groups: usize,
        dtype: Dtype,
    ) -> KVCache {
        cache_for(
            decoder.num_hidden_layers,
            decoder.num_kv_heads(),
            decoder.get_head_dim(),
            num_code_groups + 1,
            dtype,
        )
    }

    /// A fresh cache for one frame.
    pub(crate) fn new_cache(&self, config: &Qwen3TtsConfig, dtype: Dtype) -> KVCache {
        let decoder = config.predictor_decoder();
        let groups = config.talker_config.num_code_groups as usize;
        Self::new_cache_for(&decoder, groups, dtype)
    }

    /// Run `embeds` (`[b, n, talker hidden]`) after what `cache` holds and
    /// return codebook `group`'s logits at each row's last position:
    /// `[b, codebook]`. `group` counts from 1 (the first predicted codebook).
    pub(crate) fn step(
        &mut self,
        embeds: &Array,
        group: usize,
        cache: &mut KVCache,
    ) -> Result<Array> {
        let mut h = self.project(embeds);
        for (i, layer) in self.model.layers.iter_mut().enumerate() {
            h = layer.forward(&h, None, Some((cache, i)), None)?;
        }
        let (b, n) = (h.dim(0), h.dim(1));
        let last = self
            .model
            .norm
            .forward(&h.slice(&[0, n - 1, 0], &[b, n, h.dim(2)]));
        Ok(self.head(group, &last)?.reshape(&[b, -1]))
    }

    /// Every position's normed hidden state of `embeds` (`[b, n, talker
    /// hidden]`), causally and with no cache: `[b, n, hidden]`.
    pub(crate) fn hidden_states(&mut self, embeds: &Array) -> Result<Array> {
        let mut h = self.project(embeds);
        for layer in &mut self.model.layers {
            h = layer.forward(&h, None, None, None)?;
        }
        Ok(self.model.norm.forward(&h))
    }

    /// Codebook `group`'s logits from normed hidden states. `group` counts
    /// from 1.
    pub(crate) fn head(&self, group: usize, hidden: &Array) -> Result<Array> {
        let head = self.lm_head.get(group - 1).ok_or_else(|| {
            SpeechError::Config(format!(
                "the code predictor has no head for codebook {group}"
            ))
        })?;
        Ok(head.forward(hidden))
    }

    /// The talker's width to the code predictor's.
    fn project(&self, embeds: &Array) -> Array {
        match &self.small_to_mtp_projection {
            Some(projection) => projection.forward(embeds),
            None => embeds.clone(),
        }
    }

    /// Codebook `group`'s embedding (at the talker's width) of tokens held
    /// on the GPU, one a row: `[b, 1, talker hidden]`. `group` counts from 1.
    pub(crate) fn embed(&self, group: usize, token: &Array) -> Result<Array> {
        let table = self.model.codec_embedding.get(group - 1).ok_or_else(|| {
            SpeechError::Config(format!(
                "the code predictor has no embedding for codebook {group}"
            ))
        })?;
        Ok(table.forward(&token.reshape(&[-1, 1])))
    }
}
