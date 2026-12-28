//! Omni Talker decoder supporting both dense (`Qwen3Layer`) and MoE
//! (`Qwen3MoEDecoderLayer`) backbones, Thinker-to-Talker projection, and
//! multi-codebook residual prediction via [`CodePredictor`].

use super::config::OmniTalkerConfig;
use crate::error::{Result, SpeechError};
use crate::tts::{CodePredictor, TextProjection};
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_models::architectures::qwen3::Qwen3Layer;
use pmetal_models::architectures::qwen3_moe::Qwen3MoEDecoderLayer;
use pmetal_runtime::compat::{Array, Dtype, nn, ops};

fn linear(input: i32, output: i32, bias: bool) -> Result<nn::Linear> {
    Ok(nn::LinearBuilder::new(input, output).bias(bias).build()?)
}

fn rms_norm(dims: i32, eps: f32) -> Result<nn::RmsNorm> {
    Ok(nn::RmsNormBuilder::new(dims).eps(eps).build()?)
}

fn ids_array(ids: &[u32]) -> Array {
    let ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    Array::from_i32_slice(&ids).reshape(&[1, -1])
}

/// One decoder layer in [`OmniTalker`]: either dense Qwen3 or routed Qwen3-MoE.
#[derive(Debug)]
pub enum OmniTalkerLayer {
    /// Dense Qwen3 decoder layer.
    Dense(Box<Qwen3Layer>),
    /// MoE Qwen3 decoder layer (`Qwen3MoEDecoderLayer`).
    MoE(Box<Qwen3MoEDecoderLayer>),
}

impl OmniTalkerLayer {
    /// Forward pass through this decoder layer.
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array> {
        match self {
            Self::Dense(layer) => Ok(layer.forward(x, mask, cache, positions)?),
            Self::MoE(layer) => Ok(layer.forward(x, mask, cache, positions)?),
        }
    }
}

/// The Omni Talker: projects Thinker hidden states and text embeddings into the
/// speech decoder width, runs dense or MoE transformer layers to emit the
/// first RVQ codebook logits, and predicts remaining codebooks with
/// [`CodePredictor`].
#[derive(Debug)]
pub struct OmniTalker {
    /// Talker decoder layers (dense or MoE).
    pub layers: Vec<OmniTalkerLayer>,
    /// Final RMSNorm before `codec_head`.
    pub norm: nn::RmsNorm,
    /// Embedding table for first-codebook and control tokens.
    pub codec_embedding: nn::Embedding,
    /// Embedding table for text tokens at the Thinker width.
    pub text_embedding: nn::Embedding,
    /// Two-layer SiLU projection from Thinker text width to Talker width.
    pub(crate) text_projection: TextProjection,
    /// Projection mapping Thinker hidden states to the Talker width.
    pub hidden_projection: nn::Linear,
    /// Output head predicting first-codebook logits.
    pub codec_head: nn::Linear,
    /// Multi-codebook predictor for residual codebooks `1..num_code_groups`.
    pub(crate) code_predictor: CodePredictor,
    config: OmniTalkerConfig,
}

impl OmniTalker {
    /// Construct a freshly initialized [`OmniTalker`] from `config`.
    pub fn new(config: &OmniTalkerConfig) -> Result<Self> {
        let layers = if config.is_moe() {
            let moe_cfg = config.to_qwen3_moe_config();
            (0..config.num_hidden_layers as usize)
                .map(|idx| {
                    let layer = Qwen3MoEDecoderLayer::new(moe_cfg.clone(), idx)?;
                    Ok(OmniTalkerLayer::MoE(Box::new(layer)))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let dense_cfg = config.to_qwen3_config();
            (0..config.num_hidden_layers as usize)
                .map(|_| {
                    let layer = Qwen3Layer::new(&dense_cfg, false)?;
                    Ok(OmniTalkerLayer::Dense(Box::new(layer)))
                })
                .collect::<Result<Vec<_>>>()?
        };

        let predictor_decoder = config.predictor_decoder_config();
        let groups = config.num_code_groups - 1;
        let code_predictor = CodePredictor::new(
            &predictor_decoder,
            &config.code_predictor_config,
            config.hidden_size,
            groups,
        )?;

        Ok(Self {
            layers,
            norm: rms_norm(config.hidden_size, config.rms_norm_eps)?,
            codec_embedding: nn::Embedding::new(config.vocab_size, config.hidden_size)?,
            text_embedding: nn::Embedding::new(config.text_vocab_size, config.text_hidden_size)?,
            text_projection: TextProjection {
                linear_fc1: linear(config.text_hidden_size, config.text_hidden_size, true)?,
                linear_fc2: linear(config.text_hidden_size, config.hidden_size, true)?,
            },
            hidden_projection: linear(config.text_hidden_size, config.hidden_size, true)?,
            codec_head: linear(config.hidden_size, config.vocab_size, false)?,
            code_predictor,
            config: config.clone(),
        })
    }

    /// Talker configuration.
    pub fn config(&self) -> &OmniTalkerConfig {
        &self.config
    }

    /// Whether this Talker uses MoE decoder layers.
    pub fn is_moe(&self) -> bool {
        self.config.is_moe()
    }

    /// Allocate a fresh KV cache for the Talker decoder.
    pub fn new_cache(&self, capacity: usize, dtype: Dtype) -> KVCache {
        let head_dim = self
            .config
            .head_dim
            .unwrap_or(self.config.hidden_size / self.config.num_attention_heads.max(1));
        KVCache::new(
            KVCacheConfig::new(
                self.config.num_hidden_layers as usize,
                capacity,
                self.config.num_key_value_heads as usize,
                head_dim as usize,
            )
            .with_dtype(dtype),
        )
    }

    /// Allocate a fresh KV cache for a single frame of [`CodePredictor`].
    pub fn new_predictor_cache(&self, dtype: Dtype) -> KVCache {
        let decoder = self.config.predictor_decoder_config();
        CodePredictor::new_cache_for(&decoder, self.config.num_code_groups as usize, dtype)
    }

    /// Project Thinker hidden states (`[B, T, text_hidden_size]`) to the
    /// Talker width (`[B, T, hidden_size]`).
    pub fn project_thinker_hidden(&self, thinker_hidden: &Array) -> Array {
        self.hidden_projection.forward(thinker_hidden)
    }

    /// Embed text token IDs and project them to the Talker width (`[1, n, hidden]`).
    pub fn embed_text(&self, ids: &[u32]) -> Array {
        self.text_projection
            .forward(&self.text_embedding.forward(&ids_array(ids)))
    }

    /// Embed first-codebook or control token IDs (`[1, n, hidden]`).
    pub fn embed_codec(&self, ids: &[u32]) -> Array {
        self.codec_embedding.forward(&ids_array(ids))
    }

    /// Run `embeds` (`[B, n, hidden]`) through the Talker after `cache`.
    /// Returns `(last_hidden [B, 1, hidden], codebook_0_logits [B, vocab])`.
    pub fn step(&mut self, embeds: &Array, cache: &mut KVCache) -> Result<(Array, Array)> {
        self.step_with(embeds, cache, None, None)
    }

    /// Run [`step`](Self::step) with explicit RoPE `positions` and optional
    /// additive attention `mask`.
    pub fn step_with(
        &mut self,
        embeds: &Array,
        cache: &mut KVCache,
        positions: Option<&Array>,
        mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let mut h = embeds.clone();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            h = layer.forward(&h, mask, Some((cache, i)), positions)?;
        }
        let (b, n) = (h.dim(0), h.dim(1));
        let last = h.slice(&[0, n - 1, 0], &[b, n, h.dim(2)]);
        let hidden = self.norm.forward(&last);
        let logits = self.codec_head.forward(&hidden).reshape(&[b, -1]);
        Ok((hidden, logits))
    }

    /// Embed a complete RVQ frame `[groups]` as the sum of each codebook's
    /// embedding (`[1, 1, hidden]`).
    pub fn embed_frame(&self, frame: &[u32]) -> Result<Array> {
        let Some(&code0) = frame.first() else {
            return Err(SpeechError::Request("empty RVQ frame".into()));
        };
        let mut sum = self.embed_codec(&[code0]);
        for (g, &code) in frame.iter().enumerate().skip(1) {
            let tok = Array::from_i32_slice(&[code as i32]);
            let emb = self.code_predictor.embed(g, &tok)?;
            sum = sum.add(&emb);
        }
        Ok(sum)
    }

    /// Predict residual codebooks `1..num_code_groups` for one frame from the
    /// Talker's last hidden state (`[1, 1, hidden]`) and the selected first
    /// codebook token (`[1]`).
    pub fn predict_residual_codebooks(
        &mut self,
        talker_hidden: &Array,
        codebook_0: &Array,
    ) -> Result<Vec<u32>> {
        let groups = self.config.num_code_groups as usize;
        let dtype = talker_hidden.dtype();
        let mut pred_cache = self.new_predictor_cache(dtype);

        let code0_embed = self
            .codec_embedding
            .forward(&codebook_0.reshape(&[1, 1]));
        let mut pred_input = ops::concatenate_axis(&[talker_hidden, &code0_embed], 1);

        let mut frame = Vec::with_capacity(groups);
        frame.push(codebook_0.item_u32());
        for group in 1..groups {
            let logits = self
                .code_predictor
                .step(&pred_input, group, &mut pred_cache)?;
            let next_tok = ops::argmax_axis(&logits, -1);
            next_tok.eval();
            frame.push(next_tok.item_u32());
            if group + 1 < groups {
                pred_input = self.code_predictor.embed(group, &next_tok)?;
            }
        }
        Ok(frame)
    }

    /// Autoregressively generate `num_frames` RVQ frames conditioned on
    /// `thinker_hidden` (`[1, T, text_hidden_size]`).
    ///
    /// First-codebook argmax selection is restricted to
    /// `0..code_predictor_config.vocab_size` so every generated code is a
    /// valid index for the Code2Wav codec decoder.
    pub fn generate_frames(
        &mut self,
        thinker_hidden: &Array,
        num_frames: usize,
    ) -> Result<Vec<Vec<u32>>> {
        if num_frames == 0 {
            return Ok(Vec::new());
        }
        let codebook_vocab = self.config.code_predictor_config.vocab_size;
        let dtype = thinker_hidden.dtype();
        let mut projected = self.project_thinker_hidden(thinker_hidden);
        if let Some(bos) = self.config.codec_bos_id {
            let bos_emb = self.embed_codec(&[bos]);
            projected = ops::concatenate_axis(&[&projected, &bos_emb], 1);
        }

        let capacity = (projected.dim(1) as usize) + num_frames + 1;
        let mut cache = self.new_cache(capacity, dtype);
        let (mut hidden, mut logits) = self.step(&projected, &mut cache)?;

        let mut frames = Vec::with_capacity(num_frames);
        for step_idx in 0..num_frames {
            let code0_logits = ops::slice_axis(&logits, 1, 0, codebook_vocab);
            let code0 = ops::argmax_axis(&code0_logits, -1);
            code0.eval();

            let frame = self.predict_residual_codebooks(&hidden, &code0)?;
            let frame_emb = self.embed_frame(&frame)?;
            frames.push(frame);

            if step_idx + 1 < num_frames {
                (hidden, logits) = self.step(&frame_emb, &mut cache)?;
            }
        }
        Ok(frames)
    }

    /// Convert generated RVQ frames (`[frames][groups]`) into the
    /// `[1, groups, frames]` int32 tensor expected by
    /// `pmetal_vocoder::codec::Qwen3TtsCodec::decode`.
    pub fn frames_to_codec_array(frames: &[Vec<u32>]) -> Result<Array> {
        let Some(first) = frames.first() else {
            return Err(SpeechError::Request("no RVQ frames to convert".into()));
        };
        let groups = first.len();
        let num_frames = frames.len();
        let mut data = Vec::with_capacity(groups * num_frames);
        for g in 0..groups {
            for frame in frames {
                let Some(&code) = frame.get(g) else {
                    return Err(SpeechError::Request(format!(
                        "inconsistent RVQ frame length: expected {groups}, got {}",
                        frame.len()
                    )));
                };
                data.push(code as i32);
            }
        }
        Ok(Array::from_i32_slice(&data).reshape(&[1, groups as i32, num_frames as i32]))
    }
}
