//! End-to-end Qwen3-Omni / Qwen2.5-Omni multimodal pipeline.
//!
//! Composes:
//! - Audio frontend: [`LogMel`] (16 kHz, 128-bin) -> `AudioEncoder`
//!   (`thinker.audio_tower`) -> scattered at `audio_token_id`.
//! - Vision frontend: [`Qwen3_5VisionModel`] (`thinker.visual`) with DeepStack
//!   -> scattered at `image_token_id` / `video_token_id`.
//! - Thinker backbone: [`Qwen3MoE`] (`qwen3_omni_moe`) or [`Qwen2ForCausalLM`]
//!   (`qwen2_5_omni`, `qwen2_audio`) with 3-D M-RoPE, DeepStack injection, and
//!   hidden-state capture.
//! - Talker: [`OmniTalker`] (dense or MoE) + multi-codebook `CodePredictor`.
//! - Code2Wav: [`Qwen3TtsCodec`] (12.5 Hz -> 24 kHz causal waveform synthesis)
//!   plus a [`Code2WavBackend::BigVganMelFallback`] hook for Qwen2.5-Omni.

pub mod config;
pub mod minicpmo;
pub mod minicpmo_duplex;
pub mod minicpmo_fc;
pub mod talker_moe;

pub use config::{OmniTalkerConfig, OmniTextConfig, OmniThinkerConfig, Qwen3OmniConfig};
pub use minicpmo::{
    MiniCpmOAudioConfig, MiniCpmOAudioEncoder, MiniCpmOAudioStreamCache, MiniCpmOForwardOutput,
    MiniCpmOMultimodalInput, MiniCpmOPipeline, MiniCpmOTtsConfig, MiniCpmOTtsDecoder,
    MiniCpmOTtsSampling, MiniCpmOTtsSession, MiniCpmOTtsSessionState, StreamingAudioEncodeOptions,
    StreamingMelProcessor, reconstruct_weight_norm, subsequent_chunk_mask,
};
pub use minicpmo_duplex::{
    DUPLEX_CHUNK_MS, DUPLEX_CNN_REDUNDANCY_MS, DUPLEX_FIRST_CHUNK_MS, DUPLEX_INPUT_SAMPLE_RATE,
    DuplexLlmBackend, DuplexState, DuplexTokenTable, DuplexUnitInput, DuplexUnitOutput,
    KvSlidingWindowConfig, LsDecisionKind, LsDecisionMode, MiniCpmODuplexConfig,
    MiniCpmODuplexSession,
};
pub use minicpmo_fc::{
    FcActor, FcClosedSpan, FcConstrainedDecoder, FcDuplexConfig, FcDuplexSession, FcFsmConfig,
    FcFunctionDef, FcInputEvent, FcPhase, FcProtocolFsm, FcSpecialTokenKey, FcSpokenOutput,
    FcStepOptions, FcSymbol, FcTokenRegistry, FcToolCall, FcToolDef, FcToolFormat, FcTrack,
    FcUnitOutput, FcWrapper, ParsedFcToolCall, SpokenStep, TtsPadProtocol, cast_by_schema,
    deserialize_tool_call, render_tool_system_block, safe_deserialize_tool_call,
    serialize_tool_call,
};
pub use talker_moe::{OmniTalker, OmniTalkerLayer};

use crate::error::{Result, SpeechError};
use crate::stt::features::LogMel;
use crate::stt::qwen3_asr::encoder::AudioEncoder;
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_models::architectures::qwen2::Qwen2ForCausalLM;
use pmetal_models::architectures::qwen3_5_vision::{
    MropePositions, Qwen3_5VisionModel, merge_media_features, rope_index_with_audio,
};
use pmetal_models::architectures::qwen3_moe::Qwen3MoE;
use pmetal_models::traits::ModelConfig;
use pmetal_runtime::compat::{Array, Dtype, nn, ops};
use pmetal_vocoder::BigVGAN;
use pmetal_vocoder::codec::Qwen3TtsCodec;

/// Outputs returned by [`OmniThinker::forward_embeddings`].
#[derive(Debug)]
pub struct OmniThinkerOutput {
    /// Vocabulary logits `[1, T, vocab_size]`.
    pub logits: Array,
    /// Final normed hidden states `[1, T, hidden_size]` for Talker conditioning.
    pub hidden_states: Array,
}

/// Thinker language-model backbone: MoE (`qwen3_omni_moe`) or dense
/// (`qwen2_5_omni`, `qwen2_audio`).
#[derive(Debug)]
pub enum OmniThinker {
    /// Qwen3-MoE Thinker backbone.
    Qwen3MoE(Box<Qwen3MoE>),
    /// Qwen2 dense Thinker backbone.
    Qwen2(Box<Qwen2ForCausalLM>),
}

impl OmniThinker {
    /// Build a freshly initialized Thinker from `config`.
    pub fn new(config: &OmniTextConfig) -> Result<Self> {
        match config {
            OmniTextConfig::Qwen3MoE(c) => {
                Ok(Self::Qwen3MoE(Box::new(Qwen3MoE::new((**c).clone())?)))
            }
            OmniTextConfig::Qwen2(c) => {
                Ok(Self::Qwen2(Box::new(Qwen2ForCausalLM::new((**c).clone())?)))
            }
        }
    }

    /// Embed text token IDs (`[1, T]`) into `[1, T, hidden_size]`.
    pub fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array> {
        match self {
            Self::Qwen3MoE(m) => Ok(m.embed_tokens(input_ids)?),
            Self::Qwen2(m) => Ok(m.embed_tokens(input_ids)?),
        }
    }

    /// Allocate a KV cache sized for this Thinker backbone.
    pub fn new_cache(&self, capacity: usize, dtype: Dtype) -> KVCache {
        let (layers, kv_heads, head_dim) = match self {
            Self::Qwen3MoE(m) => (
                m.config.num_hidden_layers as usize,
                m.config.num_kv_heads() as usize,
                m.config.head_dim as usize,
            ),
            Self::Qwen2(m) => (
                m.model.config.num_hidden_layers as usize,
                m.model.config.num_kv_heads() as usize,
                m.model.config.get_head_dim() as usize,
            ),
        };
        KVCache::new(KVCacheConfig::new(layers, capacity, kv_heads, head_dim).with_dtype(dtype))
    }

    /// Run pre-merged multimodal embeddings `[1, T, hidden_size]` through the
    /// Thinker with optional 3-D M-RoPE `positions` (`[3, T]`), KV `cache`, and
    /// DeepStack residual injection `(media_mask, per_layer_features)`.
    ///
    /// When the Thinker backbone is configured for plain 1-D RoPE (no
    /// `mrope_section`, e.g. `qwen2_audio`), a `[3, T]` position array is
    /// reduced to its temporal row `[T]`.
    pub fn forward_embeddings(
        &mut self,
        embeddings: &Array,
        positions: Option<&Array>,
        cache: Option<&mut KVCache>,
        deepstack: Option<(&Array, &[Array])>,
    ) -> Result<OmniThinkerOutput> {
        let uses_mrope = self.uses_mrope();
        let reduced_pos = if !uses_mrope {
            positions.and_then(|p| {
                if p.ndim() == 2 && p.dim(0) == 3 {
                    Some(ops::slice_axis(p, 0, 0, 1).squeeze_axes(&[0]))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let effective_pos = reduced_pos.as_ref().or(positions);
        match self {
            Self::Qwen3MoE(m) => {
                let hidden_states = m.model.forward_embeddings_with_capture(
                    embeddings.clone(),
                    None,
                    cache,
                    effective_pos,
                    None,
                    deepstack,
                )?;
                let logits =
                    project_logits(m.lm_head.as_mut(), &m.model.embed_tokens, &hidden_states);
                Ok(OmniThinkerOutput {
                    logits,
                    hidden_states,
                })
            }
            Self::Qwen2(m) => {
                let hidden_states = m.model.forward_embeddings_with_capture(
                    embeddings.clone(),
                    None,
                    cache,
                    effective_pos,
                    None,
                    deepstack,
                )?;
                let logits =
                    project_logits(m.lm_head.as_mut(), &m.model.embed_tokens, &hidden_states);
                Ok(OmniThinkerOutput {
                    logits,
                    hidden_states,
                })
            }
        }
    }

    /// Whether the Thinker backbone is configured with 3-D multimodal M-RoPE.
    pub fn uses_mrope(&self) -> bool {
        match self {
            Self::Qwen3MoE(m) => m
                .model
                .layers
                .first()
                .is_some_and(|l| l.self_attn.mrope.is_some()),
            Self::Qwen2(m) => m
                .model
                .layers
                .first()
                .is_some_and(|l| l.self_attn.mrope.is_some()),
        }
    }
}

fn project_logits(
    lm_head: Option<&mut nn::Linear>,
    embed_tokens: &nn::Embedding,
    hidden_states: &Array,
) -> Array {
    if let Some(head) = lm_head {
        head.forward(hidden_states)
    } else {
        let w = embed_tokens.weight.value.as_ref();
        hidden_states.matmul(&w.t())
    }
}

/// Waveform synthesis backend for the Omni Code2Wav stage.
#[derive(Debug)]
pub enum Code2WavBackend {
    /// Qwen3-Omni causal 12.5 Hz RVQ codec decoder (24 kHz mono output).
    Qwen3Codec(Box<Qwen3TtsCodec>),
    /// Hook for Qwen2.5-Omni's mel-based BigVGAN vocoder fallback.
    ///
    /// Qwen2.5-Omni's Token2Wav stage predicts mel spectrograms from discrete
    /// speech tokens via a flow-matching DiT before synthesizing audio with
    /// [`BigVGAN`]. Direct RVQ decoding returns [`SpeechError::Config`] until
    /// that token-to-mel bridge is added; mel synthesis is available through
    /// [`Code2WavBackend::decode_mel`].
    BigVganMelFallback(Box<BigVGAN>),
}

impl Code2WavBackend {
    /// Decode RVQ codebooks `[batch, num_quantizers, frames]` to waveform audio
    /// `[batch, frames * samples_per_frame]`.
    pub fn decode_codes(&self, codes: &Array) -> Result<Array> {
        match self {
            Self::Qwen3Codec(codec) => Ok(codec.decode(codes)?),
            Self::BigVganMelFallback(_) => Err(SpeechError::Config(
                "BigVGAN fallback expects mel spectrograms (Qwen2.5-Omni token-to-mel flow-matching bridge is not yet implemented)".into(),
            )),
        }
    }

    /// Synthesize a waveform from a mel spectrogram `[batch, n_mels, frames]`
    /// using the BigVGAN fallback backend.
    pub fn decode_mel(&self, mel: &Array) -> Result<Array> {
        match self {
            Self::BigVganMelFallback(vocoder) => Ok(vocoder.forward(mel)?),
            Self::Qwen3Codec(_) => Err(SpeechError::Config(
                "Qwen3Codec decodes discrete RVQ codes, not mel spectrograms".into(),
            )),
        }
    }

    /// Output sample rate in Hz when reported by the backend.
    pub fn sample_rate(&self) -> Option<i32> {
        match self {
            Self::Qwen3Codec(codec) => Some(codec.sample_rate()),
            Self::BigVganMelFallback(_) => None,
        }
    }
}

/// Inputs for a single multimodal pass through [`Qwen3OmniPipeline`].
#[derive(Debug)]
pub struct OmniForwardInput<'a> {
    /// Expanded prompt token IDs containing optional audio/image/video placeholders.
    pub input_ids: &'a [u32],
    /// Optional mono 16 kHz audio waveform `[samples]`.
    pub audio_waveform: Option<&'a Array>,
    /// Optional image patches `(pixel_values [N, patch_dim], image_grids)`.
    pub image_pixels: Option<(&'a Array, &'a [[usize; 3]])>,
    /// Optional video patches `(pixel_values [N, patch_dim], video_grids)`.
    pub video_pixels: Option<(&'a Array, &'a [[usize; 3]])>,
    /// Optional seconds per temporal grid for contiguous multi-frame videos.
    pub video_second_per_grid: Option<&'a [f64]>,
}

/// Outputs produced by [`Qwen3OmniPipeline::forward`].
#[derive(Debug)]
pub struct OmniPipelineOutput {
    /// Computed 3-D M-RoPE positions `[3, T]`.
    pub positions: MropePositions,
    /// Thinker logits and final hidden states.
    pub thinker: OmniThinkerOutput,
    /// Generated Talker RVQ codebook frames (`[num_frames][num_code_groups]`).
    pub rvq_frames: Vec<Vec<u32>>,
    /// Synthesized mono waveform `[1, frames * samples_per_frame]` when both
    /// Talker and Code2Wav are configured and at least one frame was generated.
    pub waveform: Option<Array>,
    /// Output waveform sample rate in Hz.
    pub sample_rate: i32,
}

/// Unified Qwen3-Omni / Qwen2.5-Omni pipeline connecting audio encoding,
/// vision encoding (with DeepStack), the Thinker LM, the dense/MoE Talker,
/// and Code2Wav waveform synthesis.
#[derive(Debug)]
pub struct Qwen3OmniPipeline {
    /// Pipeline configuration.
    pub config: Qwen3OmniConfig,
    /// 16 kHz Whisper log-mel frontend (`n_mels = audio_config.num_mel_bins`).
    pub log_mel: LogMel,
    /// Audio encoder tower (`thinker.audio_tower`).
    pub(crate) audio_tower: AudioEncoder,
    /// Vision encoder tower (`thinker.visual`).
    pub visual: Qwen3_5VisionModel,
    /// Thinker language model backbone.
    pub thinker: OmniThinker,
    /// Optional Talker (dense or MoE) + `CodePredictor`.
    pub talker: Option<OmniTalker>,
    /// Optional Code2Wav waveform synthesizer.
    pub code2wav: Option<Code2WavBackend>,
}

impl Qwen3OmniPipeline {
    /// Build a freshly initialized pipeline from `config` and an optional
    /// pre-built [`Code2WavBackend`].
    pub fn new(config: Qwen3OmniConfig, code2wav: Option<Code2WavBackend>) -> Result<Self> {
        config.validate()?;
        let t = &config.thinker_config;
        let log_mel = LogMel::new(t.audio_config.num_mel_bins)?;
        let audio_tower = AudioEncoder::new(&t.audio_config)?;
        let visual = Qwen3_5VisionModel::new(t.vision_config.clone())?;
        let thinker = OmniThinker::new(&t.text_config)?;
        let talker = config
            .talker_config
            .as_ref()
            .map(OmniTalker::new)
            .transpose()?;
        Ok(Self {
            config,
            log_mel,
            audio_tower,
            visual,
            thinker,
            talker,
            code2wav,
        })
    }

    /// Encode a mono 16 kHz waveform `[samples]` into Thinker audio embeddings
    /// `[audio_tokens, hidden_size]`.
    pub fn encode_audio(&self, waveform: &Array) -> Result<Array> {
        let mel = self.log_mel.features(waveform)?;
        self.audio_tower.forward(&mel)
    }

    /// Encode vision patches `[N, patch_dim]` into `(merged_features, deepstack_features)`.
    pub fn encode_vision(
        &self,
        pixel_values: &Array,
        grids: &[[usize; 3]],
    ) -> Result<(Array, Vec<Array>)> {
        Ok(self.visual.forward_with_deepstack(pixel_values, grids)?)
    }

    /// Run an end-to-end multimodal pass: encode audio and vision, compute 3-D
    /// M-RoPE positions, scatter features into Thinker embeddings, execute the
    /// Thinker with DeepStack injection, optionally generate `num_audio_frames`
    /// RVQ frames with the Talker, and synthesize audio with Code2Wav.
    pub fn forward(
        &mut self,
        input: &OmniForwardInput<'_>,
        num_audio_frames: usize,
    ) -> Result<OmniPipelineOutput> {
        let tc = &self.config.thinker_config;

        // 1. Audio frontend: LogMel -> AudioEncoder.
        let audio_features = input
            .audio_waveform
            .map(|wav| self.encode_audio(wav))
            .transpose()?;
        let audio_lengths = match &audio_features {
            Some(feats) => vec![feats.dim(0) as usize],
            None => Vec::new(),
        };

        // 2. Vision frontend: Qwen3_5VisionModel with DeepStack.
        let (image_features, image_grids, image_ds) = match input.image_pixels {
            Some((pixels, grids)) => {
                let (feats, ds) = self.encode_vision(pixels, grids)?;
                (Some(feats), grids, ds)
            }
            None => (None, &[][..], Vec::new()),
        };
        let (video_features, video_grids, video_ds) = match input.video_pixels {
            Some((pixels, grids)) => {
                let (feats, ds) = self.encode_vision(pixels, grids)?;
                (Some(feats), grids, ds)
            }
            None => (None, &[][..], Vec::new()),
        };

        // 3. 3-D M-RoPE positions across text, image, audio, and video.
        let positions = rope_index_with_audio(
            input.input_ids,
            image_grids,
            video_grids,
            &audio_lengths,
            tc.vision_config.spatial_merge_size,
            tc.image_token_id,
            tc.video_token_id,
            tc.audio_token_id,
            tc.position_id_per_seconds,
            input.video_second_per_grid,
        )?;
        let pos_arr = positions.array();

        // 4. Embed text tokens and scatter vision + audio features.
        let ids_i32: Vec<i32> = input.input_ids.iter().map(|&id| id as i32).collect();
        let id_arr = Array::from_i32_slice(&ids_i32).reshape(&[1, -1]);
        let mut embeddings = self.thinker.embed_tokens(&id_arr)?;
        embeddings = merge_media_features(
            &embeddings,
            input.input_ids,
            image_features.as_ref(),
            video_features.as_ref(),
            tc.image_token_id,
            tc.video_token_id,
        )?;
        embeddings = merge_audio_features(
            &embeddings,
            input.input_ids,
            audio_features.as_ref(),
            tc.audio_token_id,
        )?;

        // 5. Optional DeepStack residual features scattered at visual token positions.
        let deepstack_scattered = scatter_deepstack_features(
            input.input_ids,
            &image_ds,
            &video_ds,
            tc.image_token_id,
            tc.video_token_id,
            tc.text_config.hidden_size(),
            embeddings.dtype(),
        )?;
        let deepstack_ref = deepstack_scattered
            .as_ref()
            .map(|(mask, feats)| (mask, feats.as_slice()));

        // 6. Thinker forward pass (logits + final hidden states).
        let thinker =
            self.thinker
                .forward_embeddings(&embeddings, Some(&pos_arr), None, deepstack_ref)?;

        // 7. Optional Talker RVQ frame generation.
        let rvq_frames = match self.talker.as_mut() {
            Some(talker) if num_audio_frames > 0 => {
                talker.generate_frames(&thinker.hidden_states, num_audio_frames)?
            }
            _ => Vec::new(),
        };

        // 8. Optional Code2Wav synthesis.
        let waveform = match (&self.code2wav, rvq_frames.is_empty()) {
            (Some(backend), false) => {
                let codes = OmniTalker::frames_to_codec_array(&rvq_frames)?;
                Some(backend.decode_codes(&codes)?)
            }
            _ => None,
        };
        let sample_rate = self
            .code2wav
            .as_ref()
            .and_then(Code2WavBackend::sample_rate)
            .unwrap_or(self.config.output_sample_rate);

        Ok(OmniPipelineOutput {
            positions,
            thinker,
            rvq_frames,
            waveform,
            sample_rate,
        })
    }
}

/// Scatter encoded audio embeddings (`[audio_tokens, hidden]`) into
/// `text_embeddings` (`[1, T, hidden]`) at positions matching `audio_token_id`.
pub fn merge_audio_features(
    text_embeddings: &Array,
    input_ids: &[u32],
    audio_features: Option<&Array>,
    audio_token_id: u32,
) -> Result<Array> {
    let audio_rows = audio_features.map_or(0, |f| f.dim(0) as usize);
    let audio_tokens = input_ids.iter().filter(|&&id| id == audio_token_id).count();
    if audio_tokens != audio_rows {
        return Err(SpeechError::Request(format!(
            "audio features and audio tokens do not match: tokens={audio_tokens}, features={audio_rows}"
        )));
    }
    let Some(features) = audio_features else {
        return Ok(text_embeddings.clone());
    };
    if audio_rows == 0 {
        return Ok(text_embeddings.clone());
    }
    let mut next = 0i32;
    let mut indices = Vec::with_capacity(input_ids.len());
    let mut is_audio = Vec::with_capacity(input_ids.len());
    for &id in input_ids {
        if id == audio_token_id {
            indices.push(next);
            next += 1;
            is_audio.push(1i32);
        } else {
            indices.push(0i32);
            is_audio.push(0i32);
        }
    }
    let t = input_ids.len() as i32;
    let mask = ops::greater(
        &Array::from_i32_slice_shaped(&is_audio, &[1, t, 1]),
        &Array::from_i32(0),
    );
    let idx_arr = Array::from_i32_slice(&indices);
    let feats = features.as_dtype(text_embeddings.dtype());
    let gathered = feats.take_axis(&idx_arr, 0).expand_dims(0);
    Ok(ops::where_fn(&mask, &gathered, text_embeddings))
}

/// Scatter DeepStack visual taps into `[1, T, hidden]` tensors aligned with
/// `image_token_id` and `video_token_id` positions.
fn scatter_deepstack_features(
    input_ids: &[u32],
    image_ds: &[Array],
    video_ds: &[Array],
    image_token_id: u32,
    video_token_id: u32,
    hidden_size: i32,
    dtype: Dtype,
) -> Result<Option<(Array, Vec<Array>)>> {
    let num_taps = image_ds.len().max(video_ds.len());
    if num_taps == 0 {
        return Ok(None);
    }
    let image_tokens = input_ids.iter().filter(|&&id| id == image_token_id).count();
    let video_tokens = input_ids.iter().filter(|&&id| id == video_token_id).count();
    let t = input_ids.len() as i32;
    let mut is_media = Vec::with_capacity(input_ids.len());
    for &id in input_ids {
        is_media.push(i32::from(id == image_token_id || id == video_token_id));
    }
    let mask = ops::greater(
        &Array::from_i32_slice_shaped(&is_media, &[1, t, 1]),
        &Array::from_i32(0),
    );
    let base = ops::zeros(&[1, t, hidden_size], dtype);
    let mut scattered = Vec::with_capacity(num_taps);
    for tap_idx in 0..num_taps {
        let img = image_ds.get(tap_idx).filter(|_| image_tokens > 0);
        let vid = video_ds.get(tap_idx).filter(|_| video_tokens > 0);
        let merged =
            merge_media_features(&base, input_ids, img, vid, image_token_id, video_token_id)?;
        scattered.push(merged);
    }
    Ok(Some((mask, scattered)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_vocoder::codec::Qwen3TtsCodecConfig;
    use pmetal_vocoder::nn::StateDict;
    use std::collections::HashMap;

    fn tiny_codec_config(num_quantizers: i32) -> Qwen3TtsCodecConfig {
        Qwen3TtsCodecConfig {
            codebook_size: 16,
            codebook_dim: 4,
            latent_dim: 8,
            decoder_dim: 8,
            hidden_size: 8,
            intermediate_size: 16,
            head_dim: Some(4),
            num_attention_heads: 2,
            num_key_value_heads: 2,
            num_hidden_layers: 1,
            num_quantizers,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            sliding_window: 4,
            upsample_rates: vec![2, 2],
            upsampling_ratios: vec![2],
            hidden_act: "silu".to_owned(),
            attention_bias: false,
        }
    }

    fn build_synthetic_codec(cfg: &Qwen3TtsCodecConfig) -> Qwen3TtsCodec {
        let mut sd = HashMap::new();
        let mut ins = |k: String, shape: &[i32], val: f32| {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            sd.insert(k, Array::from_f32_slice(&vec![val; n], shape));
        };
        let half = cfg.codebook_dim / 2;
        for (group, count) in [("rvq_first", 1), ("rvq_rest", cfg.num_quantizers - 1)] {
            let p = format!("quantizer.{group}");
            ins(
                format!("{p}.input_proj.weight"),
                &[half, cfg.codebook_dim, 1],
                0.01,
            );
            ins(
                format!("{p}.output_proj.weight"),
                &[cfg.codebook_dim, half, 1],
                0.05,
            );
            for i in 0..count {
                let kp = format!("{p}.vq.layers.{i}._codebook");
                ins(format!("{kp}.cluster_usage"), &[cfg.codebook_size], 1.0);
                ins(
                    format!("{kp}.embedding_sum"),
                    &[cfg.codebook_size, half],
                    0.02,
                );
            }
        }
        ins(
            "pre_conv.conv.weight".into(),
            &[cfg.latent_dim, cfg.codebook_dim, 3],
            0.01,
        );
        ins("pre_conv.conv.bias".into(), &[cfg.latent_dim], 0.0);
        ins(
            "pre_transformer.input_proj.weight".into(),
            &[cfg.hidden_size, cfg.latent_dim],
            0.02,
        );
        ins(
            "pre_transformer.input_proj.bias".into(),
            &[cfg.hidden_size],
            0.0,
        );
        for i in 0..cfg.num_hidden_layers {
            let p = format!("pre_transformer.layers.{i}");
            ins(
                format!("{p}.input_layernorm.weight"),
                &[cfg.hidden_size],
                1.0,
            );
            let qd = cfg.num_attention_heads * cfg.head_dim();
            let kvd = cfg.num_key_value_heads * cfg.head_dim();
            ins(
                format!("{p}.self_attn.q_proj.weight"),
                &[qd, cfg.hidden_size],
                0.01,
            );
            ins(
                format!("{p}.self_attn.k_proj.weight"),
                &[kvd, cfg.hidden_size],
                0.01,
            );
            ins(
                format!("{p}.self_attn.v_proj.weight"),
                &[kvd, cfg.hidden_size],
                0.01,
            );
            ins(
                format!("{p}.self_attn.o_proj.weight"),
                &[cfg.hidden_size, qd],
                0.01,
            );
            ins(
                format!("{p}.self_attn_layer_scale.scale"),
                &[cfg.hidden_size],
                1.0,
            );
            ins(
                format!("{p}.post_attention_layernorm.weight"),
                &[cfg.hidden_size],
                1.0,
            );
            ins(
                format!("{p}.mlp.gate_proj.weight"),
                &[cfg.intermediate_size, cfg.hidden_size],
                0.01,
            );
            ins(
                format!("{p}.mlp.up_proj.weight"),
                &[cfg.intermediate_size, cfg.hidden_size],
                0.01,
            );
            ins(
                format!("{p}.mlp.down_proj.weight"),
                &[cfg.hidden_size, cfg.intermediate_size],
                0.01,
            );
            ins(
                format!("{p}.mlp_layer_scale.scale"),
                &[cfg.hidden_size],
                1.0,
            );
        }
        ins(
            "pre_transformer.norm.weight".into(),
            &[cfg.hidden_size],
            1.0,
        );
        ins(
            "pre_transformer.output_proj.weight".into(),
            &[cfg.latent_dim, cfg.hidden_size],
            0.02,
        );
        ins(
            "pre_transformer.output_proj.bias".into(),
            &[cfg.latent_dim],
            0.0,
        );

        for (i, &factor) in cfg.upsampling_ratios.iter().enumerate() {
            let p = format!("upsample.{i}");
            ins(
                format!("{p}.0.conv.weight"),
                &[cfg.latent_dim, cfg.latent_dim, factor],
                0.01,
            );
            ins(format!("{p}.0.conv.bias"), &[cfg.latent_dim], 0.0);
            ins(
                format!("{p}.1.dwconv.conv.weight"),
                &[cfg.latent_dim, 1, 7],
                0.01,
            );
            ins(format!("{p}.1.dwconv.conv.bias"), &[cfg.latent_dim], 0.0);
            ins(format!("{p}.1.norm.weight"), &[cfg.latent_dim], 1.0);
            ins(format!("{p}.1.norm.bias"), &[cfg.latent_dim], 0.0);
            ins(
                format!("{p}.1.pwconv1.weight"),
                &[4 * cfg.latent_dim, cfg.latent_dim],
                0.01,
            );
            ins(format!("{p}.1.pwconv1.bias"), &[4 * cfg.latent_dim], 0.0);
            ins(
                format!("{p}.1.pwconv2.weight"),
                &[cfg.latent_dim, 4 * cfg.latent_dim],
                0.01,
            );
            ins(format!("{p}.1.pwconv2.bias"), &[cfg.latent_dim], 0.0);
            ins(format!("{p}.1.gamma"), &[cfg.latent_dim], 1.0);
        }
        ins(
            "decoder.0.conv.weight".into(),
            &[cfg.decoder_dim, cfg.latent_dim, 7],
            0.01,
        );
        ins("decoder.0.conv.bias".into(), &[cfg.decoder_dim], 0.0);
        for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
            let in_dim = cfg.decoder_dim >> i;
            let out_dim = in_dim / 2;
            let p = format!("decoder.{}", i + 1);
            ins(format!("{p}.block.0.alpha"), &[in_dim], 1.0);
            ins(format!("{p}.block.0.beta"), &[in_dim], 1.0);
            ins(
                format!("{p}.block.1.conv.weight"),
                &[in_dim, out_dim, 2 * rate],
                0.01,
            );
            ins(format!("{p}.block.1.conv.bias"), &[out_dim], 0.0);
            for u in 0..3 {
                let up = format!("{p}.block.{}", u + 2);
                ins(format!("{up}.act1.alpha"), &[out_dim], 1.0);
                ins(format!("{up}.act1.beta"), &[out_dim], 1.0);
                ins(
                    format!("{up}.conv1.conv.weight"),
                    &[out_dim, out_dim, 7],
                    0.01,
                );
                ins(format!("{up}.conv1.conv.bias"), &[out_dim], 0.0);
                ins(format!("{up}.act2.alpha"), &[out_dim], 1.0);
                ins(format!("{up}.act2.beta"), &[out_dim], 1.0);
                ins(
                    format!("{up}.conv2.conv.weight"),
                    &[out_dim, out_dim, 1],
                    0.01,
                );
                ins(format!("{up}.conv2.conv.bias"), &[out_dim], 0.0);
            }
        }
        let last = cfg.upsample_rates.len() + 1;
        let out_dim = cfg.decoder_dim >> cfg.upsample_rates.len();
        ins(format!("decoder.{last}.alpha"), &[out_dim], 1.0);
        ins(format!("decoder.{last}.beta"), &[out_dim], 1.0);
        ins(
            format!("decoder.{}.conv.weight", last + 1),
            &[1, out_dim, 7],
            0.01,
        );
        ins(format!("decoder.{}.conv.bias", last + 1), &[1], 0.0);

        Qwen3TtsCodec::from_state_dict(cfg.clone(), 24_000, StateDict::new(sd)).unwrap()
    }

    fn tiny_moe_omni_json() -> String {
        serde_json::json!({
            "model_type": "qwen3_omni_moe",
            "output_sample_rate": 24000,
            "thinker_config": {
                "audio_token_id": 100,
                "image_token_id": 101,
                "video_token_id": 102,
                "position_id_per_seconds": 25.0,
                "audio_config": {
                    "d_model": 16,
                    "encoder_layers": 1,
                    "encoder_attention_heads": 2,
                    "encoder_ffn_dim": 32,
                    "num_mel_bins": 128,
                    "downsample_hidden_size": 4,
                    "n_window": 5,
                    "n_window_infer": 20,
                    "max_source_positions": 16,
                    "output_dim": 32
                },
                "vision_config": {
                    "depth": 2,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "in_channels": 3,
                    "patch_size": 2,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "out_hidden_size": 32,
                    "num_position_embeddings": 16,
                    "deepstack_visual_indexes": [0]
                },
                "text_config": {
                    "model_type": "qwen3_moe",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "moe_intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "decoder_sparse_step": 1,
                    "rope_scaling": {
                        "rope_type": "mrope",
                        "mrope_section": [2, 1, 1],
                        "mrope_interleaved": false
                    }
                }
            },
            "talker_config": {
                "vocab_size": 24,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "num_code_groups": 4,
                "text_hidden_size": 32,
                "text_vocab_size": 128,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "codec_bos_id": 20,
                "codec_eos_token_id": 21,
                "codec_pad_id": 22,
                "code_predictor_config": {
                    "vocab_size": 16,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0
                }
            },
            "code2wav_config": {
                "codebook_size": 16,
                "codebook_dim": 4,
                "latent_dim": 8,
                "decoder_dim": 8,
                "hidden_size": 8,
                "intermediate_size": 16,
                "head_dim": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 1,
                "num_quantizers": 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "sliding_window": 4,
                "upsample_rates": [2, 2],
                "upsampling_ratios": [2]
            }
        })
        .to_string()
    }

    #[test]
    fn qwen3_omni_config_parses_moe_and_dense_variants() {
        let moe = Qwen3OmniConfig::from_json(&tiny_moe_omni_json()).unwrap();
        assert!(moe.thinker_config.text_config.is_moe());
        assert!(moe.talker_config.as_ref().unwrap().is_moe());
        assert_eq!(moe.thinker_config.position_id_per_seconds, 25.0);

        let mut dense_val: serde_json::Value = serde_json::from_str(&tiny_moe_omni_json()).unwrap();
        dense_val["model_type"] = serde_json::json!("qwen2_5_omni");
        dense_val["thinker_config"]["text_config"] = serde_json::json!({
            "model_type": "qwen2",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2
        });
        dense_val["talker_config"]["num_experts"] = serde_json::Value::Null;
        dense_val["talker_config"]["num_experts_per_tok"] = serde_json::Value::Null;
        let dense = Qwen3OmniConfig::from_json(&dense_val.to_string()).unwrap();
        assert!(!dense.thinker_config.text_config.is_moe());
        assert!(!dense.talker_config.as_ref().unwrap().is_moe());
    }

    #[test]
    fn end_to_end_audio_vision_text_moe_thinker_talker_code2wav() {
        let cfg = Qwen3OmniConfig::from_json(&tiny_moe_omni_json()).unwrap();
        let codec_cfg = tiny_codec_config(4);
        let codec = build_synthetic_codec(&codec_cfg);
        let samples_per_frame = codec.samples_per_frame() as usize;

        let mut pipeline = Qwen3OmniPipeline::new(
            cfg.clone(),
            Some(Code2WavBackend::Qwen3Codec(Box::new(codec))),
        )
        .unwrap();

        // 1600 samples at 16 kHz = 10 mel frames; n_window=5 => chunk_frames=10 => 2 audio tokens.
        let wav_samples = vec![0.0f32; 1600];
        let audio_wav = Array::from_f32_slice(&wav_samples, &[1600]);
        let expected_audio_tokens = cfg
            .thinker_config
            .audio_config
            .audio_tokens(LogMel::frames(1600) as i32) as usize;
        assert_eq!(expected_audio_tokens, 2);

        // One image [1, 2, 4] with spatial_merge_size=2 => 8 patches => 2 merged vision tokens.
        let img_grids = [[1, 2, 4]];
        let img_pixels =
            Array::zeros_f32(&[8, cfg.thinker_config.vision_config.patch_dim() as i32]);

        // Prompt: [text, text, img, img, aud, aud, text]
        let input_ids = [1u32, 2, 101, 101, 100, 100, 3];
        let num_frames = 3;
        let out = pipeline
            .forward(
                &OmniForwardInput {
                    input_ids: &input_ids,
                    audio_waveform: Some(&audio_wav),
                    image_pixels: Some((&img_pixels, &img_grids)),
                    video_pixels: None,
                    video_second_per_grid: None,
                },
                num_frames,
            )
            .unwrap();

        out.thinker.logits.eval();
        out.thinker.hidden_states.eval();
        assert_eq!(out.positions.len, input_ids.len());
        assert_eq!(
            out.thinker.logits.shape(),
            &[1, input_ids.len() as i32, 128]
        );
        assert_eq!(
            out.thinker.hidden_states.shape(),
            &[1, input_ids.len() as i32, 32]
        );
        assert_eq!(out.rvq_frames.len(), num_frames);
        for frame in &out.rvq_frames {
            assert_eq!(frame.len(), 4);
            assert!(frame.iter().all(|&c| (c as i32) < codec_cfg.codebook_size));
        }
        let waveform = out.waveform.expect("code2wav waveform generated");
        waveform.eval();
        assert_eq!(out.sample_rate, 24_000);
        assert_eq!(
            waveform.shape(),
            &[1, (num_frames * samples_per_frame) as i32]
        );
    }

    #[test]
    fn dense_qwen2_thinker_and_talker_forward() {
        let mut dense_val: serde_json::Value = serde_json::from_str(&tiny_moe_omni_json()).unwrap();
        dense_val["model_type"] = serde_json::json!("qwen2_5_omni");
        dense_val["thinker_config"]["vision_config"]["deepstack_visual_indexes"] =
            serde_json::json!([]);
        dense_val["thinker_config"]["text_config"] = serde_json::json!({
            "model_type": "qwen2",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2
        });
        dense_val["talker_config"]["num_experts"] = serde_json::Value::Null;
        dense_val["talker_config"]["num_experts_per_tok"] = serde_json::Value::Null;
        let cfg = Qwen3OmniConfig::from_json(&dense_val.to_string()).unwrap();

        let mut pipeline = Qwen3OmniPipeline::new(cfg, None).unwrap();
        let input_ids = [1u32, 2, 3, 4];
        let out = pipeline
            .forward(
                &OmniForwardInput {
                    input_ids: &input_ids,
                    audio_waveform: None,
                    image_pixels: None,
                    video_pixels: None,
                    video_second_per_grid: None,
                },
                2,
            )
            .unwrap();
        out.thinker.logits.eval();
        assert_eq!(out.thinker.logits.shape(), &[1, 4, 128]);
        assert_eq!(out.rvq_frames.len(), 2);
        assert!(out.waveform.is_none());
    }
}
