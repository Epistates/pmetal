//! Configuration of a Qwen3-ASR model (its `config.json`).

use crate::error::{Result, SpeechError};
use crate::qwen3::{DecoderShape, decoder_config};
use pmetal_models::architectures::qwen3::Qwen3Config;
use serde::Deserialize;

/// A Qwen3-ASR checkpoint's `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3AsrConfig {
    /// The audio encoder and the language model.
    pub thinker_config: ThinkerConfig,
    /// The languages the model names in its output.
    #[serde(default)]
    pub support_languages: Vec<String>,
    /// A forced aligner's `<timestamp>` token, whose positions it times.
    #[serde(default)]
    pub timestamp_token_id: Option<u32>,
    /// Milliseconds in each of a forced aligner's time classes.
    #[serde(default)]
    pub timestamp_segment_time: Option<f64>,
    /// Present when an MLX conversion packed the language model's weights.
    #[serde(default)]
    pub(crate) quantization: Option<serde::de::IgnoredAny>,
}

/// The audio encoder, the language model that reads its output, and the
/// tokens that mark the audio in the prompt.
#[derive(Debug, Clone, Deserialize)]
pub struct ThinkerConfig {
    /// The audio encoder.
    pub audio_config: AudioEncoderConfig,
    /// The language model.
    pub text_config: TextConfig,
    /// The placeholder each audio embedding replaces.
    pub audio_token_id: u32,
    /// `<|audio_start|>`.
    pub audio_start_token_id: u32,
    /// `<|audio_end|>`.
    pub audio_end_token_id: u32,
    /// Time classes of a forced aligner's head; absent for a recognizer,
    /// whose head is the vocabulary.
    #[serde(default)]
    pub classify_num: Option<i32>,
}

/// The audio encoder: a convolutional front end over 100-frame chunks, then a
/// transformer that attends within windows of chunks.
#[derive(Debug, Clone, Deserialize)]
pub struct AudioEncoderConfig {
    /// Encoder width.
    pub d_model: i32,
    /// Encoder layers.
    pub encoder_layers: i32,
    /// Attention heads.
    pub encoder_attention_heads: i32,
    /// MLP width.
    pub encoder_ffn_dim: i32,
    /// Mel bins of the input.
    pub num_mel_bins: i32,
    /// Channels of the convolutional front end.
    pub downsample_hidden_size: i32,
    /// Half a chunk, in mel frames (a chunk is `2 * n_window` frames).
    pub n_window: i32,
    /// Mel frames an attention window spans.
    pub n_window_infer: i32,
    /// Positions of the sinusoidal embedding.
    pub max_source_positions: i32,
    /// Width of the output, the language model's.
    pub output_dim: i32,
    /// The activation (`gelu`, exact).
    #[serde(default = "default_activation")]
    pub activation_function: String,
}

/// The language model, a Qwen3 decoder.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    /// Width.
    pub hidden_size: i32,
    /// Layers.
    pub num_hidden_layers: i32,
    /// Query heads.
    pub num_attention_heads: i32,
    /// Key/value heads.
    pub num_key_value_heads: i32,
    /// Head width.
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// MLP width.
    pub intermediate_size: i32,
    /// Vocabulary size.
    pub vocab_size: i32,
    /// RMS norm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base. The multimodal RoPE gives audio and text tokens the same
    /// position on every axis, which is ordinary RoPE.
    pub rope_theta: f32,
    /// Position limit.
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: i32,
    /// MLP activation (`silu`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Whether the output head is the embedding.
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn default_activation() -> String {
    "gelu".to_owned()
}

fn default_hidden_act() -> String {
    "silu".to_owned()
}

fn default_max_positions() -> i32 {
    65_536
}

impl Qwen3AsrConfig {
    /// Parse and check a `config.json`.
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json)
            .map_err(|e| SpeechError::Config(format!("Qwen3-ASR config: {e}")))?;
        let a = &config.thinker_config.audio_config;
        if a.activation_function != "gelu" {
            return Err(SpeechError::Config(format!(
                "audio encoder activation `{}` is not supported (the model defines `gelu`)",
                a.activation_function
            )));
        }
        if config.thinker_config.text_config.hidden_act != "silu" {
            return Err(SpeechError::Config(format!(
                "language model activation `{}` is not supported (the model defines `silu`)",
                config.thinker_config.text_config.hidden_act
            )));
        }
        if a.encoder_attention_heads <= 0
            || a.d_model <= 0
            || a.d_model % a.encoder_attention_heads != 0
            || a.n_window < 1
            || a.n_window_infer / 2 < a.n_window
        {
            return Err(SpeechError::Config(
                "audio encoder: d_model must divide by its heads, and a window must hold a chunk"
                    .into(),
            ));
        }
        if a.num_mel_bins <= 0
            || a.downsample_hidden_size <= 0
            || a.downsample_hidden_size
                .checked_mul(a.conv_bins())
                .is_none()
            || a.max_source_positions < a.audio_tokens(a.chunk_frames())
            || a.output_dim != config.thinker_config.text_config.hidden_size
        {
            return Err(SpeechError::Config(
                "incompatible mel, convolution, position or decoder dimensions".into(),
            ));
        }
        Ok(config)
    }

    /// The language model as a [`Qwen3Config`].
    pub(crate) fn decoder(&self) -> Qwen3Config {
        let t = &self.thinker_config.text_config;
        decoder_config(DecoderShape {
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            num_hidden_layers: t.num_hidden_layers,
            num_attention_heads: t.num_attention_heads,
            num_key_value_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rms_norm_eps: t.rms_norm_eps,
            rope_theta: t.rope_theta,
            max_position_embeddings: t.max_position_embeddings,
        })
    }
}

impl AudioEncoderConfig {
    /// Mel frames per chunk.
    pub fn chunk_frames(&self) -> i32 {
        2 * self.n_window
    }

    /// Mel bins after the three stride-2 convolutions.
    pub(crate) fn conv_bins(&self) -> i32 {
        conv_steps(self.num_mel_bins)
    }

    /// Embeddings produced by this checkpoint's configured chunk size.
    pub fn audio_tokens(&self, frames: i32) -> i32 {
        chunked_tokens(frames, self.chunk_frames())
    }

    /// Audio embeddings in an attention window.
    pub(crate) fn window_tokens(&self) -> i32 {
        self.audio_tokens(self.chunk_frames()) * (self.n_window_infer / self.chunk_frames())
    }
}

/// Audio embeddings the encoder makes of `frames` mel frames: 13 per full
/// chunk of 100, plus the tail's, as the reference's
/// `_get_feat_extract_output_lengths` counts them.
pub fn audio_tokens(frames: i32) -> i32 {
    chunked_tokens(frames, 100)
}

// Three stride-two, kernel-three convolutions with one cell of padding
// each take the ceiling of half their input, independently per chunk.
fn conv_steps(length: i32) -> i32 {
    length / 8 + i32::from(length % 8 != 0)
}

fn chunked_tokens(frames: i32, chunk: i32) -> i32 {
    (frames / chunk) * conv_steps(chunk) + conv_steps(frames % chunk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_boundaries_reset_convolution_rounding() {
        assert_eq!(chunked_tokens(373, 100), 49);
        assert_eq!(chunked_tokens(373, 80), 47);
        assert_eq!(chunked_tokens(202, 202), 26);
        assert_eq!(chunked_tokens(201, 100), 27);
        assert_eq!(chunked_tokens(0, 80), 0);
    }
}
