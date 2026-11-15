//! Configuration of the Qwen3-TTS 12 Hz codec decoder.

use crate::error::{Result, VocoderError};
use serde::Deserialize;

/// The decoder half of the Qwen3-TTS 12 Hz speech tokenizer, as the
/// `decoder_config` object of the tokenizer's `config.json` describes it.
///
/// Fields the decoder doesn't read (initialisation scales, the position
/// limit) are ignored.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Qwen3TtsCodecConfig {
    /// Entries per codebook.
    pub codebook_size: i32,
    /// Width of the quantizer's output (each codebook holds half of it).
    pub codebook_dim: i32,
    /// Width between the quantizer and the waveform decoder.
    pub latent_dim: i32,
    /// Channels entering the waveform decoder; halved by each upsampling block.
    pub decoder_dim: i32,
    /// Width of the transformer.
    pub hidden_size: i32,
    /// Width of the transformer's MLP.
    pub intermediate_size: i32,
    /// Width of one attention head; `hidden_size / num_attention_heads` when absent.
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Query heads.
    pub num_attention_heads: i32,
    /// Key/value heads.
    pub num_key_value_heads: i32,
    /// Transformer layers.
    pub num_hidden_layers: i32,
    /// Codebooks per frame: one semantic, the rest acoustic.
    pub num_quantizers: i32,
    /// RMS norm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base.
    pub rope_theta: f32,
    /// Frames each attention query sees, itself included.
    pub sliding_window: i32,
    /// Upsampling factor of each waveform-decoder block.
    pub upsample_rates: Vec<i32>,
    /// Upsampling factor of each stage between the transformer and the decoder.
    pub upsampling_ratios: Vec<i32>,
    /// The transformer MLP's activation (only `silu` is defined for this model).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Whether the attention projections have biases.
    #[serde(default)]
    pub attention_bias: bool,
}

fn default_hidden_act() -> String {
    "silu".to_owned()
}

impl Qwen3TtsCodecConfig {
    /// Parse a `decoder_config` object.
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json)
            .map_err(|e| VocoderError::Config(format!("codec decoder config: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    /// Parse the speech tokenizer's whole `config.json`: its `decoder_config`
    /// and the output sample rate (24 kHz when the file doesn't say).
    pub fn from_tokenizer_json(json: &str) -> Result<(Self, i32)> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| VocoderError::Config(format!("speech tokenizer config: {e}")))?;
        let decoder = value.get("decoder_config").ok_or_else(|| {
            VocoderError::Config("speech tokenizer config has no `decoder_config`".into())
        })?;
        let config = Self::from_json(&decoder.to_string())?;
        let sample_rate = value
            .get("output_sample_rate")
            .and_then(serde_json::Value::as_i64)
            .map_or(Ok(24_000), i32::try_from)
            .map_err(|_| VocoderError::Config("`output_sample_rate` is out of range".into()))?;
        Ok((config, sample_rate))
    }

    /// Width of one attention head.
    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Audio samples per codec frame.
    pub fn samples_per_frame(&self) -> i32 {
        self.upsample_rates
            .iter()
            .chain(&self.upsampling_ratios)
            .product()
    }

    /// Channels at the waveform decoder's output, before the last convolution.
    pub(crate) fn decoder_out_dim(&self) -> i32 {
        self.decoder_dim >> self.upsample_rates.len()
    }

    fn validate(&self) -> Result<()> {
        let positive = [
            ("codebook_size", self.codebook_size),
            ("latent_dim", self.latent_dim),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("num_hidden_layers", self.num_hidden_layers),
            ("sliding_window", self.sliding_window),
            ("head_dim", self.head_dim()),
        ];
        for (name, value) in positive {
            if value < 1 {
                return Err(VocoderError::Config(format!(
                    "{name} must be >= 1, got {value}"
                )));
            }
        }
        if self.codebook_dim < 2 || self.codebook_dim % 2 != 0 {
            return Err(VocoderError::Config(format!(
                "codebook_dim must be even and >= 2, got {}",
                self.codebook_dim
            )));
        }
        if self.num_quantizers < 2 {
            return Err(VocoderError::Config(format!(
                "num_quantizers must be >= 2 (one semantic, at least one acoustic), got {}",
                self.num_quantizers
            )));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(VocoderError::Config(format!(
                "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.upsample_rates.is_empty()
            || self
                .upsample_rates
                .iter()
                .chain(&self.upsampling_ratios)
                .any(|&r| r < 1)
        {
            return Err(VocoderError::Config(
                "upsample_rates must be non-empty and every factor >= 1".into(),
            ));
        }
        let halvings = self.upsample_rates.len() as u32;
        if self.decoder_dim % (1 << halvings) != 0 || self.decoder_out_dim() < 1 {
            return Err(VocoderError::Config(format!(
                "decoder_dim ({}) must halve cleanly {halvings} times",
                self.decoder_dim
            )));
        }
        if self.hidden_act != "silu" {
            return Err(VocoderError::Config(format!(
                "hidden_act `{}` is not supported (the model defines `silu`)",
                self.hidden_act
            )));
        }
        Ok(())
    }
}
