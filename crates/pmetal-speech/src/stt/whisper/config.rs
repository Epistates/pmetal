//! Configuration for OpenAI / HuggingFace Whisper ASR checkpoints (`config.json`).

use serde::Deserialize;

fn default_vocab_size() -> usize {
    51865
}
fn default_num_mel_bins() -> usize {
    80
}
fn default_d_model() -> usize {
    384
}
fn default_encoder_layers() -> usize {
    4
}
fn default_encoder_heads() -> usize {
    6
}
fn default_encoder_ffn() -> usize {
    1536
}
fn default_decoder_layers() -> usize {
    4
}
fn default_decoder_heads() -> usize {
    6
}
fn default_decoder_ffn() -> usize {
    1536
}
fn default_max_source_pos() -> usize {
    1500
}
fn default_max_target_pos() -> usize {
    448
}
fn default_decoder_start() -> u32 {
    50258
}
fn default_eos() -> u32 {
    50257
}

/// HuggingFace `WhisperConfig` subset used for encoder-decoder ASR inference.
#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    /// Vocabulary size (`51865` for v1/v2, `51866` for large-v3 / turbo).
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    /// Log-mel spectrogram bins (`80` for v1/v2, `128` for large-v3 / turbo).
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    /// Model width (`d_model`).
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    /// Encoder transformer blocks.
    #[serde(default = "default_encoder_layers")]
    pub encoder_layers: usize,
    /// Encoder attention heads.
    #[serde(default = "default_encoder_heads")]
    pub encoder_attention_heads: usize,
    /// Encoder FFN hidden dimension.
    #[serde(default = "default_encoder_ffn")]
    pub encoder_ffn_dim: usize,
    /// Decoder transformer blocks.
    #[serde(default = "default_decoder_layers")]
    pub decoder_layers: usize,
    /// Decoder attention heads.
    #[serde(default = "default_decoder_heads")]
    pub decoder_attention_heads: usize,
    /// Decoder FFN hidden dimension.
    #[serde(default = "default_decoder_ffn")]
    pub decoder_ffn_dim: usize,
    /// Maximum audio encoder positions (`1500`, corresponding to 30 seconds).
    #[serde(default = "default_max_source_pos")]
    pub max_source_positions: usize,
    /// Maximum decoder sequence positions (`448`).
    #[serde(default = "default_max_target_pos")]
    pub max_target_positions: usize,
    /// `<|startoftranscript|>` token id (`50258`).
    #[serde(default = "default_decoder_start")]
    pub decoder_start_token_id: u32,
    /// `<|endoftext|>` token id (`50257`).
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    /// Tokens suppressed during decoding.
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size(),
            num_mel_bins: default_num_mel_bins(),
            d_model: default_d_model(),
            encoder_layers: default_encoder_layers(),
            encoder_attention_heads: default_encoder_heads(),
            encoder_ffn_dim: default_encoder_ffn(),
            decoder_layers: default_decoder_layers(),
            decoder_attention_heads: default_decoder_heads(),
            decoder_ffn_dim: default_decoder_ffn(),
            max_source_positions: default_max_source_pos(),
            max_target_positions: default_max_target_pos(),
            decoder_start_token_id: default_decoder_start(),
            eos_token_id: default_eos(),
            suppress_tokens: Vec::new(),
        }
    }
}
