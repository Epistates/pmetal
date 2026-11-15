//! The Qwen3 decoders inside the speech models, as pmetal-models'
//! [`Qwen3Config`].
//!
//! Qwen3-TTS's talker and code predictor and Qwen3-ASR's language model are
//! Qwen3 decoders. Their configs spell the decoder's shape with extra fields
//! (and a multimodal RoPE that gives every axis the same position, which is
//! ordinary RoPE), so each builds a [`Qwen3Config`] from its [`DecoderShape`].

use pmetal_models::architectures::qwen3::Qwen3Config;

/// The shape of a Qwen3 decoder.
pub(crate) struct DecoderShape {
    pub(crate) vocab_size: i32,
    pub(crate) hidden_size: i32,
    pub(crate) intermediate_size: i32,
    pub(crate) num_hidden_layers: i32,
    pub(crate) num_attention_heads: i32,
    pub(crate) num_key_value_heads: i32,
    pub(crate) head_dim: Option<i32>,
    pub(crate) rms_norm_eps: f32,
    pub(crate) rope_theta: f32,
    pub(crate) max_position_embeddings: i32,
}

/// The [`Qwen3Config`] of a decoder of shape `s`, with ordinary RoPE and an
/// untied head.
pub(crate) fn decoder_config(s: DecoderShape) -> Qwen3Config {
    Qwen3Config {
        model_type: "qwen3".to_owned(),
        vocab_size: s.vocab_size,
        hidden_size: s.hidden_size,
        intermediate_size: s.intermediate_size,
        num_hidden_layers: s.num_hidden_layers,
        num_attention_heads: s.num_attention_heads,
        num_key_value_heads: Some(s.num_key_value_heads),
        head_dim: s
            .head_dim
            .unwrap_or(s.hidden_size / s.num_attention_heads.max(1)),
        max_position_embeddings: s.max_position_embeddings,
        rms_norm_eps: s.rms_norm_eps,
        rope_theta: s.rope_theta,
        tie_word_embeddings: false,
        ..Qwen3Config::default()
    }
}
