//! Configuration of a Qwen3-TTS model (its `config.json`).

use crate::error::{Result, SpeechError};
use crate::qwen3::{DecoderShape, decoder_config};
use pmetal_models::architectures::qwen3::Qwen3Config;
use serde::Deserialize;
use std::collections::BTreeMap;

/// A Qwen3-TTS checkpoint's `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3TtsConfig {
    /// The talker and its code predictor.
    pub talker_config: TalkerConfig,
    /// `<|im_start|>`.
    pub im_start_token_id: u32,
    /// `<|im_end|>`.
    pub im_end_token_id: u32,
    /// The text-side padding token.
    pub tts_pad_token_id: u32,
    /// The text-side start token.
    pub tts_bos_token_id: u32,
    /// The text-side end token.
    pub tts_eos_token_id: u32,
    /// `custom_voice`, `voice_design` or `base`.
    #[serde(default)]
    pub tts_model_type: Option<String>,
    /// `1b7`, `0b6`, ...
    #[serde(default)]
    pub tts_model_size: Option<String>,
    /// A Base model's speaker encoder, which clones voices.
    #[serde(default)]
    pub speaker_encoder_config: Option<super::speaker::SpeakerEncoderConfig>,
}

/// What a Qwen3-TTS release is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsModelKind {
    /// Named speakers, directed in plain words.
    CustomVoice,
    /// A voice described in plain words.
    VoiceDesign,
    /// A voice cloned from a recording of it.
    Base,
}

/// Whether a speaker speaks a dialect, and which (`false` or its name).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Dialect {
    /// `false`, or another flag value: no dialect.
    None(bool),
    /// The dialect's language name, a key of `codec_language_id`.
    Named(String),
}

/// The talker: a Qwen3 decoder over the first codebook, conditioned on text.
#[derive(Debug, Clone, Deserialize)]
pub struct TalkerConfig {
    /// Codec vocabulary: the first codebook's entries plus the control tokens.
    pub vocab_size: i32,
    /// Decoder width.
    pub hidden_size: i32,
    /// MLP width.
    pub intermediate_size: i32,
    /// Decoder layers.
    pub num_hidden_layers: i32,
    /// Query heads.
    pub num_attention_heads: i32,
    /// Key/value heads.
    pub num_key_value_heads: i32,
    /// Head width (`hidden_size / num_attention_heads` when absent).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// RMS norm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base.
    pub rope_theta: f32,
    /// RoPE settings. The talker's multimodal RoPE gives every axis the same
    /// position for text and speech tokens, which is ordinary RoPE.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Position limit.
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: i32,
    /// MLP activation (`silu`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Codebooks per frame.
    pub num_code_groups: i32,
    /// Width of the text embeddings before projection.
    pub text_hidden_size: i32,
    /// Text vocabulary size.
    pub text_vocab_size: i32,
    /// Codec padding token.
    pub codec_pad_id: u32,
    /// Codec start token.
    pub codec_bos_id: u32,
    /// End of speech.
    pub codec_eos_token_id: u32,
    /// Marks a language tag.
    pub codec_think_id: u32,
    /// Marks the absence of a language tag.
    pub codec_nothink_id: u32,
    /// Opens the tag block.
    pub codec_think_bos_id: u32,
    /// Closes the tag block.
    pub codec_think_eos_id: u32,
    /// Language tags by name.
    #[serde(default)]
    pub codec_language_id: BTreeMap<String, u32>,
    /// Named speakers and their codec tokens.
    #[serde(default)]
    pub spk_id: BTreeMap<String, u32>,
    /// Which speakers speak a dialect.
    #[serde(default)]
    pub spk_is_dialect: BTreeMap<String, Dialect>,
    /// The code predictor.
    pub code_predictor_config: CodePredictorConfig,
}

/// The code predictor: a small Qwen3 decoder that predicts a frame's
/// remaining codebooks from the talker's state and the first code.
#[derive(Debug, Clone, Deserialize)]
pub struct CodePredictorConfig {
    /// Entries per codebook.
    pub vocab_size: i32,
    /// Decoder width.
    pub hidden_size: i32,
    /// MLP width.
    pub intermediate_size: i32,
    /// Decoder layers.
    pub num_hidden_layers: i32,
    /// Query heads.
    pub num_attention_heads: i32,
    /// Key/value heads.
    pub num_key_value_heads: i32,
    /// Head width.
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// RMS norm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base.
    pub rope_theta: f32,
    /// Position limit.
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: i32,
    /// MLP activation (`silu`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
}

fn default_max_positions() -> i32 {
    32_768
}

fn default_hidden_act() -> String {
    "silu".to_owned()
}

impl Qwen3TtsConfig {
    /// Parse and check a `config.json`.
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json)
            .map_err(|e| SpeechError::Config(format!("Qwen3-TTS config: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        self.kind()?;
        let t = &self.talker_config;
        let p = &t.code_predictor_config;
        if t.num_code_groups < 2 {
            return Err(SpeechError::Config(format!(
                "num_code_groups must be >= 2, got {}",
                t.num_code_groups
            )));
        }
        if p.vocab_size >= t.vocab_size {
            return Err(SpeechError::Config(format!(
                "the codebook ({}) must be smaller than the talker's vocabulary ({}), which \
                 adds the control tokens",
                p.vocab_size, t.vocab_size
            )));
        }
        for (what, act) in [("talker", &t.hidden_act), ("code predictor", &p.hidden_act)] {
            if act != "silu" {
                return Err(SpeechError::Config(format!(
                    "{what} hidden_act `{act}` is not supported (the model defines `silu`)"
                )));
            }
        }
        if let Some(rope) = &t.rope_scaling {
            let kind = rope
                .get("rope_type")
                .or_else(|| rope.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("default");
            if kind != "default" {
                return Err(SpeechError::Config(format!(
                    "talker rope_type `{kind}` is not supported"
                )));
            }
        }
        for (speaker, dialect) in &t.spk_is_dialect {
            if let Dialect::Named(name) = dialect
                && !t.codec_language_id.contains_key(name)
            {
                return Err(SpeechError::Config(format!(
                    "speaker `{speaker}` speaks `{name}`, which has no language tag"
                )));
            }
        }
        Ok(())
    }

    /// The talker's decoder as a [`Qwen3Config`] (ordinary RoPE: see
    /// [`TalkerConfig::rope_scaling`]).
    pub(crate) fn talker_decoder(&self) -> Qwen3Config {
        let t = &self.talker_config;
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

    /// The code predictor's decoder as a [`Qwen3Config`].
    pub(crate) fn predictor_decoder(&self) -> Qwen3Config {
        let p = &self.talker_config.code_predictor_config;
        decoder_config(DecoderShape {
            vocab_size: p.vocab_size,
            hidden_size: p.hidden_size,
            intermediate_size: p.intermediate_size,
            num_hidden_layers: p.num_hidden_layers,
            num_attention_heads: p.num_attention_heads,
            num_key_value_heads: p.num_key_value_heads,
            head_dim: p.head_dim,
            rms_norm_eps: p.rms_norm_eps,
            rope_theta: p.rope_theta,
            max_position_embeddings: p.max_position_embeddings,
        })
    }

    /// What the release is for, by its `tts_model_type` (CustomVoice when
    /// the config does not say).
    pub fn kind(&self) -> Result<TtsModelKind> {
        match self.tts_model_type.as_deref().unwrap_or("custom_voice") {
            "custom_voice" => Ok(TtsModelKind::CustomVoice),
            "voice_design" => Ok(TtsModelKind::VoiceDesign),
            "base" => Ok(TtsModelKind::Base),
            other => Err(SpeechError::Config(format!(
                "tts_model_type `{other}` is not one pmetal knows (custom_voice, voice_design, base)"
            ))),
        }
    }

    /// Whether a request may direct the delivery in plain words: the 1.7B
    /// CustomVoice and VoiceDesign models read an instruction; the 0.6B
    /// models and the Base models do not.
    pub fn takes_instructions(&self) -> bool {
        let small = self.tts_model_size.as_deref() == Some("0b6");
        !small && self.kind().is_ok_and(|kind| kind != TtsModelKind::Base)
    }

    /// Named speakers, sorted.
    pub fn speakers(&self) -> impl Iterator<Item = &str> {
        self.talker_config.spk_id.keys().map(String::as_str)
    }

    /// Languages a request may name (dialects are reached through their
    /// speakers), sorted, `auto` first.
    pub fn languages(&self) -> impl Iterator<Item = &str> {
        std::iter::once("auto").chain(
            self.talker_config
                .codec_language_id
                .keys()
                .map(String::as_str)
                .filter(|name| !name.contains("dialect")),
        )
    }
}
