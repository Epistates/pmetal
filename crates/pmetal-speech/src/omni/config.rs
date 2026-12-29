//! Configuration types for Qwen3-Omni / Qwen2.5-Omni multimodal pipelines.

use crate::error::{Result, SpeechError};
use crate::qwen3::{DecoderShape, decoder_config};
use crate::stt::qwen3_asr::AudioEncoderConfig;
use crate::tts::CodePredictorConfig;
use pmetal_models::architectures::qwen2::Qwen2Config;
use pmetal_models::architectures::qwen3::Qwen3Config;
use pmetal_models::architectures::qwen3_5_vision::{
    OMNI_POSITION_ID_PER_SECONDS, Qwen3_5VisionConfig,
};
use pmetal_models::architectures::qwen3_moe::Qwen3MoEConfig;
use pmetal_vocoder::codec::Qwen3TtsCodecConfig;
use serde::{Deserialize, Deserializer};

/// Top-level configuration for a Qwen3-Omni or Qwen2.5-Omni checkpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3OmniConfig {
    /// Architecture tag (`"qwen3_omni_moe"`, `"qwen2_5_omni"`, `"qwen2_audio"`).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Multimodal Thinker (audio encoder, vision tower, and language model).
    pub thinker_config: OmniThinkerConfig,
    /// Optional Talker (dense or MoE) + multi-codebook `CodePredictor`.
    #[serde(default)]
    pub talker_config: Option<OmniTalkerConfig>,
    /// Optional Code2Wav causal RVQ codec decoder configuration.
    #[serde(default)]
    pub code2wav_config: Option<Qwen3TtsCodecConfig>,
    /// Output waveform sample rate in Hz (24 kHz for Qwen3-Omni / Qwen2.5-Omni).
    #[serde(default = "default_sample_rate")]
    pub output_sample_rate: i32,
}

/// Thinker subsystem configuration: audio tower, vision tower, text decoder,
/// and multimodal placeholder token IDs.
#[derive(Debug, Clone, Deserialize)]
pub struct OmniThinkerConfig {
    /// Audio encoder configuration (`thinker.audio_tower`).
    pub audio_config: AudioEncoderConfig,
    /// Vision tower configuration (`thinker.visual`).
    pub vision_config: Qwen3_5VisionConfig,
    /// Thinker text backbone configuration (`Qwen3MoE` or `Qwen2`).
    pub text_config: OmniTextConfig,
    /// Prompt placeholder token ID replaced by audio encoder features.
    pub audio_token_id: u32,
    /// Prompt placeholder token ID replaced by image vision features.
    pub image_token_id: u32,
    /// Prompt placeholder token ID replaced by video vision features.
    pub video_token_id: u32,
    /// Temporal M-RoPE rate in position IDs per second (25 Hz for Qwen3-Omni / Qwen2.5-Omni).
    #[serde(default = "default_position_id_per_seconds")]
    pub position_id_per_seconds: f64,
}

/// Thinker text decoder backbone: MoE (`qwen3_omni_moe`) or dense (`qwen2_5_omni`, `qwen2_audio`).
#[derive(Debug, Clone)]
pub enum OmniTextConfig {
    /// Qwen3-MoE Thinker backbone (used by `qwen3_omni_moe`).
    Qwen3MoE(Box<Qwen3MoEConfig>),
    /// Qwen2 dense Thinker backbone (used by `qwen2_5_omni` and `qwen2_audio`).
    Qwen2(Box<Qwen2Config>),
}

impl OmniTextConfig {
    /// Hidden width of the Thinker text decoder.
    pub fn hidden_size(&self) -> i32 {
        match self {
            Self::Qwen3MoE(c) => c.hidden_size,
            Self::Qwen2(c) => c.hidden_size,
        }
    }

    /// Number of transformer layers in the Thinker text decoder.
    pub fn num_hidden_layers(&self) -> i32 {
        match self {
            Self::Qwen3MoE(c) => c.num_hidden_layers,
            Self::Qwen2(c) => c.num_hidden_layers,
        }
    }

    /// Vocabulary size of the Thinker text decoder.
    pub fn vocab_size(&self) -> i32 {
        match self {
            Self::Qwen3MoE(c) => c.vocab_size,
            Self::Qwen2(c) => c.vocab_size,
        }
    }

    /// Whether this Thinker uses MoE layers.
    pub fn is_moe(&self) -> bool {
        matches!(self, Self::Qwen3MoE(_))
    }
}

impl<'de> Deserialize<'de> for OmniTextConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let model_type = value
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let is_moe = model_type.contains("qwen3_moe")
            || model_type.contains("omni_moe")
            || value.get("num_experts").is_some()
            || value.get("moe_intermediate_size").is_some();
        if is_moe {
            let cfg: Qwen3MoEConfig =
                serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(Self::Qwen3MoE(Box::new(cfg)))
        } else {
            let cfg: Qwen2Config =
                serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(Self::Qwen2(Box::new(cfg)))
        }
    }
}

/// Talker configuration supporting both dense (`Qwen3Layer`) and MoE
/// (`Qwen3MoEDecoderLayer`) speech-token decoders paired with a multi-codebook
/// `CodePredictor`.
#[derive(Debug, Clone, Deserialize)]
pub struct OmniTalkerConfig {
    /// Codec vocabulary size (first codebook entries plus control tokens).
    pub vocab_size: i32,
    /// Talker decoder hidden width.
    pub hidden_size: i32,
    /// Dense MLP intermediate width (also used for dense layers in sparse MoE configs).
    pub intermediate_size: i32,
    /// Expert MLP intermediate width when MoE is enabled.
    #[serde(default)]
    pub moe_intermediate_size: Option<i32>,
    /// Number of Talker decoder layers.
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    pub num_attention_heads: i32,
    /// Number of key/value attention heads (GQA).
    pub num_key_value_heads: i32,
    /// Head width (`hidden_size / num_attention_heads` when omitted).
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Maximum sequence length.
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: i32,
    /// MLP activation function (`"silu"`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Number of RVQ codebooks per audio frame.
    pub num_code_groups: i32,
    /// Input width of Thinker hidden states and text embeddings before projection.
    pub text_hidden_size: i32,
    /// Text vocabulary size for Talker text embeddings.
    pub text_vocab_size: i32,
    /// Total routed experts per MoE layer (`None` or `0` selects dense `Qwen3Layer`).
    #[serde(default)]
    pub num_experts: Option<i32>,
    /// Active experts routed per token for MoE layers.
    #[serde(default)]
    pub num_experts_per_tok: Option<i32>,
    /// Interval between MoE layers (every N-th layer uses MoE; defaults to 1).
    #[serde(default)]
    pub decoder_sparse_step: Option<i32>,
    /// Layer indices forced to dense MLP even when MoE is enabled.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Whether to renormalize top-k routing probabilities.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Optional RoPE scaling dictionary.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional transformers-v5 `rope_parameters` dictionary.
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    /// Optional codec start-of-speech token ID.
    #[serde(default)]
    pub codec_bos_id: Option<u32>,
    /// Optional codec end-of-speech token ID.
    #[serde(default)]
    pub codec_eos_token_id: Option<u32>,
    /// Optional codec padding token ID.
    #[serde(default)]
    pub codec_pad_id: Option<u32>,
    /// Multi-codebook predictor configuration for residual codebooks `1..num_code_groups`.
    pub code_predictor_config: CodePredictorConfig,
}

impl OmniTalkerConfig {
    /// Whether this Talker uses MoE decoder layers.
    pub fn is_moe(&self) -> bool {
        self.num_experts.unwrap_or(0) > 0
    }

    /// Build a [`Qwen3Config`] matching the Talker's dense decoder geometry.
    pub fn to_qwen3_config(&self) -> Qwen3Config {
        decoder_config(DecoderShape {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            max_position_embeddings: self.max_position_embeddings,
        })
    }

    /// Build a [`Qwen3MoEConfig`] matching the Talker's MoE decoder geometry.
    pub fn to_qwen3_moe_config(&self) -> Qwen3MoEConfig {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1));
        Qwen3MoEConfig {
            model_type: "qwen3_moe".to_owned(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: Some(self.num_key_value_heads),
            head_dim,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            tie_word_embeddings: false,
            num_experts: self.num_experts.unwrap_or(0),
            num_experts_per_tok: self.num_experts_per_tok.unwrap_or(1),
            decoder_sparse_step: self.decoder_sparse_step.unwrap_or(1),
            mlp_only_layers: self.mlp_only_layers.clone(),
            norm_topk_prob: self.norm_topk_prob,
            rope_scaling: self.rope_scaling.clone(),
            rope_parameters: self.rope_parameters.clone(),
        }
    }

    /// Build a [`Qwen3Config`] matching the `CodePredictor` decoder geometry.
    pub fn predictor_decoder_config(&self) -> Qwen3Config {
        let p = &self.code_predictor_config;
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
}

impl Qwen3OmniConfig {
    /// Parse and validate a Qwen3-Omni / Qwen2.5-Omni `config.json`.
    pub fn from_json(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json)
            .map_err(|e| SpeechError::Config(format!("Qwen3-Omni config: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate cross-component dimensions and supported activations.
    pub fn validate(&self) -> Result<()> {
        let thinker_hidden = self.thinker_config.text_config.hidden_size();
        let a = &self.thinker_config.audio_config;
        if a.activation_function != "gelu" {
            return Err(SpeechError::Config(format!(
                "omni audio encoder activation `{}` is not supported (expected `gelu`)",
                a.activation_function
            )));
        }
        if a.output_dim != thinker_hidden {
            return Err(SpeechError::Config(format!(
                "omni audio output_dim ({}) does not match thinker hidden_size ({thinker_hidden})",
                a.output_dim
            )));
        }
        let v = &self.thinker_config.vision_config;
        if v.out_hidden_size as i32 != thinker_hidden {
            return Err(SpeechError::Config(format!(
                "omni vision out_hidden_size ({}) does not match thinker hidden_size ({thinker_hidden})",
                v.out_hidden_size
            )));
        }
        if !self.thinker_config.position_id_per_seconds.is_finite()
            || self.thinker_config.position_id_per_seconds <= 0.0
        {
            return Err(SpeechError::Config(format!(
                "position_id_per_seconds must be positive and finite, got {}",
                self.thinker_config.position_id_per_seconds
            )));
        }
        if let Some(talker) = &self.talker_config {
            if talker.hidden_act != "silu" {
                return Err(SpeechError::Config(format!(
                    "omni talker hidden_act `{}` is not supported (expected `silu`)",
                    talker.hidden_act
                )));
            }
            if talker.code_predictor_config.hidden_act != "silu" {
                return Err(SpeechError::Config(format!(
                    "omni code predictor hidden_act `{}` is not supported (expected `silu`)",
                    talker.code_predictor_config.hidden_act
                )));
            }
            if talker.num_code_groups < 2 {
                return Err(SpeechError::Config(format!(
                    "omni talker num_code_groups must be >= 2, got {}",
                    talker.num_code_groups
                )));
            }
            if talker.text_hidden_size != thinker_hidden {
                return Err(SpeechError::Config(format!(
                    "omni talker text_hidden_size ({}) does not match thinker hidden_size ({thinker_hidden})",
                    talker.text_hidden_size
                )));
            }
            if talker.code_predictor_config.vocab_size > talker.vocab_size {
                return Err(SpeechError::Config(format!(
                    "omni code predictor vocab_size ({}) exceeds talker vocab_size ({})",
                    talker.code_predictor_config.vocab_size, talker.vocab_size
                )));
            }
            if talker.is_moe() {
                let top_k = talker.num_experts_per_tok.unwrap_or(0);
                let experts = talker.num_experts.unwrap_or(0);
                if top_k < 1 || top_k > experts {
                    return Err(SpeechError::Config(format!(
                        "omni MoE talker num_experts_per_tok ({top_k}) must be in 1..={experts}"
                    )));
                }
            }
            if let Some(codec) = &self.code2wav_config
                && codec.num_quantizers != talker.num_code_groups
            {
                return Err(SpeechError::Config(format!(
                    "omni code2wav num_quantizers ({}) does not match talker num_code_groups ({})",
                    codec.num_quantizers, talker.num_code_groups
                )));
            }
        }
        if self.output_sample_rate <= 0 {
            return Err(SpeechError::Config(format!(
                "output_sample_rate must be positive, got {}",
                self.output_sample_rate
            )));
        }
        Ok(())
    }
}

fn default_sample_rate() -> i32 {
    24_000
}

fn default_position_id_per_seconds() -> f64 {
    OMNI_POSITION_ID_PER_SECONDS
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_rope_theta() -> f32 {
    1_000_000.0
}

fn default_max_positions() -> i32 {
    32_768
}

fn default_hidden_act() -> String {
    "silu".to_owned()
}

fn default_true() -> bool {
    true
}
