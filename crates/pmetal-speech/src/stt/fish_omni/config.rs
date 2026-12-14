//! Configuration of a Fish Audio Realtime1-Mini-Thinker (`fish_omni`) checkpoint.

use crate::error::{Result, SpeechError};
use pmetal_models::architectures::qwen3_next::Qwen3NextConfig;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Top-level `config.json` of a `FishOmniModel` (`model_type: "fish_omni"`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FishOmniConfig {
    /// Model type string (expected `"fish_omni"`).
    #[serde(default)]
    pub model_type: String,
    /// Architecture class names (e.g. `["FishOmniModel"]`).
    #[serde(default)]
    pub architectures: Vec<String>,
    /// Causal streaming audio encoder config (`fish_qwen3_audio_encoder`).
    pub audio_encoder_config: FishAudioEncoderConfig,
    /// Optional audio decoder config (`null` for `realtime1-mini-thinker`).
    #[serde(default)]
    pub audio_decoder_config: Option<Value>,
    /// Qwen3.5 MoE + GDN text backbone configuration (`fish_omni_text`).
    pub text_config: Value,
    /// Front-end STFT and mel spectrogram parameters.
    #[serde(default)]
    pub fish_audio_frontend: Option<FishFrontendConfig>,
    /// Placeholder token ID replaced by encoded audio embeddings (`248076`).
    #[serde(default = "default_audio_pad_token_id")]
    pub audio_pad_token_id: u32,
    /// End-of-sequence token ID (`248046`).
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    /// Padding token ID (`248044`).
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    /// First semantic audio code token ID (reserved in vocab).
    #[serde(default)]
    pub semantic_start_token_id: Option<u32>,
    /// Last semantic audio code token ID (reserved in vocab).
    #[serde(default)]
    pub semantic_end_token_id: Option<u32>,
    /// Whether `lm_head` ties weights to `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Raw root JSON kept so `Qwen3NextConfig::from_config_value` normalizes
    /// the outer `tie_word_embeddings` together with `text_config`.
    #[serde(skip)]
    raw_root: Value,
}

/// Configuration for `fish_qwen3_audio_encoder`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FishAudioEncoderConfig {
    /// Encoder transformer width (`1280`).
    pub d_model: i32,
    /// Transformer layers (`32`).
    pub encoder_layers: i32,
    /// Self-attention head count (`20`).
    pub encoder_attention_heads: i32,
    /// Feed-forward intermediate width (`5120`).
    pub encoder_ffn_dim: i32,
    /// Input log-mel bin count (`128`).
    pub num_mel_bins: i32,
    /// Convolutional stem channel width (`480`).
    pub downsample_hidden_size: i32,
    /// Half a conv chunk in mel frames (`50`, giving 100-frame = 1s chunks).
    pub n_window: i32,
    /// Total mel frames spanning a conv inference group (`800`).
    pub n_window_infer: i32,
    /// Maximum supported RoPE sequence positions (`32000`).
    pub max_source_positions: i32,
    /// Projected output dimension matching language model `hidden_size` (`2048`).
    pub output_dim: i32,
    /// Encoder MLP / conv activation (`"gelu"`).
    #[serde(default = "default_activation")]
    pub activation_function: String,
    /// Past/future causal sliding window `[left, right]` (`[255, 0]`).
    #[serde(default = "default_attention_window")]
    pub attention_window_size: [i32; 2],
    /// Maximum conv chunks processed per pass (`500`).
    #[serde(default = "default_conv_chunksize")]
    pub conv_chunksize: i32,
    /// Positional encoding mode (`"rope"`).
    #[serde(default = "default_pe_mode")]
    pub pe_mode: String,
    /// RoPE inverse-frequency base (`10000.0`).
    #[serde(default = "default_rope_base")]
    pub rope_base: f32,
    /// Whether to scale input embeddings by `sqrt(d_model)` (`false`).
    #[serde(default)]
    pub scale_embedding: bool,
}

/// Configuration for `fish_audio_frontend`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FishFrontendConfig {
    /// Audio sample rate (`16000`).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: i32,
    /// FFT size (`400`).
    #[serde(default = "default_n_fft")]
    pub n_fft: i32,
    /// Window length (`400`).
    #[serde(default = "default_n_fft")]
    pub win_length: i32,
    /// Hop length (`160` = 10 ms at 16 kHz).
    #[serde(default = "default_hop_length")]
    pub hop_length: i32,
    /// Number of mel bins (`128`).
    #[serde(default = "default_n_mels")]
    pub n_mels: i32,
    /// Pad input waveform length on the right to a multiple of this (`640`).
    #[serde(default = "default_pad_multiple")]
    pub pad_multiple: i32,
    /// Centered STFT flag (`false` for causal streaming).
    #[serde(default)]
    pub mel_center: bool,
}

impl Default for FishFrontendConfig {
    fn default() -> Self {
        Self {
            sample_rate: default_sample_rate(),
            n_fft: default_n_fft(),
            win_length: default_n_fft(),
            hop_length: default_hop_length(),
            n_mels: default_n_mels(),
            pad_multiple: default_pad_multiple(),
            mel_center: false,
        }
    }
}

fn default_audio_pad_token_id() -> u32 {
    248_076
}
fn default_activation() -> String {
    "gelu".to_owned()
}
fn default_attention_window() -> [i32; 2] {
    [255, 0]
}
fn default_conv_chunksize() -> i32 {
    500
}
fn default_pe_mode() -> String {
    "rope".to_owned()
}
fn default_rope_base() -> f32 {
    10_000.0
}
fn default_sample_rate() -> i32 {
    16_000
}
fn default_n_fft() -> i32 {
    400
}
fn default_hop_length() -> i32 {
    160
}
fn default_n_mels() -> i32 {
    128
}
fn default_pad_multiple() -> i32 {
    640
}

impl FishOmniConfig {
    /// Parse and validate a `FishOmniModel` `config.json`.
    pub fn from_json(json: &str) -> Result<Self> {
        let raw_root: Value = serde_json::from_str(json)
            .map_err(|e| SpeechError::Config(format!("FishOmni config JSON: {e}")))?;
        let mut config: Self = serde_json::from_value(raw_root.clone())
            .map_err(|e| SpeechError::Config(format!("FishOmni config: {e}")))?;
        config.raw_root = raw_root;

        let a = &config.audio_encoder_config;
        if a.activation_function != "gelu" {
            return Err(SpeechError::Config(format!(
                "fish_omni audio encoder activation `{}` unsupported (expected `gelu`)",
                a.activation_function
            )));
        }
        if a.encoder_attention_heads <= 0
            || a.d_model <= 0
            || a.d_model % a.encoder_attention_heads != 0
            || a.n_window < 1
        {
            return Err(SpeechError::Config(
                "fish_omni audio encoder: d_model must divide evenly by heads and n_window >= 1"
                    .into(),
            ));
        }
        if a.pe_mode != "rope" {
            return Err(SpeechError::Config(format!(
                "fish_omni audio encoder pe_mode `{}` unsupported (expected `rope`)",
                a.pe_mode
            )));
        }
        // Validate the nested text config immediately so callers fail fast.
        let _ = config.text_qwen_config()?;
        Ok(config)
    }

    /// Front-end config, falling back to `fish_audio_frontend` defaults.
    pub fn frontend(&self) -> FishFrontendConfig {
        self.fish_audio_frontend.clone().unwrap_or_default()
    }

    /// Normalize the nested `text_config` into a [`Qwen3NextConfig`].
    pub fn text_qwen_config(&self) -> Result<Qwen3NextConfig> {
        Qwen3NextConfig::from_config_value(&self.raw_root)
            .map_err(|e| SpeechError::Config(format!("fish_omni text_config: {e}")))
    }

    /// Number of MTP layers configured on the text backbone (`0` if absent).
    pub fn mtp_num_hidden_layers(&self) -> usize {
        self.text_qwen_config()
            .map(|c| c.mtp_num_hidden_layers())
            .unwrap_or(0)
    }
}

impl FishAudioEncoderConfig {
    /// Mel frames per 1-second convolutional chunk (`2 * n_window`).
    pub fn chunk_frames(&self) -> i32 {
        2 * self.n_window
    }

    /// Output bins after the three stride-2 convolutions.
    pub(crate) fn conv_bins(&self) -> i32 {
        let halve = |n: i32| (n + 1) / 2;
        halve(halve(halve(self.num_mel_bins)))
    }
}

/// Output token count produced by the three stride-2 `(kernel=3, pad=1)`
/// convolutions over `frames` mel frames (13 tokens per 100 frames).
pub fn fish_audio_tokens(frames: i32) -> i32 {
    if frames <= 0 {
        return 0;
    }
    let chunk = 100;
    let full = (frames / chunk) * 13;
    let tail = frames % chunk;
    if tail == 0 {
        return full;
    }
    let s1 = (tail - 1).div_euclid(2) + 1;
    let s2 = (s1 - 1).div_euclid(2) + 1;
    let s3 = (s2 - 1).div_euclid(2) + 1;
    full + s3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stt::{AsrModelKind, detect_asr_kind};

    #[test]
    fn parses_realtime1_mini_thinker_config_and_detects_kind() {
        let json = r#"{
            "architectures": ["FishOmniModel"],
            "model_type": "fish_omni",
            "audio_pad_token_id": 248076,
            "eos_token_id": 248046,
            "pad_token_id": 248044,
            "tie_word_embeddings": false,
            "audio_encoder_config": {
                "d_model": 1280,
                "downsample_hidden_size": 480,
                "encoder_attention_heads": 20,
                "encoder_ffn_dim": 5120,
                "encoder_layers": 32,
                "max_source_positions": 32000,
                "n_window": 50,
                "n_window_infer": 800,
                "num_mel_bins": 128,
                "output_dim": 2048,
                "attention_window_size": [255, 0],
                "pe_mode": "rope",
                "rope_base": 10000
            },
            "text_config": {
                "model_type": "fish_omni_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "mtp_num_hidden_layers": 1,
                "vocab_size": 252288,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000.0,
                    "rope_type": "default"
                }
            },
            "fish_audio_frontend": {
                "sample_rate": 16000,
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "n_mels": 128,
                "pad_multiple": 640,
                "mel_center": false
            }
        }"#;
        let cfg = FishOmniConfig::from_json(json).expect("valid config");
        assert_eq!(cfg.audio_pad_token_id, 248_076);
        assert_eq!(cfg.mtp_num_hidden_layers(), 1);
        let qwen_cfg = cfg.text_qwen_config().expect("normalized text config");
        assert_eq!(qwen_cfg.vocab_size, 252_288);
        assert_eq!(qwen_cfg.num_experts, 256);

        let dir =
            std::env::temp_dir().join(format!("pmetal-fish-omni-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), json).unwrap();
        assert_eq!(detect_asr_kind(&dir).unwrap(), AsrModelKind::FishOmni);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_token_lengths_match_13_per_second() {
        assert_eq!(fish_audio_tokens(0), 0);
        assert_eq!(fish_audio_tokens(98), 13);
        assert_eq!(fish_audio_tokens(100), 13);
        assert_eq!(fish_audio_tokens(198), 26);
        assert_eq!(fish_audio_tokens(200), 26);
    }
}
