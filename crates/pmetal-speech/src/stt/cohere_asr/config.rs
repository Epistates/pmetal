//! Configuration for Cohere Transcribe 2.0 (`cohere_asr_v2`).

use crate::error::{Result, SpeechError};
use serde::Deserialize;

/// RoPE parameters in `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereRopeParameters {
    /// RoPE type (e.g. `"default"`).
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl Default for CohereRopeParameters {
    fn default() -> Self {
        Self {
            rope_type: default_rope_type(),
            rope_theta: default_rope_theta(),
        }
    }
}

/// FastConformer acoustic encoder configuration (`encoder_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct CohereEncoderConfig {
    /// Encoder hidden dimension.
    #[serde(default = "default_encoder_hidden_size")]
    pub hidden_size: i32,
    /// Number of Conformer blocks.
    #[serde(default = "default_encoder_layers")]
    pub num_hidden_layers: i32,
    /// Number of attention heads.
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: i32,
    /// Optional explicit head dimension.
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Intermediate FFN dimension.
    #[serde(default = "default_encoder_intermediate_size")]
    pub intermediate_size: i32,
    /// FFN & conv activation (`"silu"`).
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    /// Subsampling activation (`"silu"`).
    #[serde(alias = "subsampling_act", default = "default_silu")]
    pub subsampler_hidden_act: String,
    /// Bias on Q/K/V projections.
    #[serde(default)]
    pub attention_bias: bool,
    /// Bias on attention output projection (`linear_out`).
    #[serde(default = "default_true")]
    pub attention_output_bias: bool,
    /// Bias on FFN projections.
    #[serde(default = "default_true")]
    pub mlp_bias: bool,
    /// Bias on Conformer conv module layers.
    #[serde(default = "default_true")]
    pub convolution_bias: bool,
    /// Kernel size of the Conformer depthwise Conv1d.
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: i32,
    /// Total time/frequency subsampling factor (power of 2, typically 8).
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: i32,
    /// Channels in the Conv2d subsampler.
    #[serde(default = "default_subsampling_channels")]
    pub subsampling_conv_channels: i32,
    /// Kernel size in the Conv2d subsampler.
    #[serde(default = "default_subsampling_kernel")]
    pub subsampling_conv_kernel_size: i32,
    /// Stride in the Conv2d subsampler.
    #[serde(default = "default_subsampling_stride")]
    pub subsampling_conv_stride: i32,
    /// Number of input mel filterbank bins.
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: i32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Macaron feed-forward residual scale (`0.5`).
    #[serde(default = "default_ffn_scale")]
    pub feed_forward_residual_scale: f32,
    /// Whether per-head QK RMSNorm is applied.
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    /// Rotary embedding settings.
    #[serde(default)]
    pub rope_parameters: Option<CohereRopeParameters>,
}

impl CohereEncoderConfig {
    /// Head dimension (`head_dim` or `hidden_size / num_attention_heads`).
    pub fn effective_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// RoPE base frequency.
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or(default_rope_theta(), |r| r.rope_theta)
    }

    /// Number of Conv2d subsampling stages (`log2(subsampling_factor)`).
    pub fn subsampling_stages(&self) -> usize {
        (self.subsampling_factor.max(1) as u32).trailing_zeros() as usize
    }

    /// Output sequence length of the Conv2d subsampler for `input_frames`.
    pub fn subsampling_output_length(&self, input_frames: usize) -> usize {
        subsampling_output_length(
            input_frames,
            self.subsampling_conv_kernel_size as usize,
            self.subsampling_conv_stride as usize,
            self.subsampling_stages(),
        )
    }
}

/// Transformer decoder configuration (`decoder_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct CohereDecoderConfig {
    /// Output vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Decoder hidden dimension.
    #[serde(default = "default_decoder_hidden_size")]
    pub hidden_size: i32,
    /// Number of decoder layers.
    #[serde(default = "default_decoder_layers")]
    pub num_hidden_layers: i32,
    /// Number of query attention heads.
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: i32,
    /// Number of key/value heads for self-attention GQA.
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    /// Attention head dimension.
    #[serde(default)]
    pub head_dim: Option<i32>,
    /// Intermediate FFN dimension.
    #[serde(default = "default_decoder_intermediate_size")]
    pub intermediate_size: i32,
    /// Encoder hidden dimension bridged to decoder width.
    #[serde(default)]
    pub encoder_hidden_size: Option<i32>,
    /// MLP activation (`"silu"`).
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Rotary embedding settings.
    #[serde(default)]
    pub rope_parameters: Option<CohereRopeParameters>,
    /// Bias on attention projections.
    #[serde(default)]
    pub attention_bias: bool,
    /// Bias on MLP projections.
    #[serde(default)]
    pub mlp_bias: bool,
    /// Maximum position embeddings.
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: i32,
}

impl CohereDecoderConfig {
    /// Key/value head count for self-attention GQA.
    pub fn kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Head dimension.
    pub fn effective_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// RoPE base frequency.
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or(default_rope_theta(), |r| r.rope_theta)
    }
}

/// Alignment head configuration (`alignment_head_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct CohereAlignmentHeadConfig {
    /// 0-based encoder layer index whose output feeds the CTC word-timestamp head.
    #[serde(default = "default_word_timestamp_layer")]
    pub word_timestamp_layer: usize,
    /// CTC vocabulary size (including blank token).
    #[serde(default = "default_alignment_vocab_size")]
    pub vocab_size: i32,
    /// 0-based encoder layer index whose output feeds the word-boundary head.
    #[serde(default = "default_word_boundary_layer")]
    pub word_boundary_layer: usize,
    /// Width of the word-boundary head.
    #[serde(default = "default_alignment_hidden_size")]
    pub hidden_size: i32,
    /// Kernel size of the dilated Conv1d layers (must be odd).
    #[serde(default = "default_alignment_kernel_size")]
    pub kernel_size: i32,
    /// Dilations of the residual blocks in the word-boundary head.
    #[serde(default = "default_dilations")]
    pub word_boundary_dilations: Vec<i32>,
    /// Activation of the word-boundary head (`"gelu"` by default in transformers).
    #[serde(default = "default_gelu")]
    pub hidden_act: String,
}

/// Top-level `config.json` for `CohereAsrV2ForConditionalGeneration`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereAsrConfig {
    /// Model type identifier (`"cohere_asr_v2"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Conformer encoder config.
    pub encoder_config: CohereEncoderConfig,
    /// Transformer decoder config.
    pub decoder_config: CohereDecoderConfig,
    /// Optional dual CTC + word-boundary alignment head config.
    #[serde(default)]
    pub alignment_head_config: Option<CohereAlignmentHeadConfig>,
    /// Shared vocabulary size.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Whether `proj_out` ties weights with `decoder.embed_tokens`.
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    /// Padding token id.
    #[serde(default = "default_pad_id")]
    pub pad_token_id: u32,
    /// BOS token id (`<|startoftranscript|>`).
    #[serde(default = "default_bos_id")]
    pub bos_token_id: u32,
    /// EOS token id (`<|endoftext|>`).
    #[serde(default = "default_eos_id")]
    pub eos_token_id: u32,
    /// Decoder start token id (`▁`).
    #[serde(default = "default_decoder_start_id")]
    pub decoder_start_token_id: u32,
}

impl CohereAsrConfig {
    /// Parse from a `config.json` string and validate structural invariants.
    pub fn from_json(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json)
            .map_err(|e| SpeechError::Config(format!("invalid cohere_asr_v2 config.json: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate structural invariants against the checkpoint layout.
    pub fn validate(&self) -> Result<()> {
        let enc = &self.encoder_config;
        let dec = &self.decoder_config;
        if enc.subsampling_factor < 2 || !(enc.subsampling_factor as u32).is_power_of_two() {
            return Err(SpeechError::Config(format!(
                "encoder subsampling_factor must be a power of 2 >= 2, got {}",
                enc.subsampling_factor
            )));
        }
        if enc.conv_kernel_size <= 0 || enc.conv_kernel_size % 2 == 0 {
            return Err(SpeechError::Config(format!(
                "encoder conv_kernel_size must be positive and odd, got {}",
                enc.conv_kernel_size
            )));
        }
        if enc.num_mel_bins % enc.subsampling_factor != 0 {
            return Err(SpeechError::Config(format!(
                "num_mel_bins ({}) must be divisible by subsampling_factor ({})",
                enc.num_mel_bins, enc.subsampling_factor
            )));
        }
        if dec.vocab_size != self.vocab_size {
            return Err(SpeechError::Config(format!(
                "decoder vocab_size ({}) != top-level vocab_size ({})",
                dec.vocab_size, self.vocab_size
            )));
        }
        if dec.num_attention_heads % dec.kv_heads() != 0 {
            return Err(SpeechError::Config(format!(
                "decoder num_attention_heads ({}) not divisible by num_key_value_heads ({})",
                dec.num_attention_heads,
                dec.kv_heads()
            )));
        }
        if let Some(head) = &self.alignment_head_config {
            let n_layers = enc.num_hidden_layers as usize;
            if head.word_timestamp_layer >= n_layers {
                return Err(SpeechError::Config(format!(
                    "alignment_head word_timestamp_layer ({}) >= encoder layers ({n_layers})",
                    head.word_timestamp_layer
                )));
            }
            if head.word_boundary_layer >= n_layers {
                return Err(SpeechError::Config(format!(
                    "alignment_head word_boundary_layer ({}) >= encoder layers ({n_layers})",
                    head.word_boundary_layer
                )));
            }
            if head.kernel_size <= 0 || head.kernel_size % 2 == 0 {
                return Err(SpeechError::Config(format!(
                    "alignment_head kernel_size must be positive and odd, got {}",
                    head.kernel_size
                )));
            }
        }
        Ok(())
    }
}

/// Feature extractor settings inside `processor_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereFeatureConfig {
    /// Mel bins (128).
    #[serde(default = "default_num_mel_bins")]
    pub feature_size: i32,
    /// Audio sample rate (16000).
    #[serde(default = "default_sample_rate")]
    pub sampling_rate: i32,
    /// FFT size (512).
    #[serde(default = "default_n_fft")]
    pub n_fft: i32,
    /// Hann window length (400).
    #[serde(default = "default_win_length")]
    pub win_length: i32,
    /// Frame hop in samples (160).
    #[serde(default = "default_hop_length")]
    pub hop_length: i32,
    /// Preemphasis filter coefficient (`0.97`).
    #[serde(default = "default_preemphasis")]
    pub preemphasis: Option<f32>,
    /// Maximum audio duration in seconds per chunk (`35.0`).
    #[serde(default = "default_max_audio_clip_s")]
    pub max_audio_clip_s: f64,
    /// Energy search window in seconds before the chunk ceiling (`5.0`).
    #[serde(default = "default_overlap_chunk_second")]
    pub overlap_chunk_second: f64,
    /// Sliding window size in samples for energy-based split points (`1600`).
    #[serde(default = "default_min_energy_window_samples")]
    pub min_energy_window_samples: usize,
}

impl Default for CohereFeatureConfig {
    fn default() -> Self {
        Self {
            feature_size: default_num_mel_bins(),
            sampling_rate: default_sample_rate(),
            n_fft: default_n_fft(),
            win_length: default_win_length(),
            hop_length: default_hop_length(),
            preemphasis: default_preemphasis(),
            max_audio_clip_s: default_max_audio_clip_s(),
            overlap_chunk_second: default_overlap_chunk_second(),
            min_energy_window_samples: default_min_energy_window_samples(),
        }
    }
}

/// Processor settings from `processor_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereProcessorConfig {
    /// Feature extractor parameters.
    #[serde(default)]
    pub feature_extractor: CohereFeatureConfig,
    /// Encoder temporal subsampling factor (`8`).
    #[serde(default = "default_subsampling_factor_usize")]
    pub subsampling_factor: usize,
    /// SentencePiece word-start / CTC blank marker (`"▁"`).
    #[serde(default = "default_word_start_token")]
    pub word_start_token: String,
    /// Search radius in 10 ms spectrogram frames around each CTC anchor (`48`).
    #[serde(default = "default_word_boundary_window_frames")]
    pub word_boundary_window_frames: usize,
    /// Penalty per spectrogram frame moved from the CTC anchor (`0.05`).
    #[serde(default = "default_word_boundary_penalty")]
    pub word_boundary_penalty: f64,
    /// Minimum word duration in 10 ms spectrogram frames (`6`).
    #[serde(default = "default_word_boundary_min_duration_frames")]
    pub word_boundary_min_duration_frames: usize,
}

impl Default for CohereProcessorConfig {
    fn default() -> Self {
        Self {
            feature_extractor: CohereFeatureConfig::default(),
            subsampling_factor: default_subsampling_factor_usize(),
            word_start_token: default_word_start_token(),
            word_boundary_window_frames: default_word_boundary_window_frames(),
            word_boundary_penalty: default_word_boundary_penalty(),
            word_boundary_min_duration_frames: default_word_boundary_min_duration_frames(),
        }
    }
}

impl CohereProcessorConfig {
    /// Parse from `processor_config.json`.
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|e| {
            SpeechError::Config(format!("invalid cohere_asr_v2 processor_config.json: {e}"))
        })
    }
}

/// Compute the subsampler output length matching
/// `CohereAsrV2PreTrainedModel._get_subsampling_output_length`.
pub fn subsampling_output_length(
    input_frames: usize,
    kernel_size: usize,
    stride: usize,
    num_layers: usize,
) -> usize {
    let all_paddings = ((kernel_size - 1) / 2) * 2;
    let mut length = input_frames as isize;
    let add_pad = all_paddings as isize - kernel_size as isize;
    let stride = stride as isize;
    for _ in 0..num_layers {
        length = (length + add_pad).div_euclid(stride) + 1;
    }
    length.max(0) as usize
}

fn default_model_type() -> String {
    "cohere_asr_v2".to_owned()
}
fn default_rope_type() -> String {
    "default".to_owned()
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_encoder_hidden_size() -> i32 {
    1280
}
fn default_encoder_layers() -> i32 {
    48
}
fn default_num_heads() -> i32 {
    8
}
fn default_encoder_intermediate_size() -> i32 {
    3840
}
fn default_silu() -> String {
    "silu".to_owned()
}
fn default_gelu() -> String {
    "gelu".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_conv_kernel_size() -> i32 {
    9
}
fn default_subsampling_factor() -> i32 {
    8
}
fn default_subsampling_factor_usize() -> usize {
    8
}
fn default_subsampling_channels() -> i32 {
    256
}
fn default_subsampling_kernel() -> i32 {
    3
}
fn default_subsampling_stride() -> i32 {
    2
}
fn default_num_mel_bins() -> i32 {
    128
}
fn default_rms_norm_eps() -> f32 {
    2.441_406_2e-10
}
fn default_ffn_scale() -> f32 {
    0.5
}
fn default_vocab_size() -> i32 {
    16384
}
fn default_decoder_hidden_size() -> i32 {
    1024
}
fn default_decoder_layers() -> i32 {
    8
}
fn default_decoder_intermediate_size() -> i32 {
    3072
}
fn default_max_pos() -> i32 {
    4096
}
fn default_word_timestamp_layer() -> usize {
    8
}
fn default_alignment_vocab_size() -> i32 {
    14965
}
fn default_word_boundary_layer() -> usize {
    24
}
fn default_alignment_hidden_size() -> i32 {
    256
}
fn default_alignment_kernel_size() -> i32 {
    5
}
fn default_dilations() -> Vec<i32> {
    vec![1, 2, 4, 8]
}
fn default_pad_id() -> u32 {
    2
}
fn default_bos_id() -> u32 {
    4
}
fn default_eos_id() -> u32 {
    3
}
fn default_decoder_start_id() -> u32 {
    13764
}
fn default_sample_rate() -> i32 {
    16_000
}
fn default_n_fft() -> i32 {
    512
}
fn default_win_length() -> i32 {
    400
}
fn default_hop_length() -> i32 {
    160
}
fn default_preemphasis() -> Option<f32> {
    Some(0.97)
}
fn default_max_audio_clip_s() -> f64 {
    35.0
}
fn default_overlap_chunk_second() -> f64 {
    5.0
}
fn default_min_energy_window_samples() -> usize {
    1600
}
fn default_word_start_token() -> String {
    "▁".to_owned()
}
fn default_word_boundary_window_frames() -> usize {
    48
}
fn default_word_boundary_penalty() -> f64 {
    0.05
}
fn default_word_boundary_min_duration_frames() -> usize {
    6
}
