//! Configuration for Kokoro-82M / StyleTTS2+iSTFTNet TTS checkpoints (`config.json`).

use serde::Deserialize;
use std::collections::HashMap;

fn default_dim_in() -> usize {
    64
}
fn default_hidden_dim() -> usize {
    512
}
fn default_max_conv_dim() -> usize {
    512
}
fn default_n_token() -> usize {
    178
}
fn default_n_mels() -> usize {
    80
}
fn default_n_layer() -> usize {
    3
}
fn default_style_dim() -> usize {
    128
}
fn default_sample_rate() -> usize {
    24_000
}
fn default_plbert_hidden() -> usize {
    768
}
fn default_plbert_heads() -> usize {
    12
}
fn default_plbert_inter() -> usize {
    2048
}
fn default_plbert_layers() -> usize {
    12
}
fn default_plbert_max_pos() -> usize {
    512
}
fn default_plbert_emb() -> usize {
    128
}
fn default_upsample_rates() -> Vec<usize> {
    vec![10, 6]
}
fn default_upsample_kernels() -> Vec<usize> {
    vec![20, 12]
}
fn default_istft_n_fft() -> usize {
    20
}
fn default_istft_hop() -> usize {
    5
}
fn default_resblock_kernels() -> Vec<usize> {
    vec![3, 7, 11]
}
fn default_resblock_dilations() -> Vec<Vec<usize>> {
    vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]]
}
fn default_upsample_initial_channel() -> usize {
    512
}

/// Configuration for the PL-BERT / ALBERT phoneme encoder inside Kokoro.
#[derive(Debug, Clone, Deserialize)]
pub struct PlbertConfig {
    /// Factored token embedding width (`128`).
    #[serde(default = "default_plbert_emb")]
    pub embedding_size: usize,
    /// Transformer hidden size (`768`).
    #[serde(default = "default_plbert_hidden")]
    pub hidden_size: usize,
    /// Number of attention heads (`12`).
    #[serde(default = "default_plbert_heads")]
    pub num_attention_heads: usize,
    /// Feed-forward width (`2048`).
    #[serde(default = "default_plbert_inter")]
    pub intermediate_size: usize,
    /// Number of shared ALBERT passes (`12`).
    #[serde(default = "default_plbert_layers")]
    pub num_hidden_layers: usize,
    /// Max position embeddings (`512`).
    #[serde(default = "default_plbert_max_pos")]
    pub max_position_embeddings: usize,
}

impl Default for PlbertConfig {
    fn default() -> Self {
        Self {
            embedding_size: default_plbert_emb(),
            hidden_size: default_plbert_hidden(),
            num_attention_heads: default_plbert_heads(),
            intermediate_size: default_plbert_inter(),
            num_hidden_layers: default_plbert_layers(),
            max_position_embeddings: default_plbert_max_pos(),
        }
    }
}

/// Configuration for Kokoro's iSTFTNet waveform decoder.
#[derive(Debug, Clone, Deserialize)]
pub struct IstftNetConfig {
    /// Initial upsampler channels (`512`).
    #[serde(default = "default_upsample_initial_channel")]
    pub upsample_initial_channel: usize,
    /// Transposed-conv stride factors (`[10, 6]`).
    #[serde(default = "default_upsample_rates")]
    pub upsample_rates: Vec<usize>,
    /// Transposed-conv kernel widths (`[20, 12]`).
    #[serde(default = "default_upsample_kernels")]
    pub upsample_kernel_sizes: Vec<usize>,
    /// ResBlock kernel sizes (`[3, 7, 11]`).
    #[serde(default = "default_resblock_kernels")]
    pub resblock_kernel_sizes: Vec<usize>,
    /// ResBlock dilation schedules.
    #[serde(default = "default_resblock_dilations")]
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    /// Inverse STFT FFT size (`20`).
    #[serde(default = "default_istft_n_fft")]
    pub gen_istft_n_fft: usize,
    /// Inverse STFT hop size (`5`).
    #[serde(default = "default_istft_hop")]
    pub gen_istft_hop_size: usize,
}

impl Default for IstftNetConfig {
    fn default() -> Self {
        Self {
            upsample_initial_channel: default_upsample_initial_channel(),
            upsample_rates: default_upsample_rates(),
            upsample_kernel_sizes: default_upsample_kernels(),
            resblock_kernel_sizes: default_resblock_kernels(),
            resblock_dilation_sizes: default_resblock_dilations(),
            gen_istft_n_fft: default_istft_n_fft(),
            gen_istft_hop_size: default_istft_hop(),
        }
    }
}

/// Top-level Kokoro-82M `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct KokoroConfig {
    /// Model type marker (`"kokoro"` or omitted in StyleTTS2 configs).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Text-side input feature channels (`64`).
    #[serde(default = "default_dim_in")]
    pub dim_in: usize,
    /// Core hidden dimension (`512`).
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    /// Max decoder conv channel width (`512`).
    #[serde(default = "default_max_conv_dim")]
    pub max_conv_dim: usize,
    /// Phoneme vocabulary size (`178`).
    #[serde(default = "default_n_token")]
    pub n_token: usize,
    /// Acoustic feature channels (`80`).
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    /// Number of TextEncoder Conv1d blocks (`3`).
    #[serde(default = "default_n_layer")]
    pub n_layer: usize,
    /// Half-width of `[style(128) | prosody(128)]` vector (`128`).
    #[serde(default = "default_style_dim")]
    pub style_dim: usize,
    /// Output sample rate (`24000` Hz).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    /// PL-BERT / ALBERT encoder configuration.
    #[serde(default)]
    pub plbert: PlbertConfig,
    /// iSTFTNet generator configuration.
    #[serde(default)]
    pub istftnet: IstftNetConfig,
    /// Phoneme character -> token ID mapping.
    #[serde(default)]
    pub vocab: HashMap<String, i32>,
}

impl Default for KokoroConfig {
    fn default() -> Self {
        Self {
            model_type: Some("kokoro".to_string()),
            dim_in: default_dim_in(),
            hidden_dim: default_hidden_dim(),
            max_conv_dim: default_max_conv_dim(),
            n_token: default_n_token(),
            n_mels: default_n_mels(),
            n_layer: default_n_layer(),
            style_dim: default_style_dim(),
            sample_rate: default_sample_rate(),
            plbert: PlbertConfig::default(),
            istftnet: IstftNetConfig::default(),
            vocab: HashMap::new(),
        }
    }
}
