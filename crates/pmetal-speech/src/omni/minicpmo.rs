//! MiniCPM-o 5.5 audio encoder (`apm.*` + `audio_projection_layer.*`),
//! discrete speech token decoder (`tts.*`), and unified multimodal pipeline.
//!
//! Matches `modeling_minicpmo.py`:
//! - **Audio Encoder ([`MiniCpmOAudioEncoder`])**: 80-bin 16 kHz Whisper log-mel
//!   frontend -> `conv1` (k=3, s=1, pad=1, GELU) -> `conv2` (k=3, s=2, pad=1, GELU)
//!   -> learned `embed_positions` -> 24-layer Whisper encoder (no `k_proj` bias,
//!   optional causal chunk mask `audio_chunk_length * 50` frames) -> `layer_norm`
//!   -> 2-layer ReLU `audio_projection_layer` -> `AvgPool1d(kernel=5, stride=5)`.
//! - **TTS Decoder ([`MiniCpmOTtsDecoder`])**: 20-layer Llama backbone conditioned
//!   on `[emb_text(tokens) + norm(projector_semantic(hidden)) | text_eos | audio_bos]`,
//!   emitting 25 Hz S3 discrete speech tokens (`eos = num_audio_tokens - 1 = 6561`)
//!   through a `weight_norm`-reconstructed `head_code.0` linear head. Final waveform
//!   synthesis uses the checkpoint's external `assets/token2wav_causal_vocoder`
//!   StepAudio2/HiFT vocoder.
//! - **Pipeline ([`MiniCpmOPipeline`])**: composes optional vision, audio encoder,
//!   `Qwen3NextForCausalLM` backbone (`llm.*`), optional TTS decoder, and tokenizer.

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_data::Tokenizer;
use pmetal_data::minicpm_image::MiniCpmProcessedImage;
use pmetal_models::architectures::minicpmo_vision::{
    MiniCpmOVision, compute_canvas_rope_index, merge_minicpmo_vision_features,
};
use pmetal_models::architectures::qwen3_next::{
    Qwen3NextConfig, Qwen3NextForCausalLM, Qwen3NextRoutedExpertMode,
};
use pmetal_models::architectures::utils::gelu_erf;
use pmetal_models::loader::{
    Qwen3NextLoadOptions, load_qwen3_next_weights_with_options, load_weights_filtered,
};
use pmetal_runtime::compat::{Array, Dtype, Param, fast, nn, ops};
use serde::Deserialize;

use crate::error::{Result, SpeechError};
use crate::stt::features::LogMel;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn default_num_mel_bins() -> usize {
    80
}
fn default_d_model() -> usize {
    1024
}
fn default_encoder_layers() -> usize {
    24
}
fn default_encoder_heads() -> usize {
    16
}
fn default_encoder_ffn_dim() -> usize {
    4096
}
fn default_max_source_positions() -> usize {
    1500
}
fn default_audio_pool_step() -> usize {
    5
}
fn default_audio_chunk_length() -> f32 {
    1.0
}
fn default_llm_hidden_size() -> usize {
    2048
}

/// Configuration for the MiniCPM-o 5.5 Whisper audio encoder + projector.
#[derive(Debug, Clone, Deserialize)]
pub struct MiniCpmOAudioConfig {
    /// Log-mel spectrogram bins (`80`).
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    /// Whisper encoder width (`1024`).
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    /// Number of Whisper encoder layers (`24`).
    #[serde(default = "default_encoder_layers")]
    pub encoder_layers: usize,
    /// Number of encoder attention heads (`16`).
    #[serde(default = "default_encoder_heads")]
    pub encoder_attention_heads: usize,
    /// Encoder feed-forward hidden dimension (`4096`).
    #[serde(default = "default_encoder_ffn_dim")]
    pub encoder_ffn_dim: usize,
    /// Maximum audio encoder positions (`1500`, 30 seconds at 50 Hz).
    #[serde(default = "default_max_source_positions")]
    pub max_source_positions: usize,
    /// Temporal `AvgPool1d` kernel/stride after projection (`5`).
    #[serde(default = "default_audio_pool_step")]
    pub audio_pool_step: usize,
    /// Chunk attention window in seconds (`1.0` = 50 encoder frames; `<= 0` disables).
    #[serde(default = "default_audio_chunk_length")]
    pub audio_chunk_length: f32,
    /// Target LLM hidden dimension (`2048`).
    #[serde(default = "default_llm_hidden_size")]
    pub llm_hidden_size: usize,
}

impl Default for MiniCpmOAudioConfig {
    fn default() -> Self {
        Self {
            num_mel_bins: default_num_mel_bins(),
            d_model: default_d_model(),
            encoder_layers: default_encoder_layers(),
            encoder_attention_heads: default_encoder_heads(),
            encoder_ffn_dim: default_encoder_ffn_dim(),
            max_source_positions: default_max_source_positions(),
            audio_pool_step: default_audio_pool_step(),
            audio_chunk_length: default_audio_chunk_length(),
            llm_hidden_size: default_llm_hidden_size(),
        }
    }
}

impl MiniCpmOAudioConfig {
    /// Parse audio encoder settings from a MiniCPM-o `config.json` value.
    pub fn from_config_value(root: &serde_json::Value) -> Result<Self> {
        let ac = root
            .get("audio_config")
            .filter(|v| v.is_object())
            .ok_or_else(|| SpeechError::Config("MiniCPM-o config missing audio_config".into()))?;
        let mut cfg: Self = serde_json::from_value(ac.clone())
            .map_err(|e| SpeechError::Config(format!("MiniCPM-o audio_config: {e}")))?;
        if let Some(pool) = root
            .get("audio_pool_step")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.audio_pool_step = pool as usize;
        }
        if let Some(chunk) = root
            .get("audio_chunk_length")
            .and_then(serde_json::Value::as_f64)
        {
            cfg.audio_chunk_length = chunk as f32;
        }
        if let Some(llm_dim) = root
            .get("hidden_size")
            .or_else(|| root.get("text_config").and_then(|t| t.get("hidden_size")))
            .and_then(serde_json::Value::as_u64)
        {
            cfg.llm_hidden_size = llm_dim as usize;
        }
        if cfg.encoder_attention_heads == 0
            || cfg.d_model == 0
            || !cfg.d_model.is_multiple_of(cfg.encoder_attention_heads)
        {
            return Err(SpeechError::Config(format!(
                "invalid MiniCPM-o audio_config: d_model={} heads={}",
                cfg.d_model, cfg.encoder_attention_heads
            )));
        }
        if cfg.audio_pool_step == 0 {
            return Err(SpeechError::Config(
                "MiniCPM-o audio_pool_step must be >= 1".into(),
            ));
        }
        Ok(cfg)
    }

    /// Load audio encoder configuration from a checkpoint directory.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&path)?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| SpeechError::Config(format!("{}: {e}", path.display())))?;
        Self::from_config_value(&value)
    }
}

fn default_tts_hidden() -> usize {
    768
}
fn default_tts_inter() -> usize {
    3072
}
fn default_tts_heads() -> usize {
    12
}
fn default_tts_layers() -> usize {
    20
}
fn default_tts_max_pos() -> usize {
    4096
}
fn default_tts_num_audio_tokens() -> usize {
    6562
}
fn default_tts_num_text_tokens() -> usize {
    248144
}
fn default_tts_audio_bos() -> u32 {
    248100
}
fn default_tts_text_eos() -> u32 {
    248101
}
fn default_tts_norm_type() -> String {
    "l2_norm".to_string()
}
fn default_tts_rms_eps() -> f32 {
    1e-6
}
fn default_tts_rope_theta() -> f32 {
    10_000.0
}

/// Configuration for the MiniCPM-o 5.5 discrete speech token decoder (`tts.*`).
#[derive(Debug, Clone, Deserialize)]
pub struct MiniCpmOTtsConfig {
    /// Llama decoder hidden dimension (`768`).
    #[serde(default = "default_tts_hidden")]
    pub hidden_size: usize,
    /// Llama MLP intermediate dimension (`3072`).
    #[serde(default = "default_tts_inter")]
    pub intermediate_size: usize,
    /// Attention heads (`12`).
    #[serde(default = "default_tts_heads")]
    pub num_attention_heads: usize,
    /// KV heads (`12`).
    #[serde(default = "default_tts_heads")]
    pub num_key_value_heads: usize,
    /// Transformer layers (`20`).
    #[serde(default = "default_tts_layers")]
    pub num_hidden_layers: usize,
    /// Maximum position embeddings (`4096`).
    #[serde(default = "default_tts_max_pos")]
    pub max_position_embeddings: usize,
    /// LLM hidden dimension feeding `projector_semantic` (`2048`).
    #[serde(default = "default_llm_hidden_size")]
    pub llm_dim: usize,
    /// Discrete audio vocabulary size including EOS (`6562`, EOS = `6561`).
    #[serde(default = "default_tts_num_audio_tokens")]
    pub num_audio_tokens: usize,
    /// Text embedding vocabulary size (`248144`).
    #[serde(default = "default_tts_num_text_tokens")]
    pub num_text_tokens: usize,
    /// Token ID for `<|tts_bos|>` in `emb_text` (`248100`).
    #[serde(default = "default_tts_audio_bos")]
    pub audio_bos_token_id: u32,
    /// Token ID for text EOS in `emb_text` (`248101`).
    #[serde(default = "default_tts_text_eos")]
    pub text_eos_token_id: u32,
    /// Whether to normalize projected LLM hidden states (`true`).
    #[serde(default)]
    pub normalize_projected_hidden: bool,
    /// Normalization kind: `"l2_norm"` or `"layer_norm"`.
    #[serde(default = "default_tts_norm_type")]
    pub normalize_projected_hidden_type: String,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_tts_rms_eps")]
    pub rms_norm_eps: f32,
    /// RoPE theta base (`10000.0`).
    #[serde(default = "default_tts_rope_theta")]
    pub rope_theta: f32,
}

impl Default for MiniCpmOTtsConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_tts_hidden(),
            intermediate_size: default_tts_inter(),
            num_attention_heads: default_tts_heads(),
            num_key_value_heads: default_tts_heads(),
            num_hidden_layers: default_tts_layers(),
            max_position_embeddings: default_tts_max_pos(),
            llm_dim: default_llm_hidden_size(),
            num_audio_tokens: default_tts_num_audio_tokens(),
            num_text_tokens: default_tts_num_text_tokens(),
            audio_bos_token_id: default_tts_audio_bos(),
            text_eos_token_id: default_tts_text_eos(),
            normalize_projected_hidden: true,
            normalize_projected_hidden_type: default_tts_norm_type(),
            rms_norm_eps: default_tts_rms_eps(),
            rope_theta: default_tts_rope_theta(),
        }
    }
}

impl MiniCpmOTtsConfig {
    /// Parse TTS configuration from a MiniCPM-o `config.json` value.
    pub fn from_config_value(root: &serde_json::Value) -> Result<Self> {
        let tc = root
            .get("tts_config")
            .filter(|v| v.is_object())
            .ok_or_else(|| SpeechError::Config("MiniCPM-o config missing tts_config".into()))?;
        let cfg: Self = serde_json::from_value(tc.clone())
            .map_err(|e| SpeechError::Config(format!("MiniCPM-o tts_config: {e}")))?;
        if cfg.num_attention_heads == 0
            || cfg.num_key_value_heads == 0
            || cfg.hidden_size == 0
            || !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
            || !cfg
                .num_attention_heads
                .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(SpeechError::Config(format!(
                "invalid MiniCPM-o tts_config: hidden_size={} heads={} kv_heads={}",
                cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
            )));
        }
        if cfg.num_audio_tokens < 2 {
            return Err(SpeechError::Config(
                "MiniCPM-o tts_config.num_audio_tokens must be >= 2".into(),
            ));
        }
        Ok(cfg)
    }

    /// Load TTS configuration from a checkpoint directory.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&path)?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| SpeechError::Config(format!("{}: {e}", path.display())))?;
        Self::from_config_value(&value)
    }

    /// End-of-speech audio token ID (`num_audio_tokens - 1`).
    pub fn eos_audio_token_id(&self) -> u32 {
        (self.num_audio_tokens - 1) as u32
    }
}

/// Sampling parameters for discrete S3 speech token generation.
#[derive(Debug, Clone)]
pub struct MiniCpmOTtsSampling {
    /// Sampling temperature (`0.0` = greedy argmax).
    pub temperature: f32,
    /// Top-p nucleus sampling threshold.
    pub top_p: f32,
    /// Top-k sampling limit (`0` = disabled).
    pub top_k: usize,
    /// Repetition penalty applied to previously generated audio codes (`1.0` = disabled).
    pub repetition_penalty: f32,
    /// Minimum generated speech tokens before EOS is allowed.
    pub min_new_tokens: usize,
    /// Maximum generated speech tokens.
    pub max_new_tokens: usize,
}

impl Default for MiniCpmOTtsSampling {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.05,
            min_new_tokens: 0,
            max_new_tokens: 512,
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn cast_dtype(x: &Array, dtype: Dtype) -> Array {
    if x.dtype() == dtype {
        x.clone()
    } else {
        x.as_dtype(dtype.as_i32())
    }
}

fn take_tensor(weights: &mut HashMap<String, Array>, key: &str, dtype: Dtype) -> Result<Array> {
    let arr = weights
        .remove(key)
        .ok_or_else(|| SpeechError::Load(format!("MiniCPM-o missing tensor `{key}`")))?;
    let cast = cast_dtype(&arr, dtype);
    cast.eval();
    Ok(cast)
}

fn load_linear(
    weights: &mut HashMap<String, Array>,
    prefix: &str,
    has_bias: bool,
    dtype: Dtype,
) -> Result<nn::Linear> {
    let w = take_tensor(weights, &format!("{prefix}.weight"), dtype)?;
    let b = if has_bias {
        Some(take_tensor(weights, &format!("{prefix}.bias"), dtype)?)
    } else {
        None
    };
    Ok(nn::Linear::from_weight(w, b))
}

fn load_layer_norm(
    weights: &mut HashMap<String, Array>,
    prefix: &str,
    eps: f32,
    dtype: Dtype,
) -> Result<nn::LayerNorm> {
    let w = take_tensor(weights, &format!("{prefix}.weight"), dtype)?;
    let b = take_tensor(weights, &format!("{prefix}.bias"), dtype)?;
    let mut ln = nn::LayerNormBuilder::new(w.dim(0)).eps(eps).build()?;
    ln.weight = Param::new(Some(w));
    ln.bias = Param::new(Some(b));
    Ok(ln)
}

fn embedding_from_weight(weight: Array) -> nn::Embedding {
    nn::Embedding {
        weight: Param::new(weight),
        neftune_alpha: None,
        quant: None,
    }
}

fn load_conv1d_weight(raw: Array, kernel: i32, dtype: Dtype) -> Array {
    let w = if raw.ndim() == 3 && raw.dim(2) == kernel && raw.dim(1) != kernel {
        raw.transpose_axes(&[0, 2, 1])
    } else {
        raw
    };
    let cast = cast_dtype(&w, dtype);
    cast.eval();
    cast
}

/// Reconstruct a PyTorch `weight_norm` matrix from `(original0 = g, original1 = v)`:
/// `W = g * (v / max(||v||_2, eps))` computed in float32, then cast to `dtype`.
pub fn reconstruct_weight_norm(g: &Array, v: &Array, dtype: Dtype) -> Array {
    let gf = cast_dtype(g, Dtype::Float32);
    let vf = cast_dtype(v, Dtype::Float32);
    let norm = vf
        .square()
        .sum_axis(-1, true)
        .add(&Array::from_f32(1e-12))
        .sqrt();
    let out = gf.multiply(&vf.divide(&norm));
    cast_dtype(&out, dtype)
}

/// Build the additive chunk attention mask `[1, 1, seq, seq]` matching
/// `MiniCPMO.subsequent_chunk_mask(size, chunk_size, num_left_chunks=-1)`.
pub fn subsequent_chunk_mask(size: usize, chunk_size: usize, dtype: Dtype) -> Array {
    let mut mask = vec![0.0f32; size * size];
    let cs = chunk_size.max(1);
    for i in 0..size {
        let end = ((i / cs + 1) * cs).min(size);
        for j in end..size {
            mask[i * size + j] = f32::NEG_INFINITY;
        }
    }
    cast_dtype(
        &Array::from_f32_slice(&mask, &[1, 1, size as i32, size as i32]),
        dtype,
    )
}

fn avg_pool_1d_time(x: &Array, pool_step: usize) -> Array {
    let b = x.dim(0);
    let t = x.dim(1) as usize;
    let d = x.dim(2);
    let step = pool_step.max(1);
    if step == 1 {
        return x.clone();
    }
    let out_t = t / step;
    if out_t == 0 {
        return ops::zeros(&[b, 0, d], x.dtype());
    }
    let trimmed = ops::slice_axis(x, 1, 0, (out_t * step) as i32);
    trimmed
        .reshape(&[b, out_t as i32, step as i32, d])
        .mean_axis(2, false)
}

// ---------------------------------------------------------------------------
// Audio Encoder (`apm.*` + `audio_projection_layer.*`)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct WhisperAudioLayer {
    self_attn_layer_norm: nn::LayerNorm,
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    out_proj: nn::Linear,
    final_layer_norm: nn::LayerNorm,
    fc1: nn::Linear,
    fc2: nn::Linear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl WhisperAudioLayer {
    fn new(cfg: &MiniCpmOAudioConfig, dtype: Dtype) -> Result<Self> {
        let d = cfg.d_model as i32;
        let ffn = cfg.encoder_ffn_dim as i32;
        let head_dim = (cfg.d_model / cfg.encoder_attention_heads) as i32;
        let z = |r, c| ops::zeros(&[r, c], dtype);
        let b = |n| ops::zeros(&[n], dtype);
        Ok(Self {
            self_attn_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5).build()?,
            q_proj: nn::Linear::from_weight(z(d, d), Some(b(d))),
            k_proj: nn::Linear::from_weight(z(d, d), None),
            v_proj: nn::Linear::from_weight(z(d, d), Some(b(d))),
            out_proj: nn::Linear::from_weight(z(d, d), Some(b(d))),
            final_layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5).build()?,
            fc1: nn::Linear::from_weight(z(ffn, d), Some(b(ffn))),
            fc2: nn::Linear::from_weight(z(d, ffn), Some(b(d))),
            num_heads: cfg.encoder_attention_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &MiniCpmOAudioConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let head_dim = (cfg.d_model / cfg.encoder_attention_heads) as i32;
        Ok(Self {
            self_attn_layer_norm: load_layer_norm(
                weights,
                &format!("{prefix}.self_attn_layer_norm"),
                1e-5,
                dtype,
            )?,
            q_proj: load_linear(weights, &format!("{prefix}.self_attn.q_proj"), true, dtype)?,
            // Whisper k_proj has no bias tensor.
            k_proj: load_linear(weights, &format!("{prefix}.self_attn.k_proj"), false, dtype)?,
            v_proj: load_linear(weights, &format!("{prefix}.self_attn.v_proj"), true, dtype)?,
            out_proj: load_linear(
                weights,
                &format!("{prefix}.self_attn.out_proj"),
                true,
                dtype,
            )?,
            final_layer_norm: load_layer_norm(
                weights,
                &format!("{prefix}.final_layer_norm"),
                1e-5,
                dtype,
            )?,
            fc1: load_linear(weights, &format!("{prefix}.fc1"), true, dtype)?,
            fc2: load_linear(weights, &format!("{prefix}.fc2"), true, dtype)?,
            num_heads: cfg.encoder_attention_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(&self, x: &Array, mask: Option<&Array>) -> Array {
        let b = x.dim(0);
        let s = x.dim(1);
        let h = self.self_attn_layer_norm.forward(x);
        let q = self
            .q_proj
            .forward(&h)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k_proj
            .forward(&h)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(&h)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let attn = q
            .sdpa_with_mask(&k, &v, self.scale, mask)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, s, self.num_heads * self.head_dim]);
        let x = x.add(&self.out_proj.forward(&attn));
        let f = self.final_layer_norm.forward(&x);
        let f = self.fc2.forward(&gelu_erf(&self.fc1.forward(&f)));
        x.add(&f)
    }
}

/// Loaded MiniCPM-o 5.5 Whisper audio encoder + ReLU projector + `AvgPool1d`.
#[derive(Debug)]
pub struct MiniCpmOAudioEncoder {
    /// Audio encoder configuration.
    pub config: MiniCpmOAudioConfig,
    /// Compute dtype matching the loaded weights.
    pub dtype: Dtype,
    /// 80-bin 16 kHz Whisper log-mel frontend.
    pub log_mel: LogMel,
    conv1_weight: Array,
    conv1_bias: Array,
    conv2_weight: Array,
    conv2_bias: Array,
    embed_positions: Array,
    layers: Vec<WhisperAudioLayer>,
    layer_norm: nn::LayerNorm,
    proj_linear1: nn::Linear,
    proj_linear2: nn::Linear,
}

impl MiniCpmOAudioEncoder {
    /// Construct a freshly initialized audio encoder (used by unit tests).
    pub fn new(config: MiniCpmOAudioConfig, dtype: Dtype) -> Result<Self> {
        let log_mel = LogMel::new(config.num_mel_bins as i32)?;
        let d = config.d_model as i32;
        let mels = config.num_mel_bins as i32;
        let llm_d = config.llm_hidden_size as i32;
        let layers = (0..config.encoder_layers)
            .map(|_| WhisperAudioLayer::new(&config, dtype))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv1_weight: ops::zeros(&[d, 3, mels], dtype),
            conv1_bias: ops::zeros(&[d], dtype),
            conv2_weight: ops::zeros(&[d, 3, d], dtype),
            conv2_bias: ops::zeros(&[d], dtype),
            embed_positions: ops::zeros(&[config.max_source_positions as i32, d], dtype),
            layers,
            layer_norm: nn::LayerNormBuilder::new(d).eps(1e-5).build()?,
            proj_linear1: nn::Linear::from_weight(
                ops::zeros(&[llm_d, d], dtype),
                Some(ops::zeros(&[llm_d], dtype)),
            ),
            proj_linear2: nn::Linear::from_weight(
                ops::zeros(&[llm_d, llm_d], dtype),
                Some(ops::zeros(&[llm_d], dtype)),
            ),
            log_mel,
            config,
            dtype,
        })
    }

    /// Selectively load only `apm.*` and `audio_projection_layer.*` tensors from `model_dir`.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = MiniCpmOAudioConfig::from_model_dir(dir)?;
        let mut weights = load_weights_filtered(dir, |key| {
            key.starts_with("apm.") || key.starts_with("audio_projection_layer.")
        })
        .map_err(|e| SpeechError::Load(format!("MiniCPM-o audio load: {e}")))?;

        let dtype = weights
            .get("apm.conv1.weight")
            .map(Array::dtype)
            .unwrap_or(Dtype::Bfloat16);
        let conv1_weight = load_conv1d_weight(
            take_tensor(&mut weights, "apm.conv1.weight", dtype)?,
            3,
            dtype,
        );
        let conv1_bias = take_tensor(&mut weights, "apm.conv1.bias", dtype)?;
        let conv2_weight = load_conv1d_weight(
            take_tensor(&mut weights, "apm.conv2.weight", dtype)?,
            3,
            dtype,
        );
        let conv2_bias = take_tensor(&mut weights, "apm.conv2.bias", dtype)?;
        let embed_positions = take_tensor(&mut weights, "apm.embed_positions.weight", dtype)?;
        let mut layers = Vec::with_capacity(config.encoder_layers);
        for i in 0..config.encoder_layers {
            layers.push(WhisperAudioLayer::load(
                &mut weights,
                &format!("apm.layers.{i}"),
                &config,
                dtype,
            )?);
        }
        let layer_norm = load_layer_norm(&mut weights, "apm.layer_norm", 1e-5, dtype)?;
        let proj_linear1 =
            load_linear(&mut weights, "audio_projection_layer.linear1", true, dtype)?;
        let proj_linear2 =
            load_linear(&mut weights, "audio_projection_layer.linear2", true, dtype)?;
        let log_mel = LogMel::new(config.num_mel_bins as i32)?;

        Ok(Self {
            config,
            dtype,
            log_mel,
            conv1_weight,
            conv1_bias,
            conv2_weight,
            conv2_bias,
            embed_positions,
            layers,
            layer_norm,
            proj_linear1,
            proj_linear2,
        })
    }

    /// Encode a log-mel spectrogram `[batch, n_mels, frames]` into pooled LLM embeddings
    /// `[batch, num_audio_tokens, llm_hidden_size]`.
    pub fn encode_mel(&self, mel: &Array) -> Result<Array> {
        if mel.ndim() != 3 {
            return Err(SpeechError::Config(format!(
                "expected 3-D mel [batch, n_mels, frames], got shape {:?}",
                mel.shape()
            )));
        }
        // MLX conv1d expects [batch, frames, channels].
        let mut x = cast_dtype(&mel.transpose_axes(&[0, 2, 1]), self.dtype);
        x = gelu_erf(&ops::conv1d(&x, &self.conv1_weight, 1, 1, 1, 1).add(&self.conv1_bias));
        x = gelu_erf(&ops::conv1d(&x, &self.conv2_weight, 2, 1, 1, 1).add(&self.conv2_bias));

        let seq_len = x.dim(1) as usize;
        let max_pos = self.embed_positions.dim(0) as usize;
        let pos = if seq_len <= max_pos {
            ops::slice_axis(&self.embed_positions, 0, 0, seq_len as i32)
        } else {
            let last = ops::slice_axis(
                &self.embed_positions,
                0,
                (max_pos - 1) as i32,
                max_pos as i32,
            );
            let extra = ops::broadcast_to(
                &last,
                &[(seq_len - max_pos) as i32, self.embed_positions.dim(1)],
            );
            ops::concatenate_axis(&[&self.embed_positions, &extra], 0)
        };
        x = x.add(&pos);

        let mask = (self.config.audio_chunk_length > 0.0).then(|| {
            let chunk_frames = (self.config.audio_chunk_length * 50.0).round() as usize;
            subsequent_chunk_mask(seq_len, chunk_frames.max(1), self.dtype)
        });
        for layer in &self.layers {
            x = layer.forward(&x, mask.as_ref());
        }
        x = self.layer_norm.forward(&x);
        x = nn::relu(&self.proj_linear1.forward(&x));
        x = self.proj_linear2.forward(&x);
        let pooled = avg_pool_1d_time(&x, self.config.audio_pool_step);
        pooled.eval();
        Ok(pooled)
    }

    /// Encode a mono 16 kHz waveform `[samples]` into `[1, num_audio_tokens, llm_hidden_size]`.
    pub fn encode_waveform(&self, waveform_16k: &Array) -> Result<Array> {
        let mel = self.log_mel.features(waveform_16k)?;
        let batched = mel.reshape(&[1, mel.dim(0), mel.dim(1)]);
        self.encode_mel(&batched)
    }
}

// ---------------------------------------------------------------------------
// TTS Discrete Token Decoder (`tts.*`)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TtsLlamaLayer {
    input_layernorm: nn::RmsNorm,
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    o_proj: nn::Linear,
    post_attention_layernorm: nn::RmsNorm,
    gate_proj: nn::Linear,
    up_proj: nn::Linear,
    down_proj: nn::Linear,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
}

impl TtsLlamaLayer {
    fn new(cfg: &MiniCpmOTtsConfig, dtype: Dtype) -> Result<Self> {
        let h = cfg.hidden_size as i32;
        let inter = cfg.intermediate_size as i32;
        let head_dim = (cfg.hidden_size / cfg.num_attention_heads) as i32;
        let kv_dim = (cfg.num_key_value_heads * head_dim as usize) as i32;
        let z = |r, c| ops::zeros(&[r, c], dtype);
        Ok(Self {
            input_layernorm: nn::RmsNormBuilder::new(h).eps(cfg.rms_norm_eps).build()?,
            q_proj: nn::Linear::from_weight(z(h, h), None),
            k_proj: nn::Linear::from_weight(z(kv_dim, h), None),
            v_proj: nn::Linear::from_weight(z(kv_dim, h), None),
            o_proj: nn::Linear::from_weight(z(h, h), None),
            post_attention_layernorm: nn::RmsNormBuilder::new(h).eps(cfg.rms_norm_eps).build()?,
            gate_proj: nn::Linear::from_weight(z(inter, h), None),
            up_proj: nn::Linear::from_weight(z(inter, h), None),
            down_proj: nn::Linear::from_weight(z(h, inter), None),
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta: cfg.rope_theta,
        })
    }

    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &MiniCpmOTtsConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let head_dim = (cfg.hidden_size / cfg.num_attention_heads) as i32;
        let load_rms = |w: &mut HashMap<String, Array>, key: &str| -> Result<nn::RmsNorm> {
            let arr = take_tensor(w, key, dtype)?;
            let mut n = nn::RmsNormBuilder::new(arr.dim(0))
                .eps(cfg.rms_norm_eps)
                .build()?;
            n.weight = Param::new(arr);
            Ok(n)
        };
        Ok(Self {
            input_layernorm: load_rms(weights, &format!("{prefix}.input_layernorm.weight"))?,
            q_proj: load_linear(weights, &format!("{prefix}.self_attn.q_proj"), false, dtype)?,
            k_proj: load_linear(weights, &format!("{prefix}.self_attn.k_proj"), false, dtype)?,
            v_proj: load_linear(weights, &format!("{prefix}.self_attn.v_proj"), false, dtype)?,
            o_proj: load_linear(weights, &format!("{prefix}.self_attn.o_proj"), false, dtype)?,
            post_attention_layernorm: load_rms(
                weights,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?,
            gate_proj: load_linear(weights, &format!("{prefix}.mlp.gate_proj"), false, dtype)?,
            up_proj: load_linear(weights, &format!("{prefix}.mlp.up_proj"), false, dtype)?,
            down_proj: load_linear(weights, &format!("{prefix}.mlp.down_proj"), false, dtype)?,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta: cfg.rope_theta,
        })
    }

    fn forward(&self, x: &Array, layer_idx: usize, cache: &mut KVCache) -> Result<Array> {
        let b = x.dim(0);
        let s = x.dim(1);
        let offset = cache.rope_offset_for(layer_idx);
        let h = self.input_layernorm.forward(x);
        let q = self
            .q_proj
            .forward(&h)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k_proj
            .forward(&h)
            .reshape(&[b, s, self.num_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(&h)
            .reshape(&[b, s, self.num_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let q = fast::rope(&q, self.head_dim, false, self.rope_theta, 1.0, offset);
        let k = fast::rope(&k, self.head_dim, false, self.rope_theta, 1.0, offset);
        let (k, v) = cache.update_and_fetch(layer_idx, &k, &v)?;
        let out = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            self.scale,
            if s > 1 { "causal" } else { "" },
        )
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, s, self.num_heads * self.head_dim]);
        let x = x.add(&self.o_proj.forward(&out));
        let f = self.post_attention_layernorm.forward(&x);
        let gated = nn::silu(&self.gate_proj.forward(&f)).multiply(&self.up_proj.forward(&f));
        Ok(x.add(&self.down_proj.forward(&gated)))
    }
}

/// Loaded MiniCPM-o 5.5 discrete S3 speech token decoder (`tts.*`).
#[derive(Debug)]
pub struct MiniCpmOTtsDecoder {
    /// TTS configuration.
    pub config: MiniCpmOTtsConfig,
    /// Compute dtype matching loaded weights.
    pub dtype: Dtype,
    emb_text: nn::Embedding,
    emb_code: nn::Embedding,
    proj_sem_l1: nn::Linear,
    proj_sem_l2: nn::Linear,
    proj_sem_norm: nn::LayerNorm,
    layers: Vec<TtsLlamaLayer>,
    norm: nn::RmsNorm,
    head_code: nn::Linear,
}

impl MiniCpmOTtsDecoder {
    /// Construct a freshly initialized TTS decoder (used by unit tests).
    pub fn new(config: MiniCpmOTtsConfig, dtype: Dtype) -> Result<Self> {
        let h = config.hidden_size as i32;
        let llm_d = config.llm_dim as i32;
        let layers = (0..config.num_hidden_layers)
            .map(|_| TtsLlamaLayer::new(&config, dtype))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            emb_text: embedding_from_weight(ops::zeros(&[config.num_text_tokens as i32, h], dtype)),
            emb_code: embedding_from_weight(ops::zeros(
                &[config.num_audio_tokens as i32, h],
                dtype,
            )),
            proj_sem_l1: nn::Linear::from_weight(
                ops::zeros(&[h, llm_d], dtype),
                Some(ops::zeros(&[h], dtype)),
            ),
            proj_sem_l2: nn::Linear::from_weight(
                ops::zeros(&[h, h], dtype),
                Some(ops::zeros(&[h], dtype)),
            ),
            proj_sem_norm: nn::LayerNormBuilder::new(h).eps(1e-4).build()?,
            layers,
            norm: nn::RmsNormBuilder::new(h)
                .eps(config.rms_norm_eps)
                .build()?,
            head_code: nn::Linear::from_weight(
                ops::zeros(&[config.num_audio_tokens as i32, h], dtype),
                None,
            ),
            config,
            dtype,
        })
    }

    /// Selectively load only `tts.*` tensors from `model_dir`.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = MiniCpmOTtsConfig::from_model_dir(dir)?;
        let mut weights = load_weights_filtered(dir, |key| key.starts_with("tts."))
            .map_err(|e| SpeechError::Load(format!("MiniCPM-o TTS load: {e}")))?;

        let dtype = weights
            .get("tts.emb_code.0.weight")
            .map(Array::dtype)
            .unwrap_or(Dtype::Bfloat16);

        let emb_text_w = take_tensor(&mut weights, "tts.emb_text.weight", dtype)?;
        let emb_text = embedding_from_weight(emb_text_w);
        let emb_code_w = take_tensor(&mut weights, "tts.emb_code.0.weight", dtype)?;
        let emb_code = embedding_from_weight(emb_code_w);
        let proj_sem_l1 = load_linear(&mut weights, "tts.projector_semantic.linear1", true, dtype)?;
        let proj_sem_l2 = load_linear(&mut weights, "tts.projector_semantic.linear2", true, dtype)?;
        let proj_sem_norm =
            load_layer_norm(&mut weights, "tts.projector_semantic_norm", 1e-4, dtype)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(TtsLlamaLayer::load(
                &mut weights,
                &format!("tts.model.layers.{i}"),
                &config,
                dtype,
            )?);
        }
        let norm_w = take_tensor(&mut weights, "tts.model.norm.weight", dtype)?;
        let mut norm = nn::RmsNormBuilder::new(norm_w.dim(0))
            .eps(config.rms_norm_eps)
            .build()?;
        norm.weight = Param::new(norm_w);

        let head_w = if let Some(w) = weights.remove("tts.head_code.0.weight") {
            cast_dtype(&w, dtype)
        } else {
            let g = take_tensor(
                &mut weights,
                "tts.head_code.0.parametrizations.weight.original0",
                Dtype::Float32,
            )?;
            let v = take_tensor(
                &mut weights,
                "tts.head_code.0.parametrizations.weight.original1",
                Dtype::Float32,
            )?;
            reconstruct_weight_norm(&g, &v, dtype)
        };
        head_w.eval();
        let head_code = nn::Linear::from_weight(head_w, None);

        Ok(Self {
            config,
            dtype,
            emb_text,
            emb_code,
            proj_sem_l1,
            proj_sem_l2,
            proj_sem_norm,
            layers,
            norm,
            head_code,
        })
    }

    fn project_semantic(&self, llm_hidden: &Array) -> Array {
        let mut h = nn::relu(&self.proj_sem_l1.forward(llm_hidden));
        h = self.proj_sem_l2.forward(&h);
        if self.config.normalize_projected_hidden {
            if self.config.normalize_projected_hidden_type == "layer_norm" {
                h = self.proj_sem_norm.forward(&h);
            } else {
                let hf = cast_dtype(&h, Dtype::Float32);
                let norm = hf
                    .square()
                    .sum_axis(-1, true)
                    .add(&Array::from_f32(1e-12))
                    .sqrt();
                h = cast_dtype(&hf.divide(&norm), self.dtype);
            }
        }
        h
    }

    fn new_cache(&self, capacity: usize) -> KVCache {
        let head_dim = self.config.hidden_size / self.config.num_attention_heads;
        KVCache::new(
            KVCacheConfig::new(
                self.config.num_hidden_layers,
                capacity,
                self.config.num_key_value_heads,
                head_dim,
            )
            .with_dtype(self.dtype),
        )
    }

    fn forward_hidden(&self, embeds: &Array, cache: &mut KVCache) -> Result<Array> {
        let mut h = cast_dtype(embeds, self.dtype);
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, i, cache)?;
        }
        Ok(self.norm.forward(&h))
    }

    /// Generate 25 Hz S3 discrete speech token IDs conditioned on aligned LLM text tokens
    /// and their corresponding hidden states (`[seq_len, llm_dim]` or `[1, seq_len, llm_dim]`).
    pub fn generate_codes(
        &self,
        llm_tokens: &[u32],
        llm_hidden: &Array,
        sampling: &MiniCpmOTtsSampling,
    ) -> Result<Vec<u32>> {
        let hidden_2d = if llm_hidden.ndim() == 3 {
            llm_hidden.reshape(&[llm_hidden.dim(1), llm_hidden.dim(2)])
        } else {
            llm_hidden.clone()
        };
        let n = llm_tokens.len().min(hidden_2d.dim(0) as usize);
        let tok_i32: Vec<i32> = llm_tokens[..n].iter().map(|&t| t as i32).collect();
        let tok_arr = Array::from_i32_slice_shaped(&tok_i32, &[1, n as i32]);
        let tok_emb = self.emb_text.forward(&tok_arr);
        let h_slice =
            ops::slice_axis(&hidden_2d, 0, 0, n as i32).reshape(&[1, n as i32, hidden_2d.dim(1)]);
        let sem_emb = self.project_semantic(&cast_dtype(&h_slice, self.dtype));
        let merged = tok_emb.add(&sem_emb);

        let tail_ids = Array::from_i32_slice_shaped(
            &[
                self.config.text_eos_token_id as i32,
                self.config.audio_bos_token_id as i32,
            ],
            &[1, 2],
        );
        let tail_emb = self.emb_text.forward(&tail_ids);
        let cond = ops::concatenate_axis(&[&merged, &tail_emb], 1);

        let max_len = cond.dim(1) as usize + sampling.max_new_tokens + 1;
        let mut cache = self.new_cache(max_len);
        let eos = self.config.eos_audio_token_id();
        let mut codes = Vec::new();
        let mut cur_embed = cond;

        for step in 0..sampling.max_new_tokens {
            let hidden = self.forward_hidden(&cur_embed, &mut cache)?;
            let last_h = ops::slice_axis(&hidden, 1, hidden.dim(1) - 1, hidden.dim(1));
            let logits = cast_dtype(&self.head_code.forward(&last_h), Dtype::Float32)
                .reshape(&[self.config.num_audio_tokens as i32]);
            logits.eval();
            let next_id = sample_audio_token(&logits, &codes, eos, step, sampling)?;
            if next_id == eos {
                break;
            }
            codes.push(next_id);
            let next_arr = Array::from_i32_slice_shaped(&[next_id as i32], &[1, 1]);
            cur_embed = self.emb_code.forward(&next_arr);
        }

        Ok(codes)
    }
}

fn sample_audio_token(
    logits: &Array,
    history: &[u32],
    eos: u32,
    step: usize,
    sampling: &MiniCpmOTtsSampling,
) -> Result<u32> {
    let mut vals: Vec<f32> = logits.as_slice::<f32>().to_vec();
    if step < sampling.min_new_tokens && (eos as usize) < vals.len() {
        vals[eos as usize] = f32::NEG_INFINITY;
    }
    if step > 0 && sampling.repetition_penalty != 1.0 && sampling.repetition_penalty > 0.0 {
        for &prev in history {
            if let Some(v) = vals.get_mut(prev as usize) {
                if *v > 0.0 {
                    *v /= sampling.repetition_penalty;
                } else {
                    *v *= sampling.repetition_penalty;
                }
            }
        }
    }
    if sampling.temperature <= 0.0 {
        let (best_idx, _) = vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((eos as usize, &0.0));
        return Ok(best_idx as u32);
    }

    let inv_t = 1.0 / sampling.temperature;
    let mut indexed: Vec<(usize, f32)> = vals
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if sampling.top_k > 0 && sampling.top_k < indexed.len() {
        indexed.truncate(sampling.top_k);
    }
    let max_logit = indexed.first().map_or(0.0, |x| x.1);
    let mut probs: Vec<f32> = indexed
        .iter()
        .map(|&(_, v)| (v - max_logit).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Ok(indexed.first().map_or(eos, |x| x.0 as u32));
    }
    for p in &mut probs {
        *p /= sum;
    }
    if sampling.top_p > 0.0 && sampling.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= sampling.top_p {
                break;
            }
        }
        indexed.truncate(keep.max(1));
        probs.truncate(keep.max(1));
    }
    // Deterministic-friendly pseudo-random draw seeded from step + history length.
    let renorm: f32 = probs.iter().sum();
    let seed = (step as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(history.iter().fold(1442695040888963407u64, |acc, &x| {
            acc.wrapping_mul(1099511628211).wrapping_add(x as u64)
        }));
    let u = ((seed >> 40) as f32) / ((1u64 << 24) as f32) * renorm;
    let mut acc = 0.0f32;
    for (&(idx, _), &p) in indexed.iter().zip(probs.iter()) {
        acc += p;
        if acc >= u {
            return Ok(idx as u32);
        }
    }
    Ok(indexed.last().map_or(eos, |x| x.0 as u32))
}

// ---------------------------------------------------------------------------
// Unified MiniCPM-o 5.5 Pipeline
// ---------------------------------------------------------------------------

/// Multimodal inputs for a single [`MiniCpmOPipeline::forward_multimodal`] call.
pub struct MiniCpmOMultimodalInput<'a> {
    /// Expanded prompt token IDs containing image and audio placeholders.
    pub input_ids: &'a [u32],
    /// Preprocessed images in prompt order.
    pub images: &'a [MiniCpmProcessedImage],
    /// Optional mono 16 kHz audio clips with their `(start, end)` token bounds in `input_ids`.
    pub audio_clips: &'a [(&'a Array, (usize, usize))],
}

/// Output from [`MiniCpmOPipeline::forward_multimodal`].
#[derive(Debug)]
pub struct MiniCpmOForwardOutput {
    /// Final normalized LLM hidden states `[1, T, llm_hidden_size]`.
    pub hidden_states: Array,
    /// Vocabulary logits `[1, T, vocab_size]`.
    pub logits: Array,
    /// Next RoPE position after the prompt.
    pub next_position: i32,
}

/// End-to-end MiniCPM-o 5.5 pipeline combining vision, audio encoder,
/// `Qwen3Next` MoE backbone, optional S3 TTS decoder, and tokenizer.
pub struct MiniCpmOPipeline {
    /// Loaded Qwen3.5 MoE language backbone (`llm.*`).
    pub llm: Qwen3NextForCausalLM,
    /// Optional loaded vision frontend (`vpm.*`, `vit_merger.*`, `resampler.*`).
    pub vision: Option<MiniCpmOVision>,
    /// Optional loaded Whisper audio encoder + projector (`apm.*`, `audio_projection_layer.*`).
    pub audio: Option<MiniCpmOAudioEncoder>,
    /// Optional loaded discrete S3 speech token decoder (`tts.*`).
    pub tts: Option<MiniCpmOTtsDecoder>,
    /// Prompt tokenizer.
    pub tokenizer: Tokenizer,
}

impl MiniCpmOPipeline {
    /// Load MiniCPM-o 5.5 components selectively from a checkpoint directory.
    pub fn load(
        model_dir: impl AsRef<Path>,
        load_vision: bool,
        load_audio: bool,
        load_tts: bool,
        prefer_expert_offload: bool,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let tokenizer = Tokenizer::from_model_dir(dir)?;
        let config_json = std::fs::read_to_string(dir.join("config.json"))?;
        let text_cfg = Qwen3NextConfig::from_config_json(&config_json)?;
        let skip_routed_experts = prefer_expert_offload && text_cfg.num_experts > 0;
        let mode = if skip_routed_experts {
            Qwen3NextRoutedExpertMode::Placeholder
        } else {
            Qwen3NextRoutedExpertMode::Resident
        };
        let mut llm = Qwen3NextForCausalLM::new_with_routed_expert_mode(text_cfg.clone(), mode)?;
        load_qwen3_next_weights_with_options(
            &mut llm,
            dir,
            &text_cfg,
            Qwen3NextLoadOptions {
                skip_routed_experts,
                ..Default::default()
            },
        )
        .map_err(|e| SpeechError::Load(format!("MiniCPM-o LLM load: {e}")))?;
        let vision = load_vision
            .then(|| MiniCpmOVision::load(dir, &tokenizer))
            .transpose()?;
        let audio = load_audio
            .then(|| MiniCpmOAudioEncoder::load(dir))
            .transpose()?;
        let tts = load_tts
            .then(|| MiniCpmOTtsDecoder::load(dir))
            .transpose()?;
        Ok(Self {
            llm,
            vision,
            audio,
            tts,
            tokenizer,
        })
    }

    /// Run a multimodal prefill over text + optional images + optional audio clips.
    pub fn forward_multimodal(
        &mut self,
        input: &MiniCpmOMultimodalInput<'_>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<MiniCpmOForwardOutput> {
        let ids_i32: Vec<i32> = input.input_ids.iter().map(|&id| id as i32).collect();
        let ids_arr = Array::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32]);
        let mut embeds = self.llm.model.embed_tokens.forward(&ids_arr);

        let mut next_position = input.input_ids.len() as i32;
        let positions = if !input.images.is_empty() {
            let vision = self.vision.as_ref().ok_or_else(|| {
                SpeechError::Config(
                    "images provided but MiniCPM-o vision tower is not loaded".into(),
                )
            })?;
            let bounds = vision.special_ids.image_bounds(input.input_ids);
            let target_sizes: Vec<[usize; 2]> = input
                .images
                .iter()
                .flat_map(|img| img.patches.iter().map(|p| p.target_size))
                .collect();
            let slice_feats = vision.model.encode_images(input.images)?;
            embeds = merge_minicpmo_vision_features(&embeds, &slice_feats, &bounds)?;
            let pos = if vision.model.config.uses_mrope_canvas() {
                compute_canvas_rope_index(
                    input.input_ids,
                    &bounds,
                    &target_sizes,
                    vision.special_ids,
                    0,
                )
            } else {
                pmetal_models::architectures::minicpmo_vision::expand_1d_positions(
                    input.input_ids.len(),
                    0,
                )
            };
            next_position = pos.next_position;
            pos.array()
        } else {
            let len = input.input_ids.len();
            let mut p = Vec::with_capacity(3 * len);
            for _ in 0..3 {
                p.extend(0..len as i32);
            }
            Array::from_i32_slice_shaped(&p, &[3, len as i32])
        };

        if !input.audio_clips.is_empty() {
            let audio = self.audio.as_ref().ok_or_else(|| {
                SpeechError::Config(
                    "audio clips provided but MiniCPM-o audio encoder is not loaded".into(),
                )
            })?;
            let mut audio_feats = Vec::with_capacity(input.audio_clips.len());
            let mut audio_bounds = Vec::with_capacity(input.audio_clips.len());
            for &(wav, bound) in input.audio_clips {
                let feat = audio.encode_waveform(wav)?;
                let feat_2d = feat.reshape(&[feat.dim(1), feat.dim(2)]);
                audio_feats.push(feat_2d);
                audio_bounds.push(bound);
            }
            embeds = merge_minicpmo_vision_features(&embeds, &audio_feats, &audio_bounds)?;
        }

        let (hidden_states, logits) =
            self.llm
                .forward_embeddings(&embeds, &positions, kv_cache, mamba_cache)?;
        Ok(MiniCpmOForwardOutput {
            hidden_states,
            logits,
            next_position,
        })
    }

    /// Generate 25 Hz S3 discrete speech token IDs using the loaded TTS decoder.
    pub fn generate_tts_codes(
        &self,
        llm_tokens: &[u32],
        llm_hidden: &Array,
        sampling: &MiniCpmOTtsSampling,
    ) -> Result<Vec<u32>> {
        let tts = self
            .tts
            .as_ref()
            .ok_or_else(|| SpeechError::Config("MiniCPM-o TTS decoder is not loaded".into()))?;
        tts.generate_codes(llm_tokens, llm_hidden, sampling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_encoder_mel_conv_chunk_mask_and_pool_shapes() {
        let cfg = MiniCpmOAudioConfig {
            num_mel_bins: 80,
            d_model: 32,
            encoder_layers: 2,
            encoder_attention_heads: 4,
            encoder_ffn_dim: 64,
            max_source_positions: 100,
            audio_pool_step: 5,
            audio_chunk_length: 1.0,
            llm_hidden_size: 48,
        };
        let enc = MiniCpmOAudioEncoder::new(cfg, Dtype::Float32).expect("build audio enc");
        // 100 mel frames -> conv2 stride 2 -> 50 frames -> avgpool step 5 -> 10 tokens.
        let mel = ops::zeros(&[1, 80, 100], Dtype::Float32);
        let out = enc.encode_mel(&mel).expect("encode mel");
        assert_eq!(out.shape(), &[1, 10, 48]);
        assert!(out.as_slice::<f32>().iter().all(|v| v.is_finite()));

        let mask = subsequent_chunk_mask(6, 2, Dtype::Float32);
        mask.eval();
        let m = mask.as_slice::<f32>();
        // Row 0 sees columns 0..2, masked at 2..6.
        assert_eq!(m[0], 0.0);
        assert_eq!(m[1], 0.0);
        assert!(m[2].is_infinite() && m[2].is_sign_negative());
        // Row 3 sees columns 0..4, masked at 4..6.
        assert_eq!(m[3 * 6 + 3], 0.0);
        assert!(m[3 * 6 + 4].is_infinite());
    }

    #[test]
    fn weight_norm_reconstruction_matches_pytorch_definition() {
        let g = Array::from_f32_slice(&[2.0, 5.0], &[2, 1]);
        let v = Array::from_f32_slice(&[3.0, 4.0, 0.0, 1.0], &[2, 2]);
        let w = reconstruct_weight_norm(&g, &v, Dtype::Float32);
        w.eval();
        let got = w.as_slice::<f32>();
        assert!((got[0] - 1.2).abs() < 1e-5, "{got:?}");
        assert!((got[1] - 1.6).abs() < 1e-5, "{got:?}");
        assert!((got[2] - 0.0).abs() < 1e-5, "{got:?}");
        assert!((got[3] - 5.0).abs() < 1e-5, "{got:?}");
    }

    #[test]
    fn tts_decoder_generates_codes_and_respects_max_tokens_and_eos() {
        let cfg = MiniCpmOTtsConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            num_hidden_layers: 2,
            max_position_embeddings: 64,
            llm_dim: 24,
            num_audio_tokens: 16,
            num_text_tokens: 64,
            audio_bos_token_id: 10,
            text_eos_token_id: 11,
            normalize_projected_hidden: true,
            normalize_projected_hidden_type: "l2_norm".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        };
        let dec = MiniCpmOTtsDecoder::new(cfg, Dtype::Float32).expect("build tts");
        let llm_hidden = ops::zeros(&[1, 3, 24], Dtype::Float32);
        let codes = dec
            .generate_codes(
                &[1, 2, 3],
                &llm_hidden,
                &MiniCpmOTtsSampling {
                    temperature: 0.0,
                    max_new_tokens: 5,
                    ..MiniCpmOTtsSampling::default()
                },
            )
            .expect("generate codes");
        assert!(codes.len() <= 5);
        assert!(codes.iter().all(|&c| c < 15));
    }

    #[test]
    #[ignore = "requires PMETAL_MINICPMO_DIR pointing to a local MiniCPM-o 5.5 snapshot"]
    fn real_minicpmo_checkpoint_validation() {
        let dir_str = std::env::var("PMETAL_MINICPMO_DIR").expect("set PMETAL_MINICPMO_DIR");
        let dir = Path::new(&dir_str);
        assert!(dir.is_dir(), "snapshot dir missing: {}", dir.display());

        let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("read config.json");
        let cfg_val: serde_json::Value =
            serde_json::from_str(&cfg_text).expect("parse config.json");

        // Dispatcher & config normalization
        let arch = pmetal_models::dispatcher::ModelArchitecture::resolve_config(&cfg_val)
            .expect("resolve arch");
        assert_eq!(
            arch,
            pmetal_models::dispatcher::ModelArchitecture::Qwen3Next
        );
        let text_norm = pmetal_models::native::qwen3::family::normalize_text_config(&cfg_val)
            .expect("normalize text config");
        assert_eq!(text_norm["vocab_size"], 248168);
        let qcfg = Qwen3NextConfig::from_config_json(&cfg_text).expect("Qwen3NextConfig");
        assert_eq!(qcfg.num_hidden_layers, 40);
        assert_eq!(qcfg.num_experts, 256);
        assert_eq!(qcfg.num_experts_per_tok, 8);
        assert_eq!(qcfg.hidden_size, 2048);
        assert!(!qcfg.tie_word_embeddings);

        // ModelProfile & fit estimate
        let profile = pmetal_core::capabilities::inspect_model_dir(dir, false, None, false, None);
        assert_eq!(profile.family, "MiniCPM-o 5.5");
        assert!(profile.capabilities.vision);
        assert!(profile.capabilities.audio_input);
        assert!(profile.capabilities.moe);
        if let Some(spec) = pmetal_core::fit::model_spec_from_dir(dir) {
            let dev =
                pmetal_core::fit::DeviceSpec::from_device(96 * 1024 * 1024 * 1024, 546.0, true);
            let fit = pmetal_core::fit::estimate_fit(&spec, &dev);
            eprintln!(
                "MiniCPM-o-5.5 fit: params={:.2}B level={:?} weights_gb={:.1}",
                spec.params_b, fit.fit_level, fit.weights_gb
            );
        }

        // Multimodal, image, audio, TTS configs
        let mm = pmetal_models::architectures::minicpmo_vision::MiniCpmOMultimodalConfig::from_model_dir(dir)
            .expect("MiniCpmOMultimodalConfig");
        assert!(!mm.drop_vision_last_layer);
        assert_eq!(mm.active_vision_layers(), 27);
        assert!(mm.uses_mrope_canvas());
        assert!(mm.use_vit_merger());

        let img_cfg = pmetal_data::minicpm_image::MiniCpmImageConfig::from_model_dir(dir)
            .expect("MiniCpmImageConfig");
        assert_eq!(img_cfg.patch_size, 14);
        assert_eq!(img_cfg.effective_size_divisor(), 56);
        assert!(img_cfg.use_image_id);

        let audio_cfg = MiniCpmOAudioConfig::from_model_dir(dir).expect("MiniCpmOAudioConfig");
        assert_eq!(audio_cfg.num_mel_bins, 80);
        assert_eq!(audio_cfg.encoder_layers, 24);
        assert_eq!(audio_cfg.audio_pool_step, 5);

        let tts_cfg = MiniCpmOTtsConfig::from_model_dir(dir).expect("MiniCpmOTtsConfig");
        assert_eq!(tts_cfg.num_hidden_layers, 20);
        assert_eq!(tts_cfg.num_audio_tokens, 6562);
        assert_eq!(tts_cfg.eos_audio_token_id(), 6561);

        // Real sampling defaults from generation_config.json
        let defaults = pmetal_data::inference_config::load_sampling_defaults(
            dir,
            pmetal_data::inference_config::SamplingMode::Auto,
            false,
        );
        eprintln!(
            "MiniCPM-o-5.5 sampling defaults: temp={} top_p={} top_k={}",
            defaults.temperature, defaults.top_p, defaults.top_k
        );

        // Real chat_template.jinja rendering
        let tmpl = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .expect("read chat_template.jinja");
        let rendered = pmetal_data::jinja_chat::render_chat_template(
            &tmpl,
            &[pmetal_data::jinja_chat::JinjaMessage {
                role: "user".into(),
                content: serde_json::json!([
                    { "type": "image" },
                    { "type": "text", "text": "What is shown here?" }
                ]),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            &pmetal_data::jinja_chat::JinjaRenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        )
        .expect("render real chat_template.jinja");
        assert!(
            rendered.contains("(<image>./</image>)\nWhat is shown here?"),
            "{rendered}"
        );
        assert!(
            rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "{rendered}"
        );

        // Real-weight smoke checks only when shards 15 & 16 are present.
        let s15 = dir.join("model-00015-of-00016.safetensors");
        let s16 = dir.join("model-00016-of-00016.safetensors");
        if s15.is_file() && s16.is_file() {
            let vision =
                pmetal_models::architectures::minicpmo_vision::MiniCpmOVisionModel::load(dir)
                    .expect("load real vision");
            let img_path = dir.join("assets/example1.jpg");
            let proc =
                pmetal_data::minicpm_image::preprocess_minicpm_file(&img_path, &img_cfg, None)
                    .expect("preprocess example1.jpg");
            let feats = vision.encode_images(&[proc]).expect("encode example1.jpg");
            assert!(!feats.is_empty());
            for (i, f) in feats.iter().enumerate() {
                assert_eq!(f.dim(1), 2048);
                let vals = cast_dtype(f, Dtype::Float32);
                vals.eval();
                assert!(
                    vals.as_slice::<f32>().iter().all(|v| v.is_finite()),
                    "vision slice {i} non-finite"
                );
            }
            drop(vision);

            let audio_enc = MiniCpmOAudioEncoder::load(dir).expect("load real audio encoder");
            let wav_bytes =
                std::fs::read(dir.join("assets/user_audio.wav")).expect("read user_audio.wav");
            let wav = crate::stt::audio::clip_from_bytes(&wav_bytes, 30.0).expect("decode wav");
            let wav_arr = Array::from_f32_slice(&wav, &[wav.len() as i32]);
            let a_out = audio_enc.encode_waveform(&wav_arr).expect("encode audio");
            assert_eq!(a_out.dim(2), 2048);
            let a_f32 = cast_dtype(&a_out, Dtype::Float32);
            a_f32.eval();
            assert!(
                a_f32.as_slice::<f32>().iter().all(|v| v.is_finite()),
                "audio output non-finite"
            );
            drop(audio_enc);

            let tts = MiniCpmOTtsDecoder::load(dir).expect("load real TTS decoder");
            let synth_hidden = ops::zeros(&[1, 3, 2048], Dtype::Bfloat16);
            let codes = tts
                .generate_codes(
                    &[10, 11, 12],
                    &synth_hidden,
                    &MiniCpmOTtsSampling {
                        temperature: 0.0,
                        max_new_tokens: 4,
                        ..MiniCpmOTtsSampling::default()
                    },
                )
                .expect("generate real TTS codes");
            assert!(codes.len() <= 4);
            assert!(codes.iter().all(|&c| c < 6562));
            eprintln!(
                "Real shard smoke tests PASSED: vision slices={}, audio shape={:?}, tts codes={codes:?}",
                feats.len(),
                a_out.shape()
            );
        } else {
            eprintln!(
                "Shards 15/16 not yet downloaded; skipping real-weight vision/audio/TTS smoke tests."
            );
        }
    }
}
