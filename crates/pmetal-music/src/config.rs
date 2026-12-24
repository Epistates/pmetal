//! Configuration, precision, sampler, and request types for `pmetal-music`.

use std::path::Path;

use pmetal_models::architectures::qwen3_next::Qwen3NextConfig;
use serde::{Deserialize, Serialize};

use crate::error::{MusicError, Result};

/// Quantization / weight precision for the ACE-Music LM and DiT text encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MusicPrecision {
    /// 4-bit MLX affine quantization (`lm-mlx-4bit/`, group size 64).
    #[default]
    Mlx4Bit,
    /// 8-bit MLX affine quantization (`lm-mlx-8bit/`, group size 64).
    Mlx8Bit,
    /// Full-precision BF16 (`lm/`).
    Bf16,
}

impl MusicPrecision {
    /// Subdirectory name inside an ACE-Music bundle.
    pub fn lm_subdir(self) -> &'static str {
        match self {
            Self::Mlx4Bit => "lm-mlx-4bit",
            Self::Mlx8Bit => "lm-mlx-8bit",
            Self::Bf16 => "lm",
        }
    }

    /// Bit width (`4`, `8`, or `16`).
    pub fn bits(self) -> i32 {
        match self {
            Self::Mlx4Bit => 4,
            Self::Mlx8Bit => 8,
            Self::Bf16 => 16,
        }
    }

    /// Parse a CLI or API precision string (`4bit`, `8bit`, `bf16`, etc.).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "4" | "4bit" | "4-bit" | "int4" | "lm-mlx-4bit" | "mlx-4bit" => Ok(Self::Mlx4Bit),
            "8" | "8bit" | "8-bit" | "int8" | "lm-mlx-8bit" | "mlx-8bit" => Ok(Self::Mlx8Bit),
            "16" | "bf16" | "fp16" | "lm" => Ok(Self::Bf16),
            other => Err(MusicError::InvalidRequest(format!(
                "unknown precision {other:?}; expected 4bit, 8bit, or bf16"
            ))),
        }
    }
}

/// Flow-matching ODE solver for the DiT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DitSamplerKind {
    /// Explicit 2nd-order midpoint solver (default: 16 steps / 32 NFE).
    #[default]
    Midpoint,
    /// Variable-step Adams-Bashforth 3rd order with midpoint startup (default: 15 steps / 16 NFE).
    Ab3,
    /// First-order Euler solver (default: 50 steps / 50 NFE).
    Euler,
}

impl DitSamplerKind {
    /// Default ODE step count for this solver.
    pub fn default_steps(self) -> usize {
        match self {
            Self::Midpoint => 16,
            Self::Ab3 => 15,
            Self::Euler => 50,
        }
    }

    /// Total number of model velocity evaluations for `steps`.
    pub fn evaluations(self, steps: usize) -> usize {
        match self {
            Self::Midpoint => 2 * steps,
            Self::Ab3 => steps + 1,
            Self::Euler => steps,
        }
    }

    /// Parse a solver name (`midpoint`, `ab3`, `euler`, `euler50`, `euler16`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "midpoint" => Ok(Self::Midpoint),
            "ab3" => Ok(Self::Ab3),
            "euler" | "euler50" | "euler16" => Ok(Self::Euler),
            other => Err(MusicError::InvalidRequest(format!(
                "unknown DiT sampler {other:?}; expected midpoint, ab3, or euler"
            ))),
        }
    }
}

/// Sampling parameters for one LM stage (`plan`, `abc`, or `music`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StageSampling {
    /// Softmax temperature (`0.05..=2.0`).
    pub temperature: f32,
    /// Top-k cutoff (`1..=1000`).
    pub top_k: usize,
    /// Nucleus top-p cutoff (`0.01..=1.0`).
    pub top_p: f32,
    /// Windowed repetition penalty (`1.0..=2.0`, `1.0` disables).
    pub penalty: f32,
    /// Number of recent generated tokens inspected by `penalty` (`0` disables).
    pub window: usize,
}

impl StageSampling {
    /// Validate stage sampling bounds.
    pub fn validate(&self, stage: &str) -> Result<()> {
        if !(0.05..=2.0).contains(&self.temperature) {
            return Err(MusicError::InvalidRequest(format!(
                "{stage}.temperature must be in [0.05, 2.0], got {}",
                self.temperature
            )));
        }
        if !(1..=1000).contains(&self.top_k) {
            return Err(MusicError::InvalidRequest(format!(
                "{stage}.top_k must be in [1, 1000], got {}",
                self.top_k
            )));
        }
        if !(0.01..=1.0).contains(&self.top_p) {
            return Err(MusicError::InvalidRequest(format!(
                "{stage}.top_p must be in [0.01, 1.0], got {}",
                self.top_p
            )));
        }
        if !(1.0..=2.0).contains(&self.penalty) {
            return Err(MusicError::InvalidRequest(format!(
                "{stage}.penalty must be in [1.0, 2.0], got {}",
                self.penalty
            )));
        }
        if self.window > 100 {
            return Err(MusicError::InvalidRequest(format!(
                "{stage}.window must be <= 100, got {}",
                self.window
            )));
        }
        Ok(())
    }
}

/// Sampling parameters for all three LM stages.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MusicSamplingConfig {
    /// Stage 1: YAML metadata plan (`<think>...</think>`).
    pub plan: StageSampling,
    /// Stage 2: Editable ABC notation score (`<abc>...</abc>`).
    pub abc: StageSampling,
    /// Stage 3: 25 Hz music semantic tokens (`<|00000|>`..`<|32767|>`).
    pub music: StageSampling,
}

impl Default for MusicSamplingConfig {
    fn default() -> Self {
        Self {
            plan: StageSampling {
                temperature: 1.0,
                top_k: 30,
                top_p: 0.9,
                penalty: 1.0,
                window: 0,
            },
            abc: StageSampling {
                temperature: 0.7,
                top_k: 30,
                top_p: 0.9,
                penalty: 1.005,
                window: 100,
            },
            music: StageSampling {
                temperature: 1.0,
                top_k: 100,
                top_p: 0.95,
                penalty: 1.2,
                window: 50,
            },
        }
    }
}

impl MusicSamplingConfig {
    /// Validate all stage sampling configurations.
    pub fn validate(&self) -> Result<()> {
        self.plan.validate("plan")?;
        self.abc.validate("abc")?;
        self.music.validate("music")?;
        Ok(())
    }
}

/// Top-level pipeline loading options for [`crate::AceMusicPipeline`].
#[derive(Debug, Clone)]
pub struct MusicPipelineConfig {
    /// Weight precision for the LM and DiT text encoders.
    pub precision: MusicPrecision,
    /// Looped transformer depth (`1`, `2`, or `3`; `None` uses `loop/config.json` default `2`).
    pub loop_depth: Option<usize>,
    /// Whether to load and use the `Qwen3DSpark` speculative drafter when present.
    pub use_drafter: bool,
    /// Speculative draft tokens per round for text stages (`plan`, `abc`), `0` disables drafting there.
    pub draft_text_tokens: usize,
    /// Speculative draft tokens per round for the `music` stage, `0` disables drafting there.
    pub draft_music_tokens: usize,
    /// Load DiT text encoders (`prompt_encoder`, `lyrics_encoder`) only when encoding and free immediately.
    pub on_demand_text_encoders: bool,
    /// Unload the LM before loading the DiT + audio decoder to cut peak memory on smaller Macs.
    pub staged: bool,
    /// Use FP16 (default) or FP32 for the spectral audio decoder.
    pub decoder_fp32: bool,
}

impl Default for MusicPipelineConfig {
    fn default() -> Self {
        Self {
            precision: MusicPrecision::Mlx4Bit,
            loop_depth: None,
            use_drafter: true,
            draft_text_tokens: 7,
            draft_music_tokens: 4,
            on_demand_text_encoders: true,
            staged: false,
            decoder_fp32: false,
        }
    }
}

/// A song generation request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MusicRequest {
    /// Musical style / instrumentation / mood description (required).
    pub caption: String,
    /// Optional lyrics with section tags (e.g. `[Verse]\n...`); empty/tag-only becomes `[Instrumental]`.
    pub lyrics: String,
    /// Requested duration in seconds (`0.08..=600.0`). `None` lets the LM choose (`>= 30s`).
    pub duration: Option<f64>,
    /// Maximum duration ceiling in seconds (`<= 600.0`).
    pub max_duration: Option<f64>,
    /// Optional BPM override (`0.08..=300.0`).
    pub bpm: Option<f64>,
    /// Optional key / scale override (e.g. `"C major"`, `"F# minor"`).
    pub keyscale: Option<String>,
    /// Optional time signature numerator override (e.g. `"4"`, `"3"`, `"6"`).
    pub timesignature: Option<String>,
    /// Optional user-supplied ABC score (cover mode). Forces `abc = true` and injects score metadata.
    pub score: Option<String>,
    /// Whether to generate (or follow) an ABC musical score before semantic music tokens.
    pub abc: bool,
    /// Whether to generate semantic music tokens and render 48 kHz stereo audio.
    pub music: bool,
    /// Random seed for reproducible LM + DiT synthesis.
    pub seed: u64,
    /// Editable overlap frames per DiT streaming window (`12`, `16`, or `32`).
    pub redo: usize,
    /// Flow-matching ODE solver.
    pub sampler: DitSamplerKind,
    /// Number of DiT ODE steps (`1..=100`; `None` uses the sampler default).
    pub steps: Option<usize>,
    /// Guidance scale (`1.0..=20.0`; `1.0` disables unconditional pass).
    pub cfg_scale: f32,
    /// Stream windows as tokens arrive (`true`) or render the full song in one pass (`false`).
    pub streaming: bool,
    /// Pad every streaming window to 768 frames (`false` uses dynamic window ends).
    pub fixed_window: bool,
    /// Per-stage LM sampling parameters.
    pub sampling: MusicSamplingConfig,
}

impl MusicRequest {
    /// Create a request from a prompt/caption with default ACE-Music options.
    pub fn new(caption: impl Into<String>) -> Self {
        Self {
            caption: caption.into(),
            lyrics: String::new(),
            duration: None,
            max_duration: None,
            bpm: None,
            keyscale: None,
            timesignature: None,
            score: None,
            abc: true,
            music: true,
            seed: 42,
            redo: 16,
            sampler: DitSamplerKind::Midpoint,
            steps: None,
            cfg_scale: 1.0,
            streaming: true,
            fixed_window: false,
            sampling: MusicSamplingConfig::default(),
        }
    }

    /// Validate and normalize request parameters.
    pub fn validate(&self) -> Result<()> {
        let caption = self.caption.trim();
        let lyrics = self.lyrics.trim();
        if caption.is_empty() {
            return Err(MusicError::InvalidRequest("caption cannot be empty".into()));
        }
        if caption
            .chars()
            .chain(lyrics.chars())
            .nth(crate::contract::MAX_PROMPT_CHARS)
            .is_some()
        {
            return Err(MusicError::InvalidRequest(
                "combined caption and lyrics must fit within 4096 characters".into(),
            ));
        }
        if let Some(d) = self.duration
            && (!d.is_finite() || !(0.08..=600.0).contains(&d))
        {
            return Err(MusicError::InvalidRequest(format!(
                "duration must be finite and in [0.08, 600.0], got {d}"
            )));
        }
        if let Some(m) = self.max_duration
            && (!m.is_finite() || !(0.08..=600.0).contains(&m))
        {
            return Err(MusicError::InvalidRequest(format!(
                "max_duration must be finite and in [0.08, 600.0], got {m}"
            )));
        }
        if let Some(bpm) = self.bpm
            && (!bpm.is_finite() || !(0.08..=300.0).contains(&bpm))
        {
            return Err(MusicError::InvalidRequest(format!(
                "bpm must be finite and in [0.08, 300.0], got {bpm}"
            )));
        }
        if !matches!(self.redo, 12 | 16 | 32) {
            return Err(MusicError::InvalidRequest(format!(
                "redo must be 12, 16, or 32, got {}",
                self.redo
            )));
        }
        let steps = self.steps.unwrap_or_else(|| self.sampler.default_steps());
        if !(1..=100).contains(&steps) {
            return Err(MusicError::InvalidRequest(format!(
                "DiT steps must be in [1, 100], got {steps}"
            )));
        }
        if !self.cfg_scale.is_finite() || !(1.0..=20.0).contains(&self.cfg_scale) {
            return Err(MusicError::InvalidRequest(format!(
                "cfg_scale must be in [1.0, 20.0], got {}",
                self.cfg_scale
            )));
        }
        self.sampling.validate()?;
        if let Some(score) = self
            .score
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && crate::contract::completed_abc_prefix(&format!("{score}\n")).is_empty()
        {
            return Err(MusicError::InvalidRequest(
                "the musical score needs a K: header and at least one complete bar".into(),
            ));
        }
        Ok(())
    }
}

/// DiT sampler configuration stored in `dit/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DitSamplerDefaults {
    /// Default step count (50 in config, overridden by solver defaults at runtime).
    pub num_steps: usize,
    /// Guidance scale (`1.0`).
    pub cfg_scale: f32,
    /// Guidance mode (`"apg"` or `"cfg"`).
    pub guidance_mode: String,
    /// Flow-matching time grid shift (`1.0`).
    pub shift: f32,
    /// APG momentum (`-0.75`).
    pub apg_momentum: f32,
    /// APG parallel component weight (`0.0`).
    pub apg_eta: f32,
    /// APG norm clipping threshold (`2.5`).
    pub apg_norm_threshold: f32,
    /// Normalized step fraction where guidance begins (`0.0`).
    pub cfg_interval_start: f32,
    /// Normalized step fraction where guidance ends (`1.0`).
    pub cfg_interval_end: f32,
}

impl Default for DitSamplerDefaults {
    fn default() -> Self {
        Self {
            num_steps: 50,
            cfg_scale: 1.0,
            guidance_mode: "apg".to_string(),
            shift: 1.0,
            apg_momentum: -0.75,
            apg_eta: 0.0,
            apg_norm_threshold: 2.5,
            cfg_interval_start: 0.0,
            cfg_interval_end: 1.0,
        }
    }
}

/// Parsed `dit/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DitConfig {
    /// Audio frames per DiT patch (`1`).
    pub patch_size: i32,
    /// Main 24-layer bidirectional Qwen3.5 backbone configuration.
    pub tower: Qwen3NextConfig,
    /// 24-layer causal Qwen3.5 text encoder configuration (`prompt_encoder` / `lyrics_encoder`).
    pub text_tower: Qwen3NextConfig,
    /// Default sampler and guidance parameters.
    pub sampler: DitSamplerDefaults,
}

impl DitConfig {
    /// Load and parse `dit/config.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut val: serde_json::Value = serde_json::from_str(&raw)?;
        // `tower` omits `model_type` / `layer_types` in `dit/config.json`; normalize it as `qwen3_5_text`
        // so `Qwen3NextConfig::from_config_value` populates standard 3:1 GDN/FullAttention defaults.
        if let Some(tower_obj) = val
            .get_mut("tower")
            .and_then(serde_json::Value::as_object_mut)
        {
            tower_obj
                .entry("model_type")
                .or_insert_with(|| serde_json::Value::String("qwen3_5_text".to_string()));
            tower_obj
                .entry("full_attention_interval")
                .or_insert_with(|| serde_json::Value::Number(4.into()));
            tower_obj
                .entry("attn_output_gate")
                .or_insert_with(|| serde_json::Value::Bool(true));
        }
        let patch_size = val
            .get("patch_size")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(1) as i32;
        let tower_val = val
            .get("tower")
            .ok_or_else(|| MusicError::Config("dit/config.json missing `tower`".into()))?;
        let text_val = val
            .get("text_tower")
            .ok_or_else(|| MusicError::Config("dit/config.json missing `text_tower`".into()))?;
        let tower = Qwen3NextConfig::from_config_value(tower_val)?;
        let text_tower = Qwen3NextConfig::from_config_value(text_val)?;
        let sampler: DitSamplerDefaults = match val.get("sampler") {
            Some(s) => serde_json::from_value(s.clone())?,
            None => DitSamplerDefaults::default(),
        };
        Ok(Self {
            patch_size,
            tower,
            text_tower,
            sampler,
        })
    }
}

/// Parsed `decoder/config.json`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AudioDecoderConfig {
    /// Base channel width (`128`).
    pub width: i32,
    /// Input latent dimension (`128`).
    pub latent_channels: i32,
    /// ISTFT FFT size (`4096`).
    pub fft_size: i32,
    /// ISTFT hop size in samples (`480`).
    pub hop_size: i32,
    /// Stereo audio samples per 25 Hz latent frame (`1920`).
    pub samples_per_latent: usize,
    /// Chunk size in latent frames for bounded-memory decoding (`128`).
    pub chunk_frames: usize,
    /// Overlap in latent frames between adjacent chunks (`32`).
    pub chunk_overlap: usize,
}

impl Default for AudioDecoderConfig {
    fn default() -> Self {
        Self {
            width: 128,
            latent_channels: 128,
            fft_size: 4096,
            hop_size: 480,
            samples_per_latent: 1920,
            chunk_frames: 128,
            chunk_overlap: 32,
        }
    }
}

impl AudioDecoderConfig {
    /// Load and parse `decoder/config.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }
}
