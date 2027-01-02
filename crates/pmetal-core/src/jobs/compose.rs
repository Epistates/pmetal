//! `pmetal compose` — text-to-song music generation with ACE-Music-V1-Flash.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

fn default_model() -> String {
    "ACE-Music/ACE-Music-V1-Flash".to_string()
}

fn default_output() -> String {
    "./music.wav".to_string()
}

fn default_seed() -> u64 {
    42
}

fn default_precision() -> String {
    "4bit".to_string()
}

fn default_sampler() -> String {
    "midpoint".to_string()
}

fn default_redo() -> usize {
    16
}

fn default_cfg_scale() -> f32 {
    1.0
}

/// Spec for `pmetal compose`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Compose", subcommand = "compose")]
#[serde(rename_all = "snake_case")]
pub struct ComposeSpec {
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "music",
        default = "ACE-Music/ACE-Music-V1-Flash",
        always,
        help = "Hugging Face repo ID or local ACE-Music bundle directory",
        required
    )]
    #[serde(default = "default_model")]
    pub model: String,

    #[job(
        label = "Caption",
        group = "Composition",
        argv = "--caption",
        widget = "textarea",
        help = "Musical style, instrumentation, genre, vocals, and mood description",
        required
    )]
    #[serde(default)]
    pub caption: String,

    #[job(
        label = "Lyrics",
        group = "Composition",
        argv = "--lyrics",
        widget = "textarea",
        help = "Song lyrics with section tags (e.g. [Verse] ...); blank produces instrumental"
    )]
    #[serde(default)]
    pub lyrics: String,

    #[job(
        label = "Output WAV",
        group = "Output",
        argv = "--output",
        kind = "path",
        default = "./music.wav",
        always,
        help = "Destination 48 kHz stereo 16-bit WAV file",
        required
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Duration",
        group = "Structure",
        argv = "--duration",
        min = 0.08,
        max = 600.0,
        help = "Target song duration in seconds (0.08..=600.0); omit to let the LM choose"
    )]
    #[serde(default)]
    pub duration: Option<f64>,

    #[job(
        label = "Max Duration",
        group = "Structure",
        argv = "--max-duration",
        min = 0.08,
        max = 600.0,
        help = "Maximum duration ceiling in seconds (<= 600.0)"
    )]
    #[serde(default)]
    pub max_duration: Option<f64>,

    #[job(
        label = "BPM",
        group = "Structure",
        argv = "--bpm",
        min = 0.08,
        max = 300.0,
        help = "Optional tempo override in beats per minute"
    )]
    #[serde(default)]
    pub bpm: Option<f64>,

    #[job(
        label = "Key / Scale",
        group = "Structure",
        argv = "--keyscale",
        help = "Optional key and scale override (e.g. 'C major', 'F# minor')"
    )]
    #[serde(default)]
    pub keyscale: Option<String>,

    #[job(
        label = "Time Signature",
        group = "Structure",
        argv = "--timesignature",
        help = "Optional time signature numerator override (e.g. '4', '3', '6')"
    )]
    #[serde(default)]
    pub timesignature: Option<String>,

    #[job(
        label = "ABC Score",
        group = "Structure",
        argv = "--score",
        help = "Optional ABC score text or path to an .abc file (cover mode)"
    )]
    #[serde(default)]
    pub score: Option<String>,

    #[job(
        label = "Skip ABC Score",
        group = "Pipeline",
        argv = "--no-abc",
        flag,
        help = "Skip intermediate ABC musical score generation in the LM"
    )]
    #[serde(default)]
    pub no_abc: bool,

    #[job(
        label = "Plan Only",
        group = "Pipeline",
        argv = "--no-music",
        flag,
        help = "Stop after YAML plan and ABC score generation without rendering audio"
    )]
    #[serde(default)]
    pub no_music: bool,

    #[job(
        label = "Seed",
        group = "Generation",
        argv = "--seed",
        default_int = 42,
        help = "Random seed for reproducible LM and DiT synthesis"
    )]
    #[serde(default = "default_seed")]
    pub seed: u64,

    #[job(
        label = "Precision",
        group = "Model",
        argv = "--precision",
        kind = "enum",
        enum_options = ["4bit", "8bit", "bf16"],
        default = "4bit",
        always,
        help = "Weight precision for the ACE-Music LM and DiT text encoders"
    )]
    #[serde(default = "default_precision")]
    pub precision: String,

    #[job(
        label = "Loop Depth",
        group = "Model",
        argv = "--loop-depth",
        min = 1,
        max = 3,
        help = "Looped LM depth (1, 2, or 3; defaults to bundle loop/config.json)"
    )]
    #[serde(default)]
    pub loop_depth: Option<usize>,

    #[job(
        label = "Disable Drafter",
        group = "Pipeline",
        argv = "--no-drafter",
        flag,
        help = "Disable Qwen3DSpark speculative decoding in the LM"
    )]
    #[serde(default)]
    pub no_drafter: bool,

    #[job(
        label = "DiT Sampler",
        group = "Diffusion",
        argv = "--sampler",
        kind = "enum",
        enum_options = ["midpoint", "ab3", "euler"],
        default = "midpoint",
        always,
        visible_when = "no_music == false",
        help = "Flow-matching ODE solver for the DiT"
    )]
    #[serde(default = "default_sampler")]
    pub sampler: String,

    #[job(
        label = "DiT Steps",
        group = "Diffusion",
        argv = "--steps",
        min = 1,
        max = 100,
        visible_when = "no_music == false",
        help = "DiT ODE step count (1..=100; defaults to solver default: 16 midpoint, 15 ab3, 50 euler)"
    )]
    #[serde(default)]
    pub steps: Option<usize>,

    #[job(
        label = "Redo Frames",
        group = "Diffusion",
        argv = "--redo",
        min = 12,
        max = 32,
        default_int = 16,
        visible_when = "no_music == false",
        help = "Overlap crossfade frames per streaming DiT window (12, 16, or 32)"
    )]
    #[serde(default = "default_redo")]
    pub redo: usize,

    #[job(
        label = "CFG Scale",
        group = "Diffusion",
        argv = "--cfg-scale",
        min = 1.0,
        max = 20.0,
        default_float = 1.0,
        visible_when = "no_music == false",
        help = "Guidance scale (1.0 disables unconditional pass; >1.0 enables APG/CFG)"
    )]
    #[serde(default = "default_cfg_scale")]
    pub cfg_scale: f32,

    #[job(
        label = "Full Context",
        group = "Diffusion",
        argv = "--full-context",
        flag,
        visible_when = "no_music == false",
        help = "Synthesize the full song in one DiT pass instead of streaming 768-frame windows"
    )]
    #[serde(default)]
    pub full_context: bool,

    #[job(
        label = "Fixed Window",
        group = "Diffusion",
        argv = "--fixed-window",
        flag,
        visible_when = "no_music == false",
        help = "Pad every streaming DiT window to 768 frames"
    )]
    #[serde(default)]
    pub fixed_window: bool,

    #[job(
        label = "Resident Encoders",
        group = "Memory",
        argv = "--resident-text-encoders",
        flag,
        help = "Keep DiT prompt/lyrics text encoders resident in memory instead of loading on demand"
    )]
    #[serde(default)]
    pub resident_text_encoders: bool,

    #[job(
        label = "Staged Execution",
        group = "Memory",
        argv = "--staged",
        flag,
        help = "Unload LM before loading DiT and unload DiT before loading the audio decoder"
    )]
    #[serde(default)]
    pub staged: bool,

    #[job(
        label = "Decoder FP32",
        group = "Memory",
        argv = "--decoder-fp32",
        flag,
        help = "Run the 48 kHz spectral audio decoder in FP32 instead of FP16"
    )]
    #[serde(default)]
    pub decoder_fp32: bool,
}

impl Default for ComposeSpec {
    fn default() -> Self {
        Self {
            model: default_model(),
            caption: String::new(),
            lyrics: String::new(),
            output: default_output(),
            duration: None,
            max_duration: None,
            bpm: None,
            keyscale: None,
            timesignature: None,
            score: None,
            no_abc: false,
            no_music: false,
            seed: default_seed(),
            precision: default_precision(),
            loop_depth: None,
            no_drafter: false,
            sampler: default_sampler(),
            steps: None,
            redo: default_redo(),
            cfg_scale: default_cfg_scale(),
            full_context: false,
            fixed_window: false,
            resident_text_encoders: false,
            staged: false,
            decoder_fp32: false,
        }
    }
}

impl ComposeSpec {
    /// Validate and normalize cross-field invariants.
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        for opt in [&mut self.keyscale, &mut self.timesignature, &mut self.score] {
            if opt.as_deref().is_some_and(|s| s.trim().is_empty()) {
                *opt = None;
            }
        }
        if self.caption.trim().len() + self.lyrics.trim().len() > 4096 {
            errs.push(FieldError::new(
                "caption",
                "combined caption and lyrics must fit within 4096 characters",
            ));
        }
        if !matches!(self.redo, 12 | 16 | 32) {
            errs.push(FieldError::new("redo", "redo must be 12, 16, or 32"));
        }
        if let (Some(dur), Some(max_dur)) = (self.duration, self.max_duration)
            && dur > max_dur
        {
            errs.push(FieldError::new(
                "duration",
                "--duration cannot exceed --max-duration",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_fields_and_redo_checks() {
        let errs = ComposeSpec::default().validate_descriptors();
        let fields: Vec<_> = errs.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["caption"]);

        let mut bad_redo = ComposeSpec {
            caption: "upbeat indie pop".into(),
            redo: 20,
            ..Default::default()
        };
        assert!(bad_redo.normalize().is_err());

        let mut ok = ComposeSpec {
            caption: "upbeat indie pop".into(),
            ..Default::default()
        };
        assert!(ok.normalize().is_ok());
    }
}
