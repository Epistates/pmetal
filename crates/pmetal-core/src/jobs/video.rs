//! `pmetal video` — native video generation with Wan2.2 / Wan2.1 pipelines.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

fn default_model() -> String {
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_string()
}

fn default_output() -> String {
    "./video.mp4".to_string()
}

fn default_negative_prompt() -> String {
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走".to_string()
}

fn default_width() -> u32 {
    832
}

fn default_height() -> u32 {
    480
}

fn default_num_frames() -> usize {
    49
}

fn default_fps() -> f32 {
    24.0
}

fn default_steps() -> usize {
    30
}

fn default_guidance_scale() -> f32 {
    5.0
}

fn default_precision() -> String {
    "q4".to_string()
}

fn default_scheduler() -> String {
    "auto".to_string()
}

fn default_max_seq_len() -> usize {
    512
}

fn default_seed() -> u64 {
    42
}

fn default_video_codec() -> String {
    "libx264".to_string()
}

fn default_video_crf() -> u8 {
    18
}

/// Spec for `pmetal video`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Video", subcommand = "video")]
#[serde(rename_all = "snake_case")]
pub struct VideoSpec {
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "video",
        default = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        always,
        help = "Hugging Face repo ID or local Diffusers Wan2.2/Wan2.1/LTX-Video bundle directory",
        required
    )]
    #[serde(default = "default_model")]
    pub model: String,

    #[job(
        label = "Prompt",
        group = "Prompt",
        argv = "--prompt",
        widget = "textarea",
        help = "Text prompt describing scene, subject, motion, and lighting",
        required
    )]
    #[serde(default)]
    pub prompt: String,

    #[job(
        label = "Negative Prompt",
        group = "Prompt",
        argv = "--negative-prompt",
        widget = "textarea",
        default = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
        help = "Negative prompt for classifier-free guidance (used when --guidance-scale > 1.0)"
    )]
    #[serde(default = "default_negative_prompt")]
    pub negative_prompt: String,

    #[job(
        label = "Input Image",
        group = "Conditioning",
        argv = "--image",
        kind = "path",
        widget = "image_file",
        visible_when = "model.supports_image_cond",
        help = "Optional first-frame conditioning image (TI2V-5B / I2V-A14B / LTX)"
    )]
    #[serde(default)]
    pub image: Option<String>,

    #[job(
        label = "Last Image",
        group = "Conditioning",
        argv = "--last-image",
        kind = "path",
        widget = "image_file",
        visible_when = "model.supports_last_image",
        help = "Optional final-frame conditioning image (I2V-A14B / Wan2.1 interpolation)"
    )]
    #[serde(default)]
    pub last_image: Option<String>,

    #[job(
        label = "Output Video",
        group = "Output",
        argv = "--output",
        kind = "path",
        default = "./video.mp4",
        always,
        help = "Destination video (.mp4/.mov/.mkv/.webm) or animated .gif file",
        required
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Width",
        group = "Dimensions",
        argv = "--width",
        min = 64,
        max = 2048,
        default_int = 832,
        help = "Output video width in pixels (multiple of 32 for TI2V-5B, 16 for A14B)"
    )]
    #[serde(default = "default_width")]
    pub width: u32,

    #[job(
        label = "Height",
        group = "Dimensions",
        argv = "--height",
        min = 64,
        max = 2048,
        default_int = 480,
        help = "Output video height in pixels (multiple of 32 for TI2V-5B, 16 for A14B)"
    )]
    #[serde(default = "default_height")]
    pub height: u32,

    #[job(
        label = "Frames",
        group = "Dimensions",
        argv = "--num-frames",
        min = 1,
        max = 481,
        default_int = 49,
        help = "Target output frame count (snaps to 1 + 4k, e.g. 17, 49, 81)"
    )]
    #[serde(default = "default_num_frames")]
    pub num_frames: usize,

    #[job(
        label = "FPS",
        group = "Dimensions",
        argv = "--fps",
        min = 1.0,
        max = 120.0,
        default_float = 24.0,
        help = "Output frame rate (24.0 for TI2V-5B, 16.0 for A14B)"
    )]
    #[serde(default = "default_fps")]
    pub fps: f32,

    #[job(
        label = "Steps",
        group = "Diffusion",
        argv = "--steps",
        min = 1,
        max = 150,
        default_int = 30,
        help = "Number of denoising steps"
    )]
    #[serde(default = "default_steps")]
    pub steps: usize,

    #[job(
        label = "Guidance Scale",
        group = "Diffusion",
        argv = "--guidance-scale",
        min = 1.0,
        max = 20.0,
        default_float = 5.0,
        help = "Classifier-free guidance scale (1.0 disables unconditional pass)"
    )]
    #[serde(default = "default_guidance_scale")]
    pub guidance_scale: f32,

    #[job(
        label = "Guidance Scale 2",
        group = "Diffusion",
        argv = "--guidance-scale-2",
        min = 1.0,
        max = 20.0,
        visible_when = "model.dual_guidance",
        help = "Optional low-noise expert CFG scale for dual-expert A14B models"
    )]
    #[serde(default)]
    pub guidance_scale_2: Option<f32>,

    #[job(
        label = "Precision",
        group = "Memory",
        argv = "--precision",
        kind = "enum",
        enum_options = ["q4", "q8", "bf16", "mxfp4", "nvfp4"],
        default = "q4",
        help = "On-load quantization for UMT5 and DiT weights"
    )]
    #[serde(default = "default_precision")]
    pub precision: String,

    #[job(
        label = "Scheduler",
        group = "Diffusion",
        argv = "--scheduler",
        kind = "enum",
        enum_options = ["auto", "unipc", "euler"],
        default = "auto",
        help = "Flow-matching ODE solver (auto, unipc, euler)"
    )]
    #[serde(default = "default_scheduler")]
    pub scheduler: String,

    #[job(
        label = "Flow Shift",
        group = "Diffusion",
        argv = "--flow-shift",
        min = 0.1,
        max = 20.0,
        help = "Optional flow-matching time shift override (defaults to bundle scheduler_config.json)"
    )]
    #[serde(default)]
    pub flow_shift: Option<f32>,

    #[job(
        label = "Resident Pipeline",
        group = "Memory",
        argv = "--no-staged",
        flag,
        help = "Keep UMT5, transformer(s), and VAE resident instead of staging each stage"
    )]
    #[serde(default)]
    pub no_staged: bool,

    #[job(
        label = "VAE Tiling",
        group = "Memory",
        argv = "--vae-tiling",
        flag,
        help = "Tile spatial VAE decoding to reduce peak memory on high resolutions"
    )]
    #[serde(default)]
    pub vae_tiling: bool,

    #[job(
        label = "Max Text Tokens",
        group = "Prompt",
        argv = "--max-sequence-length",
        min = 16,
        max = 512,
        default_int = 512,
        help = "Maximum UMT5 sequence length (up to 512)"
    )]
    #[serde(default = "default_max_seq_len")]
    pub max_sequence_length: usize,

    #[job(
        label = "Seed",
        group = "Diffusion",
        argv = "--seed",
        default_int = 42,
        help = "Random seed for initial latent noise"
    )]
    #[serde(default = "default_seed")]
    pub seed: u64,

    #[job(
        label = "Video Codec",
        group = "Output",
        argv = "--video-codec",
        kind = "enum",
        enum_options = ["libx264", "libx265", "h264_videotoolbox", "hevc_videotoolbox", "libvpx-vp9", "prores_ks"],
        default = "libx264",
        help = "FFmpeg video codec used when writing containers"
    )]
    #[serde(default = "default_video_codec")]
    pub video_codec: String,

    #[job(
        label = "Video CRF",
        group = "Output",
        argv = "--video-crf",
        min = 0,
        max = 51,
        default_int = 18,
        help = "Video quality CRF (0..=51; lower is higher quality)"
    )]
    #[serde(default = "default_video_crf")]
    pub video_crf: u8,
}

impl Default for VideoSpec {
    fn default() -> Self {
        Self {
            model: default_model(),
            prompt: String::new(),
            negative_prompt: default_negative_prompt(),
            image: None,
            last_image: None,
            output: default_output(),
            width: default_width(),
            height: default_height(),
            num_frames: default_num_frames(),
            fps: default_fps(),
            steps: default_steps(),
            guidance_scale: default_guidance_scale(),
            guidance_scale_2: None,
            precision: default_precision(),
            scheduler: default_scheduler(),
            flow_shift: None,
            no_staged: false,
            vae_tiling: false,
            max_sequence_length: default_max_seq_len(),
            seed: default_seed(),
            video_codec: default_video_codec(),
            video_crf: default_video_crf(),
        }
    }
}

impl VideoSpec {
    /// Validate and normalize cross-field invariants.
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        for opt in [&mut self.image, &mut self.last_image] {
            if opt.as_deref().is_some_and(|s| s.trim().is_empty()) {
                *opt = None;
            }
        }
        if !self.width.is_multiple_of(16) || !self.height.is_multiple_of(16) {
            errs.push(FieldError::new(
                "width",
                "width and height must be multiples of 16 (32 for TI2V-5B)",
            ));
        }
        if self.last_image.is_some() && self.image.is_none() {
            errs.push(FieldError::new(
                "last_image",
                "--last-image requires --image for first-last frame conditioning",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_and_cross_field_checks() {
        let errs = VideoSpec::default().validate_descriptors();
        let fields: Vec<_> = errs.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["prompt"]);

        let mut bad_last = VideoSpec {
            prompt: "a drifting paper lantern".into(),
            last_image: Some("end.png".into()),
            ..Default::default()
        };
        assert!(bad_last.normalize().is_err());

        let mut ok = VideoSpec {
            prompt: "a drifting paper lantern".into(),
            ..Default::default()
        };
        assert!(ok.normalize().is_ok());
    }
}
