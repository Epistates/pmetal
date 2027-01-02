//! `pmetal upscale` — image super-resolution and enhancement with Kandinsky ImageSR 2.0.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

fn default_model() -> String {
    "kandinskylab/Kandinsky-ImageSR-2.0".to_string()
}

fn default_upscale_factor() -> u32 {
    4
}

fn default_quant() -> String {
    "none".to_string()
}

fn default_color_fix() -> String {
    "none".to_string()
}

fn default_bit_depth() -> u8 {
    8
}

fn default_quality() -> u8 {
    92
}

fn default_recursive() -> u32 {
    1
}

fn default_video_codec() -> String {
    "libx264".to_string()
}

fn default_video_crf() -> u8 {
    18
}

/// Spec for `pmetal upscale`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Upscale", subcommand = "upscale")]
#[serde(rename_all = "snake_case")]
pub struct UpscaleSpec {
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "image_sr",
        default = "kandinskylab/Kandinsky-ImageSR-2.0",
        always,
        help = "Hugging Face repo ID or local Kandinsky ImageSR bundle directory",
        required
    )]
    #[serde(default = "default_model")]
    pub model: String,

    #[job(
        label = "Input",
        group = "Input",
        argv = "--input",
        kind = "path",
        widget = "image_file",
        help = "Input image (PNG, JPEG, WebP, TIFF), GIF, video (MP4/MOV/MKV/WebM/AVI), or directory of media files",
        required
    )]
    #[serde(default)]
    pub input: String,

    #[job(
        label = "Output",
        group = "Output",
        argv = "--output",
        kind = "path",
        help = "Output file (image, GIF, or video) or output directory (when input is a directory)",
        required
    )]
    #[serde(default)]
    pub output: String,

    #[job(
        label = "Upscale Factor",
        group = "Scale",
        argv = "--upscale-factor",
        min = 1,
        max = 4,
        default_int = 4,
        help = "Output upscale factor per pass: 1 (native enhancement), 2, or 4"
    )]
    #[serde(default = "default_upscale_factor")]
    pub upscale_factor: u32,

    #[job(
        label = "Recursive Passes",
        group = "Scale",
        argv = "--recursive",
        min = 1,
        max = 16,
        default_int = 1,
        help = "Number of recursive passes feeding output back into input (e.g. factor 2 with recursive 2 = 4x total)"
    )]
    #[serde(default = "default_recursive")]
    pub recursive: u32,

    #[job(
        label = "Creativity",
        group = "Sampling",
        argv = "--creativity",
        min = 0,
        max = 8,
        help = "Calibrated creativity level (0..=8; mutually exclusive with --one-step-t)"
    )]
    #[serde(default)]
    pub creativity: Option<u8>,

    #[job(
        label = "One-Step t",
        group = "Sampling",
        argv = "--one-step-t",
        min = 0.001,
        max = 0.999,
        help = "Explicit flow timestep in (0, 1) (mutually exclusive with --creativity)"
    )]
    #[serde(default)]
    pub one_step_t: Option<f32>,

    #[job(
        label = "Tile Overlap",
        group = "Tiling",
        argv = "--overlap",
        min = 0.0,
        max = 0.95,
        help = "Low-resolution tile overlap fraction in [0, 1) (defaults to bundle setting, 0.25)"
    )]
    #[serde(default)]
    pub overlap: Option<f32>,

    #[job(
        label = "Quantization",
        group = "Quantization",
        argv = "--quant",
        kind = "enum",
        enum_options = ["none", "q8", "q4", "mxfp4", "nvfp4"],
        default = "none",
        help = "Transformer block quantization: none (BF16), q8, q4, mxfp4, or nvfp4"
    )]
    #[serde(default = "default_quant")]
    pub quant: String,

    #[job(
        label = "Color Fix",
        group = "Post-Process",
        argv = "--color-fix",
        kind = "enum",
        enum_options = ["none", "adain", "wavelet"],
        default = "none",
        help = "Post-upscale tone matching against the bicubic input: none, adain, or wavelet"
    )]
    #[serde(default = "default_color_fix")]
    pub color_fix: String,

    #[job(
        label = "Bit Depth",
        group = "Output",
        argv = "--bit-depth",
        min = 8,
        max = 16,
        default_int = 8,
        help = "Output bit depth per channel (8 or 16 for PNG/TIFF)"
    )]
    #[serde(default = "default_bit_depth")]
    pub bit_depth: u8,

    #[job(
        label = "Quality",
        group = "Output",
        argv = "--quality",
        min = 1,
        max = 100,
        default_int = 92,
        help = "JPEG encoder quality (1..=100)"
    )]
    #[serde(default = "default_quality")]
    pub quality: u8,

    #[job(
        label = "Target Width",
        group = "Scale",
        argv = "--target-width",
        min = 1,
        max = 65536,
        help = "Optional exact output width (auto-resizes via Lanczos3; preserves aspect when height omitted)"
    )]
    #[serde(default)]
    pub target_width: Option<u32>,

    #[job(
        label = "Target Height",
        group = "Scale",
        argv = "--target-height",
        min = 1,
        max = 65536,
        help = "Optional exact output height (auto-resizes via Lanczos3; preserves aspect when width omitted)"
    )]
    #[serde(default)]
    pub target_height: Option<u32>,

    #[job(
        label = "Staged Execution",
        group = "Memory",
        argv = "--staged",
        flag,
        help = "Run VAE encode for all tiles -> DiT -> VAE decode to reduce peak VRAM"
    )]
    #[serde(default)]
    pub staged: bool,

    #[job(
        label = "Tiled VAE",
        group = "Memory",
        argv = "--vae-tiling",
        flag,
        help = "Enable tiled VAE encoding/decoding inside each pixel tile"
    )]
    #[serde(default)]
    pub vae_tiling: bool,

    #[job(
        label = "VAE Tile Size",
        group = "Memory",
        argv = "--vae-tile-size",
        min = 64,
        max = 4096,
        visible_when = "vae_tiling == true",
        help = "Pixel tile size used when --vae-tiling is enabled (default: 512)"
    )]
    #[serde(default)]
    pub vae_tile_size: Option<usize>,

    #[job(
        label = "LoRA Adapters",
        group = "Adapters",
        argv = "--lora",
        repeat,
        help = "LoRA adapter .safetensors path, optionally suffixed with :SCALE (e.g. style.safetensors:0.8)"
    )]
    #[serde(default)]
    pub lora: Vec<String>,

    #[job(
        label = "Transformer GGUF",
        group = "Quantization",
        argv = "--transformer-gguf",
        kind = "path",
        help = "Optional GGUF transformer file overriding transformer/*.safetensors"
    )]
    #[serde(default)]
    pub transformer_gguf: Option<String>,

    #[job(
        label = "Save Quantized Bundle",
        group = "Quantization",
        argv = "--save-quantized",
        kind = "path",
        help = "Persist loaded (and quantized/LoRA-merged) bundle directory for instant warm reloads"
    )]
    #[serde(default)]
    pub save_quantized: Option<String>,

    #[job(
        label = "Profile Stages",
        group = "Diagnostics",
        argv = "--profile",
        flag,
        help = "Synchronize stages and print VAE encode, DiT, VAE decode, and CPU wall times"
    )]
    #[serde(default)]
    pub profile: bool,

    #[job(
        label = "Video Codec",
        group = "Video",
        argv = "--video-codec",
        kind = "enum",
        enum_options = ["libx264", "libx265", "h264_videotoolbox", "hevc_videotoolbox", "libvpx-vp9", "prores_ks"],
        default = "libx264",
        help = "Output video codec passed to ffmpeg when writing video files"
    )]
    #[serde(default = "default_video_codec")]
    pub video_codec: String,

    #[job(
        label = "Video CRF",
        group = "Video",
        argv = "--video-crf",
        min = 0,
        max = 51,
        default_int = 18,
        help = "Video quality CRF (0..=51; lower is higher quality)"
    )]
    #[serde(default = "default_video_crf")]
    pub video_crf: u8,

    #[job(
        label = "Output FPS",
        group = "Video",
        argv = "--fps",
        min = 0.1,
        max = 240.0,
        help = "Optional frame rate override when upscaling GIF or video files"
    )]
    #[serde(default)]
    pub fps: Option<f32>,

    #[job(
        label = "Max Frames",
        group = "Video",
        argv = "--max-frames",
        min = 1,
        max = 1000000,
        help = "Optional cap on the number of frames processed for GIF/video inputs"
    )]
    #[serde(default)]
    pub max_frames: Option<usize>,

    #[job(
        label = "Strip Audio",
        group = "Video",
        argv = "--no-audio",
        flag,
        help = "Do not copy the source audio stream into output video files"
    )]
    #[serde(default)]
    pub no_audio: bool,
}

impl Default for UpscaleSpec {
    fn default() -> Self {
        Self {
            model: default_model(),
            input: String::new(),
            output: String::new(),
            upscale_factor: default_upscale_factor(),
            recursive: default_recursive(),
            creativity: None,
            one_step_t: None,
            overlap: None,
            quant: default_quant(),
            color_fix: default_color_fix(),
            bit_depth: default_bit_depth(),
            quality: default_quality(),
            target_width: None,
            target_height: None,
            staged: false,
            vae_tiling: false,
            vae_tile_size: None,
            lora: Vec::new(),
            transformer_gguf: None,
            save_quantized: None,
            profile: false,
            video_codec: default_video_codec(),
            video_crf: default_video_crf(),
            fps: None,
            max_frames: None,
            no_audio: false,
        }
    }
}

impl UpscaleSpec {
    /// Validate and normalize cross-field invariants.
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        for opt in [&mut self.transformer_gguf, &mut self.save_quantized] {
            if opt.as_deref().is_some_and(|s| s.trim().is_empty()) {
                *opt = None;
            }
        }
        self.lora.retain(|s| !s.trim().is_empty());

        if !matches!(self.upscale_factor, 1 | 2 | 4) {
            errs.push(FieldError::new(
                "upscale_factor",
                "upscale_factor must be 1, 2, or 4",
            ));
        }
        if !(1..=16).contains(&self.recursive) {
            errs.push(FieldError::new(
                "recursive",
                "recursive must be between 1 and 16",
            ));
        }
        if !matches!(self.bit_depth, 8 | 16) {
            errs.push(FieldError::new("bit_depth", "bit_depth must be 8 or 16"));
        }
        if self.creativity.is_some() && self.one_step_t.is_some() {
            errs.push(FieldError::new(
                "creativity",
                "--creativity and --one-step-t are mutually exclusive",
            ));
        }
        if let Some(t) = self.one_step_t
            && !(0.0 < t && t < 1.0)
        {
            errs.push(FieldError::new(
                "one_step_t",
                "--one-step-t must lie strictly inside (0, 1)",
            ));
        }
        if let Some(ov) = self.overlap
            && !(0.0..1.0).contains(&ov)
        {
            errs.push(FieldError::new("overlap", "--overlap must lie in [0, 1)"));
        }
        if self.vae_tile_size.is_some() && !self.vae_tiling {
            errs.push(FieldError::new(
                "vae_tile_size",
                "--vae-tile-size requires --vae-tiling",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_fields_and_cross_field_checks() {
        let errs = UpscaleSpec::default().validate_descriptors();
        let fields: Vec<_> = errs.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["input", "output"]);

        let mut conflict = UpscaleSpec {
            input: "a.png".into(),
            output: "b.png".into(),
            creativity: Some(4),
            one_step_t: Some(0.05),
            ..Default::default()
        };
        assert!(conflict.normalize().is_err());

        let mut ok = UpscaleSpec {
            input: "a.png".into(),
            output: "b.png".into(),
            recursive: 2,
            ..Default::default()
        };
        assert!(ok.normalize().is_ok());

        let mut bad_rec = UpscaleSpec {
            input: "a.png".into(),
            output: "b.png".into(),
            recursive: 0,
            ..Default::default()
        };
        assert!(bad_rec.normalize().is_err());
    }
}
