//! `pmetal image` — FLUX.1 text-to-image and image-to-image generation.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

fn default_model() -> String {
    "black-forest-labs/FLUX.1-schnell".to_string()
}

fn default_output() -> String {
    "./output.png".to_string()
}

fn default_strength() -> f32 {
    0.65
}

fn default_width() -> u32 {
    1024
}

fn default_height() -> u32 {
    1024
}

fn default_steps() -> usize {
    4
}

fn default_guidance_scale() -> f32 {
    3.5
}

fn default_seed() -> u64 {
    42
}

fn default_quant() -> String {
    "q4".to_string()
}

/// Spec for `pmetal image`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Image", subcommand = "image")]
#[serde(rename_all = "snake_case")]
pub struct ImageSpec {
    #[job(
        label = "Model",
        group = "Model",
        argv = "--model",
        kind = "model_picker",
        accepts = "image_gen",
        widget = "model_file_or_dir",
        default = "black-forest-labs/FLUX.1-schnell",
        always,
        help = "Hugging Face repo ID or local FLUX.1 Diffusers/GGUF bundle path",
        required
    )]
    #[serde(default = "default_model")]
    pub model: String,

    #[job(
        label = "Prompt",
        group = "Prompt",
        argv = "--prompt",
        widget = "textarea",
        help = "Text prompt describing the generated or edited image",
        required
    )]
    #[serde(default)]
    pub prompt: String,

    #[job(
        label = "Output Image",
        group = "Output",
        argv = "--output",
        kind = "path",
        default = "./output.png",
        always,
        help = "Destination image file (PNG, JPEG, or WebP)",
        required
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Input Image",
        group = "Editing",
        argv = "--input",
        kind = "path",
        widget = "image_file",
        help = "Optional source image for image-to-image editing"
    )]
    #[serde(default)]
    pub input: Option<String>,

    #[job(
        label = "Edit Strength",
        group = "Editing",
        argv = "--strength",
        min = 0.01,
        max = 1.0,
        default_float = 0.65,
        visible_when = "input != ''",
        help = "Img2img denoising strength in (0, 1] when Input Image is set"
    )]
    #[serde(default = "default_strength")]
    pub strength: f32,

    #[job(
        label = "Width",
        group = "Dimensions",
        argv = "--width",
        min = 64,
        max = 4096,
        default_int = 1024,
        help = "Output width in pixels (positive multiple of 16)"
    )]
    #[serde(default = "default_width")]
    pub width: u32,

    #[job(
        label = "Height",
        group = "Dimensions",
        argv = "--height",
        min = 64,
        max = 4096,
        default_int = 1024,
        help = "Output height in pixels (positive multiple of 16)"
    )]
    #[serde(default = "default_height")]
    pub height: u32,

    #[job(
        label = "Steps",
        group = "Diffusion",
        argv = "--steps",
        min = 1,
        max = 150,
        default_int = 4,
        help = "Flow-matching steps (4 for FLUX.1-schnell, 20-28 for FLUX.1-dev)"
    )]
    #[serde(default = "default_steps")]
    pub steps: usize,

    #[job(
        label = "Guidance Scale",
        group = "Diffusion",
        argv = "--guidance-scale",
        min = 0.0,
        max = 20.0,
        default_float = 3.5,
        visible_when = "model.supports_guidance_embeds",
        help = "Embedded guidance scale (used by FLUX.1-dev and guidance-distilled checkpoints)"
    )]
    #[serde(default = "default_guidance_scale")]
    pub guidance_scale: f32,

    #[job(
        label = "Seed",
        group = "Diffusion",
        argv = "--seed",
        default_int = 42,
        help = "Deterministic RNG seed"
    )]
    #[serde(default = "default_seed")]
    pub seed: u64,

    #[job(
        label = "Quantization",
        group = "Memory",
        argv = "--quant",
        kind = "enum",
        enum_options = ["none", "q8", "q4", "mxfp4", "nvfp4"],
        default = "q4",
        help = "Weight quantization for transformer blocks"
    )]
    #[serde(default = "default_quant")]
    pub quant: String,

    #[job(
        label = "LoRA Adapters",
        group = "Adapters",
        argv = "--lora",
        kind = "path",
        repeat,
        help = "Optional Kohya/Diffusers .safetensors LoRA files (PATH or PATH:SCALE)"
    )]
    #[serde(default)]
    pub lora: Vec<String>,

    #[job(
        label = "Transformer GGUF",
        group = "Memory",
        argv = "--transformer-gguf",
        kind = "path",
        help = "Optional GGUF transformer override inside a Diffusers FLUX.1 bundle"
    )]
    #[serde(default)]
    pub transformer_gguf: Option<String>,
}

impl Default for ImageSpec {
    fn default() -> Self {
        Self {
            model: default_model(),
            prompt: String::new(),
            output: default_output(),
            input: None,
            strength: default_strength(),
            width: default_width(),
            height: default_height(),
            steps: default_steps(),
            guidance_scale: default_guidance_scale(),
            seed: default_seed(),
            quant: default_quant(),
            lora: Vec::new(),
            transformer_gguf: None,
        }
    }
}

impl ImageSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let mut errs = self.validate_descriptors();
        for opt in [&mut self.input, &mut self.transformer_gguf] {
            if opt.as_deref().is_some_and(|s| s.trim().is_empty()) {
                *opt = None;
            }
        }
        self.lora.retain(|s| !s.trim().is_empty());
        if !self.width.is_multiple_of(16) || !self.height.is_multiple_of(16) {
            errs.push(FieldError::new(
                "width",
                "width and height must be multiples of 16",
            ));
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_and_grid_validation() {
        let errs = ImageSpec::default().validate_descriptors();
        let fields: Vec<_> = errs.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["prompt"]);

        let mut bad = ImageSpec {
            prompt: "a mountain lake at sunrise".into(),
            width: 500,
            ..Default::default()
        };
        assert!(bad.normalize().is_err());

        let mut ok = ImageSpec {
            prompt: "a mountain lake at sunrise".into(),
            ..Default::default()
        };
        assert!(ok.normalize().is_ok());
    }
}
