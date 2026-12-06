//! Clap argument struct for `pmetal upscale`.

use clap::Args;

fn parse_upscale_factor(s: &str) -> std::result::Result<u32, String> {
    match s.parse::<u32>() {
        Ok(v @ (1 | 2 | 4)) => Ok(v),
        _ => Err(format!("invalid upscale factor '{s}'; expected 1, 2, or 4")),
    }
}

/// Super-resolve or enhance an image with Kandinsky ImageSR 2.0.
#[derive(Args, Debug)]
pub struct UpscaleArgs {
    /// Hugging Face repo ID or local Kandinsky ImageSR bundle directory
    #[arg(
        short,
        long = "model",
        default_value = "kandinskylab/Kandinsky-ImageSR-2.0"
    )]
    pub model: String,

    /// Input image path (PNG, JPEG, WebP, TIFF, etc.)
    #[arg(short, long = "input")]
    pub input: String,

    /// Output image path
    #[arg(short, long = "output")]
    pub output: String,

    /// Upscale factor: 1 (native enhancement), 2, or 4
    #[arg(long = "upscale-factor", default_value_t = 4, value_parser = parse_upscale_factor)]
    pub upscale_factor: u32,

    /// Calibrated creativity level (0..=8; mutually exclusive with --one-step-t)
    #[arg(long = "creativity", value_parser = clap::value_parser!(u8).range(0..=8), conflicts_with = "one_step_t")]
    pub creativity: Option<u8>,

    /// Explicit flow timestep in (0, 1) (mutually exclusive with --creativity)
    #[arg(long = "one-step-t", conflicts_with = "creativity")]
    pub one_step_t: Option<f32>,

    /// Low-resolution tile overlap fraction in [0, 1) (defaults to bundle setting, 0.25)
    #[arg(long = "overlap")]
    pub overlap: Option<f32>,

    /// Transformer block quantization: none (BF16), q8, or q4
    #[arg(long = "quant", default_value = "none")]
    pub quant: pmetal_image::QuantizationMode,
}
