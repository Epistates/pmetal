//! Clap argument struct for `pmetal image` (FLUX.1 text-to-image and image-to-image).

use clap::Args;
use pmetal_core::jobs::ImageSpec;

/// Generate or edit an image with a FLUX.1 model.
#[derive(Args, Debug)]
pub struct ImageArgs {
    /// Hugging Face repo ID or local Diffusers/GGUF bundle path (e.g. black-forest-labs/FLUX.1-schnell)
    #[arg(
        short,
        long = "model",
        default_value = "black-forest-labs/FLUX.1-schnell"
    )]
    pub model: String,

    /// Text prompt describing the generated or edited image
    #[arg(short, long = "prompt")]
    pub prompt: String,

    /// Output image path (PNG, JPEG, or WebP)
    #[arg(short, long = "output", default_value = "./output.png")]
    pub output: String,

    /// Optional input image for img2img editing
    #[arg(short, long = "input")]
    pub input: Option<String>,

    /// Img2img edit strength in (0, 1] when --input is given
    #[arg(long = "strength", default_value_t = 0.65)]
    pub strength: f32,

    /// Output image width (positive multiple of 16)
    #[arg(long = "width", default_value_t = 1024)]
    pub width: u32,

    /// Output image height (positive multiple of 16)
    #[arg(long = "height", default_value_t = 1024)]
    pub height: u32,

    /// Number of flow-matching denoising steps (4 for FLUX.1-schnell, 20-28 for dev)
    #[arg(long = "steps", default_value_t = 4)]
    pub steps: usize,

    /// Embedded CFG scale (used when the model supports guidance embeddings)
    #[arg(long = "guidance-scale", default_value_t = 3.5)]
    pub guidance_scale: f32,

    /// Deterministic RNG seed
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,

    /// Weight quantization: none (BF16), q8, q4, mxfp4, or nvfp4
    #[arg(long = "quant", default_value = "q4", value_parser = ["none", "q8", "q4", "mxfp4", "nvfp4"])]
    pub quant: String,

    /// LoRA adapter .safetensors path, optionally suffixed with :SCALE (e.g. style.safetensors:0.8)
    #[arg(long = "lora")]
    pub lora: Vec<String>,

    /// Optional GGUF transformer file overriding transformer/*.safetensors
    #[arg(long = "transformer-gguf")]
    pub transformer_gguf: Option<String>,
}

impl From<ImageArgs> for ImageSpec {
    fn from(a: ImageArgs) -> Self {
        Self {
            model: a.model,
            prompt: a.prompt,
            output: a.output,
            input: a.input,
            strength: a.strength,
            width: a.width,
            height: a.height,
            steps: a.steps,
            guidance_scale: a.guidance_scale,
            seed: a.seed,
            quant: a.quant,
            lora: a.lora,
            transformer_gguf: a.transformer_gguf,
        }
    }
}
