//! Clap argument struct for `pmetal upscale`.

use clap::Args;
use pmetal_core::jobs::UpscaleSpec;

fn parse_upscale_factor(s: &str) -> std::result::Result<u32, String> {
    match s.parse::<u32>() {
        Ok(v @ (1 | 2 | 4)) => Ok(v),
        _ => Err(format!("invalid upscale factor '{s}'; expected 1, 2, or 4")),
    }
}

fn parse_bit_depth(s: &str) -> std::result::Result<u8, String> {
    match s.parse::<u8>() {
        Ok(v @ (8 | 16)) => Ok(v),
        _ => Err(format!("invalid bit depth '{s}'; expected 8 or 16")),
    }
}

/// Super-resolve or enhance images with Kandinsky ImageSR 2.0.
#[derive(Args, Debug)]
pub struct UpscaleArgs {
    /// Hugging Face repo ID (safetensors or hybrid GGUF), local bundle directory, or `.gguf` file inside a bundle
    #[arg(
        short,
        long = "model",
        default_value = "kandinskylab/Kandinsky-ImageSR-2.0"
    )]
    pub model: String,

    /// Input image, GIF, video path, or directory of media files
    #[arg(short, long = "input")]
    pub input: String,

    /// Output file (image, GIF, or video) or output directory (when --input is a directory)
    #[arg(short, long = "output")]
    pub output: String,

    /// Upscale factor per pass: 1 (native enhancement), 2, or 4
    #[arg(long = "upscale-factor", default_value_t = 4, value_parser = parse_upscale_factor)]
    pub upscale_factor: u32,

    /// Number of recursive passes (feeds output back into input; e.g. factor 2 + recursive 2 = 4x)
    #[arg(long = "recursive", alias = "passes", default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub recursive: u32,

    /// Calibrated creativity level (0..=8; mutually exclusive with --one-step-t)
    #[arg(long = "creativity", value_parser = clap::value_parser!(u8).range(0..=8), conflicts_with = "one_step_t")]
    pub creativity: Option<u8>,

    /// Explicit flow timestep in (0, 1) (mutually exclusive with --creativity)
    #[arg(long = "one-step-t", conflicts_with = "creativity")]
    pub one_step_t: Option<f32>,

    /// Low-resolution tile overlap fraction in [0, 1) (defaults to bundle setting, 0.25)
    #[arg(long = "overlap")]
    pub overlap: Option<f32>,

    /// Transformer block quantization: none (BF16), q8, q4, mxfp4, or nvfp4
    #[arg(long = "quant", default_value = "none", value_parser = ["none", "q8", "q4", "mxfp4", "nvfp4"])]
    pub quant: String,

    /// Color-shift correction against the bicubic input: none, adain, or wavelet
    #[arg(long = "color-fix", default_value = "none", value_parser = ["none", "adain", "wavelet"])]
    pub color_fix: String,

    /// Output bit depth per channel (8 or 16 for PNG/TIFF)
    #[arg(long = "bit-depth", default_value_t = 8, value_parser = parse_bit_depth)]
    pub bit_depth: u8,

    /// JPEG encoder quality (1..=100)
    #[arg(long = "quality", default_value_t = 92, value_parser = clap::value_parser!(u8).range(1..=100))]
    pub quality: u8,

    /// Optional exact target width (Lanczos3 resample; preserves aspect when height omitted)
    #[arg(long = "target-width")]
    pub target_width: Option<u32>,

    /// Optional exact target height (Lanczos3 resample; preserves aspect when width omitted)
    #[arg(long = "target-height")]
    pub target_height: Option<u32>,

    /// Stage execution (VAE encode all tiles -> DiT -> VAE decode) to reduce peak VRAM
    #[arg(long = "staged")]
    pub staged: bool,

    /// Enable tiled VAE encoding/decoding inside each pixel tile
    #[arg(long = "vae-tiling")]
    pub vae_tiling: bool,

    /// Pixel tile size for tiled VAE (default: 512)
    #[arg(long = "vae-tile-size")]
    pub vae_tile_size: Option<usize>,

    /// LoRA adapter .safetensors path, optionally suffixed with :SCALE
    #[arg(long = "lora")]
    pub lora: Vec<String>,

    /// Optional GGUF transformer file overriding transformer/*.safetensors
    #[arg(long = "transformer-gguf")]
    pub transformer_gguf: Option<String>,

    /// Save the loaded (and quantized/LoRA-merged) bundle directory for instant reloads
    #[arg(long = "save-quantized")]
    pub save_quantized: Option<String>,

    /// Collect and print stage timing breakdown (VAE encode, DiT, VAE decode, CPU)
    #[arg(long = "profile")]
    pub profile: bool,

    /// Output video codec passed to ffmpeg when writing video files
    #[arg(
        long = "video-codec",
        default_value = "libx264",
        value_parser = [
            "libx264",
            "libx265",
            "h264_videotoolbox",
            "hevc_videotoolbox",
            "libvpx-vp9",
            "prores_ks",
        ]
    )]
    pub video_codec: String,

    /// Video encoder CRF quality (0..=51; lower is higher quality)
    #[arg(long = "video-crf", default_value_t = 18, value_parser = clap::value_parser!(u8).range(0..=51))]
    pub video_crf: u8,

    /// Optional output frame rate override for GIF or video inputs
    #[arg(long = "fps")]
    pub fps: Option<f32>,

    /// Optional maximum number of frames to process for GIF or video inputs
    #[arg(long = "max-frames")]
    pub max_frames: Option<usize>,

    /// Strip source audio instead of copying it into output video files
    #[arg(long = "no-audio")]
    pub no_audio: bool,
}

impl From<UpscaleArgs> for UpscaleSpec {
    fn from(a: UpscaleArgs) -> Self {
        Self {
            model: a.model,
            input: a.input,
            output: a.output,
            upscale_factor: a.upscale_factor,
            recursive: a.recursive,
            creativity: a.creativity,
            one_step_t: a.one_step_t,
            overlap: a.overlap,
            quant: a.quant,
            color_fix: a.color_fix,
            bit_depth: a.bit_depth,
            quality: a.quality,
            target_width: a.target_width,
            target_height: a.target_height,
            staged: a.staged,
            vae_tiling: a.vae_tiling,
            vae_tile_size: a.vae_tile_size,
            lora: a.lora,
            transformer_gguf: a.transformer_gguf,
            save_quantized: a.save_quantized,
            profile: a.profile,
            video_codec: a.video_codec,
            video_crf: a.video_crf,
            fps: a.fps,
            max_frames: a.max_frames,
            no_audio: a.no_audio,
        }
    }
}
