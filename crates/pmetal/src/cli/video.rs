//! Clap argument struct for `pmetal video`.

use clap::Args;
use pmetal_core::jobs::VideoSpec;

const DEFAULT_NEGATIVE_PROMPT: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

/// Generate videos with Wan2.2 / Wan2.1 pipelines on Apple Silicon.
#[derive(Args, Debug)]
pub struct VideoArgs {
    /// Hugging Face repo ID or local Diffusers Wan2.2/Wan2.1 bundle directory
    #[arg(
        short,
        long = "model",
        default_value = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    )]
    pub model: String,

    /// Text prompt describing scene, subject, motion, and lighting
    #[arg(short = 'p', long = "prompt")]
    pub prompt: String,

    /// Negative prompt for classifier-free guidance (used when --guidance-scale > 1.0)
    #[arg(long = "negative-prompt", default_value = DEFAULT_NEGATIVE_PROMPT)]
    pub negative_prompt: String,

    /// Optional first-frame conditioning image (TI2V-5B / I2V-A14B)
    #[arg(long = "image")]
    pub image: Option<String>,

    /// Optional final-frame conditioning image (I2V-A14B / Wan2.1 interpolation)
    #[arg(long = "last-image")]
    pub last_image: Option<String>,

    /// Destination video (.mp4/.mov/.mkv/.webm) or animated .gif file
    #[arg(short, long = "output", default_value = "./video.mp4")]
    pub output: String,

    /// Output video width in pixels (multiple of 32 for TI2V-5B, 16 for A14B)
    #[arg(long = "width", default_value_t = 832)]
    pub width: u32,

    /// Output video height in pixels (multiple of 32 for TI2V-5B, 16 for A14B)
    #[arg(long = "height", default_value_t = 480)]
    pub height: u32,

    /// Target output frame count (snaps to 1 + 4k, e.g. 17, 49, 81)
    #[arg(long = "num-frames", default_value_t = 49)]
    pub num_frames: usize,

    /// Output frame rate (24.0 for TI2V-5B, 16.0 for A14B)
    #[arg(long = "fps", default_value_t = 24.0)]
    pub fps: f32,

    /// Number of denoising steps
    #[arg(long = "steps", default_value_t = 30)]
    pub steps: usize,

    /// Classifier-free guidance scale (1.0 disables unconditional pass)
    #[arg(long = "guidance-scale", default_value_t = 5.0)]
    pub guidance_scale: f32,

    /// Optional low-noise expert CFG scale for dual-expert A14B models
    #[arg(long = "guidance-scale-2")]
    pub guidance_scale_2: Option<f32>,

    /// On-load quantization for UMT5 and DiT weights
    #[arg(long = "precision", default_value = "q4", value_parser = ["q4", "q8", "bf16", "mxfp4", "nvfp4"])]
    pub precision: String,

    /// Flow-matching ODE solver (auto, unipc, euler)
    #[arg(long = "scheduler", default_value = "auto", value_parser = ["auto", "unipc", "euler"])]
    pub scheduler: String,

    /// Optional flow-matching time shift override
    #[arg(long = "flow-shift")]
    pub flow_shift: Option<f32>,

    /// Keep UMT5, transformer(s), and VAE resident instead of staging each stage
    #[arg(long = "no-staged")]
    pub no_staged: bool,

    /// Tile spatial VAE decoding to reduce peak memory on high resolutions
    #[arg(long = "vae-tiling")]
    pub vae_tiling: bool,

    /// Maximum UMT5 sequence length (up to 512)
    #[arg(long = "max-sequence-length", default_value_t = 512)]
    pub max_sequence_length: usize,

    /// Random seed for initial latent noise
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,

    /// FFmpeg video codec used when writing containers
    #[arg(long = "video-codec", default_value = "libx264", value_parser = ["libx264", "libx265", "h264_videotoolbox", "hevc_videotoolbox", "libvpx-vp9", "prores_ks"])]
    pub video_codec: String,

    /// Video quality CRF (0..=51; lower is higher quality)
    #[arg(long = "video-crf", default_value_t = 18)]
    pub video_crf: u8,
}

impl From<VideoArgs> for VideoSpec {
    fn from(a: VideoArgs) -> Self {
        Self {
            model: a.model,
            prompt: a.prompt,
            negative_prompt: a.negative_prompt,
            image: a.image,
            last_image: a.last_image,
            output: a.output,
            width: a.width,
            height: a.height,
            num_frames: a.num_frames,
            fps: a.fps,
            steps: a.steps,
            guidance_scale: a.guidance_scale,
            guidance_scale_2: a.guidance_scale_2,
            precision: a.precision,
            scheduler: a.scheduler,
            flow_shift: a.flow_shift,
            no_staged: a.no_staged,
            vae_tiling: a.vae_tiling,
            max_sequence_length: a.max_sequence_length,
            seed: a.seed,
            video_codec: a.video_codec,
            video_crf: a.video_crf,
        }
    }
}
