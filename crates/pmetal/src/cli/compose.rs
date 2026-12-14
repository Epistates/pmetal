//! Clap argument struct for `pmetal compose`.

use clap::Args;
use pmetal_core::jobs::ComposeSpec;

fn parse_redo(s: &str) -> std::result::Result<usize, String> {
    match s.parse::<usize>() {
        Ok(v @ (12 | 16 | 32)) => Ok(v),
        _ => Err(format!("invalid redo frames '{s}'; expected 12, 16, or 32")),
    }
}

fn parse_usize_range(
    s: &str,
    min: usize,
    max: usize,
    label: &str,
) -> std::result::Result<usize, String> {
    match s.parse::<usize>() {
        Ok(v) if (min..=max).contains(&v) => Ok(v),
        _ => Err(format!("invalid {label} '{s}'; expected {min}..={max}")),
    }
}

fn parse_loop_depth(s: &str) -> std::result::Result<usize, String> {
    parse_usize_range(s, 1, 3, "loop depth")
}

fn parse_steps(s: &str) -> std::result::Result<usize, String> {
    parse_usize_range(s, 1, 100, "step count")
}

/// Compose stereo music from text captions and lyrics with ACE-Music-V1-Flash.
#[derive(Args, Debug)]
pub struct ComposeArgs {
    /// Hugging Face repo ID or local ACE-Music bundle directory
    #[arg(short, long = "model", default_value = "ACE-Music/ACE-Music-V1-Flash")]
    pub model: String,

    /// Musical style, instrumentation, genre, vocals, and mood description
    #[arg(short = 'c', long = "caption")]
    pub caption: String,

    /// Song lyrics with section tags (e.g. "[Verse] ..."); omit or pass blank for instrumental
    #[arg(short = 'l', long = "lyrics")]
    pub lyrics: Option<String>,

    /// Destination 48 kHz stereo 16-bit WAV file
    #[arg(short, long = "output", default_value = "./music.wav")]
    pub output: String,

    /// Target song duration in seconds (0.08..=600.0); omit to let the LM choose
    #[arg(long = "duration")]
    pub duration: Option<f64>,

    /// Maximum duration ceiling in seconds (<= 600.0)
    #[arg(long = "max-duration")]
    pub max_duration: Option<f64>,

    /// Optional tempo override in beats per minute (0.08..=300.0)
    #[arg(long = "bpm")]
    pub bpm: Option<f64>,

    /// Optional key and scale override (e.g. "C major", "F# minor")
    #[arg(long = "keyscale")]
    pub keyscale: Option<String>,

    /// Optional time signature numerator override (e.g. "4", "3", "6")
    #[arg(long = "timesignature")]
    pub timesignature: Option<String>,

    /// Optional ABC score text or path to an .abc file (cover mode)
    #[arg(long = "score")]
    pub score: Option<String>,

    /// Skip intermediate ABC musical score generation in the LM
    #[arg(long = "no-abc")]
    pub no_abc: bool,

    /// Stop after YAML plan and ABC score generation without rendering audio
    #[arg(long = "no-music")]
    pub no_music: bool,

    /// Random seed for reproducible LM and DiT synthesis
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,

    /// Weight precision for the ACE-Music LM and DiT text encoders
    #[arg(long = "precision", default_value = "4bit", value_parser = ["4bit", "8bit", "bf16"])]
    pub precision: String,

    /// Looped LM depth (1, 2, or 3; defaults to bundle loop/config.json)
    #[arg(long = "loop-depth", value_parser = parse_loop_depth)]
    pub loop_depth: Option<usize>,

    /// Disable Qwen3DSpark speculative decoding in the LM
    #[arg(long = "no-drafter")]
    pub no_drafter: bool,

    /// Flow-matching ODE solver for the DiT
    #[arg(long = "sampler", default_value = "midpoint", value_parser = ["midpoint", "ab3", "euler"])]
    pub sampler: String,

    /// DiT ODE step count (1..=100; defaults to solver default)
    #[arg(long = "steps", value_parser = parse_steps)]
    pub steps: Option<usize>,

    /// Overlap crossfade frames per streaming DiT window (12, 16, or 32)
    #[arg(long = "redo", default_value_t = 16, value_parser = parse_redo)]
    pub redo: usize,

    /// Guidance scale (1.0..=20.0; 1.0 disables unconditional pass)
    #[arg(long = "cfg-scale", default_value_t = 1.0)]
    pub cfg_scale: f32,

    /// Synthesize the full song in one DiT pass instead of streaming 768-frame windows
    #[arg(long = "full-context")]
    pub full_context: bool,

    /// Pad every streaming DiT window to 768 frames
    #[arg(long = "fixed-window")]
    pub fixed_window: bool,

    /// Keep DiT prompt/lyrics text encoders resident in memory
    #[arg(long = "resident-text-encoders")]
    pub resident_text_encoders: bool,

    /// Unload LM before loading DiT and unload DiT before loading the audio decoder
    #[arg(long = "staged")]
    pub staged: bool,

    /// Run the 48 kHz spectral audio decoder in FP32 instead of FP16
    #[arg(long = "decoder-fp32")]
    pub decoder_fp32: bool,
}

impl From<ComposeArgs> for ComposeSpec {
    fn from(a: ComposeArgs) -> Self {
        Self {
            model: a.model,
            caption: a.caption,
            lyrics: a.lyrics.unwrap_or_default(),
            output: a.output,
            duration: a.duration,
            max_duration: a.max_duration,
            bpm: a.bpm,
            keyscale: a.keyscale,
            timesignature: a.timesignature,
            score: a.score,
            no_abc: a.no_abc,
            no_music: a.no_music,
            seed: a.seed,
            precision: a.precision,
            loop_depth: a.loop_depth,
            no_drafter: a.no_drafter,
            sampler: a.sampler,
            steps: a.steps,
            redo: a.redo,
            cfg_scale: a.cfg_scale,
            full_context: a.full_context,
            fixed_window: a.fixed_window,
            resident_text_encoders: a.resident_text_encoders,
            staged: a.staged,
            decoder_fp32: a.decoder_fp32,
        }
    }
}
