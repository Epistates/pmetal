//! Clap argument struct for `pmetal speak`.

use clap::Args;
use pmetal_core::jobs::SpeakSpec;

/// Speak a line with a Qwen3-TTS model and write it as a WAV file.
///
/// A CustomVoice model speaks in its named speakers (--voice), a VoiceDesign
/// model in a voice described in plain words (--instructions), and a Base
/// model in a voice cloned from a few seconds of a recording (--reference,
/// with --reference-text if you have what it says).
#[derive(Args, Debug)]
pub struct SpeakArgs {
    /// A Qwen3-TTS or Kokoro-82M model: a Hugging Face id or a local path
    #[arg(short, long = "model")]
    pub model: String,

    /// Use Epichord for Kokoro-82M synthesis
    #[arg(long)]
    pub epichord: bool,

    /// The words to speak
    #[arg(short, long = "text")]
    pub text: String,

    /// A CustomVoice model's speaker (aiden, dylan, eric, ono_anna, ryan,
    /// serena, sohee, uncle_fu, vivian)
    #[arg(long = "voice")]
    pub voice: Option<String>,

    /// How to say it, in plain words; for a VoiceDesign model, the voice itself
    #[arg(long = "instructions")]
    pub instructions: Option<String>,

    /// For a Base model: a few seconds of the voice to clone (WAV, FLAC, MP3, M4A, ...)
    #[arg(long = "reference")]
    pub reference: Option<String>,

    /// What the recording says; with it the model reads the recording too
    #[arg(long = "reference-text")]
    pub reference_text: Option<String>,

    /// A language name, or auto to let the model tell
    #[arg(long = "language", default_value = "auto")]
    pub language: String,

    /// The 16-bit mono WAV file to write, at 24 kHz
    #[arg(short, long = "output")]
    pub output: String,

    /// The take: the same seed reads the line the same way
    #[arg(long = "seed", default_value_t = 1)]
    pub seed: u64,

    /// Default: the model's (0.9); 0 draws greedily
    #[arg(long = "temperature")]
    pub temperature: Option<f32>,

    /// Default: the model's (50)
    #[arg(long = "top-k")]
    pub top_k: Option<usize>,

    /// Default: the model's (1)
    #[arg(long = "top-p")]
    pub top_p: Option<f32>,

    /// Default: the model's (1.05)
    #[arg(long = "repetition-penalty")]
    pub repetition_penalty: Option<f32>,

    /// Maximum 12.5 Hz speech frames to synthesize (default: 8192)
    #[arg(long = "max-frames")]
    pub max_frames: Option<usize>,

    /// Speech speed multiplier for Kokoro-82M (0.25..=4.0, default 1.0)
    #[arg(long = "speed")]
    pub speed: Option<f32>,

    /// How text tokens are fed to the talker: prompt or interleaved
    #[arg(long = "text-input", value_parser = ["prompt", "interleaved"])]
    pub text_input: Option<String>,
}

impl From<SpeakArgs> for SpeakSpec {
    fn from(a: SpeakArgs) -> Self {
        SpeakSpec {
            model: a.model,
            epichord: a.epichord,
            text: a.text,
            voice: a.voice,
            instructions: a.instructions,
            reference: a.reference,
            reference_text: a.reference_text,
            language: a.language,
            speed: a.speed,
            output: a.output,
            seed: a.seed,
            temperature: a.temperature,
            top_k: a.top_k,
            top_p: a.top_p,
            repetition_penalty: a.repetition_penalty,
            max_frames: a.max_frames,
            text_input: a.text_input,
        }
    }
}
