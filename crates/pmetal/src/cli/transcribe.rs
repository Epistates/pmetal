//! Clap argument struct for `pmetal transcribe`.

use clap::Args;
use pmetal_core::jobs::TranscribeSpec;

/// Transcribe a recording with a Qwen3-ASR or Cohere Transcribe 2.0 model, optionally timing each word.
#[derive(Args, Debug)]
pub struct TranscribeArgs {
    /// An ASR model (Qwen3-ASR or Cohere Transcribe 2.0): a Hugging Face id or a local path
    #[arg(short, long = "model")]
    pub model: String,

    /// The recording: WAV, FLAC, MP3, AAC or ALAC in M4A or MP4, Opus in Ogg,
    /// AIFF or CAF, at any rate
    #[arg(short, long = "input")]
    pub input: String,

    /// The language spoken, as an ISO 639 code (en) or by name (English);
    /// left out, the model tells
    #[arg(long = "language")]
    pub language: Option<String>,

    /// Words the recording is likely to hold (product names, people, jargon)
    #[arg(long = "prompt")]
    pub prompt: Option<String>,

    /// A Qwen3-ForcedAligner model, to time each word
    #[arg(long = "aligner")]
    pub aligner: Option<String>,

    /// text: the transcript alone; json: the text, the language and, with an
    /// aligner, each word's start and end in seconds
    #[arg(long = "format", default_value = "text")]
    pub format: String,

    /// Where to write the transcript; left out, it is printed
    #[arg(short, long = "output")]
    pub output: Option<String>,
}

impl From<TranscribeArgs> for TranscribeSpec {
    fn from(a: TranscribeArgs) -> Self {
        TranscribeSpec {
            model: a.model,
            input: a.input,
            language: a.language,
            prompt: a.prompt,
            aligner: a.aligner,
            format: a.format,
            output: a.output,
        }
    }
}
