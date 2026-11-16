//! Clap argument struct for `pmetal train-asr`.

use clap::Args;
use pmetal_core::jobs::TrainAsrSpec;

/// Fine-tune a Qwen3-ASR model on recordings and their transcripts.
///
/// The dataset is JSONL, a recording a line: `audio` (a path, relative to
/// the file), `text` (what it says, or the model's own output,
/// `language English<asr_text>...`), and optionally `language` and `prompt`
/// (words the recording is likely to hold, as `transcribe --prompt`). The
/// fine-tuned model transcribes with `pmetal transcribe --model OUTPUT`.
#[derive(Args, Debug)]
pub struct TrainAsrArgs {
    /// A Qwen3-ASR release, not quantized: a Hugging Face id or a local path
    #[arg(short, long = "model")]
    pub model: String,

    /// The recordings: JSONL with audio, text, and optionally language and prompt
    #[arg(short, long = "dataset")]
    pub dataset: String,

    /// The language of the recordings that name none (English, en)
    #[arg(long = "language")]
    pub language: Option<String>,

    /// Where to write the fine-tuned model
    #[arg(short, long = "output", default_value = "./asr-finetuned")]
    pub output: String,

    /// Passes over the recordings
    #[arg(long = "epochs", default_value_t = 1)]
    pub epochs: usize,

    /// Recordings a step
    #[arg(long = "batch-size", default_value_t = 32)]
    pub batch_size: usize,

    /// The peak learning rate, falling linearly to 0
    #[arg(long = "learning-rate", default_value_t = 2e-5)]
    pub learning_rate: f32,

    /// Steps the learning rate rises over at the start
    #[arg(long = "warmup-steps", default_value_t = 0)]
    pub warmup_steps: usize,

    /// AdamW's weight decay
    #[arg(long = "weight-decay", default_value_t = 0.0)]
    pub weight_decay: f32,

    /// The longest gradient norm a step takes; 0 disables clipping
    #[arg(long = "max-grad-norm", default_value_t = 1.0)]
    pub max_grad_norm: f32,

    /// The order the recordings come in
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,
}

impl From<TrainAsrArgs> for TrainAsrSpec {
    fn from(a: TrainAsrArgs) -> Self {
        TrainAsrSpec {
            model: a.model,
            dataset: a.dataset,
            language: a.language,
            output: a.output,
            epochs: a.epochs,
            batch_size: a.batch_size,
            learning_rate: a.learning_rate,
            warmup_steps: a.warmup_steps,
            weight_decay: a.weight_decay,
            max_grad_norm: a.max_grad_norm,
            seed: a.seed,
        }
    }
}
