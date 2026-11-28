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

    /// General recordings, as --dataset: a share of every batch is drawn from
    /// them so the model keeps transcribing what it did
    #[arg(long = "replay-dataset")]
    pub replay_dataset: Option<String>,

    /// The share of each batch drawn from --replay-dataset
    #[arg(long = "replay-share", default_value_t = 0.5)]
    pub replay_share: f32,

    /// Recordings held out, as --dataset, evaluated as training goes
    #[arg(long = "eval-dataset")]
    pub eval_dataset: Option<String>,

    /// The language of the recordings that name none (English, en)
    #[arg(long = "language")]
    pub language: Option<String>,

    /// Where to write the fine-tuned model
    #[arg(short, long = "output", default_value = "./asr-finetuned")]
    pub output: String,

    /// Passes over the recordings
    #[arg(long = "epochs", default_value_t = 2)]
    pub epochs: usize,

    /// Recordings a step
    #[arg(long = "batch-size", default_value_t = 8)]
    pub batch_size: usize,

    /// The peak learning rate, falling linearly to 0. Default: 1e-4 with
    /// LoRA, 5e-6 for every weight
    #[arg(long = "learning-rate")]
    pub learning_rate: Option<f32>,

    /// Steps the learning rate rises over at the start
    #[arg(long = "warmup-steps", default_value_t = 0)]
    pub warmup_steps: usize,

    /// AdamW's weight decay
    #[arg(long = "weight-decay", default_value_t = 0.0)]
    pub weight_decay: f32,

    /// The longest gradient norm a step takes; 0 disables clipping
    #[arg(long = "max-grad-norm", default_value_t = 1.0)]
    pub max_grad_norm: f32,

    /// Steps between evaluations on --eval-dataset; 0 for once an epoch
    #[arg(long = "eval-every", default_value_t = 0)]
    pub eval_every: usize,

    /// Stop once this many evaluations in a row find no lower held-out loss,
    /// keeping the best weights; 0 runs every step
    #[arg(long = "patience", default_value_t = 0)]
    pub patience: usize,

    /// Train low-rank adapters of this rank in the language model, folded in
    /// at the end; 0 trains every weight
    #[arg(long = "lora-r", default_value_t = 16)]
    pub lora_r: usize,

    /// The order the recordings come in
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,

    /// Learning rate schedule after warmup
    #[arg(long = "lr-schedule", default_value = "linear", value_parser = ["constant", "linear", "cosine", "cosine_with_restarts", "polynomial", "wsd"])]
    pub lr_schedule: String,
}

impl From<TrainAsrArgs> for TrainAsrSpec {
    fn from(a: TrainAsrArgs) -> Self {
        TrainAsrSpec {
            model: a.model,
            dataset: a.dataset,
            replay_dataset: a.replay_dataset,
            replay_share: a.replay_share,
            eval_dataset: a.eval_dataset,
            language: a.language,
            output: a.output,
            epochs: a.epochs,
            batch_size: a.batch_size,
            learning_rate: a.learning_rate,
            warmup_steps: a.warmup_steps,
            weight_decay: a.weight_decay,
            max_grad_norm: a.max_grad_norm,
            eval_every: a.eval_every,
            patience: a.patience,
            lora_r: a.lora_r,
            seed: a.seed,
            lr_schedule: a.lr_schedule,
        }
    }
}
