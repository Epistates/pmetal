//! Clap argument struct for `pmetal train-tts`.

use clap::Args;
use pmetal_core::jobs::TrainTtsSpec;

/// Fine-tune a Qwen3-TTS Base model on one speaker's recordings, and save it
/// as a CustomVoice model that speaks as them by name.
///
/// The dataset is JSONL, a recording a line: `audio` (a path, relative to the
/// file), `text` (what it says), and optionally `language` and `ref_audio` (a
/// few seconds of the speaker, for their voice). The fine-tuned model speaks
/// with `pmetal speak --model OUTPUT --voice SPEAKER`.
#[derive(Args, Debug)]
pub struct TrainTtsArgs {
    /// A Qwen3-TTS Base model: a Hugging Face id or a local path
    #[arg(short, long = "model")]
    pub model: String,

    /// The recordings: JSONL with audio, text, and optionally language and ref_audio
    #[arg(short, long = "dataset")]
    pub dataset: String,

    /// One word: the name the fine-tuned model speaks as
    #[arg(long = "speaker")]
    pub speaker: String,

    /// A few seconds of the speaker, for their voice; default: the dataset's
    /// ref_audio, else its first recording
    #[arg(long = "reference")]
    pub reference: Option<String>,

    /// The language of the recordings that name none, or auto
    #[arg(long = "language", default_value = "auto")]
    pub language: String,

    /// Where to write the CustomVoice model
    #[arg(short, long = "output", default_value = "./tts-speaker")]
    pub output: String,

    /// Passes over the recordings
    #[arg(long = "epochs", default_value_t = 3)]
    pub epochs: usize,

    /// Recordings a step
    #[arg(long = "batch-size", default_value_t = 2)]
    pub batch_size: usize,

    /// The peak learning rate
    #[arg(long = "learning-rate", default_value_t = 2e-6)]
    pub learning_rate: f32,

    /// Steps the learning rate rises over at the start
    #[arg(long = "warmup-steps", default_value_t = 0)]
    pub warmup_steps: usize,

    /// AdamW's weight decay
    #[arg(long = "weight-decay", default_value_t = 0.01)]
    pub weight_decay: f32,

    /// The longest gradient norm a step takes; 0 disables clipping
    #[arg(long = "max-grad-norm", default_value_t = 1.0)]
    pub max_grad_norm: f32,

    /// The order the recordings come in
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,

    /// Learning rate schedule after warmup
    #[arg(long = "lr-schedule", default_value = "constant", value_parser = ["constant", "linear", "cosine", "cosine_with_restarts", "polynomial", "wsd"])]
    pub lr_schedule: String,

    /// Train low-rank adapters of this rank in the talker and fold them in on save; 0 trains every weight
    #[arg(long = "lora-r", default_value_t = 0)]
    pub lora_r: usize,
}

impl From<TrainTtsArgs> for TrainTtsSpec {
    fn from(a: TrainTtsArgs) -> Self {
        TrainTtsSpec {
            model: a.model,
            dataset: a.dataset,
            speaker: a.speaker,
            reference: a.reference,
            language: a.language,
            output: a.output,
            epochs: a.epochs,
            batch_size: a.batch_size,
            learning_rate: a.learning_rate,
            warmup_steps: a.warmup_steps,
            weight_decay: a.weight_decay,
            max_grad_norm: a.max_grad_norm,
            seed: a.seed,
            lr_schedule: a.lr_schedule,
            lora_r: a.lora_r,
        }
    }
}
