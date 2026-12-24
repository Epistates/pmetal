//! Clap argument struct for `pmetal embed-train`.

use clap::Args;

/// Thin clap argument struct for `pmetal embed-train`.
#[derive(Args, Debug, Clone)]
pub struct EmbedTrainArgs {
    /// Path to the BERT / encoder model directory.
    #[arg(short, long = "model")]
    pub model: String,

    /// Path to the training dataset (JSONL pairs or triplets).
    #[arg(short, long = "dataset")]
    pub dataset: String,

    /// Output directory for trained model weights.
    #[arg(short, long = "output", default_value = "./output-embed")]
    pub output: String,

    /// Contrastive loss function.
    #[arg(long = "loss", default_value = "info_nce")]
    pub loss: String,

    /// Pooling strategy for sentence embeddings; `auto` reads the pooling the
    /// model was trained with (its sentence-transformers configuration), mean
    /// without one.
    #[arg(long = "pooling", default_value = "auto")]
    pub pooling: String,

    /// Train the checkpoint's Dense layers jointly with the encoder or LoRA
    /// adapters. With --lora, also export the updated head beside the adapter.
    #[arg(long = "train-projections")]
    pub train_projections: bool,

    /// Temperature for InfoNCE, and 1/scale for CoSENT (0.05 is CoSENT's
    /// reference scale of 20).
    #[arg(long = "temperature", default_value = "0.05")]
    pub temperature: f32,

    /// Margin for triplet loss.
    #[arg(long = "margin", default_value = "0.3")]
    pub margin: f32,

    /// Learning rate.
    #[arg(long = "learning-rate", default_value = "2e-5")]
    pub learning_rate: f64,

    /// Training batch size.
    #[arg(long = "batch-size", default_value = "32")]
    pub batch_size: usize,

    /// Number of training epochs.
    #[arg(long = "epochs", default_value = "3")]
    pub epochs: usize,

    /// Maximum input sequence length (capped at the model's own
    /// `max_seq_length` when it declares one).
    #[arg(long = "max-seq-len", default_value = "512")]
    pub max_seq_len: usize,

    /// AdamW weight decay.
    #[arg(long = "weight-decay", default_value = "0.01")]
    pub weight_decay: f64,

    /// Disable L2 normalisation of embeddings before loss.
    #[arg(long = "no-normalize")]
    pub no_normalize: bool,

    /// Log training progress every N steps.
    #[arg(long = "log-every", default_value = "10")]
    pub log_every: usize,

    /// Random seed for dataset shuffling.
    #[arg(long = "seed", default_value = "42")]
    pub seed: u64,

    /// Train LoRA adapters on every linear layer and save them as an adapter,
    /// instead of fine-tuning the whole encoder.
    #[arg(long = "lora")]
    pub lora: bool,

    /// LoRA rank (with --lora).
    #[arg(long = "lora-r", default_value = "16")]
    pub lora_r: usize,

    /// LoRA alpha (with --lora).
    #[arg(long = "lora-alpha", default_value = "32.0")]
    pub lora_alpha: f32,
}

impl From<EmbedTrainArgs> for pmetal_core::jobs::EmbedTrainSpec {
    fn from(a: EmbedTrainArgs) -> Self {
        pmetal_core::jobs::EmbedTrainSpec {
            model: a.model,
            dataset: a.dataset,
            output_dir: a.output,
            loss: a.loss,
            pooling: a.pooling,
            train_projections: a.train_projections,
            temperature: a.temperature,
            margin: a.margin,
            learning_rate: a.learning_rate,
            batch_size: a.batch_size,
            epochs: a.epochs,
            max_seq_len: a.max_seq_len,
            weight_decay: a.weight_decay,
            no_normalize: a.no_normalize,
            log_every: a.log_every,
            seed: a.seed,
            lora: a.lora,
            lora_r: a.lora_r,
            lora_alpha: a.lora_alpha,
        }
    }
}
