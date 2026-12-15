//! Clap argument struct for `pmetal pretrain`.

use clap::Args;

/// Thin clap argument struct for `pmetal pretrain`.
#[derive(Args, Debug, Clone)]
pub struct PretrainArgs {
    /// Model architecture (e.g. gpt-oss)
    #[arg(short, long = "arch")]
    pub arch: String,

    /// Tokenized shard files (.bin) from `pmetal tokenize`: a comma-separated
    /// list, or several values (an unquoted shell glob expands to them)
    #[arg(short, long = "shards", value_delimiter = ',', num_args = 1..)]
    pub shards: Vec<String>,

    /// Optional held-out tokenized shard files for evaluation (same forms as
    /// --shards).
    #[arg(long = "eval-shards", value_delimiter = ',', num_args = 1..)]
    pub eval_shards: Vec<String>,

    /// Target sequence length for packed training batches
    #[arg(long = "seq-len", default_value = "2048")]
    pub seq_len: usize,

    /// Batch size
    #[arg(long = "batch-size", default_value = "4")]
    pub batch_size: usize,

    /// Number of training steps
    #[arg(long = "steps", default_value = "10000")]
    pub steps: usize,

    /// Peak learning rate
    #[arg(long = "learning-rate", default_value = "3e-4")]
    pub learning_rate: f32,

    /// Minimum learning rate (cosine floor)
    #[arg(long = "min-lr", default_value = "1e-5")]
    pub min_lr: f32,

    /// Linear warmup steps
    #[arg(long = "warmup-steps", default_value = "1000")]
    pub warmup_steps: usize,

    /// LR schedule (constant, linear, cosine, cosine_with_restarts, polynomial, wsd)
    #[arg(long = "lr-schedule", default_value = "cosine")]
    pub lr_schedule: String,

    /// AdamW weight decay
    #[arg(long = "weight-decay", default_value = "0.1")]
    pub weight_decay: f32,

    /// Max gradient norm for clipping (0 to disable)
    #[arg(long = "max-grad-norm", default_value = "1.0")]
    pub max_grad_norm: f32,

    /// EOS token ID (inserted between documents in packed sequences)
    #[arg(long = "eos-token-id", default_value = "0")]
    pub eos_token_id: u32,

    /// Output / checkpoint directory
    #[arg(short, long = "output", default_value = "./pretrain-output")]
    pub output: String,

    /// Save checkpoint every N steps (0 to disable)
    #[arg(long = "checkpoint-every", default_value = "1000")]
    pub checkpoint_every: usize,

    /// Resume from checkpoint directory
    #[arg(long = "resume")]
    pub resume: Option<String>,

    /// Model config JSON file (overrides arch defaults)
    #[arg(long = "model-config")]
    pub model_config: Option<String>,

    /// MoE router z-loss coefficient (0 to disable)
    #[arg(long = "z-loss", default_value = "0.0")]
    pub z_loss: f32,

    /// Mask attention to each document of a packed row, so a document never
    /// attends to the one before it in the row (the architecture must take an
    /// attention mask; the dense mask costs more than the causal fast path)
    #[arg(long = "document-mask")]
    pub document_mask: bool,

    /// Gradient accumulation steps (effective batch = batch_size * this)
    #[arg(long = "gradient-accumulation-steps", default_value = "1")]
    pub gradient_accumulation_steps: usize,

    /// Log step/loss/LR every N steps (0 to disable)
    #[arg(long = "log-every", default_value = "10")]
    pub log_every: usize,

    /// Evaluate on held-out data every N steps (0 to disable)
    #[arg(long = "eval-every", default_value = "0")]
    pub eval_every: usize,

    /// Number of batches per eval round
    #[arg(long = "eval-batches", default_value = "10")]
    pub eval_batches: usize,

    /// Random seed
    #[arg(long = "seed", default_value = "42")]
    pub seed: u64,
}

impl From<PretrainArgs> for pmetal_core::jobs::PretrainSpec {
    fn from(a: PretrainArgs) -> Self {
        pmetal_core::jobs::PretrainSpec {
            arch: a.arch,
            shards: (!a.shards.is_empty()).then(|| a.shards.join(",")),
            eval_shards: (!a.eval_shards.is_empty()).then(|| a.eval_shards.join(",")),
            seq_len: a.seq_len,
            batch_size: a.batch_size,
            steps: a.steps,
            learning_rate: a.learning_rate,
            min_lr: a.min_lr,
            warmup_steps: a.warmup_steps,
            lr_schedule: a.lr_schedule,
            weight_decay: a.weight_decay,
            max_grad_norm: a.max_grad_norm,
            eos_token_id: a.eos_token_id,
            output_dir: a.output,
            checkpoint_every: a.checkpoint_every,
            resume: a.resume,
            model_config: a.model_config,
            z_loss: a.z_loss,
            document_mask: a.document_mask,
            gradient_accumulation_steps: a.gradient_accumulation_steps,
            log_every: a.log_every,
            eval_every: a.eval_every,
            eval_batches: a.eval_batches,
            seed: a.seed,
        }
    }
}
