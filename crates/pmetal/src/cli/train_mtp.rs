//! Clap argument struct for `pmetal train-mtp`.

use clap::{Args, ValueEnum};
use pmetal_core::jobs::TrainMtpSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TrainMtpFamily {
    Auto,
    Qwen3Next,
    Gemma4,
}

#[derive(Args, Debug, Clone)]
pub struct TrainMtpArgs {
    /// Target model ID or local path.
    #[arg(short, long = "model")]
    pub model: String,

    /// MTP family to train. `auto` detects from the target config.
    #[arg(long = "family", value_enum, default_value = "auto")]
    pub family: TrainMtpFamily,

    /// Output checkpoint directory.
    #[arg(short, long = "output", default_value = "./mtp-output")]
    pub output: String,

    /// Optional existing assistant/MTP checkpoint to continue from.
    #[arg(long = "init-mtp")]
    pub init_mtp: Option<String>,

    /// Continue an earlier run: a checkpoint directory, or the output
    /// directory of the run (its furthest checkpoint). The weights, the
    /// optimizer state and the step are restored and the run goes on to
    /// --steps; the shards are read from that step on.
    #[arg(long = "resume", conflicts_with = "init_mtp")]
    pub resume: Option<String>,

    /// Number of Qwen MTP predictor layers to create when --init-mtp is omitted.
    #[arg(long = "mtp-layers", default_value = "1")]
    pub mtp_layers: usize,

    /// Number of Gemma assistant layers to create when --init-mtp is omitted.
    #[arg(long = "assistant-layers", default_value = "2")]
    pub assistant_layers: usize,

    /// Gemma generation_config.json `num_assistant_tokens`.
    #[arg(long = "num-assistant-tokens", default_value = "6")]
    pub num_assistant_tokens: usize,

    #[command(flatten)]
    pub shard: crate::cli::ShardTrainingArgs,
}

impl From<TrainMtpArgs> for TrainMtpSpec {
    fn from(a: TrainMtpArgs) -> Self {
        TrainMtpSpec {
            model: a.model,
            family: crate::cli::value_enum_string(a.family),
            init_mtp: a.init_mtp,
            mtp_layers: a.mtp_layers,
            assistant_layers: a.assistant_layers,
            num_assistant_tokens: a.num_assistant_tokens,
            shards: a.shard.shards,
            eos_token_id: a.shard.eos_token_id,
            output: a.output,
            seq_len: a.shard.seq_len,
            batch_size: a.shard.batch_size,
            steps: a.shard.steps,
            learning_rate: a.shard.learning_rate,
            min_lr: a.shard.min_lr,
            warmup_steps: a.shard.warmup_steps,
            lr_schedule: a.shard.lr_schedule.to_string(),
            weight_decay: a.shard.weight_decay,
            max_grad_norm: a.shard.max_grad_norm,
            checkpoint_every: a.shard.checkpoint_every,
            log_every: a.shard.log_every,
            seed: a.shard.seed,
            resume: a.resume,
        }
    }
}
