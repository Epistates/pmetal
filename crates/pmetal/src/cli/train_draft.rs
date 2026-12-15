//! Clap argument struct for `pmetal train-draft`.

use clap::Args;
use pmetal_core::jobs::TrainDraftSpec;

#[derive(Args, Debug, Clone)]
pub struct TrainDraftArgs {
    /// Frozen Qwen3 target model ID or local path.
    #[arg(long = "target")]
    pub target: String,

    /// Optional existing DFlash draft checkpoint to continue from.
    #[arg(long = "draft", conflicts_with = "draft_config")]
    pub draft: Option<String>,

    /// DFlash config JSON used when --draft is omitted.
    #[arg(long = "draft-config")]
    pub draft_config: Option<String>,

    /// Output checkpoint directory.
    #[arg(short, long = "output", default_value = "./draft-output")]
    pub output: String,

    /// Continue an earlier run: a checkpoint directory, or the output
    /// directory of the run (its furthest checkpoint). The draft's weights,
    /// the optimizer state and the step are restored and the run goes on to
    /// --steps; the shards are read from that step on.
    #[arg(long = "resume", conflicts_with_all = ["draft", "draft_config"])]
    pub resume: Option<String>,

    #[command(flatten)]
    pub shard: crate::cli::ShardTrainingArgs,
}

impl From<TrainDraftArgs> for TrainDraftSpec {
    fn from(a: TrainDraftArgs) -> Self {
        TrainDraftSpec {
            target: a.target,
            draft: a.draft,
            draft_config: a.draft_config,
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
