use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use pmetal_data::streaming::{StreamConfig, StreamingShardReader};
use pmetal_models::architectures::{
    Gemma4AssistantForCausalLM, Qwen3NextMtpForCausalLM, load_gemma4_assistant_from_dir,
    load_qwen3_next_mtp_from_dir,
};
use pmetal_models::dispatcher::{DynamicModel, ModelArchitecture};
use pmetal_trainer::{
    CompositeCallback, MtpTrainingConfig, batch_from_tokens, initialize_qwen3_next_mtp_from_target,
    make_gemma4_assistant_config, make_qwen3_next_mtp_config, run_gemma4_assistant_mtp_training,
    run_qwen3_next_mtp_training,
};

use crate::cli::ShardTrainingArgs;
use crate::cli::train_mtp::{TrainMtpArgs, TrainMtpFamily};
use crate::commands::RunContext;
use crate::commands::resume::find_resume_point;

/// Run `pmetal train-mtp`.
///
/// A request to stop (Ctrl-C, SIGTERM) ends the run after the step in flight,
/// writes the final checkpoint and exits with status 130
/// ([`with_run_context`](crate::commands::with_run_context)).
pub(crate) async fn run_train_mtp(args: TrainMtpArgs, ctx: RunContext) -> Result<()> {
    let mut callbacks = CompositeCallback::from(ctx.callbacks);
    let resume = args
        .resume
        .as_deref()
        .map(|dir| find_resume_point(Path::new(dir)))
        .transpose()?;
    let mut config = build_shard_training_config(
        &args.shard,
        &args.output,
        Some(args.num_assistant_tokens.max(1)),
    );
    config.resume_from = resume.as_ref().map(|point| point.dir.clone());
    // The batches the interrupted run had already consumed are not repeated.
    let batches = shard_batches(&args.shard)?.skip(resume.as_ref().map_or(0, |point| point.step));
    // A resumed run continues from its checkpoint's weights, as --init-mtp
    // would load them.
    let init_mtp = resume
        .as_ref()
        .map(|point| point.dir.to_string_lossy().into_owned())
        .or_else(|| args.init_mtp.clone());
    let target_path = pmetal_hub::resolve_model_path(&args.model, None, None)
        .await
        .map_err(|e| anyhow::anyhow!("resolve target model {}: {e}", args.model))?;
    let arch = ModelArchitecture::detect(&target_path)
        .map_err(|e| anyhow::anyhow!("detect target architecture: {e}"))?;
    let family = resolve_family(args.family, arch)?;

    match family {
        TrainMtpFamily::Qwen3Next => {
            let mut target = match DynamicModel::load(&target_path)
                .map_err(|e| anyhow::anyhow!("load target model: {e}"))?
            {
                DynamicModel::Qwen3Next(model) => model,
                other => anyhow::bail!(
                    "train-mtp qwen3-next requires Qwen3Next target, got {:?}",
                    other.architecture()
                ),
            };
            pmetal_runtime::compat::random::seed(args.shard.seed);
            let mut mtp = if let Some(init) = init_mtp.as_deref() {
                let init_path = pmetal_hub::resolve_model_path(init, None, None)
                    .await
                    .map_err(|e| anyhow::anyhow!("resolve init MTP {init}: {e}"))?;
                load_qwen3_next_mtp_from_dir(&init_path, &target.config)
                    .map_err(|e| anyhow::anyhow!("load init Qwen MTP: {e}"))?
            } else {
                let mtp_config = make_qwen3_next_mtp_config(&target.config, args.mtp_layers);
                let mut mtp = Qwen3NextMtpForCausalLM::new(mtp_config)
                    .map_err(|e| anyhow::anyhow!("create Qwen MTP model: {e}"))?;
                initialize_qwen3_next_mtp_from_target(&target, &mut mtp);
                mtp
            };
            let result = run_qwen3_next_mtp_training(
                &mut target,
                &mut mtp,
                &config,
                batches,
                &mut callbacks,
            )
            .map_err(|e| anyhow::anyhow!("train Qwen MTP: {e}"))?;
            println!(
                "Qwen MTP checkpoint saved to {} (final_loss={:.4})",
                result.output_dir.display(),
                result.final_loss.unwrap_or(f32::NAN)
            );
        }
        TrainMtpFamily::Gemma4 => {
            let mut target = match DynamicModel::load(&target_path)
                .map_err(|e| anyhow::anyhow!("load target model: {e}"))?
            {
                DynamicModel::Gemma4(model) => model,
                other => anyhow::bail!(
                    "train-mtp gemma4 requires Gemma4 target, got {:?}",
                    other.architecture()
                ),
            };
            pmetal_runtime::compat::random::seed(args.shard.seed);
            let mut assistant = if let Some(init) = init_mtp.as_deref() {
                let init_path = pmetal_hub::resolve_model_path(init, None, None)
                    .await
                    .map_err(|e| anyhow::anyhow!("resolve init assistant {init}: {e}"))?;
                let (assistant, _) = load_gemma4_assistant_from_dir(&init_path)
                    .map_err(|e| anyhow::anyhow!("load init Gemma assistant: {e}"))?;
                assistant
            } else {
                let assistant_config =
                    make_gemma4_assistant_config(&target.config, args.assistant_layers)
                        .map_err(|e| anyhow::anyhow!("create Gemma assistant config: {e}"))?;
                Gemma4AssistantForCausalLM::new(assistant_config)
                    .map_err(|e| anyhow::anyhow!("create Gemma assistant: {e}"))?
            };
            let result = run_gemma4_assistant_mtp_training(
                &mut target,
                &mut assistant,
                &config,
                batches,
                &mut callbacks,
            )
            .map_err(|e| anyhow::anyhow!("train Gemma assistant MTP: {e}"))?;
            println!(
                "Gemma assistant checkpoint saved to {} (final_loss={:.4})",
                result.output_dir.display(),
                result.final_loss.unwrap_or(f32::NAN)
            );
        }
        TrainMtpFamily::Auto => unreachable!("auto is resolved before dispatch"),
    }
    Ok(())
}

fn resolve_family(requested: TrainMtpFamily, arch: ModelArchitecture) -> Result<TrainMtpFamily> {
    match requested {
        TrainMtpFamily::Auto => match arch {
            ModelArchitecture::Qwen3Next => Ok(TrainMtpFamily::Qwen3Next),
            ModelArchitecture::Gemma4 => Ok(TrainMtpFamily::Gemma4),
            other => {
                anyhow::bail!("train-mtp auto supports Qwen3Next/Qwen3.6 and Gemma4; got {other:?}")
            }
        },
        TrainMtpFamily::Qwen3Next => Ok(TrainMtpFamily::Qwen3Next),
        TrainMtpFamily::Gemma4 => Ok(TrainMtpFamily::Gemma4),
    }
}

pub(crate) fn build_shard_training_config(
    args: &ShardTrainingArgs,
    output: &str,
    num_assistant_tokens: Option<usize>,
) -> MtpTrainingConfig {
    let mut cfg = MtpTrainingConfig::builder()
        .num_steps(args.steps)
        .learning_rate(args.learning_rate as f32)
        .min_lr(args.min_lr as f32)
        .warmup_steps(args.warmup_steps)
        .lr_schedule(args.lr_schedule)
        .weight_decay(args.weight_decay as f32)
        .max_grad_norm_opt((args.max_grad_norm > 0.0).then_some(args.max_grad_norm as f32))
        .checkpoint_every_opt((args.checkpoint_every > 0).then_some(args.checkpoint_every))
        .checkpoint_dir(PathBuf::from(output))
        .log_every(args.log_every)
        .build();
    if let Some(tokens) = num_assistant_tokens {
        cfg.num_assistant_tokens = tokens;
    }
    cfg
}

pub(crate) fn shard_batches(
    args: &ShardTrainingArgs,
) -> Result<impl Iterator<Item = pmetal_runtime::compat::Array>> {
    anyhow::ensure!(!args.shards.is_empty(), "--shards must not be empty");
    anyhow::ensure!(args.seq_len >= 2, "--seq-len must be >= 2");
    let reader = StreamingShardReader::new(StreamConfig {
        shard_paths: args
            .shards
            .iter()
            .map(Path::new)
            .map(Path::to_path_buf)
            .collect(),
        seq_len: args.seq_len,
        batch_size: args.batch_size.max(1),
        eos_token_id: args.eos_token_id,
        resume_from: None,
    })
    .context("open tokenized shards")?;
    Ok(reader.map(|(tokens, _)| {
        batch_from_tokens(&tokens).expect("streaming shard reader must yield rectangular batches")
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_family_auto_maps_supported_and_rejects_others() {
        assert!(matches!(
            resolve_family(TrainMtpFamily::Auto, ModelArchitecture::Qwen3Next).unwrap(),
            TrainMtpFamily::Qwen3Next
        ));
        assert!(matches!(
            resolve_family(TrainMtpFamily::Auto, ModelArchitecture::Gemma4).unwrap(),
            TrainMtpFamily::Gemma4
        ));
        assert!(resolve_family(TrainMtpFamily::Auto, ModelArchitecture::Llama).is_err());
    }

    #[test]
    fn build_shard_training_config_and_validation() {
        let mut args = ShardTrainingArgs {
            shards: Vec::new(),
            seq_len: 16,
            batch_size: 2,
            eos_token_id: 1,
            steps: 100,
            learning_rate: 1e-4,
            min_lr: 1e-5,
            warmup_steps: 5,
            lr_schedule: pmetal_core::LrSchedulerType::Cosine,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            checkpoint_every: 25,
            log_every: 2,
            seed: 42,
        };
        let cfg = build_shard_training_config(&args, "/tmp/mtp", Some(3));
        assert_eq!(cfg.num_steps, 100);
        assert_eq!(cfg.num_assistant_tokens, 3);
        assert_eq!(cfg.checkpoint_every, Some(25));

        assert!(shard_batches(&args).is_err());
        args.shards.push("/nonexistent/shard.bin".into());
        args.seq_len = 1;
        assert!(shard_batches(&args).is_err());
    }
}
