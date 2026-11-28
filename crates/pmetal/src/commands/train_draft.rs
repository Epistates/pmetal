use anyhow::{Context, Result};
use std::path::Path;

use pmetal_models::DynamicModel;
use pmetal_models::architectures::DFlashDraftModel;
use pmetal_models::architectures::dflash_draft::DFlashDraftConfig;
use pmetal_models::dflash_drafts::load_dflash_draft_from_dir;
use pmetal_trainer::{CompositeCallback, run_dflash_draft_training};

use crate::cli::train_draft::TrainDraftArgs;
use crate::commands::RunContext;
use crate::commands::resume::find_resume_point;
use crate::commands::train_mtp::{build_shard_training_config, shard_batches};

/// Run `pmetal train-draft`.
///
/// A request to stop (Ctrl-C, SIGTERM) ends the run after the step in flight,
/// writes the final checkpoint and exits with status 130
/// ([`with_run_context`](crate::commands::with_run_context)).
pub(crate) async fn run_train_draft(args: TrainDraftArgs, ctx: RunContext) -> Result<()> {
    let mut callbacks = CompositeCallback::from(ctx.callbacks);
    anyhow::ensure!(
        args.resume.is_some() || args.draft.is_some() || args.draft_config.is_some(),
        "train-draft requires --draft, --draft-config or --resume"
    );
    let resume = args
        .resume
        .as_deref()
        .map(|dir| find_resume_point(Path::new(dir)))
        .transpose()?;
    let mut config = build_shard_training_config(&args.shard, &args.output, None);
    config.resume_from = resume.as_ref().map(|point| point.dir.clone());
    // The batches the interrupted run had already consumed are not repeated.
    let batches = shard_batches(&args.shard)?.skip(resume.as_ref().map_or(0, |point| point.step));
    let target_path = pmetal_hub::resolve_model_path(&args.target, None, None)
        .await
        .map_err(|e| anyhow::anyhow!("resolve target model {}: {e}", args.target))?;
    let mut target = match DynamicModel::load(&target_path)
        .map_err(|e| anyhow::anyhow!("load target model: {e}"))?
    {
        DynamicModel::Qwen3(model) => model,
        other => anyhow::bail!(
            "train-draft requires a Qwen3 target for the current DFlash objective, got {:?}",
            other.architecture()
        ),
    };

    // A resumed run continues from its checkpoint's weights.
    let draft_source = resume
        .as_ref()
        .map(|point| point.dir.to_string_lossy().into_owned())
        .or_else(|| args.draft.clone());
    let mut draft = if let Some(draft) = draft_source.as_deref() {
        let draft_path = pmetal_hub::resolve_model_path(draft, None, None)
            .await
            .map_err(|e| anyhow::anyhow!("resolve draft checkpoint {draft}: {e}"))?;
        let (draft, report) = load_dflash_draft_from_dir(&draft_path)
            .map_err(|e| anyhow::anyhow!("load DFlash draft: {e}"))?;
        if !report.skipped.is_empty() {
            eprintln!(
                "DFlash draft loaded with {} unused tensor key(s)",
                report.skipped.len()
            );
        }
        draft
    } else {
        let config_path = args
            .draft_config
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("train-draft requires --draft or --draft-config"))?;
        let config_bytes = std::fs::read(config_path)
            .with_context(|| format!("read DFlash config {config_path}"))?;
        let config: DFlashDraftConfig = serde_json::from_slice(&config_bytes)
            .with_context(|| format!("parse DFlash config {config_path}"))?;
        pmetal_runtime::compat::random::seed(args.shard.seed);
        DFlashDraftModel::new(config).map_err(|e| anyhow::anyhow!("create DFlash draft: {e}"))?
    };

    let result =
        run_dflash_draft_training(&mut target, &mut draft, &config, batches, &mut callbacks)
            .map_err(|e| anyhow::anyhow!("train DFlash draft: {e}"))?;
    println!(
        "DFlash draft checkpoint saved to {} (final_loss={:.4})",
        result.output_dir.display(),
        result.final_loss.unwrap_or(f32::NAN)
    );
    Ok(())
}
