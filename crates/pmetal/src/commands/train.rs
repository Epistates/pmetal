//! `pmetal train`: supervised LoRA / QLoRA fine-tuning.

use std::collections::BTreeMap;
use std::path::Path;

use pmetal_core::jobs::{Explicit, TrainSpec};
use pmetal_core::{AgentErrorEnvelope, infer_unified_memory_gib, match_certified_mac_recipes};
use pmetal_trainer::orchestrator::{self, TrainingJobConfig};
use pmetal_trainer::validate_dataset_preflight;

use crate::cli::train::TrainArgs;

fn agent_json_enabled() -> bool {
    std::env::var("PMETAL_OUTPUT").is_ok_and(|v| v.eq_ignore_ascii_case("json"))
}

fn emit_agent_error_if_json(env: &AgentErrorEnvelope) {
    if agent_json_enabled()
        && let Ok(rendered) = env.to_json_pretty()
    {
        println!("{rendered}");
    }
}

/// Run `pmetal train`. `events` is `--log-events`.
///
/// A request to stop (Ctrl-C, SIGTERM) ends the run after the step in flight,
/// saves the adapter and exits with status 130 ([`super::with_run_context`]).
///
/// `given` is the flags the command line gave, as opposed to left at their
/// defaults: with `--config`, a setting is the flag's if given, else the
/// file's, else the default.
pub(crate) async fn run_train(
    args: TrainArgs,
    events: Option<&Path>,
    given: std::collections::BTreeSet<String>,
) -> anyhow::Result<()> {
    let mut spec = TrainSpec::from(args);
    if let Err(errors) = spec.normalize() {
        let err = super::invalid_spec::<TrainSpec>(&errors);
        emit_agent_error_if_json(&AgentErrorEnvelope::config_invalid(
            err.to_string(),
            Some(
                "Check `pmetal train --help` or run `pmetal fit --intent train --json`.".to_owned(),
            ),
            BTreeMap::new(),
        ));
        return Err(err);
    }

    // Fast pre-download JSONL preflight check when a local JSONL dataset file is given.
    if !spec.dataset.is_empty() {
        let ds_path = Path::new(&spec.dataset);
        if ds_path.is_file()
            && ds_path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
        {
            match validate_dataset_preflight(ds_path, spec.max_seq_len) {
                Ok(report) if !report.is_ok() => {
                    let diag = report.diagnostics.first().cloned().unwrap_or_else(|| {
                        pmetal_trainer::PreflightDiagnostic::dataset(
                            format!("dataset `{}` failed preflight validation", spec.dataset),
                            "Fix malformed or empty rows before starting training.",
                        )
                    });
                    emit_agent_error_if_json(&diag.to_agent_envelope());
                    anyhow::bail!("{}: {} ({})", diag.code.as_str(), diag.message, diag.hint);
                }
                Err(e) => {
                    let diag = e.to_diagnostic();
                    emit_agent_error_if_json(&diag.to_agent_envelope());
                    return Err(anyhow::Error::new(e));
                }
                Ok(_) => {}
            }
        }
    }

    // Log matching certified Apple Silicon recipe guidance when available.
    if (spec.stream_layers || spec.auto_fit)
        && !spec.model.is_empty()
        && let Ok(ctx) = pmetal_metal::context::MetalContext::global()
    {
        let props = ctx.properties();
        let mem_gib = infer_unified_memory_gib(props.recommended_working_set_size);
        let matches = match_certified_mac_recipes(Some(&spec.model), &props.name, mem_gib);
        if let Some(best) = matches.first() {
            tracing::info!(
                "Certified Mac recipe match: {} [{:?}] (path={}, peak~{:.1} GiB)",
                best.id,
                best.status,
                best.path,
                best.expected_peak_gib,
            );
        }
    }

    let mut job = TrainingJobConfig::from_spec(&spec).map_err(|msg| {
        emit_agent_error_if_json(&AgentErrorEnvelope::config_invalid(
            msg.clone(),
            None,
            BTreeMap::new(),
        ));
        anyhow::Error::msg(msg)
    })?;
    job.explicit = Explicit::Only(given);
    let job_id = job.model_id.clone();
    super::with_run_context(events, &job_id, |ctx| async move {
        let result = orchestrator::run_training(job, None, ctx.callbacks).await?;
        if ctx.emit_console_output {
            println!("{}", result.console_summary());
        }
        Ok(())
    })
    .await
}
