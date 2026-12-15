//! `pmetal train-asr`: a Qwen3-ASR model fine-tuned on recordings and their
//! transcripts.

use anyhow::Context;
use pmetal_core::TrainingCallback;
use pmetal_core::jobs::TrainAsrSpec;
use pmetal_runtime::compat::Dtype;
use pmetal_speech::stt::{TranscriptSample, TranscriptSets};
use pmetal_speech::{FinetuneOptions, Qwen3Asr};
use pmetal_trainer::CompositeCallback;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::RunContext;
use super::speech_training::{Progress, dataset_lines, read_recording};

/// A line of the dataset, in the reference fine-tuning script's format.
#[derive(Deserialize)]
struct Line {
    audio: String,
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
}

/// Run `pmetal train-asr`.
///
/// A request to stop (Ctrl-C, SIGTERM) ends the run after the step in flight
/// and saves the model as it stands ([`with_run_context`](super::with_run_context)).
pub(crate) async fn run_train_asr(spec: TrainAsrSpec, ctx: RunContext) -> anyhow::Result<()> {
    let mut callbacks = CompositeCallback::from(ctx.callbacks);
    if ctx.emit_console_output {
        callbacks.add(Box::new(Progress {
            unit: "transcript tokens",
        }));
    }
    let dir = pmetal_hub::resolve_model_path(&spec.model, None, None).await?;
    let profile = crate::commands::preflight_model_dir(&dir, Some("qwen3_asr"), &spec.model)?;
    if profile.quantized {
        anyhow::bail!(
            "'{}' is quantized and cannot be fine-tuned; start from the unquantized Qwen3-ASR release",
            spec.model
        );
    }
    let read = |path: &str, flag: &str| -> anyhow::Result<Vec<TranscriptSample>> {
        let (lines, base) =
            dataset_lines::<Line>(Path::new(path), "{\"audio\": PATH, \"text\": WORDS}")
                .with_context(|| format!("{flag} '{path}'"))?;
        lines
            .iter()
            .enumerate()
            .map(|(i, line)| {
                let wav = read_recording(&base.join(&line.audio))
                    .with_context(|| format!("{flag} line {}", i + 1))?;
                Ok(TranscriptSample {
                    audio: wav.mono(),
                    sample_rate: wav.sample_rate,
                    text: line.text.clone(),
                    language: line.language.clone().or_else(|| spec.language.clone()),
                    context: line.prompt.clone(),
                })
            })
            .collect()
    };
    let samples = read(&spec.dataset, "--dataset")?;
    let replay = spec
        .replay_dataset
        .as_deref()
        .map(|path| read(path, "--replay-dataset"))
        .transpose()?;
    let held_out = spec
        .eval_dataset
        .as_deref()
        .map(|path| read(path, "--eval-dataset"))
        .transpose()?;

    // Float32: at a fine-tune's learning rates a bfloat16 step rounds away.
    let mut asr = Qwen3Asr::from_dir_as(&dir, Dtype::Float32).with_context(|| {
        format!(
            "could not load '{}' to fine-tune (a quantized model cannot be: start from the official release)",
            spec.model
        )
    })?;
    let data = asr
        .prepare_transcripts(&samples)
        .context("could not prepare the recordings")?;
    let replay = replay
        .map(|samples| asr.prepare_transcripts(&samples))
        .transpose()
        .context("could not prepare the general recordings (--replay-dataset)")?;
    let held_out = held_out
        .map(|samples| asr.prepare_transcripts(&samples))
        .transpose()
        .context("could not prepare the held-out recordings (--eval-dataset)")?;
    let seconds: f64 = samples
        .iter()
        .map(|s| s.audio.len() as f64 / f64::from(s.sample_rate))
        .sum();
    tracing::info!(
        "{} recordings, {:.1} minutes of speech ({} transcript tokens)",
        data.len(),
        seconds / 60.0,
        data.target_tokens()
    );

    if replay.is_none() {
        tracing::warn!(
            "no --replay-dataset: the model will forget some of what it transcribed before \
             (on LibriSpeech, word errors rose from 2.2% to 3.7% for LoRA at the defaults); \
             general recordings with the model's own transcripts hold that back"
        );
    }
    let learning_rate = spec
        .learning_rate
        .unwrap_or(if spec.lora_r > 0 { 1e-4 } else { 5e-6 });
    let schedule: pmetal_core::LrSchedulerType = spec
        .lr_schedule
        .parse()
        .map_err(|e: String| anyhow::anyhow!("--lr-schedule: {e}"))?;
    let options = FinetuneOptions {
        epochs: spec.epochs,
        batch_size: spec.batch_size,
        learning_rate,
        warmup_steps: spec.warmup_steps,
        schedule,
        weight_decay: spec.weight_decay,
        max_grad_norm: spec.max_grad_norm,
        seed: spec.seed,
        replay_share: spec.replay_share,
        eval_every: spec.eval_every,
        patience: spec.patience,
        lora_rank: spec.lora_r,
    };
    let start = Instant::now();
    let sets = TranscriptSets {
        train: &data,
        replay: replay.as_ref(),
        held_out: held_out.as_ref(),
    };
    let report = asr.finetune(sets, &options, &mut callbacks)?;
    if let Some(kept) = report.kept_step {
        tracing::info!("kept the weights of step {kept}, where the held-out loss was lowest");
    }
    let output = PathBuf::from(&spec.output);
    asr.save(&dir, &output)
        .with_context(|| format!("--output: could not write '{}'", output.display()))?;
    callbacks.on_save(&output);
    println!(
        "Saved the fine-tuned model to {} after {} steps in {:.0} s (last loss {:.4}, GPU memory peak {:.1} GB){}",
        output.display(),
        report.losses.len(),
        start.elapsed().as_secs_f64(),
        report.losses.last().copied().unwrap_or(f32::NAN),
        pmetal_runtime::memory::get_memory_stats().peak_gb(),
        if report.stopped {
            ", stopped early"
        } else {
            ""
        }
    );
    println!(
        "Transcribe with it: pmetal transcribe --model {} --input recording.m4a",
        output.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn run_train_asr_rejects_missing_dataset_before_loading_weights() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = TrainAsrSpec {
            model: tmp.path().display().to_string(),
            dataset: tmp.path().join("missing.jsonl").display().to_string(),
            ..Default::default()
        };
        let err = run_train_asr(spec, crate::commands::RunContext::console())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("--dataset"), "{err}");
    }
}
