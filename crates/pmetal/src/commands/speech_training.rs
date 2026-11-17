//! What `pmetal train-tts` and `pmetal train-asr` share: their JSONL
//! datasets, the recordings they name, and each step on the console.

use anyhow::{Context, bail};
use pmetal_core::{EvalMetrics, StepMetrics, TrainingCallback};
use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};

/// The longest recording read, in seconds.
const MAX_RECORDING_SECONDS: f64 = 1200.0;

/// A JSONL dataset's lines (each like `expected`), and the directory their
/// paths are relative to.
pub(crate) fn dataset_lines<L: DeserializeOwned>(
    path: &Path,
    expected: &str,
) -> anyhow::Result<(Vec<L>, PathBuf)> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("--dataset: could not read '{}'", path.display()))?;
    let lines = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            serde_json::from_str::<L>(line)
                .with_context(|| format!("--dataset line {}: expected {expected}", i + 1))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    if lines.is_empty() {
        bail!("--dataset '{}' has no recordings", path.display());
    }
    let base = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    Ok((lines, base))
}

pub(crate) fn read_recording(path: &Path) -> anyhow::Result<pmetal_vocoder::audio::Wav> {
    let bytes =
        std::fs::read(path).with_context(|| format!("could not read '{}'", path.display()))?;
    pmetal_vocoder::audio::read_audio(&bytes, MAX_RECORDING_SECONDS)
        .with_context(|| format!("'{}' is not a recording this reads", path.display()))
}

/// Each step's loss on the console, its throughput counted in `unit`.
pub(crate) struct Progress {
    pub(crate) unit: &'static str,
}

impl TrainingCallback for Progress {
    fn on_step_end_with_metrics(&mut self, m: &StepMetrics) {
        tracing::info!(
            "step {}/{} (epoch {}): loss {:.4}, lr {:.2e}{}, {:.0} {}/s",
            m.step,
            m.total_steps,
            m.epoch + 1,
            m.loss,
            m.lr,
            m.grad_norm
                .map(|n| format!(", grad norm {n:.2}"))
                .unwrap_or_default(),
            m.tok_sec,
            self.unit
        );
    }

    fn on_epoch_end(&mut self, epoch: usize, metrics: &EvalMetrics) {
        tracing::info!("epoch {}: held-out loss {:.4}", epoch + 1, metrics.loss);
    }
}
