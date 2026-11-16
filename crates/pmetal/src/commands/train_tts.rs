//! `pmetal train-tts`: a Qwen3-TTS Base model fine-tuned on one speaker's
//! recordings, saved as a CustomVoice model that speaks as them by name.

use anyhow::{Context, bail};
use pmetal_core::jobs::TrainTtsSpec;
use pmetal_core::{StepMetrics, TrainingCallback};
use pmetal_runtime::compat::Dtype;
use pmetal_speech::Qwen3Tts;
use pmetal_speech::tts::{FinetuneOptions, SpeakerSample};
use pmetal_trainer::CompositeCallback;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::RunContext;

/// The longest recording read, in seconds.
const MAX_RECORDING_SECONDS: f64 = 1200.0;

/// A line of the dataset, in the reference fine-tuning script's format.
#[derive(Deserialize)]
struct Line {
    audio: String,
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    ref_audio: Option<String>,
}

/// Run `pmetal train-tts`.
///
/// A request to stop (Ctrl-C, SIGTERM) ends the run after the step in flight
/// and saves the model as it stands ([`with_run_context`](super::with_run_context)).
pub(crate) async fn run_train_tts(spec: TrainTtsSpec, ctx: RunContext) -> anyhow::Result<()> {
    let mut callbacks = CompositeCallback::from(ctx.callbacks);
    if ctx.emit_console_output {
        callbacks.add(Box::new(Progress));
    }
    let dir = pmetal_hub::resolve_model_path(&spec.model, None, None).await?;
    if !dir.join("speech_tokenizer").join("config.json").is_file() {
        bail!(
            "--model {} is not a Qwen3-TTS model: {} has no speech_tokenizer/config.json",
            spec.model,
            dir.display()
        );
    }
    let (lines, base) = dataset_lines::<Line>(
        Path::new(&spec.dataset),
        "{\"audio\": PATH, \"text\": WORDS}",
    )?;
    let samples = lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            let wav = read_recording(&base.join(&line.audio))
                .with_context(|| format!("--dataset line {}", i + 1))?;
            Ok(SpeakerSample {
                audio: wav.mono(),
                sample_rate: wav.sample_rate,
                text: line.text.clone(),
                language: line
                    .language
                    .clone()
                    .unwrap_or_else(|| spec.language.clone()),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let reference = match (
        &spec.reference,
        lines.iter().find_map(|l| l.ref_audio.as_ref()),
    ) {
        (Some(path), _) => Some(read_recording(Path::new(path)).context("--reference")?),
        (None, Some(path)) => {
            Some(read_recording(&base.join(path)).context("--dataset: the ref_audio")?)
        }
        (None, None) => None,
    };
    let (reference, reference_rate) = match &reference {
        Some(wav) => (wav.mono(), wav.sample_rate),
        None => (samples[0].audio.clone(), samples[0].sample_rate),
    };

    // Float32: at speaker fine-tuning's learning rates a bfloat16 step rounds away.
    let mut tts = Qwen3Tts::from_dir_as(&dir, Dtype::Float32)
        .with_context(|| format!("could not load the speech model '{}'", spec.model))?;
    let data = tts
        .prepare_speaker(&samples, &reference, reference_rate)
        .context("could not prepare the recordings")?;
    let seconds: f64 = samples
        .iter()
        .map(|s| s.audio.len() as f64 / f64::from(s.sample_rate))
        .sum();
    tracing::info!(
        "{} recordings, {:.1} minutes of speech ({} frames)",
        data.len(),
        seconds / 60.0,
        data.frames()
    );

    let options = FinetuneOptions {
        epochs: spec.epochs,
        batch_size: spec.batch_size,
        learning_rate: spec.learning_rate,
        warmup_steps: spec.warmup_steps,
        weight_decay: spec.weight_decay,
        max_grad_norm: spec.max_grad_norm,
        seed: spec.seed,
        ..FinetuneOptions::speaker()
    };
    let start = Instant::now();
    let report = tts.finetune_speaker(&data, &options, &mut callbacks)?;
    let output = PathBuf::from(&spec.output);
    tts.save_custom_voice(&dir, &output, &spec.speaker, &data)
        .with_context(|| format!("--output: could not write '{}'", output.display()))?;
    callbacks.on_save(&output);
    println!(
        "Saved a CustomVoice model speaking as '{}' to {} after {} steps in {:.0} s (last loss {:.4}, GPU memory peak {:.1} GB){}",
        spec.speaker,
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
        "Speak with it: pmetal speak --model {} --voice {} --text \"...\" --output line.wav",
        output.display(),
        spec.speaker
    );
    Ok(())
}

/// A JSONL dataset's lines (each like `expected`), and the directory their
/// paths are relative to.
pub(super) fn dataset_lines<L: DeserializeOwned>(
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

pub(super) fn read_recording(path: &Path) -> anyhow::Result<pmetal_vocoder::audio::Wav> {
    let bytes =
        std::fs::read(path).with_context(|| format!("could not read '{}'", path.display()))?;
    pmetal_vocoder::audio::read_audio(&bytes, MAX_RECORDING_SECONDS)
        .with_context(|| format!("'{}' is not a recording this reads", path.display()))
}

/// Each step's loss on the console.
pub(super) struct Progress;

impl TrainingCallback for Progress {
    fn on_step_end_with_metrics(&mut self, m: &StepMetrics) {
        tracing::info!(
            "step {}/{} (epoch {}): loss {:.4}, lr {:.2e}{}, {:.0} frames/s",
            m.step,
            m.total_steps,
            m.epoch + 1,
            m.loss,
            m.lr,
            m.grad_norm
                .map(|n| format!(", grad norm {n:.2}"))
                .unwrap_or_default(),
            m.tok_sec
        );
    }
}
