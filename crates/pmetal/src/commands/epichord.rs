//! Epichord ships its own MLX runtime and matching Metal library. Keep them
//! in a separate process, in the job's process group for supervisor cancellation.
use anyhow::{Context, bail};
use pmetal_core::jobs::{SpeakSpec, TranscribeSpec};
use pmetal_speech::{Transcription, WordTiming};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

fn worker() -> PathBuf {
    if let Some(path) = std::env::var_os("PMETAL_EPICHORD_BIN") {
        return path.into();
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && dir.ends_with("Contents/MacOS")
    {
        return dir.join("../Resources/epichord/epichord");
    }
    // The standalone staging script installs under target/. A development
    // GUI starts the workspace CLI without inheriting a shell's PATH.
    #[cfg(debug_assertions)]
    if let Ok(exe) = std::env::current_exe()
        && let Some(target) = exe.parent().and_then(Path::parent)
        && target.ends_with("target")
    {
        let staged = target.join("epichord-mlx-0.33.0/install/bin/epichord");
        if staged.is_file() {
            return staged;
        }
    }
    "epichord".into()
}

// Avoid enumerating the entire Hub cache on external drives. Give Epichord
// the repository directory so it still selects a complete speech snapshot.
fn model_arg(flag: &str, model: &str) -> std::ffi::OsString {
    let mut arg = std::ffi::OsString::from(flag);
    if let Some((owner, name)) = model.split_once('/')
        && !owner.is_empty()
        && !name.is_empty()
        && !name.contains(['/', '@'])
        && !Path::new(model).exists()
    {
        let repo = pmetal_hub::cache_dir().join(format!("models--{owner}--{name}"));
        if repo.join("snapshots").is_dir() {
            arg.push(repo);
            return arg;
        }
    }
    arg.push(model);
    arg
}

fn run(cmd: &mut Command) -> anyhow::Result<Vec<u8>> {
    let output = cmd.env_remove("HF_TOKEN")
        .env_remove("PMETAL_METALLIB_PATH")
        .output()
        .context("could not start Epichord. Run scripts/epichord/stage.sh in a PMetal checkout or set PMETAL_EPICHORD_BIN to the epichord executable")?;
    if !output.status.success() {
        bail!(
            "Epichord failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(output.stdout)
}

pub(super) fn speak(spec: &SpeakSpec) -> anyhow::Result<()> {
    let path = Path::new(&spec.output);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    // Feed arbitrary text through stdin, including leading dashes and long passages.
    let mut text = tempfile::tempfile()?;
    text.write_all(spec.text.as_bytes())?;
    text.rewind()?;
    let mut cmd = Command::new(worker());
    cmd.arg("speak")
        .arg(model_arg("--tts=", &spec.model))
        .arg(format!("--output={}", spec.output))
        .arg("--json")
        .stdin(text);
    if let Some(voice) = &spec.voice {
        cmd.arg(format!("--voice={voice}"));
    }
    if let Some(speed) = spec.speed {
        cmd.arg(format!("--speed={speed}"));
    }
    let summary = run(&mut cmd)?;
    println!("{}", String::from_utf8(summary)?.trim());
    Ok(())
}

#[derive(serde::Deserialize)]
struct ResultText {
    text: String,
    words: Vec<Timing>,
}

#[derive(serde::Deserialize)]
struct Timing {
    text: String,
    start: f64,
    end: f64,
}

pub(super) fn transcribe(
    spec: &TranscribeSpec,
    audio: &[f32],
) -> anyhow::Result<(Transcription, Option<Vec<WordTiming>>)> {
    // Reuse PMetal's decoder so all of its supported containers work with
    // Epichord's WAV-only command. The private directory is removed on return.
    let dir = tempfile::tempdir()?;
    let wav = dir.path().join("input.wav");
    super::speak::write_wav_output(
        wav.to_str().context("non-UTF8 temporary path")?,
        audio,
        16_000,
    )?;
    let mut cmd = Command::new(worker());
    cmd.arg("transcribe")
        .arg(model_arg("--stt=", &spec.model))
        .arg("--json");
    if let Some(lang) = &spec.language {
        cmd.arg(format!("--language={lang}"));
    }
    if spec.mode.as_deref() == Some("clean") {
        cmd.arg("--clean");
    }
    if spec.format == "json" {
        cmd.arg("--timestamps");
    }
    let result: ResultText =
        serde_json::from_slice(&run(cmd.arg(wav))?).context("invalid Epichord transcript")?;
    let words = (spec.format == "json").then(|| {
        result
            .words
            .into_iter()
            .map(|w| WordTiming {
                word: w.text,
                start: w.start,
                end: w.end,
            })
            .collect()
    });
    Ok((
        Transcription {
            text: result.text,
            language: spec.language.clone(),
        },
        words,
    ))
}
