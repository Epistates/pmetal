//! Transcribe a 16 kHz WAV with a Qwen3-ASR release, optionally time its
//! words with a Qwen3-ForcedAligner release, and report how fast.
//!
//! ```text
//! cargo run --release -p pmetal-speech --example transcribe -- \
//!     MODEL_DIR clip.wav [--context "TurboClipboard mcpotion pmetal"] \
//!     [--language English] [--aligner ALIGNER_DIR] [--runs 5] [--f32]
//! ```
//!
//! The first transcription warms the GPU kernels up; the timed runs follow it.
//!
//! With `--list FILE` in place of the clip, every WAV that `FILE` names (one
//! path a line) is transcribed once, and each prints as a line of JSON:
//! `{"file", "text", "ms", "seconds"}`, to score against references.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, TranscribeOptions};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: transcribe MODEL_DIR (AUDIO.wav | --list FILE) [--context C] [--language L] [--aligner DIR] [--runs N] [--f32]";
    let (Some(dir), Some(mut wav)) = (args.next(), args.next()) else {
        return Err(usage.into());
    };
    let list = match wav.as_str() {
        "--list" => {
            wav = args.next().ok_or(usage)?;
            true
        }
        _ => false,
    };
    let (mut options, mut aligner_dir, mut runs, mut f32) =
        (TranscribeOptions::default(), None, 5usize, false);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--context" => options.context = args.next(),
            "--language" => options.language = args.next(),
            "--aligner" => aligner_dir = args.next().map(PathBuf::from),
            "--runs" => runs = args.next().ok_or(usage)?.parse()?,
            "--f32" => f32 = true,
            _ => return Err(usage.into()),
        }
    }

    let load = Instant::now();
    let dir = PathBuf::from(dir);
    let mut asr = if f32 {
        Qwen3Asr::from_dir_as(&dir, Dtype::Float32)?
    } else {
        Qwen3Asr::from_dir(&dir)?
    };
    let mut aligner = aligner_dir
        .map(|dir| match f32 {
            true => Qwen3ForcedAligner::from_dir_as(&dir, Dtype::Float32),
            false => Qwen3ForcedAligner::from_dir(&dir),
        })
        .transpose()?;
    eprintln!(
        "loaded in {:.2}s, {:.2} GB active",
        load.elapsed().as_secs_f64(),
        pmetal_runtime::memory::get_memory_stats().used_gb()
    );

    if list {
        let paths = std::fs::read_to_string(&wav)?;
        let paths: Vec<&str> = paths.lines().filter(|l| !l.trim().is_empty()).collect();
        // Warm up.
        asr.transcribe(&read_clip(paths.first().ok_or("an empty list")?)?, &options)?;
        for path in paths {
            let audio = read_clip(path)?;
            let start = Instant::now();
            let transcript = asr.transcribe(&audio, &options)?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let line = serde_json::json!({
                "file": path,
                "text": transcript.text,
                "ms": ms,
                "seconds": audio.len() as f64 / 16_000.0,
            });
            println!("{line}");
        }
        return Ok(());
    }

    let audio = read_clip(&wav)?;
    let seconds = audio.len() as f64 / 16_000.0;
    // Warm up.
    let mut transcript = asr.transcribe(&audio, &options)?;
    let language = transcript.language.clone();
    if let Some(aligner) = aligner.as_mut() {
        aligner.align(&audio, &transcript.text, language.as_deref())?;
    }

    let (mut transcribe_ms, mut align_ms) = (Vec::new(), Vec::new());
    let mut words = Vec::new();
    for _ in 0..runs {
        let start = Instant::now();
        transcript = asr.transcribe(&audio, &options)?;
        transcribe_ms.push(start.elapsed().as_secs_f64() * 1e3);
        if let Some(aligner) = aligner.as_mut() {
            let start = Instant::now();
            words = aligner.align(&audio, &transcript.text, language.as_deref())?;
            align_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or_default()
    };

    println!(
        "{:?} ({})",
        transcript.text,
        transcript.language.as_deref().unwrap_or("?")
    );
    for w in &words {
        println!("  {:7.3} {:7.3}  {}", w.start, w.end, w.word);
    }
    let memory = pmetal_runtime::memory::get_memory_stats();
    println!(
        "{seconds:.2}s of audio, median of {runs}: transcribed in {:.0} ms{}; GPU memory {:.2} GB active, {:.2} GB peak",
        median(&mut transcribe_ms),
        match aligner {
            Some(_) => format!(", words timed in {:.0} ms", median(&mut align_ms)),
            None => String::new(),
        },
        memory.used_gb(),
        memory.peak_gb()
    );
    Ok(())
}

/// A mono 16 kHz clip from a WAV file.
fn read_clip(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let wav = pmetal_vocoder::audio::read_wav(&std::fs::read(path)?)?;
    if wav.sample_rate != 16_000 {
        return Err(format!(
            "{path}: {} Hz audio; resample it to 16 kHz first",
            wav.sample_rate
        )
        .into());
    }
    Ok(wav.mono())
}
