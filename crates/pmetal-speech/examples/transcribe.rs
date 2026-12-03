//! Transcribe a WAV file with a Qwen3-ASR release, optionally time its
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
//!
//! With `--stream SECONDS`, each clip (or each of `--list`) is streamed a
//! tenth of a second at a time, transcribed every SECONDS of audio
//! ([`Qwen3Asr::stream`]), its segments closed at a pause after `--segment` seconds (default 60), and
//! printed as JSON: each update's time and transcript, then the last.
//!
//! `--cache-limit MB` keeps at most that much of the freed GPU buffers for
//! reuse.
//!
//! With `--batch` and several clips, they are transcribed one at a time and
//! then together ([`Qwen3Asr::transcribe_batch`]), and both timed.
//!
//! With `--json` and one or more clips, for a harness comparing
//! implementations: `FIRST_RESULT` is printed once the first clip's cold
//! transcription is done, then for each clip one warm-up and `--runs` timed
//! transcriptions as JSON lines (`clip`, `seconds`, `ms`, `text`), then
//! `SUMMARY` with the GPU memory peak.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, StreamOptions, TranscribeOptions};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: transcribe MODEL_DIR (AUDIO.wav... | --list FILE) [--context C] [--language L] [--aligner DIR] [--runs N] [--f32] [--json] [--batch] [--stream SECONDS [--segment SECONDS]] [--cache-limit MB]";
    let Some(dir) = args.next() else {
        return Err(usage.into());
    };
    let mut args = args.peekable();
    let mut clips = Vec::new();
    while let Some(clip) = args.next_if(|a| !a.starts_with("--")) {
        clips.push(clip);
    }
    let list = match args.next_if(|a| a == "--list") {
        Some(_) => Some(args.next().ok_or(usage)?),
        None => None,
    };
    if clips.is_empty() == list.is_none() {
        return Err(usage.into());
    }
    let (mut options, mut aligner_dir, mut runs, mut f32, mut json, mut batch) = (
        TranscribeOptions::default(),
        None,
        5usize,
        false,
        false,
        false,
    );
    let mut stream: Option<f64> = None;
    let mut segment_seconds: Option<f64> = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--json" => json = true,
            "--context" => options.context = args.next(),
            "--language" => options.language = args.next(),
            "--aligner" => aligner_dir = args.next().map(PathBuf::from),
            "--runs" => runs = args.next().ok_or(usage)?.parse()?,
            "--f32" => f32 = true,
            "--batch" => batch = true,
            "--stream" => stream = Some(args.next().ok_or(usage)?.parse()?),
            "--segment" => segment_seconds = Some(args.next().ok_or(usage)?.parse()?),
            "--cache-limit" => {
                let mb: usize = args.next().ok_or(usage)?.parse()?;
                pmetal_runtime::memory::set_buffer_cache_limit(mb << 20);
            }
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

    if let Some(chunk_seconds) = stream {
        let paths: Vec<String> = match &list {
            Some(list) => std::fs::read_to_string(list)?
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(str::to_owned)
                .collect(),
            None => clips.clone(),
        };
        let stream_options = StreamOptions {
            transcribe: options.clone(),
            chunk_seconds,
            segment_seconds: segment_seconds.or(StreamOptions::default().segment_seconds),
            ..StreamOptions::default()
        };
        // Warm up.
        let first = read_clip(paths.first().ok_or("no clips")?)?;
        let mut warm = asr.stream(stream_options.clone())?;
        warm.push(&mut asr, &first)?;
        warm.finish(&mut asr)?;
        for path in &paths {
            let audio = read_clip(path)?;
            let mut s = asr.stream(stream_options.clone())?;
            let mut updates = Vec::new();
            // A tenth of a second at a time, as a microphone delivers it.
            for piece in audio.chunks(1_600) {
                let start = Instant::now();
                if s.push(&mut asr, piece)?.is_some() {
                    updates.push((
                        s.seconds(),
                        start.elapsed().as_secs_f64() * 1e3,
                        s.transcript().text.clone(),
                    ));
                }
            }
            let start = Instant::now();
            let text = s.finish(&mut asr)?.text.clone();
            let finish_ms = start.elapsed().as_secs_f64() * 1e3;
            let line = serde_json::json!({
                "file": path,
                "seconds": audio.len() as f64 / 16_000.0,
                "text": text,
                "finish_ms": finish_ms,
                "updates": updates
                    .iter()
                    .map(|(at, ms, text)| serde_json::json!({"at": at, "ms": ms, "text": text}))
                    .collect::<Vec<_>>(),
            });
            println!("{line}");
        }
        return Ok(());
    }

    if let Some(list) = list {
        let paths = std::fs::read_to_string(&list)?;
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

    if json {
        let audio: Vec<Vec<f32>> = clips
            .iter()
            .map(|c| read_clip(c))
            .collect::<Result<_, _>>()?;
        // The first clip's cold transcription.
        asr.transcribe(&audio[0], &options)?;
        println!("FIRST_RESULT");
        for (clip, audio) in clips.iter().zip(&audio) {
            asr.transcribe(audio, &options)?;
            for _ in 0..runs {
                let start = Instant::now();
                let transcript = asr.transcribe(audio, &options)?;
                let line = serde_json::json!({
                    "clip": clip,
                    "seconds": audio.len() as f64 / 16_000.0,
                    "ms": start.elapsed().as_secs_f64() * 1e3,
                    "text": transcript.text,
                });
                println!("{line}");
            }
        }
        let peak = pmetal_runtime::memory::get_memory_stats().peak_gb();
        println!("SUMMARY {}", serde_json::json!({"peak_gb": peak}));
        return Ok(());
    }

    if batch {
        let audio: Vec<Vec<f32>> = clips
            .iter()
            .map(|c| read_clip(c))
            .collect::<Result<_, _>>()?;
        let recordings: Vec<(&[f32], &TranscribeOptions)> =
            audio.iter().map(|a| (a.as_slice(), &options)).collect();
        // Warm up both ways.
        let alone = audio
            .iter()
            .map(|a| asr.transcribe(a, &options))
            .collect::<Result<Vec<_>, _>>()?;
        let together = asr.transcribe_batch(&recordings)?;
        let (mut one_ms, mut batch_ms) = (Vec::new(), Vec::new());
        for _ in 0..runs {
            let start = Instant::now();
            for a in &audio {
                asr.transcribe(a, &options)?;
            }
            one_ms.push(start.elapsed().as_secs_f64() * 1e3);
            let start = Instant::now();
            asr.transcribe_batch(&recordings)?;
            batch_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
        for (clip, (one, both)) in clips.iter().zip(alone.iter().zip(&together)) {
            let differs = if one.text == both.text {
                String::new()
            } else {
                format!(" (alone: {:?})", one.text)
            };
            println!("{clip}: {:?}{differs}", both.text);
        }
        let seconds: f64 = audio.iter().map(|a| a.len() as f64 / 16_000.0).sum();
        println!(
            "{} clips, {seconds:.1}s of audio, median of {runs}: one at a time {:.0} ms, batched {:.0} ms",
            clips.len(),
            median(&mut one_ms),
            median(&mut batch_ms)
        );
        return Ok(());
    }

    let audio = read_clip(&clips[0])?;
    let seconds = audio.len() as f64 / 16_000.0;
    // Warm up.
    let mut transcript = asr.transcribe(&audio, &options)?;
    if let Some(aligner) = aligner.as_mut() {
        asr.transcribe_timed(aligner, &audio, &options)?;
    }

    let (mut transcribe_ms, mut timed_ms) = (Vec::new(), Vec::new());
    let mut words = Vec::new();
    for _ in 0..runs {
        let start = Instant::now();
        transcript = asr.transcribe(&audio, &options)?;
        transcribe_ms.push(start.elapsed().as_secs_f64() * 1e3);
        if let Some(aligner) = aligner.as_mut() {
            let start = Instant::now();
            (transcript, words) = asr.transcribe_timed(aligner, &audio, &options)?;
            timed_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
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
            Some(_) => format!(", with its words timed in {:.0} ms", median(&mut timed_ms)),
            None => String::new(),
        },
        memory.used_gb(),
        memory.peak_gb()
    );
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or_default()
}

/// A recording as the recognizer reads it: mono, resampled to 16 kHz.
fn read_clip(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    Ok(pmetal_speech::stt::clip_from_bytes(
        &std::fs::read(path)?,
        pmetal_speech::stt::MAX_LOCAL_CLIP_SECONDS,
    )?)
}
