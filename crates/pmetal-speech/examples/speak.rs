//! Speak a line with a Qwen3-TTS release, write it as a WAV, and report how
//! fast the audio came.
//!
//! ```text
//! cargo run --release -p pmetal-speech --example speak -- \
//!     MODEL_DIR "Hello from PMetal." ryan english out.wav \
//!     [--delivery "quietly, almost a whisper"] [--runs 5] [--seed 1] [--f32]
//! ```
//!
//! The voice is a speaker's name for a CustomVoice model, `designed` for a
//! VoiceDesign model (with `--delivery` describing the voice), or a recording
//! (WAV, FLAC, MP3, M4A, ...) to clone the voice of for a Base model (with `--transcript`, what the
//! recording says, the model reads the recording too).
//!
//! The first synthesis warms the GPU kernels up; the timed runs follow it.
//!
//! `--greedy` takes the most likely codes at every step. `--cache-limit MB`
//! keeps at most that much of the freed GPU buffers for reuse.
//!
//! With `--batch N`, the line is read N ways (N seeds), one at a time and
//! then together ([`Qwen3Tts::synthesize_batch`]), and both timed.
//!
//! With `--json`, for a harness comparing implementations: `FIRST_RESULT` is
//! printed the moment the first (cold) synthesis has its first audio, then
//! one JSON line per timed run (`first_ms`, `total_ms`, `audio_s`), then
//! `SUMMARY` with the GPU memory peak.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::{
    Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions, TtsModelKind, Voice,
};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: speak MODEL_DIR TEXT (SPEAKER | designed | REFERENCE) LANGUAGE [OUT.wav] [--delivery D] [--transcript T] [--runs N] [--seed S] [--f32] [--greedy] [--json] [--batch N] [--cache-limit MB]";
    let (Some(dir), Some(text), Some(speaker), Some(language)) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        return Err(usage.into());
    };
    let mut out: Option<String> = None;
    let (mut delivery, mut transcript, mut runs, mut seed, mut f32, mut json, mut batch) =
        (None, None, 3usize, 1u64, false, false, 0usize);
    let mut sampling = SpeechSampling::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--delivery" => delivery = args.next(),
            "--transcript" => transcript = args.next(),
            "--runs" => runs = args.next().ok_or(usage)?.parse()?,
            "--seed" => seed = args.next().ok_or(usage)?.parse()?,
            "--f32" => f32 = true,
            "--greedy" => sampling = SpeechSampling::greedy(),
            "--cache-limit" => {
                let mb: usize = args.next().ok_or(usage)?.parse()?;
                pmetal_runtime::memory::set_buffer_cache_limit(mb << 20);
            }
            "--json" => json = true,
            "--batch" => batch = args.next().ok_or(usage)?.parse()?,
            other if !other.starts_with("--") && out.is_none() => out = Some(arg),
            _ => return Err(usage.into()),
        }
    }
    if batch == 0 && out.is_none() {
        return Err(usage.into());
    }

    let load = Instant::now();
    let dir = PathBuf::from(dir);
    let mut tts = if f32 {
        Qwen3Tts::from_dir_as(&dir, Dtype::Float32)?
    } else {
        Qwen3Tts::from_dir(&dir)?
    };
    let loaded = pmetal_runtime::memory::get_memory_stats();
    eprintln!(
        "loaded in {:.2}s, {:.2} GB active",
        load.elapsed().as_secs_f64(),
        loaded.used_gb()
    );

    let cloned = match tts.kind() {
        TtsModelKind::Base => {
            let wav = pmetal_vocoder::audio::read_audio(&std::fs::read(&speaker)?, 600.0)?;
            Some(match &transcript {
                Some(text) => {
                    tts.clone_voice_with_transcript(&wav.mono(), wav.sample_rate, text)?
                }
                None => tts.clone_voice(&wav.mono(), wav.sample_rate)?,
            })
        }
        _ => None,
    };
    let voice = match (tts.kind(), &cloned) {
        (TtsModelKind::CustomVoice, _) => Voice::Speaker(&speaker),
        (TtsModelKind::VoiceDesign, _) => Voice::Designed,
        (TtsModelKind::Base, voice) => Voice::Cloned(voice.as_ref().expect("cloned above")),
    };
    let request = SpeechRequest {
        text: &text,
        voice,
        language: &language,
        delivery: delivery.as_deref(),
    };
    let options = SynthesisOptions {
        seed,
        sampling: sampling.clone(),
        ..SynthesisOptions::default()
    };
    if batch > 0 {
        // The line read `batch` ways (seeds `seed`, `seed + 1`, ...), one at
        // a time and then together.
        let options: Vec<SynthesisOptions> = (0..batch as u64)
            .map(|i| SynthesisOptions {
                seed: seed + i,
                sampling: sampling.clone(),
                ..SynthesisOptions::default()
            })
            .collect();
        let lines: Vec<_> = options.iter().map(|o| (request, o)).collect();
        let speak_alone =
            |tts: &mut Qwen3Tts| -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
                lines.iter().map(|(r, o)| Ok(tts.speak(r, o)?)).collect()
            };
        let speak_together =
            |tts: &mut Qwen3Tts| -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
                let mut clips = vec![Vec::new(); lines.len()];
                tts.synthesize_batch(&lines, |line, piece| {
                    clips[line].extend_from_slice(piece);
                    ControlFlow::Continue(())
                })?;
                Ok(clips)
            };
        // Warm up both ways.
        speak_alone(&mut tts)?;
        speak_together(&mut tts)?;
        let start = Instant::now();
        let alone = speak_alone(&mut tts)?;
        let alone_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let together = speak_together(&mut tts)?;
        let together_s = start.elapsed().as_secs_f64();
        let rate = f64::from(tts.sample_rate());
        let audio: f64 = together.iter().map(|c| c.len() as f64 / rate).sum();
        let same = alone.iter().zip(&together).filter(|(a, b)| a == b).count();
        println!(
            "{batch} lines, {audio:.1}s of audio: one at a time {alone_s:.2}s, batched {together_s:.2}s ({:.1}x real time); {same} of {batch} identical to their line alone",
            audio / together_s
        );
        return Ok(());
    }

    // The first synthesis, cold: it warms the GPU kernels up. Its audio is
    // what is written when no timed runs follow.
    let mut samples = Vec::new();
    tts.synthesize(&request, &options, |piece| {
        if json && samples.is_empty() {
            println!("FIRST_RESULT");
        }
        samples.extend_from_slice(piece);
        ControlFlow::Continue(())
    })?;

    let rate = tts.sample_rate();
    let mut first_audio = Vec::new();
    let mut speeds = Vec::new();
    for run in 0..runs {
        samples.clear();
        let report = tts.synthesize(&request, &options, |piece| {
            samples.extend_from_slice(piece);
            ControlFlow::Continue(())
        })?;
        let first = report.first_audio.unwrap_or_default().as_secs_f64() * 1e3;
        let speed = report.speed(rate);
        eprintln!(
            "run {run}: {} frames, {:.2}s of audio, first audio {first:.0} ms, {:.2}s total, {speed:.2}x real time",
            report.frames,
            report.samples as f64 / f64::from(rate),
            report.elapsed.as_secs_f64(),
        );
        if json {
            let line = serde_json::json!({
                "first_ms": first,
                "total_ms": report.elapsed.as_secs_f64() * 1e3,
                "audio_s": report.samples as f64 / f64::from(rate),
            });
            println!("{line}");
        }
        first_audio.push(first);
        speeds.push(speed);
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let peak = pmetal_runtime::memory::get_memory_stats();
    if json {
        println!("SUMMARY {}", serde_json::json!({"peak_gb": peak.peak_gb()}));
    } else if runs > 0 {
        println!(
            "median of {runs}: first audio {:.0} ms, {:.2}x real time; GPU memory {:.2} GB active, {:.2} GB peak",
            median(&mut first_audio),
            median(&mut speeds),
            peak.used_gb(),
            peak.peak_gb()
        );
    }

    let out = out.expect("validated above when batch == 0");
    let pcm = pmetal_vocoder::audio::to_pcm16(&pmetal_runtime::compat::Array::from_f32_slice(
        &samples,
        &[samples.len() as i32],
    ))?;
    std::fs::write(
        &out,
        pmetal_vocoder::audio::write_wav_pcm16(&pcm, rate as u32),
    )?;
    eprintln!("wrote {out}");
    Ok(())
}
