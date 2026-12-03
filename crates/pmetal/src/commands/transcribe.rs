//! `pmetal transcribe`: a recording transcribed by a Qwen3-ASR model, its
//! words timed by a Qwen3-ForcedAligner model if one is given.

use anyhow::Context;
use pmetal_core::jobs::TranscribeSpec;
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, TranscribeOptions};
use std::time::Instant;

pub(crate) async fn run_transcribe(spec: TranscribeSpec) -> anyhow::Result<()> {
    let dir = pmetal_hub::resolve_model_path(&spec.model, None, None).await?;
    let aligner_dir = match spec.aligner.as_deref() {
        Some(id) => Some(pmetal_hub::resolve_model_path(id, None, None).await?),
        None => None,
    };
    let bytes = std::fs::read(&spec.input)
        .with_context(|| format!("--input: could not read '{}'", spec.input))?;
    let audio =
        pmetal_speech::stt::clip_from_bytes(&bytes, pmetal_speech::stt::MAX_LOCAL_CLIP_SECONDS)
            .with_context(|| format!("--input: '{}' is not a recording this reads", spec.input))?;

    let mut asr = Qwen3Asr::from_dir(&dir)
        .with_context(|| format!("could not load the transcription model '{}'", spec.model))?;
    let mut aligner = aligner_dir
        .map(|dir| Qwen3ForcedAligner::from_dir(&dir))
        .transpose()
        .context("could not load the aligner")?;
    let options = TranscribeOptions {
        language: spec.language.clone(),
        context: spec.prompt.clone(),
    };
    let start = Instant::now();
    let (transcript, words) = match aligner.as_mut() {
        Some(aligner) => {
            let (transcript, words) = asr.transcribe_timed(aligner, &audio, &options)?;
            (transcript, Some(words))
        }
        None => (asr.transcribe(&audio, &options)?, None),
    };
    let elapsed = start.elapsed().as_secs_f64();
    let seconds = audio.len() as f64 / 16_000.0;

    let out = match spec.format.as_str() {
        "json" => {
            let mut body = serde_json::json!({
                "text": transcript.text,
                "language": transcript.language,
                "duration": seconds,
            });
            if let Some(words) = &words {
                body["words"] = words
                    .iter()
                    .map(|w| serde_json::json!({"word": w.word, "start": w.start, "end": w.end}))
                    .collect();
            }
            format!("{}\n", serde_json::to_string_pretty(&body)?)
        }
        _ => format!("{}\n", transcript.text),
    };
    match spec.output.as_deref() {
        Some(path) => {
            std::fs::write(path, &out)
                .with_context(|| format!("--output: could not write '{path}'"))?;
            eprintln!(
                "Wrote {path}: {seconds:.1} s of audio transcribed in {elapsed:.2} s ({:.0}x real time)",
                seconds / elapsed.max(1e-9)
            );
        }
        None => print!("{out}"),
    }
    Ok(())
}
