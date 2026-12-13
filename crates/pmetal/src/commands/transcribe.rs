//! `pmetal transcribe`: a recording transcribed by a Qwen3-ASR or Cohere
//! Transcribe 2.0 model, with word timings from Cohere's built-in alignment
//! heads or a Qwen3-ForcedAligner model if one is given.

use anyhow::Context;
use pmetal_core::jobs::TranscribeSpec;
use pmetal_speech::{Qwen3ForcedAligner, SpeechRecognizer, TranscribeOptions};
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

    let mut asr = SpeechRecognizer::from_dir(&dir)
        .with_context(|| format!("could not load the transcription model '{}'", spec.model))?;
    let mut aligner = aligner_dir
        .map(|dir| Qwen3ForcedAligner::from_dir(&dir))
        .transpose()
        .context("could not load the aligner")?;
    if matches!(asr, SpeechRecognizer::Cohere(_)) && spec.prompt.is_some() {
        eprintln!("Warning: Cohere Transcribe 2.0 ignores free-form --prompt vocabulary hints");
    }
    let options = TranscribeOptions {
        language: spec.language.clone(),
        context: spec.prompt.clone(),
    };
    let want_words =
        aligner.is_some() || (spec.format == "json" && asr.supports_native_alignment());
    let start = Instant::now();
    let (transcript, words) = if want_words {
        let (transcript, words) = asr.transcribe_timed(aligner.as_mut(), &audio, &options)?;
        (transcript, Some(words))
    } else {
        (asr.transcribe(&audio, &options)?, None)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn run_transcribe_rejects_unreadable_input_audio() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = TranscribeSpec {
            model: tmp.path().display().to_string(),
            input: tmp.path().join("missing.wav").display().to_string(),
            ..Default::default()
        };
        let err = run_transcribe(spec).await.unwrap_err();
        assert!(err.to_string().contains("--input"), "{err}");
    }
}
