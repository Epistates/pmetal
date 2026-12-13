//! `pmetal speak`: a line spoken by a Qwen3-TTS model, written as a WAV file.

use anyhow::{Context, bail};
use pmetal_core::jobs::SpeakSpec;
use pmetal_speech::{
    Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions, TtsModelKind, Voice,
};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

/// The longest recording a voice is cloned from, in seconds; a few seconds
/// are enough.
const MAX_REFERENCE_SECONDS: f64 = 600.0;

pub(crate) async fn run_speak(spec: SpeakSpec) -> anyhow::Result<()> {
    let dir = pmetal_hub::resolve_model_path(&spec.model, None, None).await?;
    if !dir.join("speech_tokenizer").join("config.json").is_file() {
        bail!(
            "--model {} is not a Qwen3-TTS model: {} has no speech_tokenizer/config.json",
            spec.model,
            dir.display()
        );
    }
    let mut tts = Qwen3Tts::from_dir(&dir)
        .with_context(|| format!("could not load the speech model '{}'", spec.model))?;
    let kind = tts.kind();

    let cloned = match (kind, spec.reference.as_deref()) {
        (TtsModelKind::Base, Some(path)) => {
            let bytes = std::fs::read(path)
                .with_context(|| format!("--reference: could not read '{path}'"))?;
            let wav = pmetal_vocoder::audio::read_audio(&bytes, MAX_REFERENCE_SECONDS)
                .with_context(|| format!("--reference: '{path}' is not a recording this reads"))?;
            Some(match spec.reference_text.as_deref() {
                Some(text) => {
                    tts.clone_voice_with_transcript(&wav.mono(), wav.sample_rate, text)?
                }
                None => tts.clone_voice(&wav.mono(), wav.sample_rate)?,
            })
        }
        (TtsModelKind::Base, None) => {
            bail!("a Base model speaks in a voice cloned from a recording: give --reference")
        }
        (_, Some(_)) => bail!("only a Base model clones a voice; this is a {kind:?} model"),
        (_, None) => None,
    };
    let voice = match (kind, spec.voice.as_deref(), cloned.as_ref()) {
        (TtsModelKind::CustomVoice, Some(name), _) => Voice::Speaker(name),
        (TtsModelKind::CustomVoice, None, _) => bail!(
            "a CustomVoice model speaks in its named speakers: give --voice (one of {})",
            tts.speakers().join(", ")
        ),
        (_, Some(name), _) => bail!(
            "--voice {name}: only a CustomVoice model has named speakers; this is a {kind:?} model"
        ),
        (TtsModelKind::VoiceDesign, None, _) => Voice::Designed,
        (TtsModelKind::Base, None, Some(voice)) => Voice::Cloned(voice),
        (TtsModelKind::Base, None, None) => unreachable!("a Base model has its recording"),
    };
    let request = SpeechRequest {
        text: &spec.text,
        voice,
        language: &spec.language,
        delivery: spec.instructions.as_deref(),
    };
    let mut sampling = SpeechSampling::default().with(
        spec.temperature,
        spec.top_k,
        spec.top_p,
        spec.repetition_penalty,
    );
    if let Some(max_frames) = spec.max_frames {
        sampling.max_frames = max_frames;
    }
    let text_input = match spec.text_input.as_deref() {
        Some("prompt") => Some(pmetal_speech::TextInput::Prompt),
        Some("interleaved") => Some(pmetal_speech::TextInput::Interleaved),
        Some(other) => {
            bail!("--text-input: unknown mode '{other}'; expected prompt or interleaved")
        }
        None => None,
    };
    let options = SynthesisOptions {
        seed: spec.seed,
        sampling,
        text_input,
        ..SynthesisOptions::default()
    };

    let start = Instant::now();
    let mut samples = Vec::new();
    let report = tts.synthesize(&request, &options, |piece| {
        samples.extend_from_slice(piece);
        ControlFlow::Continue(())
    })?;
    let rate = tts.sample_rate();
    let pcm = pmetal_vocoder::audio::to_pcm16(&pmetal_runtime::compat::Array::from_f32_slice(
        &samples,
        &[samples.len() as i32],
    ))?;
    if let Some(parent) = Path::new(&spec.output)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("--output: could not create '{}'", parent.display()))?;
    }
    std::fs::write(
        &spec.output,
        pmetal_vocoder::audio::write_wav_pcm16(&pcm, rate as u32),
    )
    .with_context(|| format!("--output: could not write '{}'", spec.output))?;

    let seconds = samples.len() as f64 / f64::from(rate);
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "Wrote {} ({seconds:.2} s of speech) in {elapsed:.2} s: first audio after {} ms, {:.1}x real time",
        spec.output,
        report.first_audio.unwrap_or_default().as_millis(),
        seconds / elapsed.max(1e-9)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn run_speak_rejects_directory_without_speech_tokenizer() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = SpeakSpec {
            model: tmp.path().display().to_string(),
            text: "Hello".into(),
            ..Default::default()
        };
        let err = run_speak(spec).await.unwrap_err();
        assert!(err.to_string().contains("not a Qwen3-TTS model"), "{err}");
    }
}
