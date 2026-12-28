//! Real-checkpoint parity harnesses for Kokoro TTS and Whisper STT.
//!
//! Run with:
//! ```text
//! PMETAL_KOKORO_DIR=<kokoro-snapshot> cargo test --release -p pmetal-speech --test integration -- --ignored kokoro --nocapture
//! PMETAL_WHISPER_DIR=<whisper-snapshot> cargo test --release -p pmetal-speech --test integration -- --ignored whisper --nocapture
//! ```

use std::path::PathBuf;

use pmetal_speech::stt::features::SAMPLE_RATE as STT_SAMPLE_RATE;
use pmetal_speech::stt::{TranscribeOptions, WhisperAsr};
use pmetal_speech::tts::KokoroTts;

fn env_dir(name: &str) -> PathBuf {
    let dir = std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must be set to a local checkpoint directory"));
    assert!(dir.is_dir(), "{name} does not exist: {}", dir.display());
    dir
}

#[test]
#[ignore = "requires PMETAL_KOKORO_DIR"]
fn real_weights_kokoro_finiteness_and_determinism() {
    let dir = env_dir("PMETAL_KOKORO_DIR");
    let tts = KokoroTts::from_dir(&dir).expect("load KokoroTts");
    assert_eq!(tts.sample_rate(), 24_000);
    let voices = tts.voices();
    assert!(!voices.is_empty(), "Kokoro bundle must expose >=1 voice");
    let voice = &voices[0];

    let a = tts
        .synthesize("həˈloʊ wɜːld", voice, 1.0)
        .expect("kokoro run 1");
    let b = tts
        .synthesize("həˈloʊ wɜːld", voice, 1.0)
        .expect("kokoro run 2");
    assert!(!a.is_empty(), "empty Kokoro waveform");
    assert!(a.iter().all(|s| s.is_finite()), "non-finite Kokoro sample");
    assert_eq!(a.len(), b.len(), "Kokoro output length diverged");
    // iSTFTNet adds stochastic 0.003 Gaussian excitation noise; compare energy/RMS.
    let rms = |xs: &[f32]| -> f64 {
        (xs.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / xs.len() as f64).sqrt()
    };
    let rms_diff = (rms(&a) - rms(&b)).abs();
    assert!(
        rms_diff < 0.05,
        "Kokoro RMS diverged across runs: {rms_diff}"
    );

    if let Some(ref_path) = std::env::var_os("PMETAL_KOKORO_REF_WAV").map(PathBuf::from) {
        let bytes = std::fs::read(&ref_path).expect("read PMETAL_KOKORO_REF_WAV");
        let wav = pmetal_vocoder::audio::read_wav(&bytes).expect("decode Kokoro reference WAV");
        assert_eq!(wav.sample_rate, tts.sample_rate());
        let n = a.len().min(wav.samples.len());
        assert!(n > 0);
        let mse: f64 = a[..n]
            .iter()
            .zip(&wav.samples[..n])
            .map(|(&x, &y)| {
                let d = f64::from(x - y);
                d * d
            })
            .sum::<f64>()
            / n as f64;
        eprintln!("[kokoro] vs reference RMSE={:.6}", mse.sqrt());
        assert!(mse.sqrt() < 0.2, "Kokoro reference divergence too high");
    }
}

#[test]
#[ignore = "requires PMETAL_WHISPER_DIR"]
fn real_weights_whisper_shape_and_determinism() {
    let dir = env_dir("PMETAL_WHISPER_DIR");
    let mut asr = WhisperAsr::from_dir(&dir).expect("load WhisperAsr");
    let audio = if let Some(wav_path) = std::env::var_os("PMETAL_WHISPER_WAV").map(PathBuf::from) {
        let bytes = std::fs::read(&wav_path).expect("read PMETAL_WHISPER_WAV");
        pmetal_vocoder::audio::read_wav(&bytes)
            .expect("decode PMETAL_WHISPER_WAV")
            .samples
    } else {
        vec![0.0f32; STT_SAMPLE_RATE as usize]
    };
    let opts = TranscribeOptions {
        language: Some("en".to_string()),
        ..TranscribeOptions::default()
    };
    let a = asr.transcribe(&audio, &opts).expect("whisper run 1");
    let b = asr.transcribe(&audio, &opts).expect("whisper run 2");
    assert_eq!(a.text, b.text, "Whisper greedy output not deterministic");

    if let Some(expected) = std::env::var_os("PMETAL_WHISPER_REF_TEXT") {
        let expected = expected.to_string_lossy();
        assert_eq!(
            a.text.trim().to_ascii_lowercase(),
            expected.trim().to_ascii_lowercase(),
            "Whisper transcript mismatch"
        );
    }
}
