//! Real-checkpoint parity harness for ACE-Music-V1-Flash.
//!
//! Run with:
//! ```text
//! PMETAL_ACE_MUSIC_DIR=<ace-snapshot> cargo test --release -p pmetal-music --test real_weights -- --ignored --nocapture
//! ```

use std::path::PathBuf;

use pmetal_music::{
    AceMusicPipeline, CHANNELS, MusicPipelineConfig, MusicPrecision, MusicRequest, SAMPLE_RATE,
};

fn env_dir(name: &str) -> PathBuf {
    let dir = std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must be set to a local ACE-Music checkpoint directory"));
    assert!(dir.is_dir(), "{name} does not exist: {}", dir.display());
    dir
}

#[test]
#[ignore = "requires PMETAL_ACE_MUSIC_DIR"]
fn real_weights_ace_music_shape_finiteness_and_determinism() {
    let dir = env_dir("PMETAL_ACE_MUSIC_DIR");
    let cfg = MusicPipelineConfig {
        precision: MusicPrecision::Bf16,
        ..MusicPipelineConfig::default()
    };
    let mut pipe = AceMusicPipeline::from_dir(&dir, cfg).expect("load AceMusicPipeline");

    let mut req = MusicRequest::new("warm ambient piano loop");
    req.duration = Some(2.0);
    req.steps = Some(4);
    req.seed = 123;
    req.abc = false;

    let rep_a = pipe.compose(&req, None).expect("compose run 1");
    let rep_b = pipe.compose(&req, None).expect("compose run 2");

    assert_eq!(rep_a.sample_rate, SAMPLE_RATE);
    assert_eq!(rep_a.channels, CHANNELS);
    assert!(!rep_a.pcm_i16.is_empty(), "empty ACE-Music PCM output");
    assert_eq!(rep_a.pcm_i16.len() % usize::from(CHANNELS), 0);
    assert!(rep_a.seconds_elapsed.is_finite() && rep_a.seconds_elapsed >= 0.0);

    let wav_a = rep_a.to_wav_bytes().expect("encode WAV");
    let decoded_a = pmetal_vocoder::audio::read_wav(&wav_a).expect("decode WAV");
    assert_eq!(
        (decoded_a.sample_rate, decoded_a.channels),
        (SAMPLE_RATE, CHANNELS)
    );
    assert!(decoded_a.samples.iter().all(|s| s.is_finite()));

    assert_eq!(rep_a.music_tokens, rep_b.music_tokens, "LM tokens diverged");
    assert_eq!(rep_a.pcm_i16, rep_b.pcm_i16, "PCM output not deterministic");

    if let Some(ref_path) = std::env::var_os("PMETAL_ACE_MUSIC_REF_WAV").map(PathBuf::from) {
        let ref_bytes = std::fs::read(&ref_path).expect("read PMETAL_ACE_MUSIC_REF_WAV");
        let ref_wav = pmetal_vocoder::audio::read_wav(&ref_bytes).expect("decode reference WAV");
        assert_eq!(ref_wav.sample_rate, SAMPLE_RATE);
        let n = decoded_a.samples.len().min(ref_wav.samples.len());
        assert!(n > 0);
        let mse: f64 = decoded_a.samples[..n]
            .iter()
            .zip(&ref_wav.samples[..n])
            .map(|(&x, &y)| {
                let d = f64::from(x - y);
                d * d
            })
            .sum::<f64>()
            / n as f64;
        eprintln!("[ace-music] vs reference RMSE={:.6}", mse.sqrt());
        assert!(mse.sqrt() < 0.25, "ACE-Music reference divergence too high");
    }
}
