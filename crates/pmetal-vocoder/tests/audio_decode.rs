//! Compressed audio decoded by AudioToolbox. The fixtures are half a second
//! of a 440 Hz tone at half scale, 16 kHz stereo, encoded by `afconvert`
//! (FLAC, and AAC in M4A) and by FFmpeg (MP3 with LAME, Opus in Ogg).

use pmetal_vocoder::audio::{Wav, read_audio, read_wav, write_wav_pcm16};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/audio/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The first channel's pitch over the clip's middle half (an encoder's
/// delay and padding sit at the ends), from its rising zero crossings.
fn frequency(wav: &Wav) -> f64 {
    let channel: Vec<f32> = wav
        .samples
        .iter()
        .step_by(usize::from(wav.channels))
        .copied()
        .collect();
    let n = channel.len();
    let channel = &channel[n / 4..3 * n / 4];
    let rising = channel
        .windows(2)
        .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
        .count();
    rising as f64 * f64::from(wav.sample_rate) / channel.len() as f64
}

fn peak(wav: &Wav) -> f32 {
    wav.samples.iter().fold(0.0, |m, s| m.max(s.abs()))
}

#[test]
fn flac_decodes_to_every_frame() {
    let wav = read_audio(&fixture("tone.flac"), 60.0).expect("decode");
    assert_eq!(
        (wav.sample_rate, wav.channels, wav.frames()),
        (16000, 2, 8000)
    );
    assert!(
        (frequency(&wav) - 440.0).abs() < 440.0 * 0.01,
        "{}",
        frequency(&wav)
    );
    assert!((peak(&wav) - 0.5).abs() < 0.01, "{}", peak(&wav));
}

/// AudioToolbox drops the encoder's priming frames, so the clip is as long
/// as the tone.
#[test]
fn aac_in_m4a_decodes_without_its_priming() {
    let wav = read_audio(&fixture("tone.m4a"), 60.0).expect("decode");
    assert_eq!(
        (wav.sample_rate, wav.channels, wav.frames()),
        (16000, 2, 8000)
    );
    assert!(
        (frequency(&wav) - 440.0).abs() < 440.0 * 0.02,
        "{}",
        frequency(&wav)
    );
    assert!((peak(&wav) - 0.5).abs() < 0.05, "{}", peak(&wav));
}

/// An MP3 frame holds 576 samples at this rate, so the clip may run a frame
/// or two long.
#[test]
fn mp3_decodes() {
    let wav = read_audio(&fixture("tone.mp3"), 60.0).expect("decode");
    assert_eq!((wav.sample_rate, wav.channels), (16000, 2));
    assert!((8000..=9500).contains(&wav.frames()), "{}", wav.frames());
    assert!(
        (frequency(&wav) - 440.0).abs() < 440.0 * 0.03,
        "{}",
        frequency(&wav)
    );
    assert!((peak(&wav) - 0.5).abs() < 0.08, "{}", peak(&wav));
}

/// Opus decodes at 48 kHz, whatever the rate it was made from.
#[test]
fn opus_in_ogg_decodes() {
    let wav = read_audio(&fixture("tone.ogg"), 60.0).expect("decode");
    assert_eq!((wav.sample_rate, wav.channels), (48000, 2));
    let seconds = wav.frames() as f64 / 48000.0;
    assert!((0.49..=0.6).contains(&seconds), "{seconds} s");
    assert!(
        (frequency(&wav) - 440.0).abs() < 440.0 * 0.03,
        "{}",
        frequency(&wav)
    );
}

#[test]
fn a_wave_file_reads_as_read_wav_reads_it() {
    let samples: Vec<i16> = (0..1600).map(|i| ((i % 64) * 256 - 8192) as i16).collect();
    let bytes = write_wav_pcm16(&samples, 16000);
    assert_eq!(
        read_audio(&bytes, 60.0).expect("decode"),
        read_wav(&bytes).expect("read")
    );
}

#[test]
fn what_is_not_audio_is_refused() {
    let err =
        read_audio(b"plain text, and not a recording of anything", 60.0).expect_err("refused");
    assert!(err.to_string().contains("not an audio file"), "{err}");
}

#[test]
fn audio_longer_than_allowed_is_refused() {
    let err = read_audio(&fixture("tone.flac"), 0.25).expect_err("refused");
    assert!(err.to_string().contains("longer than"), "{err}");
}
