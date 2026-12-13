//! The Qwen3-TTS 12 Hz codec decoder against the reference implementation.
//!
//! `qwen3_tts_codec.safetensors` holds a small seeded decoder dumped from the
//! reference `Qwen3TTSTokenizerV2Decoder` (two sliding-window layers whose
//! window is shorter than the clip, grouped-query attention, two upsampling
//! stages), random codes, and the reference's output at every stage.
//!
//! The released decoder is checked by `released_decoder_matches_reference`,
//! which is skipped unless `QWEN3_TTS_CODEC_DIR` names the release's
//! `speech_tokenizer/` directory and `QWEN3_TTS_CODEC_REF` the reference's
//! output for it (see the test). Run it with `--ignored`.

use crate::common;

use common::{Fixture, assert_runtime_ok, max_abs_diff, to_vec};
use pmetal_runtime::compat::{Array, ops};
use pmetal_vocoder::codec::{Qwen3TtsCodec, Qwen3TtsCodecConfig};

fn load_synthetic() -> (Qwen3TtsCodec, Fixture) {
    let fx = Fixture::load("qwen3_tts_codec");
    let config = Qwen3TtsCodecConfig::from_json(fx.meta("config")).expect("config");
    let model = Qwen3TtsCodec::from_state_dict(config, 24_000, fx.state_dict("decoder"))
        .expect("load every tensor of the reference decoder");
    (model, fx)
}

/// The reference's audio `[1, 1, samples]` as `[samples]`.
fn reference_audio(fx: &Fixture, key: &str) -> Vec<f32> {
    fx.values(key).to_vec()
}

#[test]
fn decode_matches_reference() {
    let (model, fx) = load_synthetic();
    let codes = fx.array("codes");
    let audio = model.decode(&codes).expect("decode");
    assert_runtime_ok();
    let expected = reference_audio(&fx, "ref.audio");
    assert_eq!(audio.shape(), &[1, expected.len() as i32]);
    let diff = max_abs_diff(&to_vec(&audio), &expected);
    assert!(
        diff < 2e-5,
        "decoded audio differs from the reference by {diff}"
    );
}

#[test]
fn stream_in_uneven_pieces_equals_whole_decode() {
    let (model, fx) = load_synthetic();
    let codes = fx.array("codes");
    let whole = to_vec(&model.decode(&codes).expect("decode"));
    let frames = codes.dim(2);
    let mut stream = model.stream(1);
    let mut streamed = Vec::new();
    let mut start = 0;
    // 1, 2, 3, ... frames per piece: crosses the attention window and every
    // convolution's context at different offsets.
    for size in 1.. {
        if start >= frames {
            break;
        }
        let end = (start + size).min(frames);
        let piece = stream
            .push(&ops::slice_axis(&codes, 2, start, end))
            .expect("push");
        assert_eq!(piece.dim(1), (end - start) * model.samples_per_frame());
        streamed.extend(to_vec(&piece));
        start = end;
    }
    assert_runtime_ok();
    assert_eq!(stream.frames(), frames);
    let diff = max_abs_diff(&streamed, &whole);
    assert!(
        diff < 1e-5,
        "streamed audio differs from the whole decode by {diff}"
    );
}

#[test]
fn batch_rows_decode_independently() {
    let (model, fx) = load_synthetic();
    let codes = fx.array("codes");
    let reversed = {
        let frames = codes.dim(2);
        let idx: Vec<i32> = (0..frames).rev().collect();
        ops::take_axis(&codes, &Array::from_i32_slice(&idx), 2)
    };
    let batch = ops::concatenate_axis(&[&codes, &reversed], 0);
    let both = model.decode(&batch).expect("decode a batch");
    let first = to_vec(&ops::slice_axis(&both, 0, 0, 1));
    let second = to_vec(&ops::slice_axis(&both, 0, 1, 2));
    let alone = to_vec(&model.decode(&reversed).expect("decode alone"));
    assert!(max_abs_diff(&first, &reference_audio(&fx, "ref.audio")) < 2e-5);
    assert!(max_abs_diff(&second, &alone) < 1e-5);
}

#[test]
fn rejects_codes_of_the_wrong_shape() {
    let (model, _) = load_synthetic();
    let codes = Array::from_i32_slice(&[0; 12]).reshape(&[1, 3, 4]);
    assert!(model.decode(&codes).is_err());
}

#[test]
fn stream_rejects_mismatched_batch_and_accepts_zero_frames() {
    let (model, fx) = load_synthetic();
    let codes = fx.array("codes");
    let mut stream = model.stream(2);
    assert!(stream.push(&codes).is_err());
    let empty = ops::slice_axis(&codes, 2, 0, 0);
    let mut s1 = model.stream(1);
    let out = s1.push(&empty).expect("empty push");
    assert_eq!(out.shape(), &[1, 0]);
    assert_eq!(s1.frames(), 0);
}

#[test]
#[ignore = "needs the released decoder and its reference output"]
fn released_decoder_matches_reference() {
    // QWEN3_TTS_CODEC_DIR: the release's `speech_tokenizer/` directory.
    // QWEN3_TTS_CODEC_REF: `codes` and `audio` from the reference decoder.
    let dir = std::env::var_os("QWEN3_TTS_CODEC_DIR")
        .expect("set QWEN3_TTS_CODEC_DIR and QWEN3_TTS_CODEC_REF to run this #[ignore] test");
    let reference = std::env::var_os("QWEN3_TTS_CODEC_REF")
        .expect("set QWEN3_TTS_CODEC_DIR and QWEN3_TTS_CODEC_REF to run this #[ignore] test");
    let model = Qwen3TtsCodec::from_dir(std::path::Path::new(&dir)).expect("load the release");
    let fx = Fixture::load_path(std::path::Path::new(&reference));
    let codes = fx.array("codes");
    let expected = reference_audio(&fx, "audio");
    let audio = to_vec(&model.decode(&codes).expect("decode"));
    assert_runtime_ok();
    let diff = max_abs_diff(&audio, &expected);
    let signal: f32 = expected.iter().map(|x| x * x).sum();
    let noise: f32 = audio
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let snr_db = 10.0 * (signal / noise.max(f32::MIN_POSITIVE)).log10();
    eprintln!("released decoder: max |diff| {diff:.3e}, SNR {snr_db:.1} dB");
    assert!(
        diff < 1e-3 && snr_db > 60.0,
        "max |diff| {diff}, SNR {snr_db} dB"
    );

    // Streaming in 4-frame pieces (320 ms) gives the same audio.
    let mut stream = model.stream(1);
    let mut streamed = Vec::new();
    let frames = codes.dim(2);
    let mut start = 0;
    while start < frames {
        let end = (start + 4).min(frames);
        streamed.extend(to_vec(
            &stream
                .push(&ops::slice_axis(&codes, 2, start, end))
                .expect("push"),
        ));
        start = end;
    }
    let stream_diff = max_abs_diff(&streamed, &audio);
    assert!(stream_diff < 1e-4, "streaming differs by {stream_diff}");
}
