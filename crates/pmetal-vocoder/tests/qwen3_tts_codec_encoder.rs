//! The Qwen3-TTS codec's encoder (Mimi's) against the reference.
//!
//! `tests/fixtures/qwen3_tts_codec_encoder.safetensors` holds a tiny seeded
//! encoder dumped from transformers' `MimiModel` (two stages of strides 3 and
//! 2, two transformer layers, four codebooks of 32), under the `encoder.`
//! prefix the speech tokenizer stores it with, 1000 samples of random audio,
//! and the reference's codes for them: 84 frames of 12 samples, the last one
//! padded.

use crate::common;

use common::{Fixture, assert_runtime_ok};
use pmetal_vocoder::codec::{CodecEncoderConfig, Qwen3TtsCodecEncoder};

#[test]
fn encoder_codes_match_reference() {
    let fx = Fixture::load("qwen3_tts_codec_encoder");
    let config: CodecEncoderConfig = serde_json::from_str(fx.meta("config")).expect("config");
    let encoder = Qwen3TtsCodecEncoder::from_state_dict(config, fx.state_dict("encoder"))
        .expect("load every tensor of the reference encoder");
    let codes = encoder.encode(fx.values("audio"), 4).expect("encode");
    let expected: Vec<Vec<u32>> = fx
        .values("codes")
        .chunks(4)
        .map(|frame| frame.iter().map(|&c| c as u32).collect())
        .collect();
    assert_eq!(codes.len(), 84);
    let first_difference = codes.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!(first_difference, None, "the first frame whose codes differ");
    // Fewer codebooks: a prefix of the same codes.
    let two = encoder.encode(fx.values("audio"), 2).expect("encode");
    assert!(two.iter().zip(&expected).all(|(a, b)| a[..] == b[..2]));
    assert!(
        encoder.encode(&[], 4).expect("empty audio").is_empty(),
        "empty audio should produce zero frames"
    );
    // Chunked sliding-window encoding must match single-pass codes exactly.
    let chunked = encoder
        .encode_chunked(fx.values("audio"), 4, 32)
        .expect("chunked encode");
    assert_eq!(chunked, expected, "chunked codes must match single-pass");
    assert_runtime_ok();
}
