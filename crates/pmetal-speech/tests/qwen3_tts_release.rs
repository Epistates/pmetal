//! A released Qwen3-TTS model against the reference implementation.
//!
//! Skipped unless `QWEN3_TTS_DIR` names a release directory (config, weights,
//! tokenizer, `speech_tokenizer/`) and `QWEN3_TTS_TALKER_REF` the reference's
//! greedy codes for the prompts below (float32, eager attention). Run with
//! `--ignored`.

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_speech::{AudioChunking, Qwen3Tts, SpeechRequest, SpeechSampling, SynthesisOptions};
use std::ops::ControlFlow;
use std::path::Path;

fn reference_codes(path: &Path, case: usize) -> (Vec<u32>, usize) {
    let bytes = std::fs::read(path).expect("reference");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
    let view = st.tensor(&format!("case{case}.codes")).expect("codes");
    let groups = view.shape()[1];
    let codes = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b) as u32)
        .collect();
    (codes, groups)
}

#[test]
#[ignore = "needs a released model and the reference's codes"]
fn release_generates_the_reference_codes() {
    let (Some(dir), Some(reference)) = (
        std::env::var_os("QWEN3_TTS_DIR"),
        std::env::var_os("QWEN3_TTS_TALKER_REF"),
    ) else {
        eprintln!("QWEN3_TTS_DIR / QWEN3_TTS_TALKER_REF not set; skipping");
        return;
    };
    let mut tts = Qwen3Tts::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let requests = [
        SpeechRequest {
            text: "Hello from pmetal, speaking natively on Apple silicon.",
            speaker: "ryan",
            language: "english",
            delivery: None,
        },
        SpeechRequest {
            text: "Quietly now.",
            speaker: "aiden",
            language: "auto",
            delivery: Some("quietly, almost a whisper"),
        },
    ];
    for (case, request) in requests.iter().enumerate() {
        let (expected, groups) = reference_codes(Path::new(&reference), case);
        let frames = expected.len() / groups;
        // The reference drew 60 talker tokens: up to 59 complete frames.
        let sampling = SpeechSampling {
            max_frames: 59,
            ..SpeechSampling::greedy()
        };
        let got = tts
            .generate_codes(request, &sampling, 0, |_| ControlFlow::Continue(()))
            .expect("generate");
        let got: Vec<u32> = got.concat();
        let first_difference = got
            .chunks(groups)
            .zip(expected.chunks(groups))
            .position(|(a, b)| a != b);
        assert_eq!(
            first_difference, None,
            "case {case}: frames differ from frame {first_difference:?} of {frames}"
        );
        assert_eq!(got.len(), expected.len(), "case {case}: frame count");
        eprintln!("case {case}: {frames} frames identical to the reference");
    }
}

#[test]
#[ignore = "needs a released model"]
fn streamed_audio_is_the_clip_decoded_whole_and_a_seed_repeats_it() {
    let Some(dir) = std::env::var_os("QWEN3_TTS_DIR") else {
        eprintln!("QWEN3_TTS_DIR not set; skipping");
        return;
    };
    let mut tts = Qwen3Tts::from_dir(Path::new(&dir)).expect("load");
    let request = SpeechRequest {
        text: "Streaming should not change a single sample.",
        speaker: "ryan",
        language: "english",
        delivery: Some("bright and quick"),
    };
    let options = SynthesisOptions {
        seed: 42,
        chunking: AudioChunking { first: 1, rest: 3 },
        ..SynthesisOptions::default()
    };
    let mut pieces = Vec::new();
    let report = tts
        .synthesize(&request, &options, |piece| {
            pieces.push(piece.to_vec());
            ControlFlow::Continue(())
        })
        .expect("synthesize");
    assert!(pieces.len() > 2, "the clip came in {} pieces", pieces.len());
    assert_eq!(pieces[0].len(), 1920, "the first piece is one frame");
    let streamed: Vec<f32> = pieces.concat();
    assert_eq!(report.samples, streamed.len());

    // The same seed: the same codes, decoded whole, are the same audio.
    let codes = tts
        .generate_codes(&request, &options.sampling, options.seed, |_| {
            ControlFlow::Continue(())
        })
        .expect("codes");
    let (frames, groups) = (codes.len() as i32, codes[0].len() as i32);
    let flat: Vec<i32> = codes.concat().iter().map(|&c| c as i32).collect();
    let codes = Array::from_i32_slice(&flat)
        .reshape(&[frames, groups])
        .transpose_axes(&[1, 0])
        .reshape(&[1, groups, frames]);
    let whole = tts.codec().decode(&codes).expect("decode");
    let whole = whole.as_slice::<f32>();
    assert_eq!(whole.len(), streamed.len());
    let diff = whole
        .iter()
        .zip(&streamed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff < 1e-3,
        "streamed audio differs from the whole decode by {diff}"
    );

    // Another seed is another take.
    let other = tts
        .speak(
            &request,
            &SynthesisOptions {
                seed: 43,
                ..options.clone()
            },
        )
        .expect("another take");
    assert_ne!(
        other, streamed,
        "seed 43 read the line exactly as seed 42 did"
    );
}
