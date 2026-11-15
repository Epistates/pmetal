//! A released Qwen3-TTS model against the reference implementation.
//!
//! Skipped unless `QWEN3_TTS_DIR` names a release directory (config, weights,
//! tokenizer, `speech_tokenizer/`) and `QWEN3_TTS_TALKER_REF` the reference's
//! greedy codes for the prompts below (float32, eager attention). Run with
//! `--ignored`.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::{Qwen3Tts, SpeechRequest, SpeechSampling};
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
