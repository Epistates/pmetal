//! Released Qwen3-ASR and Qwen3-ForcedAligner models against the reference
//! implementation, on a real recording.
//!
//! Skipped unless `QWEN3_ASR_DIR` names a recognizer release and
//! `QWEN3_ASR_REF` the reference's greedy transcript of a clip (float32,
//! eager attention, the clip's samples beside it); or `QWEN3_ALIGNER_DIR` an
//! aligner release and `QWEN3_ALIGNER_REF` the reference's word timings of a
//! clip and its transcript. Run with `--ignored`.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, TranscribeOptions};
use std::collections::HashMap;
use std::path::Path;

struct Reference {
    tensors: HashMap<String, Vec<f32>>,
    metadata: HashMap<String, String>,
}

impl Reference {
    fn load(path: &Path) -> Self {
        let bytes = std::fs::read(path).expect("reference");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes).expect("metadata");
        let tensors = st
            .tensors()
            .into_iter()
            .map(|(key, view)| {
                let data = view
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                (key, data)
            })
            .collect();
        Self {
            tensors,
            metadata: meta.metadata().clone().unwrap_or_default(),
        }
    }
}

fn paths(dir: &str, reference: &str) -> Option<(String, String)> {
    match (std::env::var(dir), std::env::var(reference)) {
        (Ok(dir), Ok(reference)) => Some((dir, reference)),
        _ => {
            eprintln!("{dir} / {reference} not set; skipping");
            None
        }
    }
}

#[test]
#[ignore = "needs a released recognizer and the reference's transcript"]
fn release_writes_the_reference_transcript() {
    let Some((dir, reference)) = paths("QWEN3_ASR_DIR", "QWEN3_ASR_REF") else {
        return;
    };
    let reference = Reference::load(Path::new(&reference));
    let mut asr = Qwen3Asr::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let options = TranscribeOptions {
        language: Some("en".into()),
        context: None,
    };
    let transcript = asr
        .transcribe(&reference.tensors["audio"], &options)
        .expect("transcribe");
    assert_eq!(transcript.text, reference.metadata["text"]);
    assert_eq!(transcript.language.as_deref(), Some("English"));
}

#[test]
#[ignore = "needs a released aligner and the reference's word timings"]
fn release_times_words_as_the_reference_does() {
    let Some((dir, reference)) = paths("QWEN3_ALIGNER_DIR", "QWEN3_ALIGNER_REF") else {
        return;
    };
    let reference = Reference::load(Path::new(&reference));
    let mut aligner =
        Qwen3ForcedAligner::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let words = aligner
        .align(
            &reference.tensors["audio"],
            &reference.metadata["text"],
            Some("English"),
        )
        .expect("align");
    let expected: Vec<String> = serde_json::from_str(&reference.metadata["words"]).expect("words");
    let written: Vec<&str> = words.iter().map(|w| w.word.as_str()).collect();
    assert_eq!(written, expected);
    let times: Vec<f64> = words.iter().flat_map(|w| [w.start, w.end]).collect();
    let expected: Vec<f64> = reference.tensors["fixed_ms"]
        .iter()
        .map(|&ms| f64::from(ms) / 1000.0)
        .collect();
    assert_eq!(times, expected);
}
