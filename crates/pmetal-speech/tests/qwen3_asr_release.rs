//! Released Qwen3-ASR and Qwen3-ForcedAligner models against the reference
//! implementation, on a real recording.
//!
//! Skipped unless `QWEN3_ASR_DIR` names a recognizer release and
//! `QWEN3_ASR_REF` the reference's greedy transcript of a clip (float32,
//! eager attention, the clip's samples beside it); or `QWEN3_ALIGNER_DIR` an
//! aligner release and `QWEN3_ALIGNER_REF` the reference's word timings of a
//! clip and its transcript. Run with `--ignored`.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::{Qwen3Asr, Qwen3ForcedAligner, StreamOptions, TranscribeOptions};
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

fn paths(dir: &str, reference: &str) -> (String, String) {
    let dir_val = std::env::var(dir)
        .unwrap_or_else(|e| panic!("set {dir} and {reference} to run this #[ignore] test: {e}"));
    let ref_val = std::env::var(reference)
        .unwrap_or_else(|e| panic!("set {dir} and {reference} to run this #[ignore] test: {e}"));
    (dir_val, ref_val)
}

#[test]
#[ignore = "needs a released recognizer and the reference's transcript"]
fn release_writes_the_reference_transcript() {
    let (dir, reference) = paths("QWEN3_ASR_DIR", "QWEN3_ASR_REF");
    let reference = Reference::load(Path::new(&reference));
    let mut asr = Qwen3Asr::from_dir_as(Path::new(&dir), Dtype::Float32).expect("load");
    let options = TranscribeOptions {
        language: Some("en".into()),
        context: None,
        ..Default::default()
    };
    let transcript = asr
        .transcribe(&reference.tensors["audio"], &options)
        .expect("transcribe");
    assert_eq!(transcript.text, reference.metadata["text"]);
    assert_eq!(transcript.language.as_deref(), Some("English"));
}

/// A stream whose one chunk is the whole clip transcribes it as a recording
/// is transcribed; in 2 s chunks, it transcribes as it goes and ends on the
/// same words.
#[test]
#[ignore = "needs a released recognizer and the reference's transcript"]
fn a_stream_ends_on_the_recording_s_transcript() {
    let (dir, reference) = paths("QWEN3_ASR_DIR", "QWEN3_ASR_REF");
    let reference = Reference::load(Path::new(&reference));
    let audio = &reference.tensors["audio"];
    let mut asr = Qwen3Asr::from_dir(Path::new(&dir)).expect("load");
    let transcribe = TranscribeOptions {
        language: Some("en".into()),
        context: None,
        ..Default::default()
    };
    let whole = asr.transcribe(audio, &transcribe).expect("transcribe");

    let mut one = asr
        .stream(StreamOptions {
            transcribe: transcribe.clone(),
            chunk_seconds: audio.len() as f64 / 16_000.0 + 1.0,
            ..StreamOptions::default()
        })
        .expect("stream");
    assert!(one.push(&mut asr, audio).expect("push").is_none());
    assert_eq!(one.finish(&mut asr).expect("finish"), &whole);

    let mut chunked = asr
        .stream(StreamOptions {
            transcribe: transcribe.clone(),
            ..StreamOptions::default()
        })
        .expect("stream");
    let mut updates = 0;
    // A tenth of a second at a time, as a microphone delivers it.
    for piece in audio.chunks(1_600) {
        if chunked.push(&mut asr, piece).expect("push").is_some() {
            updates += 1;
        }
    }
    let last = chunked.finish(&mut asr).expect("finish").clone();
    assert_eq!(updates, audio.len() / 32_000);
    // The words alone: punctuation may differ (`right, quite` / `right—quite`).
    let words = |t: &str| {
        t.split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        words(&last.text),
        words(&whole.text),
        "{:?} / {:?}",
        last.text,
        whole.text
    );

    // Cut into segments of about 5 s at its quiet moments, it still ends on
    // the same words.
    let mut segmented = asr
        .stream(StreamOptions {
            transcribe: transcribe.clone(),
            segment_seconds: Some(5.0),
            ..StreamOptions::default()
        })
        .expect("stream");
    for piece in audio.chunks(1_600) {
        segmented.push(&mut asr, piece).expect("push");
    }
    let last = segmented.finish(&mut asr).expect("finish").clone();
    assert_eq!(
        words(&last.text),
        words(&whole.text),
        "{:?} / {:?}",
        last.text,
        whole.text
    );
}

#[test]
#[ignore = "needs a released aligner and the reference's word timings"]
fn release_times_words_as_the_reference_does() {
    let (dir, reference) = paths("QWEN3_ALIGNER_DIR", "QWEN3_ALIGNER_REF");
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

/// Recordings of every length, as a server transcribes them all day, leave
/// MLX's buffer cache within `pmetal serve`'s default limit of 256 MB:
/// unbounded, it keeps whatever each recording freed. Uses the clip of
/// `QWEN3_ASR_REF`, cut to twenty lengths.
#[test]
#[ignore = "needs a released recognizer and the reference's transcript"]
fn recordings_of_every_length_leave_the_buffer_cache_bounded() {
    struct RestoreLimit(usize);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            pmetal_runtime::memory::set_buffer_cache_limit(self.0);
        }
    }
    let (dir, reference) = paths("QWEN3_ASR_DIR", "QWEN3_ASR_REF");
    let audio = &Reference::load(Path::new(&reference)).tensors["audio"];
    let limit = 256 << 20;
    let _restore = RestoreLimit(pmetal_runtime::memory::set_buffer_cache_limit(limit));
    let mut asr = Qwen3Asr::from_dir(Path::new(&dir)).expect("load");
    let options = TranscribeOptions {
        language: Some("en".into()),
        context: None,
        ..Default::default()
    };
    for i in 1..=20 {
        let end = audio.len() * i / 20;
        asr.transcribe(&audio[..end], &options).expect("transcribe");
    }
    let held = pmetal_runtime::inline_array::get_cache_memory();
    eprintln!("cache after twenty lengths: {} MB", held >> 20);
    assert!(
        held <= limit + (64 << 20),
        "the cache holds {} MB against a limit of 256 MB",
        held >> 20
    );
}
