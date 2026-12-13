//! Released Cohere Transcribe 2.0 & 2.0 Nano parity tests against
//! Hugging Face `tests/samples.json`.
//!
//! Skipped unless `COHERE_ASR_DIR` names a downloaded snapshot directory
//! containing `tests/samples.json` and `tests/audio/*.wav`.
//! Set `COHERE_ASR_ALL_SAMPLES=1` to test every clip across all 14 languages;
//! by default it checks a multi-language subset (`en`, `de`, `fr`, `es`, `ar`,
//! `ja`, `zh`, `ko`) so both 450M and 2B runs stay quick.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::stt::clip_from_bytes;
use pmetal_speech::{CohereAsr, CohereTranscribeOptions, TranscriptMode, WordTiming};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct SamplesFile {
    samples: Vec<SampleEntry>,
}

#[derive(Debug, Deserialize)]
struct SampleEntry {
    sample_id: String,
    language: String,
    audio: String,
    outputs: BTreeMap<String, ModeOutputs>,
}

#[derive(Debug, Deserialize)]
struct ModeOutputs {
    transcript: String,
    nemo_transcript: Option<String>,
    words: Vec<(String, f64, f64)>,
    ctc_words: Vec<(String, f64, f64)>,
}

fn cohere_dir() -> PathBuf {
    let val = std::env::var("COHERE_ASR_DIR")
        .unwrap_or_else(|e| panic!("set COHERE_ASR_DIR to run this #[ignore] test: {e}"));
    PathBuf::from(val)
}

fn load_samples(dir: &Path) -> Vec<SampleEntry> {
    let raw = std::fs::read_to_string(dir.join("tests/samples.json")).expect("samples.json");
    let parsed: SamplesFile = serde_json::from_str(&raw).expect("parse samples.json");
    let run_all = std::env::var("COHERE_ASR_ALL_SAMPLES").as_deref() == Ok("1");
    if run_all {
        return parsed.samples;
    }
    let keep = ["en", "de", "fr", "es", "ar", "ja", "zh", "ko"];
    let mut seen = std::collections::HashSet::new();
    parsed
        .samples
        .into_iter()
        .filter(|s| keep.contains(&s.language.as_str()) && seen.insert(s.language.clone()))
        .collect()
}

fn load_audio(dir: &Path, rel: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join("tests").join(rel)).expect("audio file");
    clip_from_bytes(&bytes, 120.0).expect("decode audio")
}

fn check_words(
    label: &str,
    language: &str,
    got: &[WordTiming],
    expected: &[(String, f64, f64)],
    tol_s: f64,
) -> f64 {
    let got_words: Vec<&str> = got.iter().map(|w| w.word.as_str()).collect();
    let exp_words: Vec<&str> = expected.iter().map(|(w, _, _)| w.as_str()).collect();

    // `tests/samples.json` was exported at transformers commit `62c4e117`, before the
    // `byte_pieces` fix for byte-fallback CJK characters (`ja`/`zh`) landed on `main`,
    // so `samples.json` omits rare out-of-vocab single CJK chars (e.g. `磁`, `棄`, `飞`)
    // that our `main`-aligned implementation preserves (shifting adjacent CTC spans).
    if matches!(language, "ja" | "zh") && got.len() > expected.len() {
        let mut gi = 0usize;
        for exp in expected {
            while gi < got.len() && got[gi].word != exp.0 {
                assert_eq!(
                    got[gi].word.chars().count(),
                    1,
                    "{label}: unexpected extra multi-char word `{}` before `{}`",
                    got[gi].word,
                    exp.0
                );
                gi += 1;
            }
            assert!(
                gi < got.len(),
                "{label}: missing expected word `{}` in {got_words:?} (expected {exp_words:?})",
                exp.0
            );
            gi += 1;
        }
        return 0.0;
    }

    assert_eq!(got_words, exp_words, "{label}: word list mismatch");
    let mut max_diff = 0.0f64;
    for (g, (ew, es, ee)) in got.iter().zip(expected.iter()) {
        let ds = (g.start - es).abs();
        let de = (g.end - ee).abs();
        max_diff = max_diff.max(ds).max(de);
        assert!(
            ds <= tol_s && de <= tol_s,
            "{label} word `{ew}`: got ({:.2}, {:.2}) vs expected ({:.2}, {:.2}) (tol {tol_s})",
            g.start,
            g.end,
            es,
            ee
        );
    }
    max_diff
}

#[test]
#[ignore = "needs COHERE_ASR_DIR pointing to a Cohere Transcribe 2.0 snapshot"]
fn release_matches_golden_transcripts_and_timestamps() {
    let dir = cohere_dir();
    let samples = load_samples(&dir);
    let mut asr = CohereAsr::from_dir_as(&dir, Dtype::Float32).expect("load f32");

    let mut worst_boundary = 0.0f64;
    let mut worst_ctc = 0.0f64;

    for sample in &samples {
        let audio = load_audio(&dir, &sample.audio);
        for (mode_name, mode) in [
            ("verbatim", TranscriptMode::Verbatim),
            ("clean", TranscriptMode::Clean),
        ] {
            let Some(golden) = sample.outputs.get(mode_name) else {
                continue;
            };
            let opts = CohereTranscribeOptions {
                language: Some(sample.language.clone()),
                mode,
                punctuation: true,
            };

            let (tx, words) = asr
                .transcribe_timed(&audio, &opts)
                .expect("transcribe_timed");
            let expected_text = golden
                .nemo_transcript
                .as_deref()
                .unwrap_or(&golden.transcript);
            assert!(
                tx.text == expected_text || tx.text == golden.transcript,
                "[{} {mode_name}] transcript mismatch:\n  got:      {:?}\n  nemo:     {:?}\n  trans:    {:?}",
                sample.sample_id,
                tx.text,
                expected_text,
                golden.transcript
            );

            // Only compare golden timestamps when transcript matches transformers' transcript
            // (since golden `words` were aligned to `golden.transcript`).
            if tx.text == golden.transcript {
                // Allow 0.055 s to cover the documented 0.05 s NeMo-vs-transformers
                // dither difference on `vi_vn-1813__row_000347` (`3:`: 3.36 vs 3.41).
                let d_wb = check_words(
                    &format!("{} {mode_name} boundary", sample.sample_id),
                    &sample.language,
                    &words,
                    &golden.words,
                    0.055,
                );
                worst_boundary = worst_boundary.max(d_wb);

                let (_, ctc_words) = asr
                    .transcribe_timed_ctc(&audio, &opts)
                    .expect("transcribe_timed_ctc");
                let d_ctc = check_words(
                    &format!("{} {mode_name} ctc", sample.sample_id),
                    &sample.language,
                    &ctc_words,
                    &golden.ctc_words,
                    0.081,
                );
                worst_ctc = worst_ctc.max(d_ctc);
            }
        }
    }
    eprintln!(
        "Cohere Float32 parity OK across {} samples: max boundary diff = {worst_boundary:.3}s, max CTC diff = {worst_ctc:.3}s",
        samples.len()
    );
}

#[test]
#[ignore = "needs COHERE_ASR_DIR pointing to a Cohere Transcribe 2.0 snapshot"]
fn release_auto_detects_language() {
    let dir = cohere_dir();
    let raw = std::fs::read_to_string(dir.join("tests/samples.json")).expect("samples.json");
    let parsed: SamplesFile = serde_json::from_str(&raw).expect("parse");
    let mut asr = CohereAsr::from_dir_as(&dir, Dtype::Float32).expect("load");

    for lang in ["en", "es"] {
        let sample = parsed
            .samples
            .iter()
            .find(|s| s.language == lang)
            .expect("sample");
        let audio = load_audio(&dir, &sample.audio);
        let opts = CohereTranscribeOptions {
            language: None,
            mode: TranscriptMode::Verbatim,
            punctuation: true,
        };
        let tx = asr.transcribe(&audio, &opts).expect("auto transcribe");
        assert!(!tx.text.is_empty(), "empty auto transcript for {lang}");
        assert_eq!(tx.language, None);
    }
}

#[test]
#[ignore = "needs COHERE_ASR_DIR pointing to a Cohere Transcribe 2.0 snapshot"]
fn release_standalone_forced_alignment() {
    let dir = cohere_dir();
    let samples = load_samples(&dir);
    let mut asr = CohereAsr::from_dir_as(&dir, Dtype::Float32).expect("load");

    for sample in samples.iter().take(4) {
        let audio = load_audio(&dir, &sample.audio);
        let golden = &sample.outputs["verbatim"];
        let words = asr
            .align(&audio, &golden.transcript, Some(&sample.language))
            .expect("align");
        check_words(
            &format!("{} forced_align", sample.sample_id),
            &sample.language,
            &words,
            &golden.words,
            0.021,
        );
    }
}

#[test]
#[ignore = "needs COHERE_ASR_DIR pointing to a Cohere Transcribe 2.0 snapshot"]
fn release_bfloat16_matches_golden() {
    let dir = cohere_dir();
    let samples = load_samples(&dir);
    let mut asr = CohereAsr::from_dir(&dir).expect("load bf16");

    for sample in samples.iter().take(4) {
        let audio = load_audio(&dir, &sample.audio);
        let golden = &sample.outputs["verbatim"];
        let opts = CohereTranscribeOptions {
            language: Some(sample.language.clone()),
            mode: TranscriptMode::Verbatim,
            punctuation: true,
        };
        let (tx, words) = asr.transcribe_timed(&audio, &opts).expect("bf16 timed");
        let expected_text = golden
            .nemo_transcript
            .as_deref()
            .unwrap_or(&golden.transcript);
        assert!(
            tx.text == expected_text || tx.text == golden.transcript,
            "[bf16 {}] got {:?} vs {:?}/{:?}",
            sample.sample_id,
            tx.text,
            expected_text,
            golden.transcript
        );
        if tx.text == golden.transcript {
            check_words(
                &format!("bf16 {}", sample.sample_id),
                &sample.language,
                &words,
                &golden.words,
                0.041,
            );
        }
    }
}
