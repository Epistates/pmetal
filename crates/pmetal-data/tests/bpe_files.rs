//! Tokenizers released as `vocab.json` + `merges.txt` (no `tokenizer.json`)
//! against transformers' conversion of the same files.
//!
//! `fixtures/qwen2_bpe_files/` is a self-consistent subset of a real Qwen
//! vocabulary (the 256 byte symbols, the first 3000 merges and the tokens they
//! make, the added tokens renumbered after them); `expected.json` holds the
//! ids transformers gives a set of strings (English, contractions, numbers,
//! CJK, emoji, decomposed accents, special tokens), which its slow tokenizer
//! gives too.
//!
//! `full_release_matches_transformers` checks a whole release's files the same
//! way; it is skipped unless `QWEN2_BPE_DIR` names a directory holding them and
//! `QWEN2_BPE_EXPECTED` the reference ids. Run it with `--ignored`.

use pmetal_data::Tokenizer;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn nfc(text: &str) -> String {
    use tokenizers_legacy::{NormalizedString, Normalizer, normalizers::NFC};
    let mut normalized = NormalizedString::from(text);
    NFC.normalize(&mut normalized).expect("NFC");
    normalized.get().to_owned()
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen2_bpe_files")
}

fn check(dir: &Path, expected: &Path) {
    let tokenizer = Tokenizer::from_model_dir(dir).expect("build from vocab.json and merges.txt");
    let cases: Vec<Case> =
        serde_json::from_str(&std::fs::read_to_string(expected).expect("expected ids"))
            .expect("expected ids parse");
    assert!(!cases.is_empty());
    for case in cases {
        // transformers' `tokenizer(text)`: a Qwen2 tokenizer adds no BOS/EOS.
        let ids = tokenizer
            .encode_with_special_tokens(&case.text)
            .expect("encode");
        assert_eq!(ids, case.ids, "ids of {:?}", case.text);
        let round_trip = tokenizer.decode_with_special_tokens(&ids).expect("decode");
        // Decoding restores the text up to NFC normalisation.
        assert_eq!(round_trip, nfc(&case.text), "round trip of {:?}", case.text);
    }
}

#[test]
fn small_vocabulary_matches_transformers() {
    let dir = fixture_dir();
    check(&dir, &dir.join("expected.json"));
}

#[test]
fn special_tokens_keep_their_configured_ids() {
    let tokenizer = Tokenizer::from_model_dir(fixture_dir()).expect("build");
    let inner = tokenizer.inner();
    // The subset has 3256 tokens; `<|endoftext|>` is the first added token.
    assert_eq!(inner.token_to_id("<|endoftext|>"), Some(3256));
    let im_start = inner.token_to_id("<|im_start|>").expect("<|im_start|>");
    assert_eq!(inner.token_to_id("<|im_end|>"), Some(im_start + 1));
    assert_eq!(
        tokenizer.encode("<tts_pad>").expect("encode"),
        vec![inner.token_to_id("<tts_pad>").expect("<tts_pad>")]
    );
}

#[test]
fn an_unknown_tokenizer_class_is_refused() {
    let dir = tempfile::tempdir().expect("temp dir");
    for file in ["vocab.json", "merges.txt"] {
        std::fs::copy(fixture_dir().join(file), dir.path().join(file)).expect("copy");
    }
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"tokenizer_class": "SomeOtherTokenizer"}"#,
    )
    .expect("config");
    let Err(error) = Tokenizer::from_model_dir(dir.path()) else {
        panic!("an unknown tokenizer class was guessed rather than refused");
    };
    assert!(error.to_string().contains("SomeOtherTokenizer"), "{error}");
}

#[test]
#[ignore = "needs a release's vocab.json/merges.txt and the reference ids"]
fn full_release_matches_transformers() {
    let dir = std::env::var_os("QWEN2_BPE_DIR")
        .expect("QWEN2_BPE_DIR must be set when running ignored BPE parity test");
    let expected = std::env::var_os("QWEN2_BPE_EXPECTED")
        .expect("QWEN2_BPE_EXPECTED must be set when running ignored BPE parity test");
    check(Path::new(&dir), Path::new(&expected));
}
