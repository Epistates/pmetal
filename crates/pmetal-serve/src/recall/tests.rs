use std::fs;

use super::*;
use tempfile::TempDir;

#[test]
fn crc32_ieee_matches_standard_check_vector() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee_chunks(&[b"1234", b"56789"]), 0xCBF4_3926);
}

#[test]
fn roundtrip_persistence_and_0o600_mode_verification() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("recall.pmrc");
    let tok_hash = tokenizer_hash_from_identity("Qwen/Qwen3-8B:vocab-151936");

    let mut store = RecallStore::new(tok_hash, RecallConfig::default());
    // Record twice to satisfy default min_corroborations = 2.
    assert!(store.record_ngram(&[10, 20, 30], &[40, 50, 60]));
    assert!(store.draft(&[10, 20, 30], 4).is_empty());
    assert!(store.record_ngram(&[10, 20, 30], &[40, 50, 60]));
    assert_eq!(store.draft(&[99, 10, 20, 30], 4), vec![40, 50, 60]);

    // Longer n-gram supersedes shorter suffix when corroborated.
    assert!(store.record_ngram(&[99, 10, 20, 30], &[77, 88]));
    assert!(store.record_ngram(&[99, 10, 20, 30], &[77, 88]));
    assert_eq!(store.draft(&[99, 10, 20, 30], 4), vec![77, 88]);

    store.save(&file).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let mode = fs::metadata(&file).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600, "saved recall file must be exact 0o600");
    }

    let mut reloaded = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap();
    assert_eq!(reloaded.len(), store.len());
    assert_eq!(reloaded.draft(&[99, 10, 20, 30], 4), vec![77, 88]);
    assert_eq!(reloaded.draft(&[1, 10, 20, 30], 2), vec![40, 50]);
}

#[cfg(unix)]
#[test]
fn rejects_permissive_file_mode_on_load() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = TempDir::new().unwrap();
    let file = dir.path().join("recall.pmrc");
    let tok_hash = tokenizer_hash_from_identity("model-a");

    let mut store = RecallStore::new(tok_hash, RecallConfig::default());
    store.record_ngram(&[1, 2, 3], &[4, 5]);
    store.save(&file).unwrap();

    for bad_mode in [0o644, 0o640, 0o604, 0o666, 0o700] {
        fs::set_permissions(&file, fs::Permissions::from_mode(bad_mode)).unwrap();
        let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
        assert!(
            matches!(err, RecallError::InsecurePermissions { mode, .. } if mode == bad_mode),
            "expected InsecurePermissions for {bad_mode:04o}, got {err:?}"
        );
    }

    // Restoring 0o600 succeeds again.
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(RecallStore::load(&file, tok_hash, RecallConfig::default()).is_ok());
}

#[test]
fn rejects_cross_tokenizer_mismatch_fail_closed() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("recall.pmrc");
    let qwen_hash = tokenizer_hash_from_identity("qwen3-bpe");
    let llama_hash = tokenizer_hash_from_identity("llama3-tiktoken");

    let mut store = RecallStore::new(qwen_hash, RecallConfig::default());
    store.record_ngram(&[5, 6, 7], &[8, 9]);
    store.save(&file).unwrap();

    let err = RecallStore::load(&file, llama_hash, RecallConfig::default()).unwrap_err();
    assert!(
        matches!(err, RecallError::TokenizerMismatch { .. }),
        "expected TokenizerMismatch, got {err:?}"
    );
}

#[test]
fn detects_crc32_bitflips_truncation_and_trailing_garbage() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("recall.pmrc");
    let tok_hash = tokenizer_hash_from_identity("tok-integrity");

    let mut store = RecallStore::new(tok_hash, RecallConfig::default());
    store.record_ngram(&[100, 200, 300], &[400, 500, 600]);
    store.save(&file).unwrap();
    let valid_bytes = fs::read(&file).unwrap();

    // 1. Single-bit flip in payload -> ChecksumMismatch.
    let mut flipped_payload = valid_bytes.clone();
    let last = flipped_payload.len() - 1;
    flipped_payload[last] ^= 0x01;
    fs::write(&file, &flipped_payload).unwrap();
    let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
    assert!(matches!(err, RecallError::ChecksumMismatch { .. }));

    // 2. Single-bit flip in tokenizer hash inside header -> ChecksumMismatch.
    let mut flipped_header = valid_bytes.clone();
    flipped_header[12] ^= 0x80;
    fs::write(&file, &flipped_header).unwrap();
    let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
    assert!(matches!(err, RecallError::ChecksumMismatch { .. }));

    // 3. Truncated file -> Corrupt.
    fs::write(&file, &valid_bytes[..valid_bytes.len() - 5]).unwrap();
    let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
    assert!(matches!(err, RecallError::Corrupt { .. }));

    // 4. Trailing extra byte -> Corrupt.
    let mut trailing = valid_bytes;
    trailing.push(0xAA);
    fs::write(&file, &trailing).unwrap();
    let err = RecallStore::load(&file, tok_hash, RecallConfig::default()).unwrap_err();
    assert!(matches!(err, RecallError::Corrupt { .. }));
}

#[test]
fn enforces_max_entries_max_ngram_and_disk_byte_eviction() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("bounded.pmrc");
    let tok_hash = tokenizer_hash_from_identity("tok-bounded");

    // Each 3-token key + 2-token continuation = 16 + 4*(3+2) = 36 bytes.
    // Header = 56 bytes. Budget = 56 + 3 * 36 = 164 bytes -> fits at most 3 entries!
    let cfg = RecallConfig {
        max_disk_bytes: 164,
        max_entries: 10,
        min_ngram: 3,
        max_ngram: 4,
        max_continuation_tokens: 2,
        min_corroborations: 2,
    };
    let mut store = RecallStore::new(tok_hash, cfg.clone());

    // Rejects keys shorter than min_ngram or longer than max_ngram.
    assert!(!store.record_ngram(&[1, 2], &[3]));
    assert!(!store.record_ngram(&[1, 2, 3, 4, 5], &[6]));

    // Insert corroborated entry A (count = 2) and uncorroborated B, C, D.
    assert!(store.record_ngram(&[1, 1, 1], &[10, 11, 12])); // cont truncated to 2 tokens
    assert!(store.record_ngram(&[1, 1, 1], &[10, 11]));
    assert!(store.record_ngram(&[2, 2, 2], &[20, 21]));
    assert!(store.record_ngram(&[3, 3, 3], &[30, 31]));
    assert!(store.record_ngram(&[4, 4, 4], &[40, 41]));

    // Disk budget of 164 bytes caps live entries at 3 and preserves corroborated [1,1,1]
    // while evicting oldest uncorroborated [2,2,2].
    assert!(store.len() <= 3);
    assert!(store.serialized_bytes() <= cfg.max_disk_bytes);
    assert!(
        store.get(&[1, 1, 1]).is_some(),
        "corroborated entry must outlive older uncorroborated entry"
    );
    assert!(
        store.get(&[2, 2, 2]).is_none(),
        "oldest uncorroborated entry should be evicted first"
    );

    store.save(&file).unwrap();
    let disk_len = fs::metadata(&file).unwrap().len() as usize;
    assert!(disk_len <= cfg.max_disk_bytes);

    let reloaded = RecallStore::load(&file, tok_hash, cfg).unwrap();
    assert_eq!(reloaded.len(), store.len());
}
