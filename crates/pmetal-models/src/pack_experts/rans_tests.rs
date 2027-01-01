//! Unit tests for the `int4-rans256-g0` codec, validators, decoders, and manifests.

use std::collections::BTreeMap;

use super::*;

fn gaussian_int4_packed(n_bytes: usize, seed: u64) -> Vec<u8> {
    // Deterministic Box-Muller-like sum of uniforms mapped to symmetric int4 (-7..=7).
    let mut state = seed;
    let mut next_u = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let mut sample_nibble = || -> u8 {
        let sum = (0..6).map(|_| next_u()).sum::<f32>() - 3.0;
        let q = (sum * 2.4).round().clamp(-7.0, 7.0) as i8;
        (q as u8) & 0x0F
    };
    (0..n_bytes)
        .map(|_| sample_nibble() | (sample_nibble() << 4))
        .collect()
}

#[test]
fn roundtrip_compression_and_batched_identity() {
    let packed = gaussian_int4_packed(65_536, 0xCAFE_BABE_1234_5678);
    let n_symbols = (packed.len() * 2) as u64;
    let hist = RansTable::histogram_from_packed(&packed, n_symbols);
    // Symmetric int4 never emits -8 (code 0x8).
    assert_eq!(hist[8], 0);
    let table = RansTable::from_histogram(&hist).unwrap();
    assert_eq!(table.freq[8], 0);
    assert_eq!(table.freq.iter().sum::<u32>(), RANS_M as u32);

    // Table JSON metadata round-trip + CRC verification.
    let json = table.to_metadata_json();
    let parsed = RansTable::from_metadata_json(&json).unwrap();
    assert_eq!(parsed, table);

    let record = encode_packed(&packed, n_symbols, &table).unwrap();
    let ratio = record.len() as f64 / packed.len() as f64;
    assert!(
        ratio < 0.85,
        "expected ~20-25% compression on Gaussian int4 weights, got ratio {ratio:.4}"
    );

    let dec_scalar = decode_record_checked(&record, &parsed).unwrap();
    let dec_4 = decode_record_batched(&record, &parsed, 4).unwrap();
    let dec_8 = decode_record_batched(&record, &parsed, 8).unwrap();
    assert_eq!(dec_scalar, packed);
    assert_eq!(dec_4, packed);
    assert_eq!(dec_8, packed);
}

#[test]
fn odd_symbol_count_and_tiny_record_roundtrip() {
    // Fewer than 256 symbols exercises zero-symbol streams (4 flushed state bytes each).
    let packed = vec![0x21u8, 0x43, 0x05];
    let n_symbols = 5u64;
    let hist = RansTable::histogram_from_packed(&packed, n_symbols);
    let table = RansTable::from_histogram(&hist).unwrap();
    let record = encode_packed(&packed, n_symbols, &table).unwrap();
    let decoded = decode_record_checked(&record, &table).unwrap();
    assert_eq!(decoded, vec![0x21u8, 0x43, 0x05]);
}

#[test]
fn rejects_every_framing_and_decompression_bomb_corruption() {
    let packed = gaussian_int4_packed(1024, 42);
    let n_symbols = (packed.len() * 2) as u64;
    let hist = RansTable::histogram_from_packed(&packed, n_symbols);
    let table = RansTable::from_histogram(&hist).unwrap();
    let valid = encode_packed(&packed, n_symbols, &table).unwrap();
    let head = record_header_bytes(RANS_NSTREAMS);

    // 1. Truncated header
    assert_eq!(
        parse_record(&valid[..head - 1]).unwrap_err().code(),
        "E_TRUNCATED"
    );
    // 2. Empty n_symbols == 0
    let mut b = valid.clone();
    b[0..8].copy_from_slice(&0u64.to_le_bytes());
    b[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_EMPTY");
    // 3. Overflow-safe u64::MAX forged packed_bytes == 0
    let mut b = valid.clone();
    b[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
    b[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_COUNT_MISMATCH");
    // 4. Offset[0] != 0
    let mut b = valid.clone();
    b[16..20].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_OFFSET_FIRST");
    // 5. Non-monotonic offsets
    let mut b = valid.clone();
    b[20..24].copy_from_slice(&12u32.to_le_bytes());
    b[24..28].copy_from_slice(&8u32.to_le_bytes());
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_OFFSETS_MONOTONIC");
    // 6. Stream shorter than 4 bytes
    let mut b = valid.clone();
    b[20..24].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_STREAM_SHORT");
    // 7. Length mismatch (trailing garbage)
    let mut b = valid.clone();
    b.push(0);
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_LENGTH_MISMATCH");
    // 8. Non-zero header padding byte
    let mut b = valid.clone();
    b[head - 1] = 1;
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_PAD_NONZERO");
    // 9. Decompression bomb: valid packed_bytes = ceil(n/2) but n > payload * 8 * 32768
    let mut b = valid.clone();
    let payload_len = u32::from_le_bytes(
        b[16 + RANS_NSTREAMS * 4..16 + (RANS_NSTREAMS + 1) * 4]
            .try_into()
            .unwrap(),
    ) as u64;
    let bomb_n = payload_len * 8 * (1 << RANS_SCALE_BITS_MAX) + 2;
    b[0..8].copy_from_slice(&bomb_n.to_le_bytes());
    b[8..16].copy_from_slice(&(bomb_n / 2).to_le_bytes());
    assert_eq!(parse_record(&b).unwrap_err().code(), "E_OVERSIZE");
    // 10. Non-zero payload padding (when payload isn't already 16-aligned)
    let mut b = valid.clone();
    if payload_len as usize % 16 != 0 {
        let last = b.len() - 1;
        b[last] = 0xAA;
        assert_eq!(parse_record(&b).unwrap_err().code(), "E_PAD_NONZERO");
    }
    // 11. Initial state < L
    let mut b = valid.clone();
    b[head..head + 4].copy_from_slice(&(RANS_L - 1).to_be_bytes());
    assert_eq!(
        decode_record_checked(&b, &table).unwrap_err().code(),
        "E_STREAM_STATE_RANGE"
    );
    // 12. Corrupted table CRC & uncodable absent symbol
    let bad_json = table
        .to_metadata_json()
        .replace(&format!("{:08x}", table.table_crc32), "deadbeef");
    assert_eq!(
        RansTable::from_metadata_json(&bad_json).unwrap_err().code(),
        "E_TABLE_CRC"
    );
    assert_eq!(
        encode_nibbles(&[8], &table).unwrap_err().code(),
        "E_SYMBOL_UNCODABLE"
    );
}

#[test]
fn rejects_final_state_and_leftover_corruption() {
    let hist = [1u64; 16];
    let table = RansTable::from_histogram(&hist).unwrap();
    // Encoding 0 symbols produces the exact 4-byte state L; changing it fails E_STREAM_FINAL_STATE.
    let mut buf = RANS_L.to_be_bytes().to_vec();
    let mut out = [];
    decode_stream_checked(&buf, 0, &table, &mut out).unwrap();
    buf[3] ^= 1;
    assert_eq!(
        decode_stream_checked(&buf, 0, &table, &mut out)
            .unwrap_err()
            .code(),
        "E_STREAM_FINAL_STATE"
    );
    // Appending a trailing byte fails E_STREAM_LEFTOVER.
    let mut leftover = RANS_L.to_be_bytes().to_vec();
    leftover.push(0x00);
    assert_eq!(
        decode_stream_checked(&leftover, 0, &table, &mut out)
            .unwrap_err()
            .code(),
        "E_STREAM_LEFTOVER"
    );
}

#[test]
fn manifest_sha256_verification_catches_tampering() {
    let packed = gaussian_int4_packed(512, 99);
    let table =
        RansTable::from_histogram(&RansTable::histogram_from_packed(&packed, 1024)).unwrap();
    let rec = encode_packed(&packed, 1024, &table).unwrap();
    let shard_bytes = rec.clone();
    let mut records = BTreeMap::new();
    records.insert("blk.0.ffn_down.weight".to_string(), rec.clone());
    let mut rec_digests = BTreeMap::new();
    rec_digests.insert("blk.0.ffn_down.weight".to_string(), sha256_hex(&rec));
    let mut shards = BTreeMap::new();
    shards.insert(
        "model-00001.safetensors".to_string(),
        ShardManifestEntry {
            sha256: sha256_hex(&shard_bytes),
            records: rec_digests,
        },
    );
    let manifest = RepackManifest {
        format: RANS_FORMAT_NAME.to_string(),
        shards,
    };
    let json = serde_json::to_string(&manifest).unwrap();
    RepackManifest::verify_shard_json(&json, "model-00001.safetensors", &shard_bytes, &records)
        .unwrap();

    // Tampered shard bytes -> E_SHARD_DIGEST_MISMATCH
    let mut bad_shard = shard_bytes.clone();
    bad_shard[0] ^= 1;
    assert_eq!(
        RepackManifest::verify_shard_json(&json, "model-00001.safetensors", &bad_shard, &records)
            .unwrap_err()
            .code(),
        "E_SHARD_DIGEST_MISMATCH"
    );
    // Tampered record bytes -> E_DIGEST_MISMATCH
    let mut bad_records = records.clone();
    bad_records.get_mut("blk.0.ffn_down.weight").unwrap()[0] ^= 1;
    assert_eq!(
        RepackManifest::verify_shard_json(
            &json,
            "model-00001.safetensors",
            &shard_bytes,
            &bad_records
        )
        .unwrap_err()
        .code(),
        "E_DIGEST_MISMATCH"
    );
    // Extra record missing from manifest -> E_DIGEST_MISSING
    let mut extra_records = records;
    extra_records.insert("blk.1.ffn_up.weight".to_string(), rec);
    assert_eq!(
        RepackManifest::verify_shard_json(
            &json,
            "model-00001.safetensors",
            &shard_bytes,
            &extra_records
        )
        .unwrap_err()
        .code(),
        "E_DIGEST_MISSING"
    );
}
