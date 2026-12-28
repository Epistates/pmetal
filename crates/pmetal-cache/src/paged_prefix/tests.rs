use super::*;

fn test_cfg() -> KVCacheConfig {
    KVCacheConfig::new(2, 2048, 2, 8)
}

fn make_cache_tagged(seq_len: usize, bs: usize) -> KVCache {
    let mut cache = KVCache::new(test_cfg());
    let (mut k_ch, mut v_ch) = (vec![0.0f32; seq_len * 16], vec![0.0f32; seq_len * 16]);
    for h in 0..2 {
        for t in 0..seq_len {
            let (tag, base) = (((t / bs) + 1) as f32, (h * seq_len + t) * 8);
            k_ch[base..base + 8].fill(tag);
            v_ch[base..base + 8].fill(tag * 10.0);
        }
    }
    let k = Array::from_f32_slice(&k_ch, &[1, 2, seq_len as i32, 8]);
    let v = Array::from_f32_slice(&v_ch, &[1, 2, seq_len as i32, 8]);
    cache.update_and_fetch(0, &k, &v).unwrap();
    cache.update_and_fetch(1, &k, &v).unwrap();
    cache
}

#[test]
fn chain_hash_determinism_salt_media_and_path_validation() {
    let tokens: Vec<u32> = (0..512).collect();
    let base = PagedPrefixKey {
        namespace: "m",
        cache_salt: None,
        media_digest: None,
        tokens: &tokens,
    };
    let h1 = compute_block_chain_hashes(&base, DEFAULT_PREFIX_BLOCK_SIZE);
    assert_eq!(h1.len(), 2);
    assert_eq!(
        h1,
        compute_block_chain_hashes(&base, DEFAULT_PREFIX_BLOCK_SIZE)
    );
    assert_ne!(h1[0], h1[1]);
    let s_a = compute_block_chain_hashes(
        &PagedPrefixKey {
            cache_salt: Some(b"a"),
            ..base
        },
        256,
    );
    let s_b = compute_block_chain_hashes(
        &PagedPrefixKey {
            cache_salt: Some(b"b"),
            ..base
        },
        256,
    );
    assert_ne!(s_a, h1);
    assert_ne!(s_a, s_b);
    let m_a = compute_block_chain_hashes(
        &PagedPrefixKey {
            media_digest: Some([0x11; 32]),
            ..base
        },
        256,
    );
    let m_b = compute_block_chain_hashes(
        &PagedPrefixKey {
            media_digest: Some([0x22; 32]),
            ..base
        },
        256,
    );
    assert_ne!(m_a, h1);
    assert_ne!(m_a, m_b);
    assert!(is_valid_sha256_hex(&encode_hex(&h1[0])));
    assert!(
        !is_valid_sha256_hex("../etc/passwd")
            && !is_valid_sha256_hex(&"A".repeat(64))
            && !is_valid_sha256_hex(&"a".repeat(63))
    );
}

#[test]
fn partial_prefix_shift_reuses_leading_blocks_and_skips_incompatible_modes() {
    let mut store = PagedPrefixStore::open(PagedPrefixConfig::new(test_cfg(), 8)).unwrap();
    let prompt: Vec<u32> = (1..=768).collect();
    let cache = make_cache_tagged(768, DEFAULT_PREFIX_BLOCK_SIZE);
    let key = PagedPrefixKey {
        namespace: "qwen",
        cache_salt: Some(b"org-1"),
        media_digest: None,
        tokens: &prompt,
    };
    assert_eq!(store.insert_prefix_blocks(&key, &cache).unwrap(), 3);
    assert_eq!(store.insert_prefix_blocks(&key, &cache).unwrap(), 0);
    let mut shifted = prompt.clone();
    shifted[600] = 999_999;
    let res = store
        .lookup_prefix_blocks(&PagedPrefixKey {
            tokens: &shifted,
            ..key
        })
        .unwrap();
    assert_eq!(
        (res.matched_tokens, res.ram_blocks, res.ssd_promoted_blocks),
        (512, 2, 0)
    );
    let restored = res.kv_cache.expect("restored KV cache");
    assert_eq!(restored.total_tokens(), 512);
    let vals = crate::test_utils::to_f32_vec_eval(&restored.get(0).unwrap().0);
    assert_eq!((vals[0], vals[256 * 8]), (1.0, 2.0));
    let other = store
        .lookup_prefix_blocks(&PagedPrefixKey {
            cache_salt: Some(b"org-2"),
            tokens: &shifted,
            ..key
        })
        .unwrap();
    assert_eq!(other.matched_tokens, 0);
    assert!(other.kv_cache.is_none());
    let sliding = KVCache::new(test_cfg().with_sliding_window(64));
    assert_eq!(store.insert_prefix_blocks(&key, &sliding).unwrap(), 0);
}

#[test]
fn ram_eviction_spills_to_ssd_and_survives_restart_with_promotion() {
    let dir = tempfile::tempdir().unwrap();
    let prompt: Vec<u32> = (10..778).collect();
    let key = PagedPrefixKey {
        namespace: "llama",
        cache_salt: None,
        media_digest: Some([0xab; 32]),
        tokens: &prompt,
    };
    {
        let cfg = PagedPrefixConfig::new(test_cfg(), 2).with_ssd_dir(dir.path().to_path_buf());
        let mut store = PagedPrefixStore::open(cfg).unwrap();
        assert_eq!(
            store
                .insert_prefix_blocks(&key, &make_cache_tagged(768, 256))
                .unwrap(),
            3
        );
        store.flush();
        let st = store.stats();
        assert_eq!((st.ram_blocks_resident, st.ssd_blocks_indexed), (2, 3));
        assert!(st.pool.evictions >= 1 && dir.path().join("manifest.json").is_file());
    }
    // Repeated records must not double-count bytes or leave stale LRU keys.
    let path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["entries"].as_array_mut().unwrap();
    let expected_bytes: u64 = entries.iter().map(|e| e["bytes"].as_u64().unwrap()).sum();
    entries.push(entries[0].clone());
    std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let unrelated = dir.path().join("download.tmp");
    std::fs::write(&unrelated, b"keep").unwrap();
    let cfg = PagedPrefixConfig::new(test_cfg(), 4).with_ssd_dir(dir.path().to_path_buf());
    let mut reopened = PagedPrefixStore::open(cfg).unwrap();
    assert!(unrelated.exists());
    assert_eq!(reopened.stats().ssd_bytes as u64, expected_bytes);
    assert_eq!(
        (
            reopened.stats().ram_blocks_resident,
            reopened.stats().ssd_blocks_indexed
        ),
        (0, 3)
    );
    let mut query = prompt.clone();
    query.push(42_000);
    let hit = reopened
        .lookup_prefix_blocks(&PagedPrefixKey {
            tokens: &query,
            ..key
        })
        .unwrap();
    assert_eq!(
        (hit.matched_tokens, hit.ram_blocks, hit.ssd_promoted_blocks),
        (768, 0, 3)
    );
    let (k0, v0) = hit.kv_cache.expect("promoted cache").get(0).unwrap();
    assert_eq!(
        (
            crate::test_utils::to_f32_vec_eval(&k0)[512 * 8],
            crate::test_utils::to_f32_vec_eval(&v0)[512 * 8]
        ),
        (3.0, 30.0)
    );
    let warm = reopened
        .lookup_prefix_blocks(&PagedPrefixKey {
            tokens: &query,
            ..key
        })
        .unwrap();
    assert_eq!(
        (
            warm.matched_tokens,
            warm.ram_blocks,
            warm.ssd_promoted_blocks
        ),
        (768, 3, 0)
    );
}

#[test]
fn ssd_startup_gcs_orphan_safetensors_and_load_rejects_wrong_dtype() {
    let dir = tempfile::tempdir().unwrap();
    let blocks_dir = dir.path().join("blocks");
    std::fs::create_dir_all(&blocks_dir).unwrap();
    let orphan_name = format!("{}.safetensors", "ab".repeat(32));
    let orphan_path = blocks_dir.join(orphan_name);
    std::fs::write(&orphan_path, b"orphan").unwrap();
    let unrelated = blocks_dir.join("notes.txt");
    std::fs::write(&unrelated, b"keep").unwrap();

    let cfg = PagedPrefixConfig::new(test_cfg(), 4).with_ssd_dir(dir.path().to_path_buf());
    let mut store = PagedPrefixStore::open(cfg).unwrap();
    assert!(!orphan_path.exists());
    assert!(unrelated.exists());

    // Store one fp32 block and reopen with fp16 config; dtype mismatch must miss.
    let prompt: Vec<u32> = (1..=512).collect();
    let key = PagedPrefixKey {
        namespace: "dt",
        cache_salt: None,
        media_digest: None,
        tokens: &prompt,
    };
    assert_eq!(
        store
            .insert_prefix_blocks(&key, &make_cache_tagged(512, 256))
            .unwrap(),
        2
    );
    store.flush();
    drop(store);

    let fp16_cfg = PagedPrefixConfig::new(
        test_cfg().with_dtype(pmetal_runtime::compat::Dtype::Float16),
        4,
    )
    .with_ssd_dir(dir.path().to_path_buf());
    let mut reopened = PagedPrefixStore::open(fp16_cfg).unwrap();
    let mut query = prompt.clone();
    query.push(999);
    let res = reopened
        .lookup_prefix_blocks(&PagedPrefixKey {
            tokens: &query,
            ..key
        })
        .unwrap();
    assert_eq!(res.matched_tokens, 0);
}
