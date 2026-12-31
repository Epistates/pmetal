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

fn make_quantized_cache(cfg: &KVCacheConfig, seq_len: usize, bs: usize) -> KVCache {
    let mut cache = KVCache::new(cfg.clone());
    let (h, d) = (cfg.num_kv_heads, cfg.head_dim);
    let mut k_ch = vec![0.0f32; h * seq_len * d];
    let mut v_ch = vec![0.0f32; h * seq_len * d];
    for head in 0..h {
        for t in 0..seq_len {
            let tag = ((t / bs) + 1) as f32;
            let base = (head * seq_len + t) * d;
            for c in 0..d {
                k_ch[base + c] = tag + (c as f32) * 0.01;
                v_ch[base + c] = tag * 2.0 + (c as f32) * 0.01;
            }
        }
    }
    let k = Array::from_f32_slice(&k_ch, &[1, h as i32, seq_len as i32, d as i32]);
    let v = Array::from_f32_slice(&v_ch, &[1, h as i32, seq_len as i32, d as i32]);
    cache.update_and_fetch(0, &k, &v).unwrap();
    cache.update_and_fetch(1, &k, &v).unwrap();
    cache
}

#[test]
fn quantized_and_asymmetric_kv_roundtrip_ram_and_ssd_restart() {
    for mode in [
        CacheMode::Quantized {
            bits: 4,
            group_size: 32,
        },
        CacheMode::AsymmetricQuantized {
            key_bits: 8,
            value_bits: 4,
            group_size: 32,
        },
    ] {
        let dir = tempfile::tempdir().unwrap();
        let kv_cfg = KVCacheConfig::new(2, 512, 2, 32).with_mode(mode);
        let prompt: Vec<u32> = (1..=128).collect();
        let key = PagedPrefixKey {
            namespace: "quant",
            cache_salt: Some(b"tenant-q"),
            media_digest: None,
            tokens: &prompt,
        };
        let orig = make_quantized_cache(&kv_cfg, 128, 64);
        let (orig_k0, orig_v0) = orig.get(0).unwrap();
        let orig_k0_vec = crate::test_utils::to_f32_vec_eval(&orig_k0);
        let orig_v0_vec = crate::test_utils::to_f32_vec_eval(&orig_v0);

        {
            let cfg = PagedPrefixConfig::new(kv_cfg.clone(), 4)
                .with_block_size(64)
                .with_ssd_dir(dir.path().to_path_buf());
            let mut store = PagedPrefixStore::open(cfg).unwrap();
            assert_eq!(store.insert_prefix_blocks(&key, &orig).unwrap(), 2);
            store.flush();
            assert_eq!(store.stats().ssd_blocks_indexed, 2);

            let mut query = prompt.clone();
            query.push(999);
            let ram_hit = store
                .lookup_prefix_blocks(&PagedPrefixKey {
                    tokens: &query,
                    ..key
                })
                .unwrap();
            assert_eq!((ram_hit.matched_tokens, ram_hit.ram_blocks), (128, 2));
            let restored = ram_hit.kv_cache.expect("ram quantized cache");
            let (rk, rv) = restored.get(0).unwrap();
            assert_eq!(crate::test_utils::to_f32_vec_eval(&rk), orig_k0_vec);
            assert_eq!(crate::test_utils::to_f32_vec_eval(&rv), orig_v0_vec);
        }

        // Restart from SSD and promote back cleanly.
        let cfg = PagedPrefixConfig::new(kv_cfg.clone(), 4)
            .with_block_size(64)
            .with_ssd_dir(dir.path().to_path_buf());
        let mut reopened = PagedPrefixStore::open(cfg).unwrap();
        let mut query = prompt.clone();
        query.push(999);
        let ssd_hit = reopened
            .lookup_prefix_blocks(&PagedPrefixKey {
                tokens: &query,
                ..key
            })
            .unwrap();
        assert_eq!(
            (ssd_hit.matched_tokens, ssd_hit.ssd_promoted_blocks),
            (128, 2)
        );
        let restored = ssd_hit.kv_cache.expect("ssd quantized cache");
        let (rk, rv) = restored.get(0).unwrap();
        assert_eq!(crate::test_utils::to_f32_vec_eval(&rk), orig_k0_vec);
        assert_eq!(crate::test_utils::to_f32_vec_eval(&rv), orig_v0_vec);
    }
}

#[test]
fn hybrid_boundary_snapshots_roundtrip_budget_eviction_and_crc32c_tamper() {
    let dir = tempfile::tempdir().unwrap();
    let kv_cfg = test_cfg();
    let make_state = |marker: f32| {
        let mut m = MambaCache::new(2);
        let conv = Array::from_f32_slice(&[marker; 8], &[1, 2, 4]);
        let ssm = Array::from_f32_slice(&[marker * 10.0; 16], &[1, 2, 2, 4]);
        let e = m.get_mut(0).unwrap();
        e.conv_state = Some(conv);
        e.ssm_state = Some(ssm);
        m
    };

    let t300: Vec<u32> = (1..=300).collect();
    let base_key = PagedPrefixKey {
        namespace: "hybrid",
        cache_salt: Some(b"s1"),
        media_digest: None,
        tokens: &t300,
    };

    {
        let cfg = PagedPrefixConfig::new(kv_cfg.clone(), 4)
            .with_block_size(256)
            .with_ssd_dir(dir.path().to_path_buf());
        let mut store = PagedPrefixStore::open(cfg).unwrap();

        // Non-boundary token length (100) is skipped.
        assert!(
            !store
                .insert_hybrid_boundary_snapshot(
                    &PagedPrefixKey {
                        tokens: &t300[..100],
                        ..base_key
                    },
                    &make_state(1.0),
                )
                .unwrap()
        );
        // Configured interval 64 and block boundary 256 are accepted.
        assert!(
            store
                .insert_hybrid_boundary_snapshot(
                    &PagedPrefixKey {
                        tokens: &t300[..64],
                        ..base_key
                    },
                    &make_state(64.0),
                )
                .unwrap()
        );
        assert!(
            store
                .insert_hybrid_boundary_snapshot(
                    &PagedPrefixKey {
                        tokens: &t300[..256],
                        ..base_key
                    },
                    &make_state(256.0),
                )
                .unwrap()
        );
        store.flush();
        assert_eq!(store.stats().hybrid_snapshots_ram, 2);
        assert_eq!(store.stats().hybrid_snapshots_ssd, 2);

        // Deepest boundary lookup for 300 tokens hits 256.
        let (pos, state) = store
            .lookup_hybrid_boundary_snapshot(&base_key, 2)
            .unwrap()
            .expect("hybrid boundary hit");
        assert_eq!(pos, 256);
        let ssm =
            crate::test_utils::to_f32_vec_eval(state.get(0).unwrap().get_ssm_state().unwrap());
        assert_eq!(ssm[0], 2560.0);

        // Mismatched expected_mamba_layers misses cleanly.
        assert!(
            store
                .lookup_hybrid_boundary_snapshot(&base_key, 4)
                .unwrap()
                .is_none()
        );
    }

    // Reopen across restart: RAM empty, SSD restores 256 and promotes.
    {
        let cfg = PagedPrefixConfig::new(kv_cfg.clone(), 4)
            .with_block_size(256)
            .with_ssd_dir(dir.path().to_path_buf())
            .with_max_hybrid_snapshot_bytes(make_state(1.0).memory_usage());
        let mut reopened = PagedPrefixStore::open(cfg).unwrap();
        assert_eq!(reopened.stats().hybrid_snapshots_ram, 0);
        assert_eq!(reopened.stats().hybrid_snapshots_ssd, 2);

        let (pos, state) = reopened
            .lookup_hybrid_boundary_snapshot(&base_key, 2)
            .unwrap()
            .expect("restarted hybrid hit");
        assert_eq!(pos, 256);
        assert_eq!(reopened.stats().hybrid_snapshots_ram, 1);
        let conv =
            crate::test_utils::to_f32_vec_eval(state.get(0).unwrap().conv_state.as_ref().unwrap());
        assert_eq!(conv[0], 256.0);

        // Tamper the 256 snapshot on SSD and reopen -> CRC32C fails and falls back to 64!
        let mamba_dir = dir.path().join("mamba");
        let h256 = encode_hex(
            &compute_block_chain_hashes(
                &PagedPrefixKey {
                    tokens: &t300[..256],
                    ..base_key
                },
                256,
            )[0],
        );
        let p256 = mamba_dir.join(format!("{h256}.safetensors"));
        let mut raw = std::fs::read(&p256).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        std::fs::write(&p256, raw).unwrap();
        drop(reopened);

        let cfg2 = PagedPrefixConfig::new(kv_cfg, 4)
            .with_block_size(256)
            .with_ssd_dir(dir.path().to_path_buf());
        let mut reopened2 = PagedPrefixStore::open(cfg2).unwrap();
        let (pos2, state2) = reopened2
            .lookup_hybrid_boundary_snapshot(&base_key, 2)
            .unwrap()
            .expect("fallback hybrid hit at 64");
        assert_eq!(pos2, 64);
        assert!(!p256.exists());
        let conv2 =
            crate::test_utils::to_f32_vec_eval(state2.get(0).unwrap().conv_state.as_ref().unwrap());
        assert_eq!(conv2[0], 64.0);
    }
}
