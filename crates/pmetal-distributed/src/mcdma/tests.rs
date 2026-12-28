use super::*;
use crate::error::DistributedError;
use crate::secret::ClusterSecret;
use std::path::PathBuf;

#[test]
fn graceful_unavailable_detection_when_library_missing() {
    let avail = McdmaAvailability::probe_with_inputs(
        vec![PathBuf::from("/nonexistent/path/libmcdma.dylib")],
        &["rdma_en2".to_owned()],
        McdmaFabricQos::LowLatency,
    );
    assert!(!avail.is_available());
    #[cfg(target_os = "macos")]
    assert!(matches!(avail, McdmaAvailability::LibraryMissing { .. }));
    #[cfg(not(target_os = "macos"))]
    assert!(matches!(avail, McdmaAvailability::UnsupportedPlatform));

    // Direct probe never panics on dev/CI hosts.
    let _ = McdmaAvailability::probe();
}

#[test]
fn qos_env_parsing_validates_modes_and_service_levels() {
    assert_eq!(
        McdmaFabricQos::parse("").unwrap(),
        McdmaFabricQos::BestEffort
    );
    assert_eq!(
        McdmaFabricQos::parse("low_latency").unwrap(),
        McdmaFabricQos::LowLatency
    );
    assert_eq!(McdmaFabricQos::LowLatency.service_level(), 1);
    assert_eq!(
        McdmaFabricQos::parse("high-throughput").unwrap(),
        McdmaFabricQos::HighThroughput
    );
    assert_eq!(McdmaFabricQos::HighThroughput.service_level(), 2);
    assert_eq!(
        McdmaFabricQos::parse("5").unwrap(),
        McdmaFabricQos::ServiceLevel(5)
    );
    assert_eq!(McdmaFabricQos::ServiceLevel(5).service_level(), 5);
    assert!(McdmaFabricQos::parse("8").is_err());
    assert!(McdmaFabricQos::parse("bogus_mode").is_err());
}

#[test]
fn explicit_mtu_and_gid_validation_rejects_bad_configs() {
    let good_a = McdmaDeviceSpec::thunderbolt5("rdma_en2", "fe80::1");
    let good_b = McdmaDeviceSpec::thunderbolt5("rdma_en2", "fe80::2");
    assert!(
        validate_bonded_link_pair(std::slice::from_ref(&good_a), std::slice::from_ref(&good_b))
            .is_ok()
    );

    // Non-RDMA interface rejected.
    let mut bad_name = good_a.clone();
    bad_name.device_name = "en0".into();
    assert!(bad_name.validate().is_err());

    // Unspecified all-zero GID rejected.
    let mut zero_gid = good_a.clone();
    zero_gid.gid = "::".into();
    assert!(zero_gid.validate().is_err());

    // Malformed GID rejected.
    let mut bad_gid = good_a.clone();
    bad_gid.gid = "not-a-gid".into();
    assert!(bad_gid.validate().is_err());

    // Out-of-range MTU rejected.
    let mut tiny_mtu = good_a.clone();
    tiny_mtu.mtu = 512;
    assert!(tiny_mtu.validate().is_err());

    // Mismatched peer MTU rejected.
    let mut diff_mtu = good_b.clone();
    diff_mtu.mtu = 2048;
    let err = validate_bonded_link_pair(std::slice::from_ref(&good_a), &[diff_mtu]).unwrap_err();
    assert!(matches!(err, DistributedError::ClusterMismatch(_)), "{err}");

    // Identical local/remote GID (loopback miswiring) rejected.
    assert!(
        validate_bonded_link_pair(std::slice::from_ref(&good_a), std::slice::from_ref(&good_a))
            .is_err()
    );

    // Link count > 8 rejected.
    let nine: Vec<McdmaDeviceSpec> = (0..9)
        .map(|i| McdmaDeviceSpec::thunderbolt5(format!("rdma_en{i}"), format!("fe80::{:x}", i + 1)))
        .collect();
    assert!(validate_bonded_devices(&nine).is_err());
}

#[test]
fn fake_mcdma_fabric_multi_link_striping_across_1_to_8_links() {
    let secret = ClusterSecret::generate();
    let payload: Vec<u8> = (0usize..180_000)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8)
        .collect();

    for num_links in [1usize, 4, 8] {
        let fabric = FakeMcdmaFabric::new(num_links).unwrap();
        let (mut ep_a, mut ep_b) = fabric
            .bootstrap_endpoints(&secret, &secret, McdmaFabricQos::HighThroughput, 4096)
            .unwrap();
        ep_a = ep_a.with_stripe_bytes(16 * 1024);

        let report = ep_a.send_striped(1, &payload).unwrap();
        assert_eq!(report.total_bytes, payload.len());
        assert_eq!(report.failovers, 0);
        assert!(
            report.per_link_stripes.iter().all(|&c| c > 0),
            "all {num_links} links must carry stripes: {:?}",
            report.per_link_stripes
        );

        let received = ep_b.recv_striped(1, payload.len()).unwrap();
        assert_eq!(
            received, payload,
            "reassembled payload mismatch for {num_links} links"
        );
    }
}

#[test]
fn fake_mcdma_fabric_failover_when_one_link_drops() {
    let secret = ClusterSecret::generate();
    let fabric = FakeMcdmaFabric::new(4).unwrap();
    let (mut ep_a, mut ep_b) = fabric
        .bootstrap_endpoints(&secret, &secret, McdmaFabricQos::LowLatency, 4096)
        .unwrap();
    ep_a = ep_a.with_stripe_bytes(8 * 1024);

    // Unplug link 1 before sending 96 KiB (12 stripes).
    fabric.drop_link(1);
    let payload: Vec<u8> = (0..96 * 1024)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let report = ep_a.send_striped(7, &payload).unwrap();

    assert!(
        report.failovers >= 1,
        "expected failover away from dropped link 1"
    );
    assert_eq!(
        report.per_link_stripes[1], 0,
        "dropped link must carry 0 stripes"
    );
    assert_eq!(ep_a.scheduler().healthy_link_count(), 3);
    assert!(report.per_link_stripes[0] > 0);
    assert!(report.per_link_stripes[2] > 0);
    assert!(report.per_link_stripes[3] > 0);

    let received = ep_b.recv_striped(7, payload.len()).unwrap();
    assert_eq!(
        received, payload,
        "payload must arrive intact after 1-link failover"
    );
}

#[test]
fn bad_auth_bootstrap_and_tampered_stripe_are_rejected() {
    let secret_a = ClusterSecret::generate();
    let secret_b = ClusterSecret::generate();
    let fabric = FakeMcdmaFabric::new(2).unwrap();

    let err = fabric
        .bootstrap_endpoints(&secret_a, &secret_b, McdmaFabricQos::BestEffort, 4096)
        .err()
        .expect("mismatched secrets must fail bootstrap");
    assert!(
        matches!(err, DistributedError::Auth(_)),
        "expected Auth error, got {err:?}"
    );

    // Valid bootstrap followed by bit-flip tamper on link 0 -> rejected with Auth error!
    let (mut ep_a, mut ep_b) = fabric
        .bootstrap_endpoints(&secret_a, &secret_a, McdmaFabricQos::BestEffort, 4096)
        .unwrap();
    fabric.corrupt_next_stripe(0);
    let payload = vec![0x5Au8; 4096];
    ep_a.send_striped(3, &payload).unwrap();
    let recv_err = ep_b.recv_striped(3, payload.len()).unwrap_err();
    assert!(
        matches!(recv_err, DistributedError::Auth(_)),
        "tampered MCDMA stripe must fail auth, got {recv_err:?}"
    );

    // Stale-epoch stripe is rejected cleanly when receiver requires min_epoch = 2.
    let sealed = ep_a.session.seal_stripe(1, 9, 0, 1, 0, b"stale").unwrap();
    let stale_err = ep_b.session.open_stripe(&sealed, 2).unwrap_err();
    assert!(stale_err.to_string().contains("stale"), "{stale_err}");

    // Reusing a previously sent transfer_id is refused before sealing to prevent nonce reuse.
    let reuse_err = ep_a.send_striped(3, &payload).unwrap_err();
    assert!(reuse_err.to_string().contains("nonce reuse"), "{reuse_err}");
    // Auto-allocated monotonic transfer_id succeeds cleanly.
    let auto_report = ep_a.send_striped_auto(&payload).unwrap();
    assert_eq!(auto_report.transfer_id, 4);
    assert_eq!(ep_b.recv_striped(4, payload.len()).unwrap(), payload);
}

#[test]
fn mcdma_session_rejects_nonce_reuse_and_replays_while_allowing_out_of_order_stripes() {
    let secret = ClusterSecret::generate();
    let fabric = FakeMcdmaFabric::new(4).unwrap();
    let (ep_a, ep_b) = fabric
        .bootstrap_endpoints(&secret, &secret, McdmaFabricQos::BestEffort, 4096)
        .unwrap();

    // 1. Duplicate (transfer_id, stripe_idx) on seal_stripe is rejected even across epochs/payloads.
    let f0 = ep_a.session.seal_stripe(1, 7, 0, 4, 0, b"s0").unwrap();
    let dup_err = ep_a
        .session
        .seal_stripe(1, 7, 0, 4, 0, b"s0-again")
        .unwrap_err();
    assert!(
        dup_err.to_string().contains("nonce reuse"),
        "unexpected error: {dup_err}"
    );
    let dup_epoch_err = ep_a
        .session
        .seal_stripe(2, 7, 0, 4, 0, b"s0-epoch2")
        .unwrap_err();
    assert!(
        dup_epoch_err.to_string().contains("nonce reuse"),
        "unexpected error: {dup_epoch_err}"
    );

    // 2. Out-of-order multi-link stripes within the active transfer window are accepted.
    let f1 = ep_a.session.seal_stripe(1, 7, 1, 4, 2, b"s1").unwrap();
    let f2 = ep_a.session.seal_stripe(1, 7, 2, 4, 4, b"s2").unwrap();
    let f3 = ep_a.session.seal_stripe(1, 7, 3, 4, 6, b"s3").unwrap();
    assert_eq!(ep_b.session.open_stripe(&f3, 1).unwrap().payload, b"s3");
    assert_eq!(ep_b.session.open_stripe(&f0, 1).unwrap().payload, b"s0");
    assert_eq!(ep_b.session.open_stripe(&f2, 1).unwrap().payload, b"s2");
    assert_eq!(ep_b.session.open_stripe(&f1, 1).unwrap().payload, b"s1");

    // 3. Replaying any already-accepted frame within the active epoch is rejected.
    for frame in [&f0, &f1, &f2, &f3] {
        let replay_err = ep_b.session.open_stripe(frame, 1).unwrap_err();
        assert!(
            matches!(replay_err, DistributedError::Auth(_)),
            "expected Auth replay rejection, got {replay_err:?}"
        );
    }

    // 4. Transfer far behind the high-water mark falls outside the bounded replay window.
    let old = ep_a.session.seal_stripe(1, 0, 0, 1, 0, b"old").unwrap();
    let far = ep_a.session.seal_stripe(1, 2000, 0, 1, 0, b"far").unwrap();
    assert_eq!(ep_b.session.open_stripe(&far, 1).unwrap().payload, b"far");
    let old_err = ep_b.session.open_stripe(&old, 1).unwrap_err();
    assert!(
        matches!(old_err, DistributedError::Auth(_)),
        "expected Auth out-of-window rejection, got {old_err:?}"
    );
}

#[test]
fn mcdma_library_path_validation_rejects_untrusted_and_relative_paths() {
    // Relative filename (dylib hijack risk) is rejected even with opt-in.
    assert!(validate_mcdma_library_path(std::path::Path::new("libmcdma.dylib"), true).is_err());

    // Parent directory traversal is rejected even with opt-in.
    assert!(
        validate_mcdma_library_path(
            std::path::Path::new("/usr/local/lib/../tmp/libmcdma.dylib"),
            true
        )
        .is_err()
    );

    let dir = tempfile::tempdir().unwrap();
    let lib_path = dir.path().join("libmcdma.dylib");
    std::fs::write(&lib_path, b"fake").unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&lib_path, std::fs::Permissions::from_mode(0o644)).unwrap();
    }

    // Untrusted prefix is rejected without explicit opt-in.
    assert!(validate_mcdma_library_path(&lib_path, false).is_err());
    // Explicit opt-in allows a non-writable regular file.
    assert!(validate_mcdma_library_path(&lib_path, true).is_ok());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Group/world-writable library is always rejected.
        std::fs::set_permissions(&lib_path, std::fs::Permissions::from_mode(0o666)).unwrap();
        assert!(validate_mcdma_library_path(&lib_path, true).is_err());

        // Symlink inside a trusted prefix pointing outside is rejected.
        let trusted_dir = tempfile::tempdir().unwrap();
        let outside_dir = tempfile::tempdir().unwrap();
        let target = outside_dir.path().join("evil.dylib");
        std::fs::write(&target, b"evil").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644)).unwrap();
        let link = trusted_dir.path().join("libmcdma.dylib");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let trusted_prefix = trusted_dir.path().to_str().unwrap();
        assert!(
            super::fabric::validate_mcdma_library_path_with_prefixes(
                &link,
                false,
                &[trusted_prefix]
            )
            .is_err(),
            "symlink escaping trusted prefix must be rejected"
        );
    }
}

#[test]
fn mcdma_unverified_and_simulated_never_report_live_available() {
    let sim = McdmaAvailability::Simulated {
        reason: "fake fabric".into(),
    };
    assert!(!sim.is_available());
    assert!(!sim.is_live_bonding_verified());
    assert!(sim.is_simulated());

    let unverified = McdmaAvailability::UnverifiedSymbols {
        library_path: PathBuf::from("/usr/local/lib/libmcdma.dylib"),
        devices: vec!["rdma_en2".into()],
        qos: McdmaFabricQos::LowLatency,
        abi_version: Some(1),
        reason: "data path not bound".into(),
    };
    assert!(!unverified.is_available());
    assert!(!unverified.is_live_bonding_verified());
    assert!(!unverified.is_simulated());
}
