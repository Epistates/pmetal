use std::fs::{self, OpenOptions};
use std::io::Write;

use super::*;
use tempfile::TempDir;

fn sample_adapter() -> InMemoryLoraAdapter {
    let mut adapter = InMemoryLoraAdapter::default();
    adapter.insert_f32(
        "layers.0.q_proj.lora_a",
        vec![2, 4],
        &[0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2, 0.4],
    );
    adapter.insert_f32(
        "layers.0.q_proj.lora_b",
        vec![4, 2],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    adapter.metadata.insert("rank".into(), "4".into());
    adapter.metadata.insert("alpha".into(), "8".into());
    adapter
}

fn clean_probes(count: usize, kl: f64, firing: f64) -> OffSubjectSuite {
    let outcomes = (0..count)
        .map(|i| ProbeOutcome {
            probe_id: format!("probe-{i:03}"),
            kl_divergence: kl,
            firing_magnitude: firing,
        })
        .collect();
    OffSubjectSuite {
        baseline_firing_rate: 0.0,
        outcomes,
    }
}

fn healthy_anchor() -> AnchorMetrics {
    AnchorMetrics {
        sample_count: 64,
        baseline_loss: 1.42,
        post_loss: 1.425,
        baseline_accuracy: 0.875,
        post_accuracy: 0.875,
    }
}

#[test]
fn ieee_crc32_matches_check_vector_and_kl_logits_is_stable() {
    assert_eq!(IEEE_CRC32.checksum(b"123456789"), 0xCBF4_3926);
    let identical = kl_divergence_from_logits(&[1.0, 2.0, -0.5], &[1.0, 2.0, -0.5]).unwrap();
    assert!(identical < 1e-12);
    let shifted = kl_divergence_from_logits(&[2.0, 0.0, -1.0], &[0.0, 2.0, -1.0]).unwrap();
    assert!(shifted > 0.5);
    assert!(kl_divergence_from_logits(&[f32::NAN, 1.0], &[0.0, 1.0]).is_err());
}

#[test]
fn snapshot_and_automatic_rollback_on_failed_kl_gate() {
    let dir = TempDir::new().unwrap();
    let journal_path = dir.path().join("deltas.pmcl");
    let (mut guard, _) = ContinualGuard::open(
        ContinualGuardConfig::default(),
        SnapshotStorage::InMemory,
        &journal_path,
    )
    .unwrap();

    let mut adapter = sample_adapter();
    let before = adapter.capture_snapshot(0).unwrap();

    let mut suite = clean_probes(DEFAULT_OFF_SUBJECT_PROBES, 0.001, 0.001);
    // One off-subject prompt suffers a KL spike past max_probe_kl (0.05).
    suite.outcomes[137].kl_divergence = 0.25;

    let err = guard
        .apply_micro_update(
            &mut adapter,
            "bad-kl-edit",
            |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.5; 8]),
            |_| {
                Ok(AuditBundle {
                    off_subject: suite,
                    anchor: healthy_anchor(),
                })
            },
        )
        .unwrap_err();

    assert!(matches!(
        err,
        ContinualGuardError::OffSubjectAuditFailed { .. }
    ));
    assert_eq!(guard.generation(), 0);
    assert!(guard.journal().records().is_empty());

    // Adapter weights & metadata must be restored bit-for-bit verbatim.
    let after = adapter.capture_snapshot(0).unwrap();
    assert_eq!(after, before);
    assert_eq!(after.digest, before.digest);
}

#[test]
fn anchor_regression_gate_rejects_loss_and_accuracy_drops_with_rollback() {
    let dir = TempDir::new().unwrap();
    let journal_path = dir.path().join("anchor.pmcl");
    let (mut guard, _) = ContinualGuard::open(
        ContinualGuardConfig::default(),
        SnapshotStorage::Directory(dir.path().join("snapshots")),
        &journal_path,
    )
    .unwrap();

    let mut adapter = sample_adapter();
    let before = adapter.capture_snapshot(0).unwrap();

    // 1. Anchor loss increase exceeds tolerance (0.08 > 0.02).
    let err_loss = guard
        .apply_micro_update(
            &mut adapter,
            "loss-regression",
            |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.2; 8]),
            |_| {
                Ok(AuditBundle {
                    off_subject: clean_probes(DEFAULT_OFF_SUBJECT_PROBES, 0.001, 0.001),
                    anchor: AnchorMetrics {
                        sample_count: 64,
                        baseline_loss: 1.20,
                        post_loss: 1.28,
                        baseline_accuracy: 0.90,
                        post_accuracy: 0.90,
                    },
                })
            },
        )
        .unwrap_err();
    assert!(matches!(
        err_loss,
        ContinualGuardError::AnchorRegression { .. }
    ));
    assert_eq!(adapter.capture_snapshot(0).unwrap().digest, before.digest);

    // 2. Anchor accuracy drop exceeds tolerance (0.03 > 0.005).
    let err_acc = guard
        .apply_micro_update(
            &mut adapter,
            "acc-regression",
            |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.2; 8]),
            |_| {
                Ok(AuditBundle {
                    off_subject: clean_probes(DEFAULT_OFF_SUBJECT_PROBES, 0.001, 0.001),
                    anchor: AnchorMetrics {
                        sample_count: 64,
                        baseline_loss: 1.20,
                        post_loss: 1.20,
                        baseline_accuracy: 0.90,
                        post_accuracy: 0.87,
                    },
                })
            },
        )
        .unwrap_err();
    assert!(matches!(
        err_acc,
        ContinualGuardError::AnchorRegression { .. }
    ));
    assert_eq!(adapter.capture_snapshot(0).unwrap().digest, before.digest);
    assert_eq!(guard.generation(), 0);
}

#[test]
fn off_subject_256_prompt_firing_audit_pass_and_fail() {
    let dir = TempDir::new().unwrap();
    let journal_path = dir.path().join("firing.pmcl");
    let (mut guard, _) = ContinualGuard::open(
        ContinualGuardConfig::default(),
        SnapshotStorage::InMemory,
        &journal_path,
    )
    .unwrap();

    let mut adapter = sample_adapter();
    let before = adapter.capture_snapshot(0).unwrap();

    // Fail closed when fewer than 256 off-subject prompts are evaluated.
    let err_short = guard
        .apply_micro_update(
            &mut adapter,
            "too-few-probes",
            |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.01; 8]),
            |_| {
                Ok(AuditBundle {
                    off_subject: clean_probes(64, 0.0005, 0.0005),
                    anchor: healthy_anchor(),
                })
            },
        )
        .unwrap_err();
    assert!(matches!(
        err_short,
        ContinualGuardError::InsufficientProbes {
            provided: 64,
            required: 256
        }
    ));
    assert_eq!(adapter.capture_snapshot(0).unwrap().digest, before.digest);

    // Fail closed when 20/256 (~7.8% > 5%) off-subject prompts fire despite low KL.
    let mut excessive_firing = clean_probes(DEFAULT_OFF_SUBJECT_PROBES, 0.002, 0.002);
    for probe in excessive_firing.outcomes.iter_mut().take(20) {
        probe.firing_magnitude = 0.05;
    }
    let err_fire = guard
        .apply_micro_update(
            &mut adapter,
            "excessive-off-subject-firing",
            |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.02; 8]),
            |_| {
                Ok(AuditBundle {
                    off_subject: excessive_firing,
                    anchor: healthy_anchor(),
                })
            },
        )
        .unwrap_err();
    assert!(matches!(
        err_fire,
        ContinualGuardError::OffSubjectAuditFailed {
            fired_probes: 20,
            total_probes: 256,
            ..
        }
    ));
    assert_eq!(adapter.capture_snapshot(0).unwrap().digest, before.digest);

    // Pass cleanly when 256 probes stay within KL & firing rate/drift budgets.
    let mut passing_suite = clean_probes(DEFAULT_OFF_SUBJECT_PROBES, 0.001, 0.001);
    // 3/256 (~1.17% <= 2% drift and <= 5% cap) probes lightly fire.
    for probe in passing_suite.outcomes.iter_mut().take(3) {
        probe.firing_magnitude = 0.02;
    }
    let receipt = guard
        .apply_micro_update(
            &mut adapter,
            "clean-256-edit",
            |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.01; 8]),
            |_| {
                Ok(AuditBundle {
                    off_subject: passing_suite,
                    anchor: healthy_anchor(),
                })
            },
        )
        .unwrap();
    assert_eq!(receipt.generation, 1);
    assert_eq!(receipt.off_subject.total_probes, 256);
    assert_eq!(receipt.off_subject.fired_probes, 3);
    assert_eq!(
        receipt.delta.changed_tensors,
        vec!["layers.0.q_proj.lora_b"]
    );
    assert_ne!(receipt.pre_digest, receipt.post_digest);
}

#[test]
fn crc32_delta_journal_recovers_torn_tails_and_bitflips_preserving_committed_gens() {
    let dir = TempDir::new().unwrap();
    let journal_path = dir.path().join("crash_recovery.pmcl");

    let (mut guard, init_report) = ContinualGuard::open(
        ContinualGuardConfig::default(),
        SnapshotStorage::InMemory,
        &journal_path,
    )
    .unwrap();
    assert_eq!(init_report.recovered_records, 0);

    let mut adapter = sample_adapter();
    for step in 1..=3u64 {
        let receipt = guard
            .apply_micro_update(
                &mut adapter,
                format!("gen-{step}"),
                |a| a.apply_f32_delta("layers.0.q_proj.lora_b", &[0.01 * step as f32; 8]),
                |_| {
                    Ok(AuditBundle {
                        off_subject: clean_probes(DEFAULT_OFF_SUBJECT_PROBES, 0.001, 0.001),
                        anchor: healthy_anchor(),
                    })
                },
            )
            .unwrap();
        assert_eq!(receipt.generation, step);
    }
    let valid_len_after_3 = guard.journal().valid_bytes();
    drop(guard);

    // Case 1: Simulate torn partial header write (23 trailing bytes).
    {
        let mut f = OpenOptions::new().append(true).open(&journal_path).unwrap();
        f.write_all(&JOURNAL_MAGIC).unwrap();
        f.write_all(&[0x01; 19]).unwrap();
        f.sync_all().unwrap();
    }
    let (recovered1, rep1) = DeltaJournal::open(&journal_path).unwrap();
    assert_eq!(rep1.recovered_records, 3);
    assert_eq!(rep1.last_generation, 3);
    assert_eq!(rep1.truncated_bytes, 23);
    assert!(rep1.corruption_reason.is_some());
    assert_eq!(
        fs::metadata(&journal_path).unwrap().len(),
        valid_len_after_3
    );
    drop(recovered1);

    // Case 1b: Simulate valid header claiming 200-byte payload but crashing after 40 payload bytes.
    {
        let mut f = OpenOptions::new().append(true).open(&journal_path).unwrap();
        let mut torn_hdr = [0u8; JOURNAL_HEADER_BYTES];
        torn_hdr[0..4].copy_from_slice(&JOURNAL_MAGIC);
        torn_hdr[4..6].copy_from_slice(&JOURNAL_VERSION.to_le_bytes());
        torn_hdr[8..16].copy_from_slice(&4u64.to_le_bytes());
        torn_hdr[88..92].copy_from_slice(&200u32.to_le_bytes());
        f.write_all(&torn_hdr).unwrap();
        f.write_all(&[0xAB; 40]).unwrap();
        f.sync_all().unwrap();
    }
    let (mut recovered, rep1b) = DeltaJournal::open(&journal_path).unwrap();
    assert_eq!(rep1b.recovered_records, 3);
    assert_eq!(rep1b.last_generation, 3);
    assert_eq!(rep1b.truncated_bytes, (JOURNAL_HEADER_BYTES + 40) as u64);
    assert!(
        rep1b
            .corruption_reason
            .as_deref()
            .is_some_and(|r| r.contains("torn payload")),
        "expected torn payload diagnostic, got {:?}",
        rep1b.corruption_reason
    );
    assert_eq!(
        fs::metadata(&journal_path).unwrap().len(),
        valid_len_after_3
    );

    // Append gen 4 cleanly on top of recovered journal.
    let gen3_post = recovered.records()[2].post_digest;
    recovered
        .append(JournalRecord {
            generation: 4,
            timestamp_ms: 4000,
            pre_digest: gen3_post,
            post_digest: [0x44u8; 32],
            payload: b"{\"label\":\"gen-4\"}".to_vec(),
        })
        .unwrap();
    let valid_len_after_4 = recovered.valid_bytes();

    // Append gen 5, then corrupt one bit in gen 5's payload on disk.
    recovered
        .append(JournalRecord {
            generation: 5,
            timestamp_ms: 5000,
            pre_digest: [0x44u8; 32],
            post_digest: [0x55u8; 32],
            payload: b"{\"label\":\"gen-5-will-flip\"}".to_vec(),
        })
        .unwrap();
    let len_after_5 = recovered.valid_bytes();
    drop(recovered);

    // Case 2: Single-bit flip in gen 5 payload -> CRC-32 mismatch truncates back to gen 4!
    {
        let mut raw = fs::read(&journal_path).unwrap();
        let flip_idx = valid_len_after_4 as usize + JOURNAL_HEADER_BYTES + 2;
        raw[flip_idx] ^= 0x04;
        fs::write(&journal_path, &raw).unwrap();
    }
    let (mut recovered2, rep2) = DeltaJournal::open(&journal_path).unwrap();
    assert_eq!(rep2.recovered_records, 4);
    assert_eq!(rep2.last_generation, 4);
    assert_eq!(rep2.truncated_bytes, len_after_5 - valid_len_after_4);
    assert!(
        rep2.corruption_reason
            .as_deref()
            .is_some_and(|r| r.contains("CRC-32 mismatch")),
        "expected CRC-32 mismatch diagnostic, got {:?}",
        rep2.corruption_reason
    );
    assert_eq!(
        fs::metadata(&journal_path).unwrap().len(),
        valid_len_after_4
    );

    // Case 3: Fresh gen 5 commits cleanly after bitflip recovery and reloads cleanly!
    recovered2
        .append(JournalRecord {
            generation: 5,
            timestamp_ms: 5500,
            pre_digest: [0x44u8; 32],
            post_digest: [0x5Au8; 32],
            payload: b"{\"label\":\"gen-5-clean\"}".to_vec(),
        })
        .unwrap();
    drop(recovered2);

    let (final_j, rep3) = DeltaJournal::open(&journal_path).unwrap();
    assert_eq!(rep3.recovered_records, 5);
    assert_eq!(rep3.last_generation, 5);
    assert_eq!(rep3.truncated_bytes, 0);
    assert!(rep3.corruption_reason.is_none());
    assert_eq!(final_j.records()[4].post_digest, [0x5Au8; 32]);
}
