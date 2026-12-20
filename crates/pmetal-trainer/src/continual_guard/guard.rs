//! [`ContinualGuard`] transaction coordinator, disk snapshot staging, and rollback.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::*;

// ---------------------------------------------------------------------------
// ContinualGuard Coordinator
// ---------------------------------------------------------------------------

/// Receipt returned when a micro-update passes all safety gates and commits
/// durably to the [`DeltaJournal`].
#[derive(Debug, Clone)]
pub struct CommitReceipt {
    pub generation: u64,
    pub pre_digest: [u8; 32],
    pub post_digest: [u8; 32],
    pub delta: AdapterDeltaSummary,
    pub off_subject: OffSubjectReport,
    pub anchor: AnchorReport,
}

/// Transactional guardrail coordinator for live/incremental LoRA micro-updates.
pub struct ContinualGuard {
    config: ContinualGuardConfig,
    storage: SnapshotStorage,
    journal: DeltaJournal,
}

impl ContinualGuard {
    /// Construct a guard from an already-opened [`DeltaJournal`].
    pub fn new(
        config: ContinualGuardConfig,
        storage: SnapshotStorage,
        journal: DeltaJournal,
    ) -> Self {
        Self {
            config,
            storage,
            journal,
        }
    }

    /// Open (with automatic torn-tail recovery) the journal at `journal_path`
    /// and construct a [`ContinualGuard`].
    pub fn open(
        config: ContinualGuardConfig,
        storage: SnapshotStorage,
        journal_path: impl AsRef<Path>,
    ) -> Result<(Self, JournalRecoveryReport), ContinualGuardError> {
        let (journal, report) = DeltaJournal::open(journal_path)?;
        Ok((Self::new(config, storage, journal), report))
    }

    /// Current committed generation counter.
    pub fn generation(&self) -> u64 {
        self.journal.last_generation()
    }

    /// Active guard thresholds.
    pub fn config(&self) -> &ContinualGuardConfig {
        &self.config
    }

    /// Access the underlying durable [`DeltaJournal`].
    pub fn journal(&self) -> &DeltaJournal {
        &self.journal
    }

    /// Execute a guarded LoRA micro-update transaction:
    /// snapshot -> mutate -> off-subject KL/firing audit -> anchor audit ->
    /// CRC-32 journal commit, with automatic bit-for-bit rollback on any failure.
    pub fn apply_micro_update<T, U, E, Ev>(
        &mut self,
        target: &mut T,
        label: impl Into<String>,
        apply_update: U,
        evaluate: Ev,
    ) -> Result<CommitReceipt, ContinualGuardError>
    where
        T: LoraAdapterTarget,
        U: FnOnce(&mut T) -> Result<(), E>,
        E: std::fmt::Display,
        Ev: FnOnce(&T) -> Result<AuditBundle, ContinualGuardError>,
    {
        let current_gen = self.generation();
        let pre_snapshot = target
            .capture_snapshot(current_gen)
            .map_err(|e| ContinualGuardError::SnapshotFailed(e.to_string()))?;

        let staged_path = match &self.storage {
            SnapshotStorage::InMemory => None,
            SnapshotStorage::Directory(dir) => Some(stage_snapshot_to_disk(dir, &pre_snapshot)?),
        };

        // Step 1: apply the micro-update.
        if let Err(err) = apply_update(target) {
            let cause = err.to_string();
            rollback_target(target, &pre_snapshot, staged_path.as_deref(), &cause)?;
            return Err(ContinualGuardError::UpdateFailed(cause));
        }

        // Step 2: run off-subject + anchor evaluation and enforce both gates fail-closed.
        let (off_subject, anchor) = match evaluate(target).and_then(|bundle| {
            let off = evaluate_off_subject_gate(&bundle.off_subject, &self.config)?;
            let anc = evaluate_anchor_gate(&bundle.anchor, &self.config)?;
            Ok((off, anc))
        }) {
            Ok(reports) => reports,
            Err(gate_err) => {
                let cause = gate_err.to_string();
                rollback_target(target, &pre_snapshot, staged_path.as_deref(), &cause)?;
                return Err(gate_err);
            }
        };

        // Step 3: capture post-edit snapshot and commit delta record to CRC-32 journal.
        let next_gen = current_gen.saturating_add(1);
        let post_snapshot = match target.capture_snapshot(next_gen) {
            Ok(snap) => snap,
            Err(err) => {
                let cause = format!("post-edit snapshot failed: {err}");
                rollback_target(target, &pre_snapshot, staged_path.as_deref(), &cause)?;
                return Err(ContinualGuardError::SnapshotFailed(cause));
            }
        };

        let delta = compute_adapter_delta(&pre_snapshot, &post_snapshot);
        let payload_obj = JournalDeltaPayload {
            label: label.into(),
            delta: delta.clone(),
            off_subject: off_subject.clone(),
            anchor: anchor.clone(),
        };
        let payload = match serde_json::to_vec(&payload_obj) {
            Ok(bytes) => bytes,
            Err(err) => {
                let cause = format!("failed to serialize delta payload: {err}");
                rollback_target(target, &pre_snapshot, staged_path.as_deref(), &cause)?;
                return Err(ContinualGuardError::Serialization(cause));
            }
        };

        let record = JournalRecord {
            generation: next_gen,
            timestamp_ms: now_unix_ms(),
            pre_digest: pre_snapshot.digest,
            post_digest: post_snapshot.digest,
            payload,
        };
        if let Err(journal_err) = self.journal.append(record) {
            let cause = journal_err.to_string();
            rollback_target(target, &pre_snapshot, staged_path.as_deref(), &cause)?;
            return Err(journal_err);
        }

        if let Some(ref p) = staged_path {
            let _ = fs::remove_file(p);
        }

        Ok(CommitReceipt {
            generation: next_gen,
            pre_digest: pre_snapshot.digest,
            post_digest: post_snapshot.digest,
            delta,
            off_subject,
            anchor,
        })
    }
}

fn stage_snapshot_to_disk(
    dir: &Path,
    snapshot: &AdapterSnapshot,
) -> Result<PathBuf, ContinualGuardError> {
    fs::create_dir_all(dir).map_err(|source| ContinualGuardError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let bytes = serde_json::to_vec(snapshot)
        .map_err(|e| ContinualGuardError::Serialization(e.to_string()))?;
    let seq = SNAP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let final_path = dir.join(format!(
        "pre_edit_gen_{}_{pid}_{seq}.snap.json",
        snapshot.generation
    ));
    let tmp_path = dir.join(format!(
        ".pre_edit_gen_{}_{pid}_{seq}.tmp",
        snapshot.generation
    ));

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp_path)?;
        f.write_all(&bytes)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ContinualGuardError::Io {
            path: tmp_path,
            source,
        });
    }
    if let Err(source) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ContinualGuardError::Io {
            path: final_path,
            source,
        });
    }
    Ok(final_path)
}

fn rollback_target<T: LoraAdapterTarget>(
    target: &mut T,
    fallback_snapshot: &AdapterSnapshot,
    staged_path: Option<&Path>,
    cause: &str,
) -> Result<(), ContinualGuardError> {
    let loaded_from_disk = staged_path.and_then(|p| {
        fs::read(p)
            .ok()
            .and_then(|b| serde_json::from_slice::<AdapterSnapshot>(&b).ok())
            .filter(AdapterSnapshot::verify_digest)
    });
    let snap = loaded_from_disk.as_ref().unwrap_or(fallback_snapshot);

    target
        .restore_snapshot(snap)
        .map_err(|e| ContinualGuardError::RollbackFailed {
            cause: cause.to_owned(),
            rollback_error: e.to_string(),
        })?;

    let verified = target.capture_snapshot(snap.generation).map_err(|e| {
        ContinualGuardError::RollbackFailed {
            cause: cause.to_owned(),
            rollback_error: format!("post-rollback verification snapshot failed: {e}"),
        }
    })?;
    if verified.digest != snap.digest {
        return Err(ContinualGuardError::RollbackFailed {
            cause: cause.to_owned(),
            rollback_error: "post-rollback digest mismatch".into(),
        });
    }

    if let Some(p) = staged_path {
        let _ = fs::remove_file(p);
    }
    Ok(())
}
