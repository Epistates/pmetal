//! Safe continual LoRA micro-update guardrails and crash-recoverable delta journal.
//!
//! Wraps live or incremental LoRA adapter micro-updates in an atomic
//! snapshot -> edit -> audit -> journal-commit transaction that fails closed on
//! any regression:
//!
//! 1. **Pre-edit snapshot & automatic rollback**: captures exact LoRA adapter
//!    weights and metadata (in memory or atomically staged on disk) and restores
//!    them bit-for-bit on update errors, audit gate failures, or journal I/O errors.
//! 2. **Off-subject firing / KL regression audit gate**: evaluates a configurable
//!    probe suite (default 256 off-subject prompts), failing closed if max KL
//!    divergence, mean KL divergence, firing rate, or firing-rate drift exceeds
//!    budget, or if fewer than `min_off_subject_probes` are supplied.
//! 3. **Anchor regression gate**: rejects updates whose anchor loss increases or
//!    anchor accuracy drops beyond configured tolerances.
//! 4. **CRC-32 generation-stamped delta journal (`PMCL`)**: append-only binary
//!    journal with monotonic generation numbers and IEEE 802.3 CRC-32 per record,
//!    providing deterministic torn-tail crash recovery across partial writes and
//!    bitflips without losing committed generations.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;

use crc::{CRC_32_ISO_HDLC, Crc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default number of off-subject audit prompts required to pass the firing/KL gate.
pub const DEFAULT_OFF_SUBJECT_PROBES: usize = 256;

/// Magic header prefix for PMetal Continual LoRA delta journal records (`PMCL`).
pub const JOURNAL_MAGIC: [u8; 4] = *b"PMCL";

/// Binary record format version for [`DeltaJournal`].
pub const JOURNAL_VERSION: u16 = 1;

/// Fixed record header size in bytes (`4 + 2 + 2 + 8 + 8 + 32 + 32 + 4`).
pub const JOURNAL_HEADER_BYTES: usize = 92;

/// Trailing IEEE CRC-32 checksum size in bytes.
pub const JOURNAL_CRC_BYTES: usize = 4;

/// Minimum framed record size (`header + crc32`).
pub const JOURNAL_MIN_RECORD_BYTES: usize = JOURNAL_HEADER_BYTES + JOURNAL_CRC_BYTES;

/// Hard cap on a single journal record payload (64 MiB).
pub const MAX_JOURNAL_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

const IEEE_CRC32: Crc<u32> = Crc::<u32>::new(&CRC_32_ISO_HDLC);
const SNAPSHOT_DIGEST_DOMAIN: &[u8] = b"pmetal-continual-lora-snapshot-v1\0";

static SNAP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Errors & Configuration
// ---------------------------------------------------------------------------

/// Errors produced by [`ContinualGuard`] and [`DeltaJournal`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ContinualGuardError {
    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("failed to capture adapter snapshot: {0}")]
    SnapshotFailed(String),

    #[error("micro-update closure failed (adapter rolled back): {0}")]
    UpdateFailed(String),

    #[error("adapter rollback failed after `{cause}`: {rollback_error}")]
    RollbackFailed {
        cause: String,
        rollback_error: String,
    },

    #[error(
        "off-subject audit requires at least {required} probes, received {provided}; failing closed"
    )]
    InsufficientProbes { provided: usize, required: usize },

    #[error("invalid non-finite or out-of-range metric `{metric}`: {detail}")]
    InvalidMetric {
        metric: &'static str,
        detail: String,
    },

    #[error(
        "off-subject audit gate failed (max_kl={max_kl:.6} limit={max_kl_limit:.6}, mean_kl={mean_kl:.6} limit={mean_kl_limit:.6}, firing_rate={firing_rate:.4} [{fired_probes}/{total_probes}] limit={firing_rate_limit:.4}, drift={firing_drift:.4} limit={firing_drift_limit:.4})"
    )]
    OffSubjectAuditFailed {
        max_kl: f64,
        max_kl_limit: f64,
        mean_kl: f64,
        mean_kl_limit: f64,
        firing_rate: f64,
        firing_rate_limit: f64,
        firing_drift: f64,
        firing_drift_limit: f64,
        fired_probes: usize,
        total_probes: usize,
    },

    #[error(
        "anchor regression gate failed (samples={sample_count} min={min_samples}, loss_delta={loss_delta:+.6} max={max_loss_increase:.6}, accuracy_drop={accuracy_drop:+.6} max={max_accuracy_drop:.6})"
    )]
    AnchorRegression {
        sample_count: usize,
        min_samples: usize,
        loss_delta: f64,
        max_loss_increase: f64,
        accuracy_drop: f64,
        max_accuracy_drop: f64,
    },

    #[error("journal generation mismatch: expected generation {expected}, got {actual}")]
    JournalGenerationMismatch { expected: u64, actual: u64 },

    #[error("journal payload exceeds cap ({actual} > {max} bytes)")]
    JournalPayloadTooLarge { actual: usize, max: usize },
}

/// Gate thresholds and safety budgets for [`ContinualGuard`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinualGuardConfig {
    /// Minimum off-subject prompts evaluated per update (default: 256).
    pub min_off_subject_probes: usize,
    /// Maximum tolerated KL divergence (nats) on any single off-subject prompt.
    pub max_probe_kl: f64,
    /// Maximum tolerated mean KL divergence (nats) across the off-subject suite.
    pub max_mean_kl: f64,
    /// Activation/firing magnitude above which an off-subject probe counts as fired.
    pub firing_magnitude_threshold: f64,
    /// Per-probe KL above which an off-subject probe also counts as fired.
    pub firing_kl_threshold: f64,
    /// Maximum fraction of off-subject prompts permitted to fire (`0.0..=1.0`).
    pub max_off_subject_firing_rate: f64,
    /// Maximum allowed increase in firing rate over baseline (`0.0..=1.0`).
    pub max_firing_rate_drift: f64,
    /// Minimum anchor benchmark samples required.
    pub min_anchor_samples: usize,
    /// Maximum allowed anchor loss increase (`post_loss - baseline_loss`).
    pub max_anchor_loss_increase: f64,
    /// Maximum allowed anchor accuracy drop (`baseline_accuracy - post_accuracy`).
    pub max_anchor_accuracy_drop: f64,
}

impl Default for ContinualGuardConfig {
    fn default() -> Self {
        Self {
            min_off_subject_probes: DEFAULT_OFF_SUBJECT_PROBES,
            max_probe_kl: 0.05,
            max_mean_kl: 0.01,
            firing_magnitude_threshold: 0.01,
            firing_kl_threshold: 0.01,
            max_off_subject_firing_rate: 0.05,
            max_firing_rate_drift: 0.02,
            min_anchor_samples: 1,
            max_anchor_loss_increase: 0.02,
            max_anchor_accuracy_drop: 0.005,
        }
    }
}

/// Where pre-edit snapshots are staged during a guarded micro-update.
#[derive(Debug, Clone)]
pub enum SnapshotStorage {
    /// Keep pre-edit snapshots in process memory.
    InMemory,
    /// Atomically stage pre-edit snapshots to a directory on disk (`0o600`).
    Directory(PathBuf),
}

// ---------------------------------------------------------------------------
// Adapter Snapshots & Rollback Target Abstraction
// ---------------------------------------------------------------------------

/// Byte-exact snapshot of one LoRA tensor (`dtype`, `shape`, little-endian bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSnapshot {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl TensorSnapshot {
    /// Build an `f32` tensor snapshot from `shape` and little-endian `values`.
    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Self {
        let mut data = Vec::with_capacity(values.len().saturating_mul(4));
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            dtype: "f32".to_owned(),
            shape,
            data,
        }
    }

    /// Decode an `f32` tensor snapshot back into `Vec<f32>`.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        if self.dtype != "f32" || self.data.len() % 4 != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(self.data.len() / 4);
        for &chunk in self.data.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Some(out)
    }
}

/// Exact pre- or post-edit snapshot of a LoRA adapter's weights and metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterSnapshot {
    /// Adapter generation counter at snapshot capture time.
    pub generation: u64,
    /// Ordered LoRA parameter map (`name -> exact tensor snapshot`).
    pub tensors: BTreeMap<String, TensorSnapshot>,
    /// Ordered adapter metadata (`rank`, `alpha`, `base_model`, etc.).
    pub metadata: BTreeMap<String, String>,
    /// Canonical SHA-256 content digest over `(tensors, metadata)`.
    pub digest: [u8; 32],
}

impl AdapterSnapshot {
    /// Build a snapshot and compute its canonical SHA-256 content digest.
    pub fn new(
        generation: u64,
        tensors: BTreeMap<String, TensorSnapshot>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        let digest = compute_snapshot_digest(&tensors, &metadata);
        Self {
            generation,
            tensors,
            metadata,
            digest,
        }
    }

    /// Verify that `self.digest` matches the canonical SHA-256 of `(tensors, metadata)`.
    pub fn verify_digest(&self) -> bool {
        compute_snapshot_digest(&self.tensors, &self.metadata) == self.digest
    }
}

/// Canonical SHA-256 digest over ordered `(tensors, metadata)`.
pub fn compute_snapshot_digest(
    tensors: &BTreeMap<String, TensorSnapshot>,
    metadata: &BTreeMap<String, String>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(SNAPSHOT_DIGEST_DOMAIN);
    hasher.update((tensors.len() as u64).to_le_bytes());
    for (name, tensor) in tensors {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((tensor.dtype.len() as u64).to_le_bytes());
        hasher.update(tensor.dtype.as_bytes());
        hasher.update((tensor.shape.len() as u64).to_le_bytes());
        for &dim in &tensor.shape {
            hasher.update((dim as u64).to_le_bytes());
        }
        hasher.update((tensor.data.len() as u64).to_le_bytes());
        hasher.update(&tensor.data);
    }
    hasher.update((metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        hasher.update((k.len() as u64).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update((v.len() as u64).to_le_bytes());
        hasher.update(v.as_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Live LoRA adapter state that [`ContinualGuard`] can snapshot and roll back.
pub trait LoraAdapterTarget {
    type Error: std::fmt::Display;

    /// Capture an exact snapshot of all mutable adapter weights and metadata.
    fn capture_snapshot(&self, generation: u64) -> Result<AdapterSnapshot, Self::Error>;

    /// Restore adapter weights and metadata verbatim from `snapshot`.
    fn restore_snapshot(&mut self, snapshot: &AdapterSnapshot) -> Result<(), Self::Error>;
}

/// Deterministic in-memory LoRA adapter implementing [`LoraAdapterTarget`].
#[derive(Debug, Clone, Default)]
pub struct InMemoryLoraAdapter {
    pub tensors: BTreeMap<String, TensorSnapshot>,
    pub metadata: BTreeMap<String, String>,
}

impl InMemoryLoraAdapter {
    /// Insert or overwrite an `f32` LoRA tensor.
    pub fn insert_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, values: &[f32]) {
        self.tensors
            .insert(name.into(), TensorSnapshot::from_f32(shape, values));
    }

    /// Add `delta` elementwise to an existing `f32` tensor.
    pub fn apply_f32_delta(&mut self, name: &str, delta: &[f32]) -> Result<(), String> {
        let Some(tensor) = self.tensors.get_mut(name) else {
            return Err(format!("LoRA tensor `{name}` not found"));
        };
        let Some(mut vals) = tensor.to_f32() else {
            return Err(format!("LoRA tensor `{name}` is not valid f32"));
        };
        if vals.len() != delta.len() {
            return Err(format!(
                "delta length {} does not match tensor `{name}` length {}",
                delta.len(),
                vals.len()
            ));
        }
        for (w, &d) in vals.iter_mut().zip(delta.iter()) {
            *w += d;
        }
        *tensor = TensorSnapshot::from_f32(tensor.shape.clone(), &vals);
        Ok(())
    }
}

impl LoraAdapterTarget for InMemoryLoraAdapter {
    type Error = String;

    fn capture_snapshot(&self, generation: u64) -> Result<AdapterSnapshot, Self::Error> {
        Ok(AdapterSnapshot::new(
            generation,
            self.tensors.clone(),
            self.metadata.clone(),
        ))
    }

    fn restore_snapshot(&mut self, snapshot: &AdapterSnapshot) -> Result<(), Self::Error> {
        if !snapshot.verify_digest() {
            return Err("refusing to restore snapshot with invalid SHA-256 digest".into());
        }
        self.tensors = snapshot.tensors.clone();
        self.metadata = snapshot.metadata.clone();
        Ok(())
    }
}

/// Summary of parameter changes recorded in a committed delta journal entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterDeltaSummary {
    pub changed_tensors: Vec<String>,
    pub total_l2_norm: f64,
    pub max_abs_delta: f64,
    pub changed_bytes: usize,
}

/// Compute a concise numerical/byte delta summary between `before` and `after`.
pub fn compute_adapter_delta(
    before: &AdapterSnapshot,
    after: &AdapterSnapshot,
) -> AdapterDeltaSummary {
    let mut changed_tensors = Vec::new();
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut changed_bytes = 0usize;

    for (name, after_t) in &after.tensors {
        match before.tensors.get(name) {
            Some(before_t) if before_t == after_t => {}
            Some(before_t) => {
                changed_tensors.push(name.clone());
                changed_bytes = changed_bytes.saturating_add(after_t.data.len());
                if let (Some(b_vals), Some(a_vals)) = (before_t.to_f32(), after_t.to_f32())
                    && b_vals.len() == a_vals.len()
                {
                    for (&bv, &av) in b_vals.iter().zip(a_vals.iter()) {
                        let diff = f64::from(av) - f64::from(bv);
                        sum_sq += diff * diff;
                        max_abs = max_abs.max(diff.abs());
                    }
                }
            }
            None => {
                changed_tensors.push(name.clone());
                changed_bytes = changed_bytes.saturating_add(after_t.data.len());
                if let Some(a_vals) = after_t.to_f32() {
                    for &av in &a_vals {
                        let v = f64::from(av);
                        sum_sq += v * v;
                        max_abs = max_abs.max(v.abs());
                    }
                }
            }
        }
    }
    for name in before.tensors.keys() {
        if !after.tensors.contains_key(name) {
            changed_tensors.push(name.clone());
        }
    }

    AdapterDeltaSummary {
        changed_tensors,
        total_l2_norm: sum_sq.sqrt(),
        max_abs_delta: max_abs,
        changed_bytes,
    }
}

mod gates;
mod gates_math;
mod guard;
mod journal;

pub use gates::{
    AnchorMetrics, AnchorReport, AuditBundle, OffSubjectReport, OffSubjectSuite, ProbeOutcome,
    evaluate_anchor_gate, evaluate_off_subject_gate, kl_divergence_from_logits,
};
pub use guard::{CommitReceipt, ContinualGuard};
use journal::now_unix_ms;
pub use journal::{DeltaJournal, JournalDeltaPayload, JournalRecord, JournalRecoveryReport};

#[cfg(test)]
mod tests;
