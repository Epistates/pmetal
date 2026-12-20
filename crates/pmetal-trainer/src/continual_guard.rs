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
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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

// ---------------------------------------------------------------------------
// Off-Subject Firing / KL Audit & Anchor Regression Gates
// ---------------------------------------------------------------------------

/// Compute forward KL divergence `D_KL(softmax(base_logits) || softmax(edited_logits))`
/// in nats using numerically stable log-softmax.
pub fn kl_divergence_from_logits(
    base_logits: &[f32],
    edited_logits: &[f32],
) -> Result<f64, ContinualGuardError> {
    if base_logits.is_empty() || base_logits.len() != edited_logits.len() {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "logits",
            detail: format!(
                "non-empty matching logit slices required (got {} vs {})",
                base_logits.len(),
                edited_logits.len()
            ),
        });
    }
    if base_logits.iter().any(|v| !v.is_finite()) || edited_logits.iter().any(|v| !v.is_finite()) {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "logits",
            detail: "non-finite logit value encountered".into(),
        });
    }

    let max_b = base_logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_e = edited_logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);

    let lse_b = max_b
        + base_logits
            .iter()
            .map(|&v| (f64::from(v) - max_b).exp())
            .sum::<f64>()
            .ln();
    let lse_e = max_e
        + edited_logits
            .iter()
            .map(|&v| (f64::from(v) - max_e).exp())
            .sum::<f64>()
            .ln();

    let mut kl = 0.0f64;
    for (&b, &e) in base_logits.iter().zip(edited_logits.iter()) {
        let log_p = f64::from(b) - lse_b;
        let log_q = f64::from(e) - lse_e;
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    if !kl.is_finite() {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "kl_divergence",
            detail: "computed non-finite KL divergence".into(),
        });
    }
    Ok(kl.max(0.0))
}

/// Evaluation outcome for one off-subject probe prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeOutcome {
    pub probe_id: String,
    /// Forward KL divergence `D_KL(P_base || P_new)` in nats (`>= 0.0`).
    pub kl_divergence: f64,
    /// Off-subject LoRA firing/activation magnitude (`>= 0.0`).
    pub firing_magnitude: f64,
}

/// Complete off-subject audit probe suite measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffSubjectSuite {
    /// Pre-edit baseline off-subject firing fraction (`0.0..=1.0`).
    pub baseline_firing_rate: f64,
    /// Per-probe KL & firing measurements (default minimum: 256 probes).
    pub outcomes: Vec<ProbeOutcome>,
}

/// Summary produced by [`evaluate_off_subject_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffSubjectReport {
    pub total_probes: usize,
    pub fired_probes: usize,
    pub firing_rate: f64,
    pub firing_rate_drift: f64,
    pub max_kl: f64,
    pub mean_kl: f64,
}

/// Evaluate the off-subject firing & KL regression audit gate (fail-closed).
pub fn evaluate_off_subject_gate(
    suite: &OffSubjectSuite,
    config: &ContinualGuardConfig,
) -> Result<OffSubjectReport, ContinualGuardError> {
    let required = config.min_off_subject_probes.max(1);
    let total_probes = suite.outcomes.len();
    if total_probes < required {
        return Err(ContinualGuardError::InsufficientProbes {
            provided: total_probes,
            required,
        });
    }
    if !suite.baseline_firing_rate.is_finite() || !(0.0..=1.0).contains(&suite.baseline_firing_rate)
    {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "baseline_firing_rate",
            detail: format!(
                "must be finite in [0, 1], got {}",
                suite.baseline_firing_rate
            ),
        });
    }

    let mut max_kl = 0.0f64;
    let mut sum_kl = 0.0f64;
    let mut fired_probes = 0usize;

    for probe in &suite.outcomes {
        if !probe.kl_divergence.is_finite() || probe.kl_divergence < 0.0 {
            return Err(ContinualGuardError::InvalidMetric {
                metric: "probe.kl_divergence",
                detail: format!("probe `{}` had KL {}", probe.probe_id, probe.kl_divergence),
            });
        }
        if !probe.firing_magnitude.is_finite() || probe.firing_magnitude < 0.0 {
            return Err(ContinualGuardError::InvalidMetric {
                metric: "probe.firing_magnitude",
                detail: format!(
                    "probe `{}` had firing_magnitude {}",
                    probe.probe_id, probe.firing_magnitude
                ),
            });
        }
        max_kl = max_kl.max(probe.kl_divergence);
        sum_kl += probe.kl_divergence;
        if probe.firing_magnitude > config.firing_magnitude_threshold
            || probe.kl_divergence > config.firing_kl_threshold
        {
            fired_probes += 1;
        }
    }

    let mean_kl = sum_kl / total_probes as f64;
    let firing_rate = fired_probes as f64 / total_probes as f64;
    let firing_rate_drift = (firing_rate - suite.baseline_firing_rate).max(0.0);

    if max_kl > config.max_probe_kl
        || mean_kl > config.max_mean_kl
        || firing_rate > config.max_off_subject_firing_rate
        || firing_rate_drift > config.max_firing_rate_drift
    {
        return Err(ContinualGuardError::OffSubjectAuditFailed {
            max_kl,
            max_kl_limit: config.max_probe_kl,
            mean_kl,
            mean_kl_limit: config.max_mean_kl,
            firing_rate,
            firing_rate_limit: config.max_off_subject_firing_rate,
            firing_drift: firing_rate_drift,
            firing_drift_limit: config.max_firing_rate_drift,
            fired_probes,
            total_probes,
        });
    }

    Ok(OffSubjectReport {
        total_probes,
        fired_probes,
        firing_rate,
        firing_rate_drift,
        max_kl,
        mean_kl,
    })
}

/// Baseline vs post-edit evaluation metrics on the anchor benchmark set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorMetrics {
    pub sample_count: usize,
    pub baseline_loss: f64,
    pub post_loss: f64,
    pub baseline_accuracy: f64,
    pub post_accuracy: f64,
}

/// Summary produced by [`evaluate_anchor_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorReport {
    pub sample_count: usize,
    pub loss_delta: f64,
    pub accuracy_drop: f64,
}

/// Evaluate the anchor benchmark regression gate (fail-closed).
pub fn evaluate_anchor_gate(
    metrics: &AnchorMetrics,
    config: &ContinualGuardConfig,
) -> Result<AnchorReport, ContinualGuardError> {
    for (name, val) in [
        ("baseline_loss", metrics.baseline_loss),
        ("post_loss", metrics.post_loss),
        ("baseline_accuracy", metrics.baseline_accuracy),
        ("post_accuracy", metrics.post_accuracy),
    ] {
        if !val.is_finite() {
            return Err(ContinualGuardError::InvalidMetric {
                metric: name,
                detail: format!("non-finite value {val}"),
            });
        }
    }
    if !(0.0..=1.0).contains(&metrics.baseline_accuracy)
        || !(0.0..=1.0).contains(&metrics.post_accuracy)
    {
        return Err(ContinualGuardError::InvalidMetric {
            metric: "anchor_accuracy",
            detail: "accuracy values must lie in [0.0, 1.0]".into(),
        });
    }

    let loss_delta = metrics.post_loss - metrics.baseline_loss;
    let accuracy_drop = metrics.baseline_accuracy - metrics.post_accuracy;

    if metrics.sample_count < config.min_anchor_samples
        || loss_delta > config.max_anchor_loss_increase
        || accuracy_drop > config.max_anchor_accuracy_drop
    {
        return Err(ContinualGuardError::AnchorRegression {
            sample_count: metrics.sample_count,
            min_samples: config.min_anchor_samples,
            loss_delta,
            max_loss_increase: config.max_anchor_loss_increase,
            accuracy_drop,
            max_accuracy_drop: config.max_anchor_accuracy_drop,
        });
    }

    Ok(AnchorReport {
        sample_count: metrics.sample_count,
        loss_delta,
        accuracy_drop,
    })
}

/// Combined audit outputs returned by an update evaluator callback.
#[derive(Debug, Clone)]
pub struct AuditBundle {
    pub off_subject: OffSubjectSuite,
    pub anchor: AnchorMetrics,
}

// ---------------------------------------------------------------------------
// CRC-32 Generation-Stamped DeltaJournal (`PMCL`) with Torn-Tail Recovery
// ---------------------------------------------------------------------------

/// One committed generation record stored in [`DeltaJournal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalRecord {
    pub generation: u64,
    pub timestamp_ms: u64,
    pub pre_digest: [u8; 32],
    pub post_digest: [u8; 32],
    pub payload: Vec<u8>,
}

/// JSON payload stored inside each [`JournalRecord`] committed by [`ContinualGuard`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalDeltaPayload {
    pub label: String,
    pub delta: AdapterDeltaSummary,
    pub off_subject: OffSubjectReport,
    pub anchor: AnchorReport,
}

/// Outcome of scanning and crash-recovering a [`DeltaJournal`] on open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalRecoveryReport {
    pub recovered_records: usize,
    pub last_generation: u64,
    pub valid_bytes: u64,
    pub truncated_bytes: u64,
    pub corruption_reason: Option<String>,
}

/// Append-only binary journal (`PMCL` magic + generation counter + IEEE CRC-32)
/// with automatic torn-tail truncation back to the last valid record.
pub struct DeltaJournal {
    path: PathBuf,
    file: File,
    valid_bytes: u64,
    last_generation: u64,
    records: Vec<JournalRecord>,
}

impl DeltaJournal {
    /// Open (or create with `0o600` on Unix) the journal at `path`, scanning
    /// every record from byte 0 and truncating any torn or CRC-corrupted tail
    /// cleanly back to the last valid generation.
    pub fn open(
        path: impl AsRef<Path>,
    ) -> Result<(Self, JournalRecoveryReport), ContinualGuardError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| ContinualGuardError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).map_err(|source| ContinualGuardError::Io {
            path: path.clone(),
            source,
        })?;

        let file_len = file
            .metadata()
            .map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?
            .len();

        let mut records = Vec::new();
        let mut offset = 0u64;
        let mut last_generation = 0u64;
        let mut corruption_reason: Option<String> = None;

        file.seek(SeekFrom::Start(0))
            .map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?;

        while offset < file_len {
            let remaining = file_len - offset;
            if remaining < JOURNAL_MIN_RECORD_BYTES as u64 {
                corruption_reason = Some(format!(
                    "torn record header at offset {offset} ({remaining} trailing bytes)"
                ));
                break;
            }

            let mut header = [0u8; JOURNAL_HEADER_BYTES];
            if let Err(e) = file.read_exact(&mut header) {
                corruption_reason = Some(format!("short header read at offset {offset}: {e}"));
                break;
            }

            if header[0..4] != JOURNAL_MAGIC {
                corruption_reason = Some(format!("invalid PMCL magic at offset {offset}"));
                break;
            }
            let version = u16::from_le_bytes([header[4], header[5]]);
            if version != JOURNAL_VERSION {
                corruption_reason = Some(format!(
                    "unsupported journal version {version} at offset {offset}"
                ));
                break;
            }
            let generation = u64::from_le_bytes(slice_8(&header[8..16]));
            let expected_gen = last_generation.saturating_add(1);
            if generation != expected_gen {
                corruption_reason = Some(format!(
                    "non-contiguous generation {generation} (expected {expected_gen}) at offset {offset}"
                ));
                break;
            }
            let timestamp_ms = u64::from_le_bytes(slice_8(&header[16..24]));
            let mut pre_digest = [0u8; 32];
            pre_digest.copy_from_slice(&header[24..56]);
            let mut post_digest = [0u8; 32];
            post_digest.copy_from_slice(&header[56..88]);
            let payload_len =
                u32::from_le_bytes([header[88], header[89], header[90], header[91]]) as usize;

            if payload_len > MAX_JOURNAL_PAYLOAD_BYTES {
                corruption_reason = Some(format!(
                    "payload_len {payload_len} exceeds cap at offset {offset}"
                ));
                break;
            }

            let record_total = (JOURNAL_MIN_RECORD_BYTES as u64).saturating_add(payload_len as u64);
            if remaining < record_total {
                corruption_reason = Some(format!(
                    "torn payload at offset {offset}: need {record_total} bytes, only {remaining} present"
                ));
                break;
            }

            let mut payload = vec![0u8; payload_len];
            if let Err(e) = file.read_exact(&mut payload) {
                corruption_reason = Some(format!("short payload read at offset {offset}: {e}"));
                break;
            }

            let mut crc_bytes = [0u8; JOURNAL_CRC_BYTES];
            if let Err(e) = file.read_exact(&mut crc_bytes) {
                corruption_reason = Some(format!("short CRC-32 read at offset {offset}: {e}"));
                break;
            }
            let stored_crc = u32::from_le_bytes(crc_bytes);

            let mut digest = IEEE_CRC32.digest();
            digest.update(&header);
            digest.update(&payload);
            let computed_crc = digest.finalize();
            if computed_crc != stored_crc {
                corruption_reason = Some(format!(
                    "CRC-32 mismatch at offset {offset} gen {generation} (stored {stored_crc:#010x}, computed {computed_crc:#010x})"
                ));
                break;
            }

            records.push(JournalRecord {
                generation,
                timestamp_ms,
                pre_digest,
                post_digest,
                payload,
            });
            last_generation = generation;
            offset = offset.saturating_add(record_total);
        }

        let truncated_bytes = file_len.saturating_sub(offset);
        if truncated_bytes > 0 {
            tracing::warn!(
                path = %path.display(),
                valid_bytes = offset,
                truncated_bytes,
                last_generation,
                reason = ?corruption_reason,
                "Truncating torn/corrupt tail in continual LoRA delta journal"
            );
            file.set_len(offset)
                .map_err(|source| ContinualGuardError::Io {
                    path: path.clone(),
                    source,
                })?;
            file.sync_all().map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?;
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|source| ContinualGuardError::Io {
                path: path.clone(),
                source,
            })?;

        let report = JournalRecoveryReport {
            recovered_records: records.len(),
            last_generation,
            valid_bytes: offset,
            truncated_bytes,
            corruption_reason,
        };
        Ok((
            Self {
                path,
                file,
                valid_bytes: offset,
                last_generation,
                records,
            },
            report,
        ))
    }

    /// Append a generation-stamped, CRC-32-framed record and `sync_all` to disk.
    pub fn append(&mut self, record: JournalRecord) -> Result<(), ContinualGuardError> {
        let expected_gen = self.last_generation.saturating_add(1);
        if record.generation != expected_gen {
            return Err(ContinualGuardError::JournalGenerationMismatch {
                expected: expected_gen,
                actual: record.generation,
            });
        }
        if record.payload.len() > MAX_JOURNAL_PAYLOAD_BYTES {
            return Err(ContinualGuardError::JournalPayloadTooLarge {
                actual: record.payload.len(),
                max: MAX_JOURNAL_PAYLOAD_BYTES,
            });
        }

        let payload_len = u32::try_from(record.payload.len()).map_err(|_| {
            ContinualGuardError::JournalPayloadTooLarge {
                actual: record.payload.len(),
                max: MAX_JOURNAL_PAYLOAD_BYTES,
            }
        })?;

        let mut header = [0u8; JOURNAL_HEADER_BYTES];
        header[0..4].copy_from_slice(&JOURNAL_MAGIC);
        header[4..6].copy_from_slice(&JOURNAL_VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&0u16.to_le_bytes());
        header[8..16].copy_from_slice(&record.generation.to_le_bytes());
        header[16..24].copy_from_slice(&record.timestamp_ms.to_le_bytes());
        header[24..56].copy_from_slice(&record.pre_digest);
        header[56..88].copy_from_slice(&record.post_digest);
        header[88..92].copy_from_slice(&payload_len.to_le_bytes());

        let mut digest = IEEE_CRC32.digest();
        digest.update(&header);
        digest.update(&record.payload);
        let checksum = digest.finalize();

        let mut frame = Vec::with_capacity(JOURNAL_MIN_RECORD_BYTES + record.payload.len());
        frame.extend_from_slice(&header);
        frame.extend_from_slice(&record.payload);
        frame.extend_from_slice(&checksum.to_le_bytes());

        self.file
            .seek(SeekFrom::Start(self.valid_bytes))
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.file
            .write_all(&frame)
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.file
            .flush()
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.file
            .sync_all()
            .map_err(|source| ContinualGuardError::Io {
                path: self.path.clone(),
                source,
            })?;

        self.valid_bytes = self.valid_bytes.saturating_add(frame.len() as u64);
        self.last_generation = record.generation;
        self.records.push(record);
        Ok(())
    }

    /// Journal file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Highest committed generation (`0` if empty).
    pub fn last_generation(&self) -> u64 {
        self.last_generation
    }

    /// Valid byte length of the journal on disk.
    pub fn valid_bytes(&self) -> u64 {
        self.valid_bytes
    }

    /// All committed records recovered or appended in this session.
    pub fn records(&self) -> &[JournalRecord] {
        &self.records
    }
}

fn slice_8(s: &[u8]) -> [u8; 8] {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&s[..8]);
    arr
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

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

#[cfg(test)]
mod tests {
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
}
