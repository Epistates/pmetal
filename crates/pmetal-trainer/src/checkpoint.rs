//! Training checkpoint save/load functionality.
//!
//! This module provides utilities for saving and loading training state,
//! including model weights, optimizer state, and training progress.

use pmetal_runtime::compat::FlattenedModuleParam;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pmetal_data::LoaderState;
use pmetal_runtime::compat::optimizers::OptimizerState;
use pmetal_runtime::compat::{Array, Exception};
use pmetal_runtime::inline_array;
use serde::{Deserialize, Serialize};

use crate::{Result, SftError};

mod publication;

// ---------------------------------------------------------------------------
// Best-snapshot persistence (for rollback-on-resume)
// ---------------------------------------------------------------------------

/// Persist the best in-memory LoRA snapshot to disk as a safetensors file.
///
/// Writes `best_snapshot.safetensors` inside `checkpoint_dir`. Intended to be
/// called whenever the training loop takes a new in-memory best snapshot so
/// that the weights are recoverable if the process is interrupted and resumed.
///
/// The file is written atomically (beside the file, then renamed) to avoid leaving a
/// partially-written snapshot that could corrupt a resume.
pub fn save_best_snapshot(checkpoint_dir: &Path, weights: &FlattenedModuleParam) -> Result<()> {
    fs::create_dir_all(checkpoint_dir).map_err(|e| {
        SftError::Io(std::io::Error::new(
            e.kind(),
            format!("Failed to create checkpoint directory: {e}"),
        ))
    })?;

    let final_path = checkpoint_dir.join("best_snapshot.safetensors");
    let tmp_path = temp_sibling_path(&final_path);
    let entries: Vec<(&str, &Array)> = weights.iter().map(|(k, v)| (k.as_ref(), v)).collect();
    let save_res = (|| -> Result<()> {
        Array::save_safetensors(path_as_str(&tmp_path)?, &entries).map_err(Exception::from)?;
        File::open(&tmp_path)
            .and_then(|f| f.sync_all())
            .map_err(SftError::Io)?;
        fs::rename(&tmp_path, &final_path).map_err(SftError::Io)?;
        sync_dir(checkpoint_dir).map_err(SftError::Io)?;
        Ok(())
    })();
    if save_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return save_res;
    }

    tracing::debug!("Persisted best snapshot to {:?}", final_path);
    Ok(())
}

/// Load the persisted best LoRA snapshot from `checkpoint_dir`, if present.
///
/// Returns `None` if `best_snapshot.safetensors` does not exist.
/// Errors in the file I/O are logged as warnings and `None` is returned so
/// that a missing or corrupt snapshot degrades gracefully to a fresh start.
pub fn load_best_snapshot(checkpoint_dir: &Path) -> Option<FlattenedModuleParam> {
    let path = checkpoint_dir.join("best_snapshot.safetensors");
    if !path.exists() {
        return None;
    }

    match inline_array::load_safetensors_shard(path_as_str(&path).ok()?) {
        Some(params) => {
            let weights: FlattenedModuleParam =
                params.into_iter().map(|(k, v)| (Rc::from(k), v)).collect();
            tracing::info!(
                "Loaded best snapshot from {:?} ({} params)",
                path,
                weights.len()
            );
            Some(weights)
        }
        None => {
            tracing::warn!("Failed to load best snapshot from {:?}", path);
            None
        }
    }
}

/// A loaded checkpoint: its parameters by name, and its metadata.
pub type LoadedCheckpoint = (FlattenedModuleParam, CheckpointMetadata);

/// What a resumed run needs beyond the weights to take the steps the
/// uninterrupted run would have: the optimizer's moments and counters (and the
/// f32 master copies of half-precision weights), and where the data loader
/// was in its epoch.
#[derive(Debug, Clone, Default)]
pub struct TrainState {
    /// The optimizer's state.
    pub optimizer: Option<OptimizerState>,
    /// The data loader's position, for this rank.
    pub loader: Option<LoaderState>,
    /// Adaptive LR controller state for exact resume across rollbacks and reductions.
    pub adaptive_lr: Option<crate::adaptive_lr::AdaptiveLrState>,
    /// Best evaluation loss observed prior to this checkpoint.
    pub best_eval_loss: Option<f64>,
    /// Cumulative tokens processed prior to this checkpoint.
    pub total_tokens: Option<usize>,
    /// Base RNG seed used by the run (combined with step on resume).
    pub rng_seed: Option<u64>,
    /// Optional stateful TAID schedule state for distillation checkpoints.
    pub taid: Option<pmetal_distill::TaidState>,
}

/// The optimizer's tensors, beside the weights.
const OPTIMIZER_FILE: &str = "optimizer.safetensors";
/// Everything else a resume needs.
const TRAIN_STATE_FILE: &str = "train_state.json";

/// The JSON half of [`TrainState`].
#[derive(Debug, Serialize, Deserialize)]
struct TrainStateJson {
    /// The kind of optimizer that wrote the state.
    optimizer_kind: Option<String>,
    /// Its counters.
    #[serde(default)]
    optimizer_scalars: std::collections::BTreeMap<String, f64>,
    /// The data loader's position.
    loader: Option<LoaderState>,
    /// Adaptive LR controller state (optional for backward compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adaptive_lr: Option<crate::adaptive_lr::AdaptiveLrState>,
    /// Best evaluation loss seen so far (optional for backward compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    best_eval_loss: Option<f64>,
    /// Cumulative tokens processed so far (optional for backward compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    total_tokens: Option<usize>,
    /// RNG seed for reproducible resume (optional for backward compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rng_seed: Option<u64>,
    /// TAID distillation state (optional for backward compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    taid: Option<pmetal_distill::TaidState>,
}

/// Schema version recorded in transactional checkpoint `COMMIT` markers.
pub const CHECKPOINT_COMMIT_SCHEMA_VERSION: u32 = 1;
/// Filename of the commit marker written after all checkpoint files are durable.
pub const CHECKPOINT_COMMIT_FILE: &str = "COMMIT";

/// Metadata recorded in a checkpoint's [`CHECKPOINT_COMMIT_FILE`] marker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointCommit {
    /// Format version of this commit marker.
    pub schema_version: u32,
    /// Optional data-loader position for exact mid-epoch resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loader_state: Option<LoaderState>,
    /// Final filenames committed by this transaction.
    #[serde(default)]
    pub files: Vec<String>,
    /// RFC 3339 UTC timestamp when the commit marker was written.
    pub committed_at: String,
}

/// Generate a unique sibling temporary path that preserves the target extension
/// (important for libraries such as MLX `save_safetensors` that inspect `.safetensors`).
pub(crate) fn temp_sibling_path(path: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("checkpoint");
    let ext = path.extension().and_then(|e| e.to_str());
    let name = match ext {
        Some(ext) if !ext.is_empty() => format!(".{stem}.tmp.{pid}.{seq}.{ext}"),
        _ => format!(".{stem}.tmp.{pid}.{seq}"),
    };
    path.with_file_name(name)
}

/// Fsync a directory so renames and newly created directory entries are durable.
pub(crate) fn sync_dir(dir: &Path) -> std::io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Atomically write `bytes` to `path` via a sibling temp file + `sync_all` +
/// rename + parent-directory fsync so crashes mid-write never corrupt checkpoint
/// metadata or markers.
pub(crate) fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = temp_sibling_path(path);
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            sync_dir(parent)?;
        }
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// Serialize `value` as pretty JSON and atomically write it to `path`.
pub(crate) fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_file_atomic(path, json.as_bytes())
}

/// Write a checkpoint transactionally into `dir`.
///
/// The `stage` closure writes all checkpoint payload files to sibling temporary
/// paths inside `dir` and returns `(final_filename, temp_path)` pairs. Once all
/// staged files are written:
/// 1. Each temporary file is fsynced (`sync_all`).
/// 2. Each temporary file is atomically renamed to `dir.join(final_filename)`.
/// 3. `dir` is fsynced.
/// 4. A [`CheckpointCommit`] marker (`COMMIT`) carrying
///    [`CHECKPOINT_COMMIT_SCHEMA_VERSION`] and optional `loader_state` is
///    atomically written and `dir` is fsynced again.
///
/// On error during staging, no final checkpoint files or `COMMIT` marker are
/// touched, and any staged temp paths that failed are best-effort removed.
pub fn write_transactional_checkpoint<F>(
    dir: &Path,
    loader_state: Option<LoaderState>,
    stage: F,
) -> std::io::Result<CheckpointCommit>
where
    F: FnOnce(&Path) -> std::io::Result<Vec<(String, PathBuf)>>,
{
    fs::create_dir_all(dir)?;
    let staged = stage(dir)?;

    let cleanup = |items: &[(String, PathBuf)]| {
        for (_, p) in items {
            let _ = fs::remove_file(p);
        }
    };

    // Pass 1: validate every final filename and fsync every staged temp file
    // before performing any rename, so a validation or sync failure leaves all
    // existing target files untouched and removes all staged temps.
    for (final_name, tmp_path) in &staged {
        if final_name.is_empty()
            || final_name.contains(['/', '\\', '\0'])
            || final_name == "."
            || final_name == ".."
        {
            cleanup(&staged);
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid checkpoint filename `{final_name}`"),
            ));
        }
        if let Err(e) = File::open(tmp_path).and_then(|f| f.sync_all()) {
            cleanup(&staged);
            return Err(e);
        }
    }

    // Pass 2: rename all validated and fsynced temp files into place.
    let mut committed_files = Vec::with_capacity(staged.len());
    for (idx, (final_name, tmp_path)) in staged.iter().enumerate() {
        let final_path = dir.join(final_name);
        if let Err(e) = fs::rename(tmp_path, &final_path) {
            cleanup(&staged[idx..]);
            return Err(e);
        }
        committed_files.push(final_name.clone());
    }
    sync_dir(dir)?;

    let commit = CheckpointCommit {
        schema_version: CHECKPOINT_COMMIT_SCHEMA_VERSION,
        loader_state,
        files: committed_files,
        committed_at: chrono_timestamp(),
    };
    write_json_atomic(&dir.join(CHECKPOINT_COMMIT_FILE), &commit)?;
    Ok(commit)
}

/// Read the [`CheckpointCommit`] marker in `dir`, if present.
pub fn read_checkpoint_commit(dir: &Path) -> std::io::Result<Option<CheckpointCommit>> {
    let path = dir.join(CHECKPOINT_COMMIT_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let commit = pmetal_core::util::read_json_file(&path)?;
    Ok(Some(commit))
}

impl TrainState {
    /// Write the state into `dir`. Every array must be evaluated, as it is
    /// when this runs on a background thread.
    pub(crate) fn write(&self, dir: &Path) -> Result<()> {
        let mut json = TrainStateJson {
            optimizer_kind: None,
            optimizer_scalars: Default::default(),
            loader: self.loader,
            adaptive_lr: self.adaptive_lr.clone(),
            best_eval_loss: self.best_eval_loss,
            total_tokens: self.total_tokens,
            rng_seed: self.rng_seed,
            taid: self.taid.clone(),
        };
        if let Some(state) = &self.optimizer {
            json.optimizer_kind = Some(state.kind.clone());
            json.optimizer_scalars = state.scalars.clone();
            let entries: Vec<(&str, &Array)> = state
                .tensors
                .iter()
                .map(|(name, array)| (name.as_str(), array))
                .collect();
            Array::save_safetensors(path_as_str(&dir.join(OPTIMIZER_FILE))?, &entries)
                .map_err(Exception::from)?;
        }
        let text = serde_json::to_string_pretty(&json).map_err(|e| {
            SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to serialize the training state: {e}"),
            ))
        })?;
        write_file_atomic(&dir.join(TRAIN_STATE_FILE), text.as_bytes()).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to write the training state: {e}"),
            ))
        })
    }

    /// Read the state the checkpoint at `dir` holds, if it holds one.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let json_path = dir.join(TRAIN_STATE_FILE);
        if !json_path.exists() {
            return Ok(None);
        }
        let text = fs::read_to_string(&json_path)?;
        let json: TrainStateJson = serde_json::from_str(&text).map_err(|e| {
            SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to parse {}: {e}", json_path.display()),
            ))
        })?;
        let optimizer = match json.optimizer_kind {
            Some(kind) => {
                let tensors_path = dir.join(OPTIMIZER_FILE);
                let tensors = inline_array::load_safetensors_shard(path_as_str(&tensors_path)?)
                    .ok_or_else(|| {
                        SftError::Io(std::io::Error::other(format!(
                            "Failed to load the optimizer state from {}",
                            tensors_path.display()
                        )))
                    })?;
                Some(OptimizerState {
                    kind,
                    scalars: json.optimizer_scalars,
                    tensors: tensors.into_iter().collect(),
                })
            }
            None => None,
        };
        Ok(Some(Self {
            optimizer,
            loader: json.loader,
            adaptive_lr: json.adaptive_lr,
            best_eval_loss: json.best_eval_loss,
            total_tokens: json.total_tokens,
            rng_seed: json.rng_seed,
            taid: json.taid,
        }))
    }
}

/// Training state metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CheckpointMetadata {
    /// Versioned, content-bound identity for strict orchestrated resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_identity: Option<serde_json::Value>,
    /// Current training step.
    pub step: usize,
    /// Current epoch.
    pub epoch: usize,
    /// Running loss average.
    pub running_loss: f64,
    /// Best validation loss seen.
    pub best_val_loss: Option<f64>,
    /// Learning rate at checkpoint.
    pub learning_rate: f64,
    /// Model configuration (as JSON string for flexibility).
    pub model_config: Option<String>,
    /// Training configuration (as JSON string).
    pub training_config: Option<String>,
    /// Random seed used.
    pub seed: u64,
    /// Timestamp (ISO 8601).
    pub timestamp: String,
}

impl CheckpointMetadata {
    /// Create new metadata for the current training state.
    pub fn new(step: usize, epoch: usize, running_loss: f64, learning_rate: f64) -> Self {
        Self {
            resume_identity: None,
            step,
            epoch,
            running_loss,
            best_val_loss: None,
            learning_rate,
            model_config: None,
            training_config: None,
            seed: 42,
            timestamp: chrono_timestamp(),
        }
    }

    /// Set the best validation loss.
    pub fn with_best_val_loss(mut self, loss: f64) -> Self {
        self.best_val_loss = Some(loss);
        self
    }

    /// Set the model configuration.
    pub fn with_model_config(mut self, config: &str) -> Self {
        self.model_config = Some(config.to_string());
        self
    }

    /// Set the training configuration.
    pub fn with_training_config(mut self, config: &str) -> Self {
        self.training_config = Some(config.to_string());
        self
    }

    /// Set the seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Get current timestamp in ISO 8601 (RFC 3339 UTC) format.
fn chrono_timestamp() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Write checkpoint files (safetensors + metadata JSON) to a directory.
///
/// Creates the directory if it doesn't exist, writes `lora_weights.safetensors`
/// and `metadata.json`. Used by both `save_checkpoint` and `save_checkpoint_owned`
/// to eliminate duplicated file I/O logic.
fn write_checkpoint_to_dir<'a>(
    dir: &Path,
    params: impl IntoIterator<Item = (&'a str, &'a Array)>,
    metadata_json: &str,
    state: Option<&TrainState>,
) -> Result<()> {
    publication::publish(dir, state.and_then(|s| s.loader), |dir| {
        let weights_path = dir.join("lora_weights.safetensors");
        let entries: Vec<(&str, &Array)> = params.into_iter().collect();
        Array::save_safetensors(path_as_str(&weights_path)?, &entries).map_err(Exception::from)?;

        let metadata_path = dir.join("metadata.json");
        write_file_atomic(&metadata_path, metadata_json.as_bytes()).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to write metadata: {e}"),
            ))
        })?;

        if let Some(state) = state {
            state.write(dir)?;
        }

        Ok(())
    })
}

/// Checkpoint manager for saving and loading training state.
pub struct CheckpointManager {
    /// Base directory for checkpoints.
    checkpoint_dir: PathBuf,
    /// Maximum number of checkpoints to keep (None = unlimited).
    max_checkpoints: Option<usize>,
    /// Save best model separately.
    save_best: bool,
}

impl CheckpointManager {
    /// Create a new checkpoint manager.
    pub fn new<P: AsRef<Path>>(checkpoint_dir: P) -> Result<Self> {
        let checkpoint_dir = checkpoint_dir.as_ref().to_path_buf();
        fs::create_dir_all(&checkpoint_dir).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to create checkpoint directory: {}", e),
            ))
        })?;

        Ok(Self {
            checkpoint_dir,
            max_checkpoints: Some(5),
            save_best: true,
        })
    }

    /// Set maximum number of checkpoints to keep.
    pub fn with_max_checkpoints(mut self, max: usize) -> Self {
        self.max_checkpoints = Some(max);
        self
    }

    /// Set whether to save best model separately.
    pub fn with_save_best(mut self, save_best: bool) -> Self {
        self.save_best = save_best;
        self
    }

    /// Save a training checkpoint.
    ///
    /// # Arguments
    /// * `lora_params` - LoRA parameters to save
    /// * `metadata` - Training state metadata
    /// * `is_best` - Whether this is the best checkpoint so far
    pub fn save_checkpoint(
        &self,
        lora_params: &FlattenedModuleParam,
        metadata: &CheckpointMetadata,
        is_best: bool,
    ) -> Result<PathBuf> {
        let entries = lora_params.iter().map(|(k, v)| (k.as_ref(), v)).collect();
        self.save_entries(entries, metadata, is_best, None)
    }

    /// [`save_checkpoint`](Self::save_checkpoint) with the optimizer's state
    /// and the data loader's position, which a resume continues from.
    pub fn save_checkpoint_with_state(
        &self,
        lora_params: &FlattenedModuleParam,
        metadata: &CheckpointMetadata,
        is_best: bool,
        state: &TrainState,
    ) -> Result<PathBuf> {
        let entries = lora_params.iter().map(|(k, v)| (k.as_ref(), v)).collect();
        self.save_entries(entries, metadata, is_best, Some(state))
    }

    /// Write one checkpoint (and the best one, when this is it) and trim the
    /// old ones.
    fn save_entries(
        &self,
        entries: Vec<(&str, &Array)>,
        metadata: &CheckpointMetadata,
        is_best: bool,
        state: Option<&TrainState>,
    ) -> Result<PathBuf> {
        let metadata_json = serde_json::to_string_pretty(metadata).map_err(|e| {
            SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to serialize metadata: {e}"),
            ))
        })?;

        let step_dir = self.checkpoint_dir.join(format!("step_{}", metadata.step));
        write_checkpoint_to_dir(&step_dir, entries.iter().copied(), &metadata_json, state)?;

        self.update_latest_link(metadata.step)?;

        if is_best && self.save_best {
            let best_dir = self.checkpoint_dir.join("best");
            write_checkpoint_to_dir(&best_dir, entries.iter().copied(), &metadata_json, state)?;
            tracing::info!("Saved best checkpoint at step {}", metadata.step);
        }

        self.cleanup_old_checkpoints(metadata.step)?;

        tracing::info!(
            "Saved checkpoint at step {} to {:?}",
            metadata.step,
            step_dir
        );

        Ok(step_dir)
    }

    /// Update the "latest" symlink/marker atomically.
    fn update_latest_link(&self, step: usize) -> Result<()> {
        let latest_path = self.checkpoint_dir.join("latest");
        let step_name = format!("step_{}", step);

        write_file_atomic(&latest_path, step_name.as_bytes()).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to write latest marker: {}", e),
            ))
        })?;

        Ok(())
    }

    /// Clean up old checkpoints, keeping only the most recent ones.
    fn cleanup_old_checkpoints(&self, current: usize) -> Result<()> {
        let Some(max) = self.max_checkpoints else {
            return Ok(());
        };

        // List step directories
        let mut step_dirs: Vec<(usize, PathBuf)> = fs::read_dir(&self.checkpoint_dir)
            .map_err(|e| {
                SftError::Io(std::io::Error::new(
                    e.kind(),
                    format!("Failed to read checkpoint directory: {}", e),
                ))
            })?
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().to_string();
                let step = name.strip_prefix("step_")?.parse::<usize>().ok()?;
                let path = entry.path();
                if step == current
                    || name != format!("step_{step}")
                    || publication::check_contents(&path).is_err()
                    || !path.join(CHECKPOINT_COMMIT_FILE).is_file()
                    || !path.join("lora_weights.safetensors").is_file()
                    || !path.join("metadata.json").is_file()
                {
                    return None;
                }
                Some((step, path))
            })
            .collect();

        // A resumed branch may publish a lower step. Always reserve the latest slot.
        step_dirs.sort_unstable_by_key(|(step, _)| std::cmp::Reverse(*step));
        for (step, path) in step_dirs.into_iter().skip(max.saturating_sub(1)) {
            if let Err(e) = fs::remove_dir_all(&path) {
                tracing::warn!("Failed to remove old checkpoint {}: {}", step, e);
            } else {
                tracing::debug!("Removed old checkpoint at step {}", step);
            }
        }

        Ok(())
    }

    /// Load a checkpoint from a directory.
    pub fn load_checkpoint<P: AsRef<Path>>(checkpoint_path: P) -> Result<LoadedCheckpoint> {
        let checkpoint_path = checkpoint_path.as_ref();

        publication::verify(checkpoint_path)?;
        // Load weights
        let weights_path = checkpoint_path.join("lora_weights.safetensors");
        let params =
            inline_array::load_safetensors_shard(path_as_str(&weights_path)?).ok_or_else(|| {
                SftError::Io(std::io::Error::other(format!(
                    "Failed to load weights from {}",
                    weights_path.display()
                )))
            })?;

        // Convert HashMap<String, Array> to FlattenedModuleParam
        let params: FlattenedModuleParam =
            params.into_iter().map(|(k, v)| (Rc::from(k), v)).collect();

        // Load metadata
        let metadata_path = checkpoint_path.join("metadata.json");
        let mut file = File::open(&metadata_path).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to open metadata file: {}", e),
            ))
        })?;
        let mut metadata_json = String::new();
        file.read_to_string(&mut metadata_json).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to read metadata: {}", e),
            ))
        })?;
        let metadata: CheckpointMetadata = serde_json::from_str(&metadata_json).map_err(|e| {
            SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to parse metadata: {}", e),
            ))
        })?;

        tracing::info!(
            "Loaded checkpoint from step {} ({:?})",
            metadata.step,
            checkpoint_path
        );

        Ok((params, metadata))
    }

    /// Load the latest checkpoint.
    pub fn load_latest(&self) -> Result<Option<LoadedCheckpoint>> {
        match self.latest_dir()? {
            Some(dir) => Self::load_checkpoint(&dir).map(Some),
            None => Ok(None),
        }
    }

    /// The directory of the latest checkpoint, if there is one.
    pub fn latest_dir(&self) -> Result<Option<PathBuf>> {
        let latest_path = self.checkpoint_dir.join("latest");
        if !latest_path.exists() {
            return Ok(None);
        }

        // Read latest marker
        let mut file = File::open(&latest_path).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to open latest marker: {}", e),
            ))
        })?;
        let mut step_name = String::new();
        file.read_to_string(&mut step_name).map_err(|e| {
            SftError::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to read latest marker: {}", e),
            ))
        })?;

        let step = step_name
            .trim()
            .strip_prefix("step_")
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|step| format!("step_{step}") == step_name.trim())
            .ok_or_else(|| SftError::Config("invalid latest checkpoint marker".into()))?;
        let checkpoint_path = self.checkpoint_dir.join(format!("step_{step}"));
        if !checkpoint_path.symlink_metadata()?.is_dir() {
            return Err(SftError::Config(
                "latest checkpoint must be a directory".into(),
            ));
        }
        Ok(Some(checkpoint_path))
    }

    /// Load the best checkpoint.
    pub fn load_best(&self) -> Result<Option<LoadedCheckpoint>> {
        let best_path = self.checkpoint_dir.join("best");
        if best_path.exists() {
            Self::load_checkpoint(&best_path).map(Some)
        } else {
            Ok(None)
        }
    }

    /// List all available checkpoints.
    pub fn list_checkpoints(&self) -> Result<Vec<(usize, PathBuf)>> {
        let mut checkpoints: Vec<(usize, PathBuf)> = fs::read_dir(&self.checkpoint_dir)
            .map_err(|e| {
                SftError::Io(std::io::Error::new(
                    e.kind(),
                    format!("Failed to read checkpoint directory: {}", e),
                ))
            })?
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("step_") {
                    let step = name.strip_prefix("step_")?.parse::<usize>().ok()?;
                    Some((step, entry.path()))
                } else {
                    None
                }
            })
            .collect();

        checkpoints.sort_by_key(|(step, _)| *step);
        Ok(checkpoints)
    }

    /// Get the checkpoint directory.
    pub fn checkpoint_dir(&self) -> &Path {
        &self.checkpoint_dir
    }

    /// Return the configured maximum number of checkpoints to retain.
    pub fn max_checkpoints_limit(&self) -> Option<usize> {
        self.max_checkpoints
    }

    /// Return whether the best-checkpoint-separately flag is set.
    pub fn save_best_flag(&self) -> bool {
        self.save_best
    }

    /// Construct a `CheckpointManager` from raw parts without creating directories.
    ///
    /// Used by background checkpoint threads that operate on directories that have
    /// already been created by the foreground trainer thread.
    pub(crate) fn from_parts(
        checkpoint_dir: PathBuf,
        max_checkpoints: Option<usize>,
        save_best: bool,
    ) -> Self {
        Self {
            checkpoint_dir,
            max_checkpoints,
            save_best,
        }
    }

    /// Save a checkpoint using `String`-keyed (i.e. `Send`) parameter maps.
    ///
    /// This is the background-thread-compatible counterpart of `save_checkpoint`.
    /// It accepts `HashMap<String, Array>` (where both `String` and `Array` are `Send`)
    /// rather than the `Rc<str>`-keyed variant used in the public API.
    pub(crate) fn save_checkpoint_owned(
        &self,
        lora_params: HashMap<String, Array>,
        metadata: &CheckpointMetadata,
        is_best: bool,
        state: Option<&TrainState>,
    ) -> Result<PathBuf> {
        let entries = lora_params.iter().map(|(k, v)| (k.as_str(), v)).collect();
        self.save_entries(entries, metadata, is_best, state)
    }
}

fn path_as_str(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| {
        SftError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Non-UTF8 path: {}", path.display()),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_checkpoint_metadata() {
        let meta = CheckpointMetadata::new(100, 2, 0.5, 1e-4)
            .with_best_val_loss(0.4)
            .with_seed(123);

        assert_eq!(meta.step, 100);
        assert_eq!(meta.epoch, 2);
        assert!((meta.running_loss - 0.5).abs() < 1e-6);
        assert_eq!(meta.best_val_loss, Some(0.4));
        assert_eq!(meta.seed, 123);
    }

    #[test]
    fn test_checkpoint_save_load() {
        let temp_dir = TempDir::new().unwrap();
        let manager = CheckpointManager::new(temp_dir.path()).unwrap();

        // Create dummy parameters
        let mut params = FlattenedModuleParam::new();
        params.insert(
            Rc::from("test_param"),
            Array::from_slice(&[1.0_f32, 2.0, 3.0], &[3]),
        );

        // Create metadata
        let metadata = CheckpointMetadata::new(50, 1, 0.3, 1e-4);

        // Save checkpoint
        let saved_path = manager.save_checkpoint(&params, &metadata, false).unwrap();
        assert!(saved_path.exists());

        // Load checkpoint
        let (loaded_params, loaded_meta) = CheckpointManager::load_checkpoint(&saved_path).unwrap();

        assert!(loaded_params.contains_key("test_param"));
        assert_eq!(loaded_meta.step, 50);
        assert_eq!(loaded_meta.epoch, 1);
    }

    #[test]
    fn test_checkpoint_latest() {
        let temp_dir = TempDir::new().unwrap();
        let manager = CheckpointManager::new(temp_dir.path()).unwrap();

        // Save multiple checkpoints
        let mut params = FlattenedModuleParam::new();
        params.insert(Rc::from("p1"), Array::from_f32(1.0));

        for step in [10, 20, 30] {
            let meta = CheckpointMetadata::new(step, 0, 0.5, 1e-4);
            manager.save_checkpoint(&params, &meta, false).unwrap();
        }

        // Load latest
        let (_, meta) = manager.load_latest().unwrap().unwrap();
        assert_eq!(meta.step, 30);
    }

    #[test]
    fn test_checkpoint_best() {
        let temp_dir = TempDir::new().unwrap();
        let manager = CheckpointManager::new(temp_dir.path()).unwrap();

        let mut params = FlattenedModuleParam::new();
        params.insert(Rc::from("p1"), Array::from_f32(1.0));

        let meta = CheckpointMetadata::new(100, 2, 0.3, 1e-4).with_best_val_loss(0.25);

        // Save as best
        manager.save_checkpoint(&params, &meta, true).unwrap();

        // Load best
        let (_, loaded_meta) = manager.load_best().unwrap().unwrap();
        assert_eq!(loaded_meta.step, 100);
        assert_eq!(loaded_meta.best_val_loss, Some(0.25));
    }

    #[test]
    fn test_checkpoint_cleanup() {
        let temp_dir = TempDir::new().unwrap();
        let manager = CheckpointManager::new(temp_dir.path())
            .unwrap()
            .with_max_checkpoints(3);

        let mut params = FlattenedModuleParam::new();
        params.insert(Rc::from("p1"), Array::from_f32(1.0));

        // Save 5 checkpoints
        for step in [10, 20, 30, 40, 50] {
            let meta = CheckpointMetadata::new(step, 0, 0.5, 1e-4);
            manager.save_checkpoint(&params, &meta, false).unwrap();
        }

        // Should only have 3 checkpoints
        let checkpoints = manager.list_checkpoints().unwrap();
        assert_eq!(checkpoints.len(), 3);

        // Should have kept the most recent ones
        let steps: Vec<usize> = checkpoints.iter().map(|(s, _)| *s).collect();
        assert_eq!(steps, vec![30, 40, 50]);

        let extra = manager.checkpoint_dir.join("step_30/notes");
        fs::write(&extra, "keep").unwrap();
        let manager = manager.with_max_checkpoints(1);
        let latest = manager
            .save_checkpoint(&params, &CheckpointMetadata::new(1, 0, 0.4, 1e-4), false)
            .unwrap();
        assert_eq!(manager.latest_dir().unwrap(), Some(latest));
        assert!(extra.exists());
        assert!(!manager.checkpoint_dir.join("step_50").exists());
    }

    #[test]
    fn test_write_transactional_checkpoint_commits_atomically() {
        let temp_dir = TempDir::new().unwrap();
        let commit = write_transactional_checkpoint(temp_dir.path(), None, |dir| {
            let tmp_a = temp_sibling_path(&dir.join("weights.bin"));
            fs::write(&tmp_a, b"abc").unwrap();
            let tmp_b = temp_sibling_path(&dir.join("meta.json"));
            fs::write(&tmp_b, br#"{"step":1}"#).unwrap();
            Ok(vec![
                ("weights.bin".to_string(), tmp_a),
                ("meta.json".to_string(), tmp_b),
            ])
        })
        .unwrap();

        assert_eq!(commit.schema_version, CHECKPOINT_COMMIT_SCHEMA_VERSION);
        assert_eq!(commit.files, vec!["weights.bin", "meta.json"]);
        assert_eq!(
            fs::read(temp_dir.path().join("weights.bin")).unwrap(),
            b"abc"
        );
        let loaded = read_checkpoint_commit(temp_dir.path()).unwrap().unwrap();
        assert_eq!(loaded.schema_version, CHECKPOINT_COMMIT_SCHEMA_VERSION);
        assert_eq!(loaded.files, vec!["weights.bin", "meta.json"]);

        // Failed staging must not write a COMMIT marker or overwrite committed files.
        let fail_dir = TempDir::new().unwrap();
        let err = write_transactional_checkpoint(fail_dir.path(), None, |_dir| {
            Err(std::io::Error::other("simulated disk full"))
        })
        .unwrap_err();
        assert!(err.to_string().contains("simulated disk full"));
        assert!(!fail_dir.path().join(CHECKPOINT_COMMIT_FILE).exists());

        // Pass-1 validation failure on entry #2 must leave entry #1 untouched and remove temps.
        let invalid_dir = TempDir::new().unwrap();
        let existing = invalid_dir.path().join("weights.bin");
        fs::write(&existing, b"orig").unwrap();
        let mut tmp_first = PathBuf::new();
        let mut tmp_second = PathBuf::new();
        let err = write_transactional_checkpoint(invalid_dir.path(), None, |dir| {
            tmp_first = temp_sibling_path(&dir.join("weights.bin"));
            fs::write(&tmp_first, b"new").unwrap();
            tmp_second = temp_sibling_path(&dir.join("evil.bin"));
            fs::write(&tmp_second, b"bad").unwrap();
            Ok(vec![
                ("weights.bin".to_string(), tmp_first.clone()),
                ("../evil.bin".to_string(), tmp_second.clone()),
            ])
        })
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(fs::read(&existing).unwrap(), b"orig");
        assert!(!tmp_first.exists());
        assert!(!tmp_second.exists());
        assert!(!invalid_dir.path().join(CHECKPOINT_COMMIT_FILE).exists());

        // Pass-1 sync failure (missing temp file) on entry #2 must leave entry #1 untouched.
        let missing_tmp_dir = TempDir::new().unwrap();
        let existing_m = missing_tmp_dir.path().join("weights.bin");
        fs::write(&existing_m, b"orig2").unwrap();
        let mut tmp_m1 = PathBuf::new();
        let err = write_transactional_checkpoint(missing_tmp_dir.path(), None, |dir| {
            tmp_m1 = temp_sibling_path(&dir.join("weights.bin"));
            fs::write(&tmp_m1, b"new2").unwrap();
            let missing_tmp = temp_sibling_path(&dir.join("missing.json"));
            Ok(vec![
                ("weights.bin".to_string(), tmp_m1.clone()),
                ("missing.json".to_string(), missing_tmp),
            ])
        })
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(fs::read(&existing_m).unwrap(), b"orig2");
        assert!(!tmp_m1.exists());
        assert!(!missing_tmp_dir.path().join(CHECKPOINT_COMMIT_FILE).exists());
    }
}
