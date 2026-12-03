//! Enterprise training run ledger (`run_manifest.json`).
//!
//! Every completed training run writes a self-contained, schema-versioned JSON
//! manifest atomically to `<output_dir>/run_manifest.json` capturing:
//! - Hardware profile (Apple Silicon UMA, memory bandwidth, Metal 4 availability)
//! - Base model provenance (model ID, architecture, SHA-256 of `config.json`)
//! - Dataset provenance (path, sample counts, optional SHA-256 digest)
//! - Exact hyperparameters (method, LoRA/QLoRA/QAT, optimizer, batch/seq/LR, seed)
//! - Final outcomes (steps, tokens, loss, throughput, peak unified memory)

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::planner::HardwareProfile;

/// Current schema version for `run_manifest.json`.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Default file name inside a training run's output directory.
pub const RUN_MANIFEST_FILENAME: &str = "run_manifest.json";

/// Maximum dataset file size hashed automatically (128 MiB) so multi-GB
/// pretraining corpora do not stall run finalization.
const MAX_AUTO_HASH_BYTES: u64 = 128 * 1024 * 1024;

/// Hardware snapshot recorded with a training run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HardwareManifest {
    /// Apple Silicon GPU device name (e.g. `Apple M4 Max`), when detectable.
    pub device_name: String,
    /// Recommended GPU working set size in GiB.
    pub working_set_gib: f64,
    /// Whether unified memory is available.
    pub has_unified_memory: bool,
    /// Whether Metal 4 / NAX (Neural Accelerator) hardware is present.
    pub has_nax: bool,
    /// Target OS and architecture (e.g. `macos/aarch64`).
    pub target: String,
}

impl HardwareManifest {
    /// Capture the current host's Apple Silicon hardware profile.
    pub fn detect() -> Self {
        let target = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
        match HardwareProfile::detect() {
            Some(hw) => Self {
                device_name: hw.device_name,
                working_set_gib: hw.recommended_working_set_bytes as f64
                    / (1024.0 * 1024.0 * 1024.0),
                has_unified_memory: hw.has_unified_memory,
                has_nax: hw.has_nax,
                target,
            },
            None => Self {
                device_name: "unknown".to_string(),
                working_set_gib: 0.0,
                has_unified_memory: false,
                has_nax: false,
                target,
            },
        }
    }
}

/// Base model provenance recorded in a run manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelManifest {
    /// HuggingFace repo ID or local path specified by the user.
    pub model_id: String,
    /// Resolved local directory or checkpoint path.
    pub model_path: String,
    /// SHA-256 hex digest of `config.json` (when readable).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_sha256: Option<String>,
    /// Model architecture / `model_type` from `config.json`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Training method (`lora`, `qlora`, `full`, `ane`).
    pub method: String,
    /// Quantization scheme for QLoRA (`nf4`, `fp4`, `int8`), if active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// QAT scheme name (`nf4`, `nvfp4`, `mxfp4`, etc.), if active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qat_scheme: Option<String>,
}

/// Dataset provenance recorded in a run manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetManifest {
    /// Training dataset path or identifier.
    pub train_path: String,
    /// Number of tokenized training samples.
    pub train_samples: usize,
    /// Evaluation dataset path, if provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_path: Option<String>,
    /// Number of evaluation samples, if provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_samples: Option<usize>,
    /// SHA-256 hex digest of `train_path` when it is a single file <= 128 MiB.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_sha256: Option<String>,
}

/// Effective hyperparameters used for the run (after `--auto` planning if enabled).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HyperparametersManifest {
    pub batch_size: usize,
    pub gradient_accumulation_steps: usize,
    pub max_seq_len: usize,
    pub learning_rate: f64,
    pub num_epochs: usize,
    pub optimizer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_r: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_alpha: Option<f32>,
    pub gradient_checkpointing: bool,
    pub cut_cross_entropy: bool,
    pub auto_fit: bool,
    pub seed: u64,
}

/// Final outcomes and resource consumption of the run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResultsManifest {
    pub total_steps: usize,
    pub total_tokens: usize,
    pub final_loss: f64,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    /// Peak MLX GPU unified memory allocation observed during the run (bytes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_memory_bytes: Option<usize>,
    /// Output weights file (adapter safetensors or full model safetensors).
    pub weights_path: String,
}

/// Complete, auditable record of a PMetal training run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunManifest {
    pub schema_version: u32,
    pub pmetal_version: String,
    pub timestamp_utc: String,
    pub hardware: HardwareManifest,
    pub model: ModelManifest,
    pub dataset: DatasetManifest,
    pub hyperparameters: HyperparametersManifest,
    pub results: ResultsManifest,
}

impl RunManifest {
    /// Write `run_manifest.json` atomically inside `output_dir` via a temp file
    /// and rename so readers never observe a truncated manifest.
    pub fn write_atomic(&self, output_dir: &Path) -> io::Result<PathBuf> {
        fs::create_dir_all(output_dir)?;
        let final_path = output_dir.join(RUN_MANIFEST_FILENAME);
        let tmp_path = output_dir.join(format!("{RUN_MANIFEST_FILENAME}.tmp"));

        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mut file = File::create(&tmp_path)?;
        file.write_all(json.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);

        fs::rename(&tmp_path, &final_path)?;
        Ok(final_path)
    }

    /// Write the manifest, logging a warning instead of failing the run if disk
    /// I/O encounters an unexpected error.
    pub fn write_or_warn(&self, output_dir: &Path) {
        match self.write_atomic(output_dir) {
            Ok(path) => tracing::info!(path = %path.display(), "Wrote enterprise run manifest"),
            Err(e) => tracing::warn!(
                dir = %output_dir.display(),
                error = %e,
                "Failed to write run_manifest.json"
            ),
        }
    }

    /// Read and deserialize `run_manifest.json` from `output_dir`.
    pub fn read(output_dir: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(output_dir.join(RUN_MANIFEST_FILENAME))?;
        serde_json::from_str(&content).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

/// Compute lowercase hex SHA-256 of `path`, skipping directories or files larger
/// than `max_bytes` (when `Some`).
pub fn sha256_file(path: &Path, max_bytes: Option<u64>) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    if let Some(limit) = max_bytes
        && meta.len() > limit
    {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Some(hex)
}

/// Extract `model_type` (or first `architectures` entry) from `model_dir/config.json`.
pub fn detect_architecture(model_dir: &Path) -> Option<String> {
    let text = fs::read_to_string(model_dir.join("config.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    val.get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| {
            val.get("architectures")
                .and_then(|a| a.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
        })
        .map(ToOwned::to_owned)
}

/// Build a [`ModelManifest`] from a resolved model directory and run parameters.
pub fn build_model_manifest(
    model_id: &str,
    model_path: &Path,
    method: &str,
    quantization: Option<String>,
    qat_scheme: Option<String>,
) -> ModelManifest {
    let config_path = model_path.join("config.json");
    ModelManifest {
        model_id: model_id.to_string(),
        model_path: model_path.display().to_string(),
        config_sha256: sha256_file(&config_path, Some(16 * 1024 * 1024)),
        architecture: detect_architecture(model_path),
        method: method.to_string(),
        quantization,
        qat_scheme,
    }
}

/// Build a [`DatasetManifest`] from resolved paths and sample counts.
pub fn build_dataset_manifest(
    train_path: &Path,
    train_samples: usize,
    eval_path: Option<&Path>,
    eval_samples: Option<usize>,
) -> DatasetManifest {
    DatasetManifest {
        train_path: train_path.display().to_string(),
        train_samples,
        eval_path: eval_path.map(|p| p.display().to_string()),
        eval_samples,
        train_sha256: sha256_file(train_path, Some(MAX_AUTO_HASH_BYTES)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_atomic_write_round_trip_and_config_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"qwen3","hidden_size":2048}"#,
        )
        .unwrap();

        let dataset_file = dir.path().join("train.jsonl");
        fs::write(&dataset_file, "{\"text\":\"hello world\"}\n").unwrap();

        let model = build_model_manifest(
            "Qwen/Qwen3-0.6B",
            &model_dir,
            "qlora",
            Some("nf4".into()),
            Some("nvfp4".into()),
        );
        assert_eq!(model.architecture.as_deref(), Some("qwen3"));
        let config_hash = model.config_sha256.as_deref().expect("config hash");
        assert_eq!(config_hash.len(), 64);
        assert!(config_hash.chars().all(|c| c.is_ascii_hexdigit()));

        let dataset = build_dataset_manifest(&dataset_file, 42, None, None);
        assert_eq!(dataset.train_samples, 42);
        assert_eq!(dataset.train_sha256.as_deref().unwrap().len(), 64);

        let manifest = RunManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            pmetal_version: env!("CARGO_PKG_VERSION").to_string(),
            timestamp_utc: "2026-12-02T12:00:00Z".into(),
            hardware: HardwareManifest {
                device_name: "Apple M4 Max".into(),
                working_set_gib: 96.0,
                has_unified_memory: true,
                has_nax: true,
                target: "macos/aarch64".into(),
            },
            model,
            dataset,
            hyperparameters: HyperparametersManifest {
                batch_size: 2,
                gradient_accumulation_steps: 4,
                max_seq_len: 2048,
                learning_rate: 2e-4,
                num_epochs: 1,
                optimizer: "adamw".into(),
                lora_r: Some(16),
                lora_alpha: Some(32.0),
                gradient_checkpointing: true,
                cut_cross_entropy: true,
                auto_fit: true,
                seed: 42,
            },
            results: ResultsManifest {
                total_steps: 100,
                total_tokens: 163_840,
                final_loss: 1.2345,
                elapsed_secs: 45.2,
                tokens_per_sec: 3624.8,
                peak_memory_bytes: Some(12_345_678_900),
                weights_path: "adapter_model.safetensors".into(),
            },
        };

        let out_dir = dir.path().join("output");
        let path = manifest.write_atomic(&out_dir).unwrap();
        assert_eq!(path, out_dir.join(RUN_MANIFEST_FILENAME));
        assert!(
            !out_dir
                .join(format!("{RUN_MANIFEST_FILENAME}.tmp"))
                .exists()
        );

        let loaded = RunManifest::read(&out_dir).unwrap();
        assert_eq!(loaded, manifest);
    }
}
