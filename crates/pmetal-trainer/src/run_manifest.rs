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
    /// Write `run_manifest.json` atomically inside `output_dir` via a unique
    /// temp file, fsync, rename, and parent directory fsync so concurrent
    /// writers never collide and readers never observe a truncated manifest.
    pub fn write_atomic(&self, output_dir: &Path) -> io::Result<PathBuf> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

        fs::create_dir_all(output_dir)?;
        let final_path = output_dir.join(RUN_MANIFEST_FILENAME);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = output_dir.join(format!(
            ".{RUN_MANIFEST_FILENAME}.{}.{seq}.tmp",
            std::process::id()
        ));

        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let write_res = (|| -> io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(json.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp_path, &final_path)?;
            File::open(output_dir)?.sync_all()?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
            return write_res.map(|()| final_path);
        }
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
    Some(digest_hex(hasher))
}

fn digest_hex(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Extract canonical `model_type` (including nested `text_config.model_type`
/// for VLMs) or first `architectures` entry from `model_dir/config.json`.
pub fn detect_architecture(model_dir: &Path) -> Option<String> {
    let text = fs::read_to_string(model_dir.join("config.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    pmetal_core::model_type::effective_model_type(&val).or_else(|| {
        val.get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned)
    })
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

/// Hash the exact ordered input to the loader, including supervision masks.
/// Prefix every variable-length field with its length so sample boundaries
/// and missing vs explicit labels cannot alias. Image file digests are memoized
/// by path so shared multi-turn VLM images are read once.
pub fn dataset_identity(dataset: &pmetal_data::TrainingDataset) -> io::Result<String> {
    let mut h = Sha256::new();
    let mut image_digests: std::collections::HashMap<&Path, String> =
        std::collections::HashMap::new();
    h.update(b"pmetal.dataset.v1");
    h.update(dataset.len().to_le_bytes());
    for sample in dataset.samples() {
        h.update(sample.input_ids.len().to_le_bytes());
        for token in &sample.input_ids {
            h.update(token.to_le_bytes());
        }
        h.update([u8::from(sample.labels.is_some())]);
        if let Some(labels) = &sample.labels {
            h.update(labels.len().to_le_bytes());
            for label in labels {
                h.update(label.to_le_bytes());
            }
        }
        let images = sample.images.as_deref().unwrap_or_default();
        h.update(images.len().to_le_bytes());
        for path in images {
            let digest = match image_digests.get(path.as_path()) {
                Some(cached) => cached.as_str(),
                None => {
                    let computed = required_digest(path)?;
                    image_digests.entry(path.as_path()).or_insert(computed)
                }
            };
            h.update(digest);
        }
    }
    Ok(digest_hex(h))
}

fn required_digest(path: &Path) -> io::Result<String> {
    sha256_file(path, None)
        .ok_or_else(|| io::Error::other(format!("cannot fingerprint {}", path.display())))
}

/// Content identities are independent of the snapshot's location and mtime.
pub fn checkpoint_inputs(root: &Path) -> io::Result<std::collections::BTreeMap<String, String>> {
    artifact_inputs(root, true)
}

/// Hash tokenizer and template assets without scanning the student weights.
pub fn tokenizer_inputs(root: &Path) -> io::Result<std::collections::BTreeMap<String, String>> {
    artifact_inputs(root, false)
}

fn artifact_inputs(
    root: &Path,
    weights: bool,
) -> io::Result<std::collections::BTreeMap<String, String>> {
    let mut files = std::collections::BTreeMap::new();
    let single = root.is_file();
    let directory = if single {
        if root.extension().and_then(|ext| ext.to_str()) == Some("gguf") {
            let model = pmetal_gguf::GgufModel::open(root).map_err(io::Error::other)?;
            for (index, shard) in model.shard_paths().enumerate() {
                files.insert(format!("gguf/{index}"), required_digest(shard)?);
            }
        } else {
            files.insert("weights".into(), required_digest(root)?);
        }
        root.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    } else {
        root
    };
    let index = directory.join("model.safetensors.index.json");
    if weights && !single && index.try_exists()? {
        let shards =
            pmetal_core::safetensors_index::ShardIndex::read(&index).map_err(io::Error::other)?;
        for name in shards.shards() {
            files.insert(name.to_owned(), required_digest(&directory.join(name))?);
        }
    }
    for prefix in ["", "tokenizer-compat", "chat_templates"] {
        let dir = directory.join(prefix);
        if !prefix.is_empty() && !dir.try_exists()? {
            continue;
        }
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let relative = if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            };
            if name.starts_with("._") || files.contains_key(&relative) {
                continue;
            }
            let ext = path.extension().and_then(|s| s.to_str());
            let is_weight = weights
                && !single
                && prefix.is_empty()
                && (matches!(ext, Some("safetensors" | "gguf" | "bin"))
                    || name == "model.safetensors.index.json");
            if is_weight
                || matches!(ext, Some("jinja" | "model"))
                || matches!(
                    name,
                    "config.json"
                        | "tokenizer.json"
                        | "tokenizer_config.json"
                        | "added_tokens.json"
                        | "generation_config.json"
                        | "special_tokens_map.json"
                        | "preprocessor_config.json"
                        | "processor_config.json"
                        | "chat_template.json"
                        | "video_preprocessor_config.json"
                        | "merges.txt"
                        | "vocab.json"
                        | "vocab.txt"
                )
            {
                files.insert(relative, required_digest(&path)?);
            }
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_inputs_distinguish_order_masks_and_changed_shards() {
        use pmetal_data::{Sample, TrainingDataset};
        let a = Sample::new(vec![1, 2]);
        let b = Sample::new(vec![3, 4]);
        let fingerprint =
            |samples| dataset_identity(&TrainingDataset::from_samples(samples)).unwrap();
        let initial = fingerprint(vec![a.clone(), b.clone()]);
        assert_ne!(initial, fingerprint(vec![b.clone(), a.clone()]));
        let mut masked = a;
        masked.labels = Some(vec![-100, 2]);
        assert_ne!(initial, fingerprint(vec![masked, b]));
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        fs::write(&shard, b"123").unwrap();
        let before = checkpoint_inputs(dir.path()).unwrap();
        fs::write(dir.path().join("._model.safetensors"), b"metadata").unwrap();
        assert_eq!(before, checkpoint_inputs(dir.path()).unwrap());
        fs::write(shard, b"456").unwrap();
        assert_ne!(before, checkpoint_inputs(dir.path()).unwrap());
    }

    #[test]
    fn nested_shards_and_alternate_tokenizers_are_part_of_the_identity() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("parts")).unwrap();
        fs::create_dir(root.join("tokenizer-compat")).unwrap();
        fs::write(
            root.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"parts/w.safetensors"}}"#,
        )
        .unwrap();
        assert!(checkpoint_inputs(root).is_err());
        fs::write(root.join("parts/w.safetensors"), "abc").unwrap();
        let first = checkpoint_inputs(root).unwrap();
        fs::write(root.join("parts/w.safetensors"), "xyz").unwrap();
        let second = checkpoint_inputs(root).unwrap();
        assert_ne!(first, second);
        fs::write(root.join("tokenizer-compat/tokenizer.json"), "{}").unwrap();
        assert_ne!(second, checkpoint_inputs(root).unwrap());
        assert!(
            !tokenizer_inputs(root)
                .unwrap()
                .contains_key("parts/w.safetensors")
        );
    }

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

    #[test]
    fn detect_architecture_preserves_wrapper_and_falls_back_to_nested_model_type() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_vl","text_config":{"model_type":"qwen3_vl_text"}}"#,
        )
        .unwrap();
        assert_eq!(detect_architecture(dir.path()).as_deref(), Some("qwen3_vl"));

        fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_vl_text"}}"#,
        )
        .unwrap();
        assert_eq!(
            detect_architecture(dir.path()).as_deref(),
            Some("qwen3_vl_text")
        );
    }

    #[test]
    fn dataset_identity_memoizes_shared_images_and_tracks_changes() {
        let dir = tempfile::tempdir().unwrap();
        let img = dir.path().join("shared.png");
        fs::write(&img, b"fake-image-bytes-v1").unwrap();

        let make_ds = || {
            let mut s1 = pmetal_data::Sample::new(vec![1, 2, 3]);
            s1.images = Some(vec![img.clone()]);
            let mut s2 = pmetal_data::Sample::new(vec![4, 5, 6]);
            s2.images = Some(vec![img.clone()]);
            pmetal_data::TrainingDataset::from_samples(vec![s1, s2])
        };

        let d1 = dataset_identity(&make_ds()).unwrap();
        let d2 = dataset_identity(&make_ds()).unwrap();
        assert_eq!(d1, d2);

        fs::write(&img, b"fake-image-bytes-v2").unwrap();
        let d3 = dataset_identity(&make_ds()).unwrap();
        assert_ne!(d1, d3);
    }
}
