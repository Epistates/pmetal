//! Model and dataset path resolution.
//!
//! Provides canonical `resolve_model_path()` used by all consumers (CLI, GUI,
//! Python bindings, orchestrator) to resolve a HuggingFace model ID or local
//! path to a directory on disk, downloading if necessary.

use pmetal_core::SecretString;
use std::path::{Path, PathBuf};

use crate::download::{DownloadOptions, download_model_with};
use crate::select::WeightFormat;

/// Check if a string looks like a HuggingFace model ID (e.g., `"org/model"`)
/// rather than a local filesystem path.
pub fn is_hf_id(s: &str) -> bool {
    !s.starts_with('/') && !s.starts_with('.') && s.contains('/')
}

/// Split a trailing `:QUANT` selector off a model reference:
/// `"org/model-GGUF:Q4_K_M"` is `("org/model-GGUF", Some("Q4_K_M"))`. A string
/// without one, or whose tail looks like a path, is returned whole.
pub fn split_quant_selector(reference: &str) -> (&str, Option<&str>) {
    match reference.rsplit_once(':') {
        Some((id, quant))
            if !quant.is_empty()
                && !quant.contains(['/', '\\'])
                && is_hf_id(id)
                && !id.contains(':') =>
        {
            (id, Some(quant))
        }
        _ => (reference, None),
    }
}

/// Resolve a model identifier to a local directory path.
///
/// If `model_id` looks like a HuggingFace ID and the path does not already
/// exist on disk, the model is downloaded via [`crate::download_model`] using
/// the supplied `revision` and `token`. Otherwise the string is treated as a
/// local path and the optional arguments are ignored.
///
/// A `:QUANT` suffix (`org/model-GGUF:Q4_K_M`) selects one GGUF quantization
/// of a multi-quant repository.
pub async fn resolve_model_path(
    model_id: &str,
    revision: Option<&str>,
    token: Option<&SecretString>,
) -> pmetal_core::Result<PathBuf> {
    resolve_model_path_with(model_id, &DownloadOptions::new(revision, token)).await
}

/// [`resolve_model_path`] with explicit [`DownloadOptions`].
pub async fn resolve_model_path_with(
    model_id: &str,
    options: &DownloadOptions,
) -> pmetal_core::Result<PathBuf> {
    resolve_model_path_in(None, model_id, options).await
}

/// Resolve a HuggingFace Hub cache repository root (`models--org--name/` with a
/// `snapshots/` subdirectory and no top-level `config.json`) to its snapshot
/// directory.
fn resolve_hf_cache_repo_dir(repo_dir: &Path, revision: Option<&str>) -> Option<PathBuf> {
    if !repo_dir.is_dir()
        || repo_dir.join("config.json").exists()
        || !repo_dir.join("snapshots").is_dir()
    {
        return None;
    }
    crate::cache::find_snapshot_in_repo(repo_dir, revision, |p| {
        crate::verify::verify_model_dir(p).is_complete()
    })
    .or_else(|| crate::cache::find_snapshot_in_repo(repo_dir, revision, |_| true))
}

async fn resolve_model_path_in(
    base: Option<&Path>,
    model_id: &str,
    options: &DownloadOptions,
) -> pmetal_core::Result<PathBuf> {
    let local = base.map_or_else(|| PathBuf::from(model_id), |b| b.join(model_id));
    if local.exists() {
        if let Some(snapshot) = resolve_hf_cache_repo_dir(&local, options.revision.as_deref()) {
            tracing::info!(
                repo_dir = %local.display(),
                snapshot = %snapshot.display(),
                "Resolved HuggingFace cache repository directory to snapshot"
            );
            return Ok(snapshot);
        }
        return Ok(local);
    }
    let (id, quant) = split_quant_selector(model_id);
    if !is_hf_id(id) {
        return Ok(PathBuf::from(model_id));
    }
    let mut options = options.clone();
    if let Some(quant) = quant {
        options.gguf_quant = Some(quant.to_owned());
        if options.weights == WeightFormat::Auto {
            options.weights = WeightFormat::Gguf;
        }
    }
    download_model_with(id, &options).await
}

/// Resolved component directories for an ACE-Music-V1-Flash bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AceMusicBundle {
    /// Root bundle directory.
    pub root: PathBuf,
    /// Selected language model component directory (e.g. `lm-mlx-4bit`, `lm-mlx-8bit`, `lm`).
    pub lm: PathBuf,
    /// Optional speculative drafter directory (`drafter/`).
    pub drafter: Option<PathBuf>,
    /// Diffusion transformer directory (`dit/`).
    pub dit: PathBuf,
    /// Spectral audio decoder directory (`decoder/`).
    pub decoder: PathBuf,
}

/// Resolve an ACE-Music-V1-Flash repository ID or local directory into its
/// component paths, downloading only the requested LM variant (`lm-mlx-4bit`,
/// `lm-mlx-8bit`, or `lm`) plus `dit/`, `decoder/`, and optional `drafter/`.
pub async fn resolve_ace_music_bundle(
    model_id: &str,
    preferred_lm_dir: Option<&str>,
    include_drafter: bool,
    options: &DownloadOptions,
) -> pmetal_core::Result<AceMusicBundle> {
    let local = PathBuf::from(model_id);
    let root = if local.exists() {
        resolve_hf_cache_repo_dir(&local, options.revision.as_deref()).unwrap_or(local)
    } else if is_hf_id(model_id) {
        crate::download::download_ace_music_model(
            model_id,
            preferred_lm_dir,
            include_drafter,
            options,
        )
        .await?
    } else {
        local
    };

    let lm_dir = if let Some(pref) = preferred_lm_dir {
        let candidate = root.join(pref);
        if !candidate.join("model.safetensors").is_file() {
            return Err(pmetal_core::PMetalError::Hub(format!(
                "ACE-Music bundle {} does not contain `{pref}/model.safetensors`",
                root.display()
            )));
        }
        candidate
    } else {
        ["lm-mlx-4bit", "lm-mlx-8bit", "lm"]
            .iter()
            .map(|name| root.join(name))
            .find(|p| p.join("model.safetensors").is_file())
            .ok_or_else(|| {
                pmetal_core::PMetalError::Hub(format!(
                    "ACE-Music bundle {} has no supported LM folder (`lm-mlx-4bit`, `lm-mlx-8bit`, or `lm`)",
                    root.display()
                ))
            })?
    };

    let dit = root.join("dit");
    if !dit.join("weights.safetensors").is_file() {
        return Err(pmetal_core::PMetalError::Hub(format!(
            "ACE-Music bundle {} is missing `dit/weights.safetensors`",
            root.display()
        )));
    }
    let decoder = root.join("decoder");
    if !decoder.join("weights.safetensors").is_file() {
        return Err(pmetal_core::PMetalError::Hub(format!(
            "ACE-Music bundle {} is missing `decoder/weights.safetensors`",
            root.display()
        )));
    }
    let drafter = if include_drafter {
        let d = root.join("drafter");
        if d.join("model.safetensors").is_file() {
            Some(d)
        } else {
            None
        }
    } else {
        None
    };

    Ok(AceMusicBundle {
        root,
        lm: lm_dir,
        drafter,
        dit,
        decoder,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quant_selector_is_split_off_a_hub_id() {
        assert_eq!(
            split_quant_selector("bartowski/Qwen_Qwen3-0.6B-GGUF:Q4_K_M"),
            ("bartowski/Qwen_Qwen3-0.6B-GGUF", Some("Q4_K_M"))
        );
        assert_eq!(split_quant_selector("org/model"), ("org/model", None));
        // Not selectors: a path with a colon, an empty tail, a bare name.
        assert_eq!(split_quant_selector("org/model:"), ("org/model:", None));
        assert_eq!(split_quant_selector("./a/b:c/d"), ("./a/b:c/d", None));
        assert_eq!(split_quant_selector("model:Q4"), ("model:Q4", None));
        assert_eq!(split_quant_selector("a:b/c:d"), ("a:b/c:d", None));
    }

    #[test]
    fn hub_ids_are_told_from_paths() {
        assert!(is_hf_id("Qwen/Qwen3-0.6B"));
        assert!(!is_hf_id("/abs/path"));
        assert!(!is_hf_id("./rel/path"));
        assert!(!is_hf_id("plain"));
    }

    #[tokio::test]
    async fn an_existing_directory_wins_over_a_hub_id() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("org").join("model");
        std::fs::create_dir_all(&nested).unwrap();
        let resolved =
            resolve_model_path_in(Some(dir.path()), "org/model", &DownloadOptions::default())
                .await
                .unwrap();
        assert_eq!(resolved, nested);
    }

    #[tokio::test]
    async fn resolves_hf_cache_repo_root_via_refs_main() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--Qwen--Qwen4-35B-A3B");
        let sha_a = "1111111111111111111111111111111111111111";
        let sha_b = "2222222222222222222222222222222222222222";
        let snap_a = repo.join("snapshots").join(sha_a);
        let snap_b = repo.join("snapshots").join(sha_b);
        std::fs::create_dir_all(&snap_a).unwrap();
        std::fs::create_dir_all(&snap_b).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), sha_a).unwrap();

        let resolved =
            resolve_model_path_in(None, repo.to_str().unwrap(), &DownloadOptions::default())
                .await
                .unwrap();
        assert_eq!(resolved, snap_a);
    }

    #[tokio::test]
    async fn resolves_hf_cache_repo_root_without_refs_main_to_newest_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--org--model");
        let snap = repo
            .join("snapshots")
            .join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        std::fs::create_dir_all(&snap).unwrap();

        let resolved =
            resolve_model_path_in(None, repo.to_str().unwrap(), &DownloadOptions::default())
                .await
                .unwrap();
        assert_eq!(resolved, snap);
    }

    #[tokio::test]
    async fn leaves_regular_model_dir_with_config_unchanged_even_with_snapshots_dir() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("my-model");
        std::fs::create_dir_all(model.join("snapshots").join("sub")).unwrap();
        std::fs::write(model.join("config.json"), "{}").unwrap();

        let resolved =
            resolve_model_path_in(None, model.to_str().unwrap(), &DownloadOptions::default())
                .await
                .unwrap();
        assert_eq!(resolved, model);
    }
}
