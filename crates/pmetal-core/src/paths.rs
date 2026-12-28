//! Where a command may write: wherever the person running it can.
//!
//! The command line runs with the user's own permissions, so an output path is
//! theirs to choose (another volume, a parent directory, a path under a
//! mounted drive). What a command owes is to make the path absolute, create the
//! directory it goes in, and say what is wrong when it cannot, before hours of
//! work rather than after them. Servers that take paths from a client (the MCP
//! server) apply their own policy before a path gets here.

use std::path::{Component, Path, PathBuf};

use crate::{PMetalError, Result};

/// The absolute, lexically normalised path `path` names (relative to the
/// current directory; `.` and `..` resolved without touching the disk), with
/// its parent directory created. `what` names the option in errors
/// (`"quantization output"`).
///
/// # Errors
///
/// An empty path, the current directory being unreadable, or a parent
/// directory that cannot be created (a file is in the way, no permission).
pub fn output_path(path: &str, what: &str) -> Result<PathBuf> {
    if path.trim().is_empty() {
        return Err(PMetalError::InvalidArgument(format!(
            "{what}: the path is empty"
        )));
    }
    let given = expand_home(path);
    let absolute = if given.is_absolute() {
        given
    } else {
        std::env::current_dir()
            .map_err(|e| {
                PMetalError::InvalidArgument(format!("{what}: no current directory: {e}"))
            })?
            .join(given)
    };
    let mut clean = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::ParentDir => {
                clean.pop();
            }
            Component::CurDir => {}
            other => clean.push(other.as_os_str()),
        }
    }
    if clean.parent().is_none() {
        return Err(PMetalError::InvalidArgument(format!(
            "{what}: refusing to write to filesystem root '{}'",
            clean.display()
        )));
    }
    if let Some(parent) = clean.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            PMetalError::InvalidArgument(format!(
                "{what}: could not create '{}': {e}",
                parent.display()
            ))
        })?;
    }
    Ok(clean)
}

/// Where `path` is, when relative paths are relative to `dir`: an absolute
/// `path` as it is, anything else beneath `dir`.
///
/// The rule for every file a command writes into its output directory
/// (`--log-metrics`): the same answer for the command that writes the file and
/// for whatever follows it.
pub fn resolve_in(dir: &Path, path: &str) -> PathBuf {
    let path = expand_home(path);
    if path.is_absolute() {
        path
    } else {
        dir.join(path)
    }
}

/// The folder name the Hub's cache gives a repository: `models--owner--name`
/// (`kind` is the prefix, `models` or `datasets`; the `/` of the id is written
/// `--`). The one place the encoding is spelled.
pub fn hub_repo_folder(kind: &str, repo_id: &str) -> String {
    format!("{kind}--{}", repo_id.replace('/', "--"))
}

/// The repository id of a cache folder of `kind` (`models--owner--name` is
/// `owner/name`), or `None` for a folder of another kind. Only the first `--`
/// is the owner's: names may contain `--`.
pub fn hub_repo_id(kind: &str, folder: &str) -> Option<String> {
    let encoded = folder.strip_prefix(kind)?.strip_prefix("--")?;
    Some(encoded.replacen("--", "/", 1))
}

/// Where a path sits in a Hub cache.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CacheLocation {
    /// The cache directory (the one holding `models--owner--name`, the shared
    /// `blobs/` store and `.locks`).
    pub cache_root: PathBuf,
    /// The repository folder (`models--owner--name`) the path is inside.
    pub repo_dir: PathBuf,
}

impl CacheLocation {
    /// Whether `file` is stored by this cache: inside the repository folder,
    /// or in the cache-wide blob store that `huggingface_hub` shares between
    /// repositories so a file is kept once however many repositories hold it.
    ///
    /// Both paths should be canonical: a snapshot file is a symlink into
    /// `blobs/`, and it is what the link points at that has to be checked.
    pub fn stores(&self, file: &Path) -> bool {
        file.starts_with(&self.repo_dir) || file.starts_with(self.cache_root.join("blobs"))
    }
}

/// The Hub cache a path lies in, if it lies in one: the nearest ancestor named
/// like a cache repository folder (`models--…`, `datasets--…`, `spaces--…`)
/// and the cache directory above it.
///
/// Purely lexical: the path is not touched, so canonicalise it first to see
/// through symlinks.
pub fn locate_in_cache(path: &Path) -> Option<CacheLocation> {
    path.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?;
        let is_repo = ["models--", "datasets--", "spaces--"]
            .iter()
            .any(|prefix| name.starts_with(prefix));
        is_repo.then(|| CacheLocation {
            cache_root: dir.parent().map(Path::to_path_buf).unwrap_or_default(),
            repo_dir: dir.to_path_buf(),
        })
    })
}

/// `~` and `~/x` spelled out against the home directory; anything else (a
/// `~user` path included) as it was.
pub fn expand_home(text: &str) -> PathBuf {
    if text == "~" {
        return dirs::home_dir().unwrap_or_else(|| PathBuf::from("~"));
    }
    if let Some(rest) = text.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(text)
}

/// The weights file PEFT looks for.
pub const ADAPTER_WEIGHTS: &str = "adapter_model.safetensors";

/// The config file PEFT looks for.
pub const ADAPTER_CONFIG: &str = "adapter_config.json";

/// The weights file adapters were saved under before the PEFT layout.
pub const LEGACY_ADAPTER_WEIGHTS: &str = "lora_weights.safetensors";

/// The adapter weights `path` names: the file itself, or the weights file in
/// the directory (PEFT's name first, then the older one).
pub fn find_adapter_weights(path: impl AsRef<Path>) -> Option<PathBuf> {
    let path = path.as_ref();
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    [ADAPTER_WEIGHTS, LEGACY_ADAPTER_WEIGHTS]
        .iter()
        .map(|name| path.join(name))
        .find(|candidate| candidate.is_file())
}

/// The directory an adapter's config sits in, given its weights file or the
/// directory itself.
pub fn adapter_dir(path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    }
}

/// The base model an `adapter_config.json` names: PEFT's
/// `base_model_name_or_path`, else the `base_model` earlier adapters carried.
pub fn adapter_base_model(config: &serde_json::Value) -> Option<String> {
    ["base_model_name_or_path", "base_model"]
        .iter()
        .find_map(|key| config[key].as_str().filter(|s| !s.is_empty()))
        .map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relative_path_is_beneath_the_directory_and_an_absolute_one_is_not() {
        let dir = Path::new("/runs/a");
        assert_eq!(
            resolve_in(dir, "metrics.jsonl"),
            PathBuf::from("/runs/a/metrics.jsonl")
        );
        assert_eq!(
            resolve_in(dir, "logs/m.jsonl"),
            PathBuf::from("/runs/a/logs/m.jsonl")
        );
        assert_eq!(
            resolve_in(dir, "/elsewhere/m.jsonl"),
            PathBuf::from("/elsewhere/m.jsonl")
        );
    }

    #[test]
    fn a_hub_cache_folder_and_its_repository_id_are_each_others_encoding() {
        assert_eq!(
            hub_repo_folder("models", "Qwen/Qwen3-0.6B"),
            "models--Qwen--Qwen3-0.6B"
        );
        assert_eq!(hub_repo_folder("datasets", "gpt2"), "datasets--gpt2");
        assert_eq!(
            hub_repo_id("models", "models--Qwen--Qwen3-0.6B").as_deref(),
            Some("Qwen/Qwen3-0.6B")
        );
        // A bare name has no owner; a name with `--` in it keeps it.
        assert_eq!(
            hub_repo_id("models", "models--gpt2").as_deref(),
            Some("gpt2")
        );
        assert_eq!(
            hub_repo_id("models", "models--o--a--b").as_deref(),
            Some("o/a--b")
        );
        assert_eq!(hub_repo_id("models", "datasets--o--d"), None);
        assert_eq!(hub_repo_id("models", "modelsx--o"), None);
    }

    #[test]
    fn a_leading_tilde_is_the_home_directory() {
        let home = dirs::home_dir().expect("a home directory");
        assert_eq!(expand_home("~"), home);
        assert_eq!(expand_home("~/models/a"), home.join("models/a"));
        // Not the current user's home, and not a tilde at the start.
        assert_eq!(expand_home("~other/x"), PathBuf::from("~other/x"));
        assert_eq!(expand_home("a/~/b"), PathBuf::from("a/~/b"));
        assert_eq!(expand_home("/abs"), PathBuf::from("/abs"));
    }

    /// `..` is a path like any other, and a directory that does not exist yet
    /// is created: what `--output ../models/out.gguf` means.
    #[test]
    fn parent_references_resolve_and_the_directory_is_created() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let given = root
            .join("a")
            .join("..")
            .join("b")
            .join("c")
            .join("out.gguf");
        let resolved = output_path(given.to_str().unwrap(), "output").unwrap();
        assert_eq!(resolved, root.join("b").join("c").join("out.gguf"));
        assert!(root.join("b").join("c").is_dir());
        assert!(
            !root.join("a").exists(),
            "a directory the path only passes over is not made"
        );
    }

    #[test]
    fn a_relative_path_is_made_absolute_from_the_current_directory() {
        let resolved = output_path("some-pmetal-test-output-dir/../out.bin", "output").unwrap();
        assert!(resolved.is_absolute());
        assert_eq!(resolved, std::env::current_dir().unwrap().join("out.bin"));
    }

    #[test]
    fn what_cannot_be_made_is_an_error_naming_the_option() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let file = root.join("a-file");
        std::fs::write(&file, b"x").unwrap();
        let err = output_path(
            file.join("out.gguf").to_str().unwrap(),
            "quantization output",
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("quantization output") && err.contains("could not create"),
            "{err}"
        );
        let err = output_path("  ", "config output").unwrap_err().to_string();
        assert!(
            err.contains("config output") && err.contains("empty"),
            "{err}"
        );
        let err = output_path("/", "config output").unwrap_err().to_string();
        assert!(err.contains("filesystem root"), "{err}");
    }

    #[test]
    fn adapter_helpers_resolve_weights_directories_and_base_models() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        assert_eq!(find_adapter_weights(root), None);
        let legacy = root.join(LEGACY_ADAPTER_WEIGHTS);
        std::fs::write(&legacy, b"legacy").unwrap();
        assert_eq!(find_adapter_weights(root), Some(legacy.clone()));
        assert_eq!(find_adapter_weights(&legacy), Some(legacy.clone()));

        let peft = root.join(ADAPTER_WEIGHTS);
        std::fs::write(&peft, b"peft").unwrap();
        assert_eq!(find_adapter_weights(root), Some(peft.clone()));

        assert_eq!(adapter_dir(root), root);
        assert_eq!(adapter_dir(&peft), root);
        assert_eq!(adapter_dir("adapter_model.safetensors"), PathBuf::from("."));

        assert_eq!(
            adapter_base_model(&serde_json::json!({
                "base_model_name_or_path": "org/peft-base",
                "base_model": "org/legacy-base"
            })),
            Some("org/peft-base".into())
        );
        assert_eq!(
            adapter_base_model(&serde_json::json!({
                "base_model_name_or_path": "",
                "base_model": "org/legacy-base"
            })),
            Some("org/legacy-base".into())
        );
        assert_eq!(adapter_base_model(&serde_json::json!({})), None);
    }
}
