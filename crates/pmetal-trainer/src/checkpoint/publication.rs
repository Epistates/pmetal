//! Build a complete checkpoint off-path. An exchange keeps a previous
//! generation readable even if writing its replacement fails.
use super::*;
use std::collections::BTreeMap;

const WEIGHTS: &str = "lora_weights.safetensors";
const METADATA: &str = "metadata.json";
const PAYLOADS: [&str; 4] = [WEIGHTS, METADATA, OPTIMIZER_FILE, TRAIN_STATE_FILE];

#[derive(Serialize, Deserialize)]
struct Manifest {
    #[serde(flatten)]
    commit: CheckpointCommit,
    sha256: BTreeMap<String, String>,
}

fn digest(path: &Path) -> Result<String> {
    crate::run_manifest::sha256_file(path, None)
        .ok_or_else(|| SftError::Config(format!("cannot fingerprint {}", path.display())))
}

pub(super) fn check_contents(destination: &Path) -> Result<()> {
    if !destination.symlink_metadata()?.is_dir() {
        return Err(SftError::Config(
            "checkpoint destination must be a directory".into(),
        ));
    }
    for item in fs::read_dir(destination)? {
        let item = item?;
        let filename = item.file_name();
        let name = filename.to_str().unwrap_or_default();
        if !item.file_type()?.is_file()
            || !(PAYLOADS.contains(&name) || name == CHECKPOINT_COMMIT_FILE)
        {
            return Err(SftError::Config(format!(
                "unexpected checkpoint entry {}",
                item.path().display()
            )));
        }
    }
    Ok(())
}

pub(super) fn publish(
    destination: &Path,
    loader_state: Option<LoaderState>,
    write: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let parent = destination
        .parent()
        .ok_or_else(|| SftError::Config("checkpoint has no parent".into()))?;
    let staging = tempfile::Builder::new()
        .prefix(".saving-")
        .tempdir_in(parent)?;
    let dir = staging.path();
    write(dir)?;
    let mut sha256 = BTreeMap::new();
    for name in PAYLOADS {
        let path = dir.join(name);
        if path.try_exists()? {
            File::open(&path)?.sync_all()?;
            sha256.insert(name.to_owned(), digest(&path)?);
        }
    }
    if !sha256.contains_key(WEIGHTS) || !sha256.contains_key(METADATA) {
        return Err(SftError::Config("incomplete staged checkpoint".into()));
    }
    let manifest = Manifest {
        commit: CheckpointCommit {
            schema_version: CHECKPOINT_COMMIT_SCHEMA_VERSION,
            loader_state,
            files: sha256.keys().cloned().collect(),
            committed_at: chrono_timestamp(),
        },
        sha256,
    };
    write_json_atomic(&dir.join(CHECKPOINT_COMMIT_FILE), &manifest)?;
    if destination.try_exists()? {
        // Never let TempDir's cleanup remove unrelated files from a reused path.
        check_contents(destination)?;
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        {
            use rustix::fs::{CWD, RenameFlags, renameat_with};
            renameat_with(CWD, dir, CWD, destination, RenameFlags::EXCHANGE)
                .map_err(std::io::Error::from)?;
        }
        #[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
        return Err(SftError::Config(
            "atomic checkpoint replacement unavailable on this platform".into(),
        ));
    } else {
        fs::rename(dir, destination)?;
    }
    sync_dir(parent)?;
    Ok(())
}

pub(super) fn verify(dir: &Path) -> Result<()> {
    let marker = dir.join(CHECKPOINT_COMMIT_FILE);
    if !marker.try_exists()? {
        // Compatibility for legacy weight-only users. Strict resume requires a marker.
        return Ok(());
    }
    let manifest: Manifest = pmetal_core::util::read_json_file(&marker)?;
    if manifest.commit.schema_version != CHECKPOINT_COMMIT_SCHEMA_VERSION
        || !manifest.sha256.contains_key(WEIGHTS)
        || !manifest.sha256.contains_key(METADATA)
        || manifest
            .sha256
            .keys()
            .any(|name| !PAYLOADS.contains(&name.as_str()))
        || !manifest.sha256.keys().eq(manifest.commit.files.iter())
    {
        return Err(SftError::Config("invalid checkpoint manifest".into()));
    }
    for name in PAYLOADS {
        let path = dir.join(name);
        let valid = match manifest.sha256.get(name) {
            Some(hash) => path.symlink_metadata()?.is_file() && digest(&path)? == *hash,
            None => !path.try_exists()?,
        };
        if !valid {
            return Err(SftError::Config(format!(
                "checkpoint payload mismatch for {name}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interrupted_overwrite_leaves_the_original_generation() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("best");
        let save = |value: &str| {
            publish(&path, None, |dir| {
                fs::write(dir.join(WEIGHTS), value)?;
                fs::write(dir.join(METADATA), "{}")?;
                Ok(())
            })
        };
        save("one").unwrap();
        assert!(
            publish(&path, None, |dir| {
                fs::write(dir.join(WEIGHTS), "partial")?;
                Err(SftError::Config("interrupted".into()))
            })
            .is_err()
        );
        verify(&path).unwrap();
        assert_eq!(fs::read_to_string(path.join(WEIGHTS)).unwrap(), "one");
        save("two").unwrap();
        verify(&path).unwrap();
        assert_eq!(fs::read_to_string(path.join(WEIGHTS)).unwrap(), "two");
        fs::write(path.join(WEIGHTS), "bad").unwrap();
        assert!(verify(&path).is_err());
        fs::write(path.join("unrelated"), "keep").unwrap();
        assert!(save("three").is_err());
        assert_eq!(fs::read_to_string(path.join("unrelated")).unwrap(), "keep");
    }

    #[test]
    fn latest_must_name_a_local_step() {
        let tmp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(tmp.path()).unwrap();
        for name in ["../", ".", "best", "step_01", "step_42"] {
            fs::write(tmp.path().join("latest"), name).unwrap();
            assert!(manager.latest_dir().is_err());
        }
    }
}
