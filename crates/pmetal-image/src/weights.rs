//! Shared safetensors weight loading helpers.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::inline_array::try_load_safetensors_shard;
use serde::Deserialize;

use crate::error::{ImageError, Result};

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Resolve single or sharded `.safetensors` files under a component directory.
pub(crate) fn resolve_safetensors_files(component_dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = component_dir.join("diffusion_pytorch_model.safetensors.index.json");
    if index_path.is_file() {
        let index: SafetensorsIndex = serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
        let unique: BTreeSet<&str> = index.weight_map.values().map(String::as_str).collect();
        if unique.is_empty() {
            return Err(ImageError::WeightLoad(format!(
                "index {} has an empty weight_map",
                index_path.display()
            )));
        }
        return Ok(unique
            .into_iter()
            .map(|name| component_dir.join(name))
            .collect());
    }

    let single = component_dir.join("diffusion_pytorch_model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    let mut found = Vec::new();
    for entry in std::fs::read_dir(component_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            found.push(path);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(ImageError::WeightLoad(format!(
            "no safetensors files found in {}",
            component_dir.display()
        )));
    }
    Ok(found)
}

/// Load every tensor from a Diffusers component directory into a map.
pub(crate) fn load_component_tensors(component_dir: &Path) -> Result<HashMap<String, Array>> {
    let files = resolve_safetensors_files(component_dir)?;
    let mut tensors = HashMap::new();
    for file in files {
        let path_str = file
            .to_str()
            .ok_or_else(|| ImageError::WeightLoad(format!("non-UTF-8 path: {}", file.display())))?;
        let entries = try_load_safetensors_shard(path_str)
            .map_err(|e| ImageError::WeightLoad(format!("{}: {e}", file.display())))?;
        for (name, arr) in entries {
            if tensors.insert(name.clone(), arr).is_some() {
                return Err(ImageError::WeightLoad(format!(
                    "duplicate tensor '{name}' across shards in {}",
                    component_dir.display()
                )));
            }
        }
    }
    Ok(tensors)
}

/// Remove a required tensor from the map.
pub(crate) fn take_tensor(tensors: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    tensors
        .remove(key)
        .ok_or_else(|| ImageError::WeightLoad(format!("missing tensor '{key}'")))
}

/// Remove an optional tensor from the map.
pub(crate) fn take_opt_tensor(tensors: &mut HashMap<String, Array>, key: &str) -> Option<Array> {
    tensors.remove(key)
}

/// Assert exact tensor shape.
pub(crate) fn expect_shape(arr: &Array, expected: &[i32], key: &str) -> Result<()> {
    if arr.shape() != expected {
        return Err(ImageError::WeightLoad(format!(
            "tensor '{key}' has shape {:?}, expected {:?}",
            arr.shape(),
            expected
        )));
    }
    Ok(())
}

/// Cast array to target dtype only when it differs.
pub(crate) fn cast_if_needed(arr: Array, dtype: Dtype) -> Array {
    if arr.dtype() == dtype {
        arr
    } else {
        arr.as_dtype(dtype.as_i32())
    }
}

/// Ensure no unconsumed tensors remain after model construction.
pub(crate) fn ensure_all_consumed(tensors: &HashMap<String, Array>, scope: &str) -> Result<()> {
    if tensors.is_empty() {
        return Ok(());
    }
    let mut keys: Vec<&str> = tensors.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let preview = keys.iter().take(8).copied().collect::<Vec<_>>().join(", ");
    Err(ImageError::WeightLoad(format!(
        "{scope}: {} unexpected tensor(s): {preview}{}",
        keys.len(),
        if keys.len() > 8 { ", ..." } else { "" }
    )))
}
