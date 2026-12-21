//! Full-state pretraining checkpoint: model weights + optimizer state + metadata.
//!
//! Saves three files per checkpoint:
//! - `model.safetensors` — all model parameters
//! - `optimizer.safetensors` — the optimizer's tensors, named `<slot>/<param>`:
//!   AdamW's moments (`m`, `v`) and the f32 master copy (`master`) of every
//!   half-precision parameter, without which a resumed bf16 run lost every
//!   update the master had accumulated below bf16's resolution
//! - `metadata.json` — step count, loss, learning rate, the stream position
//!   and the optimizer's counters

use std::collections::{HashMap, HashSet};
use std::path::Path;

use pmetal_data::streaming::StreamPosition;
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::{
    ModuleParametersExt,
    module::ModuleParameters,
    optimizers::{OptimizerState, StatefulOptimizer},
};

use super::PretrainError;

/// Metadata written alongside the checkpoint.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CheckpointMeta {
    pub step: u64,
    pub loss: f32,
    pub learning_rate: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_position: Option<StreamPosition>,
}

/// The optimizer's counters, beside [`CheckpointMeta`].
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct OptimizerMeta {
    kind: String,
    scalars: std::collections::BTreeMap<String, f64>,
}

#[derive(serde::Serialize)]
struct MetadataOut<'a> {
    #[serde(flatten)]
    meta: &'a CheckpointMeta,
    optimizer: OptimizerMeta,
}

#[derive(serde::Deserialize)]
struct MetadataIn {
    #[serde(flatten)]
    meta: CheckpointMeta,
    #[serde(default)]
    optimizer: Option<OptimizerMeta>,
}

/// Save a full pretraining checkpoint to `dir/` transactionally.
///
/// Writes `model.safetensors`, `optimizer.safetensors`, and `metadata.json` to
/// sibling temporary files, fsyncs and atomically renames them, fsyncs `dir`,
/// and commits a `COMMIT` marker with the schema version.
pub fn save_checkpoint<M: ModuleParameters, O: StatefulOptimizer>(
    dir: &Path,
    model: &M,
    optimizer: &O,
    meta: &CheckpointMeta,
) -> Result<(), PretrainError> {
    let flat = model.flatten_params();
    let entries: Vec<(&str, &InlineArray)> = flat.iter().map(|(k, v)| (k.as_ref(), v)).collect();
    for (_, arr) in &entries {
        arr.eval();
    }

    let state = optimizer.export_state();
    let opt_entries: Vec<(&str, &InlineArray)> = state
        .tensors
        .iter()
        .map(|(name, array)| {
            array.eval();
            (name.as_str(), array)
        })
        .collect();

    let meta_json = serde_json::to_vec_pretty(&MetadataOut {
        meta,
        optimizer: OptimizerMeta {
            kind: state.kind.clone(),
            scalars: state.scalars.clone(),
        },
    })
    .map_err(|e| PretrainError::Checkpoint(format!("serialize meta: {e}")))?;

    crate::checkpoint::write_transactional_checkpoint(dir, None, |d| {
        let model_tmp = crate::checkpoint::temp_sibling_path(&d.join("model.safetensors"));
        let opt_tmp = crate::checkpoint::temp_sibling_path(&d.join("optimizer.safetensors"));
        let meta_tmp = crate::checkpoint::temp_sibling_path(&d.join("metadata.json"));

        if let Err(e) = InlineArray::save_safetensors(&model_tmp.to_string_lossy(), &entries) {
            let _ = std::fs::remove_file(&model_tmp);
            return Err(std::io::Error::other(format!("save model weights: {e}")));
        }
        if let Err(e) = InlineArray::save_safetensors(&opt_tmp.to_string_lossy(), &opt_entries) {
            let _ = std::fs::remove_file(&model_tmp);
            let _ = std::fs::remove_file(&opt_tmp);
            return Err(std::io::Error::other(format!("save optimizer state: {e}")));
        }
        if let Err(e) = std::fs::write(&meta_tmp, &meta_json) {
            let _ = std::fs::remove_file(&model_tmp);
            let _ = std::fs::remove_file(&opt_tmp);
            let _ = std::fs::remove_file(&meta_tmp);
            return Err(e);
        }

        Ok(vec![
            ("model.safetensors".to_string(), model_tmp),
            ("optimizer.safetensors".to_string(), opt_tmp),
            ("metadata.json".to_string(), meta_tmp),
        ])
    })
    .map_err(|e| PretrainError::Checkpoint(format!("commit checkpoint {}: {e}", dir.display())))?;

    Ok(())
}

/// Load a full pretraining checkpoint from `dir/`.
///
/// Fails closed if any expected model parameter key is missing from
/// `model.safetensors`, if any unexpected extra key is present, or if any
/// tensor shape disagrees with `model`. Model weights are only written after
/// full validation and optimizer restoration succeed, so a rejected checkpoint
/// leaves `model` unchanged.
pub fn load_checkpoint<M: ModuleParameters, O: StatefulOptimizer>(
    dir: &Path,
    model: &mut M,
    optimizer: &mut O,
) -> Result<CheckpointMeta, PretrainError> {
    load_checkpoint_with_optional_keys(dir, model, optimizer, &[])
}

/// Like [`load_checkpoint`], allowing keys listed in `optional_keys` to be
/// absent from `model.safetensors` or present as ignored extras.
pub fn load_checkpoint_with_optional_keys<M: ModuleParameters, O: StatefulOptimizer>(
    dir: &Path,
    model: &mut M,
    optimizer: &mut O,
    optional_keys: &[&str],
) -> Result<CheckpointMeta, PretrainError> {
    // Metadata
    let meta_bytes = std::fs::read(dir.join("metadata.json"))
        .map_err(|e| PretrainError::Checkpoint(format!("read meta: {e}")))?;
    let MetadataIn {
        meta,
        optimizer: optimizer_meta,
    } = serde_json::from_slice(&meta_bytes)
        .map_err(|e| PretrainError::Checkpoint(format!("parse meta: {e}")))?;

    // Model weights
    let model_path = dir.join("model.safetensors");
    let raw_loaded =
        pmetal_runtime::inline_array::load_safetensors_shard(&model_path.to_string_lossy())
            .ok_or_else(|| {
                PretrainError::Checkpoint(format!("load model: {}", model_path.display()))
            })?;
    let mut loaded: HashMap<String, InlineArray> = HashMap::with_capacity(raw_loaded.len());
    let mut duplicates: Vec<String> = Vec::new();
    for (k, v) in raw_loaded {
        if loaded.insert(k.clone(), v).is_some() {
            duplicates.push(k);
        }
    }
    if !duplicates.is_empty() {
        duplicates.sort();
        duplicates.dedup();
        return Err(PretrainError::Checkpoint(format!(
            "checkpoint weight validation failed for {}: duplicate keys: [{}]",
            model_path.display(),
            duplicates.join(", ")
        )));
    }

    // Validate model keys and shapes BEFORE mutating `model` or `optimizer`.
    {
        let optional: HashSet<&str> = optional_keys.iter().copied().collect();
        let flat = model.flatten_params();

        let mut missing: Vec<String> = flat
            .keys()
            .filter(|k| {
                let key: &str = k;
                !loaded.contains_key(key) && !optional.contains(key)
            })
            .map(|k| k.to_string())
            .collect();
        missing.sort();

        let mut unexpected: Vec<String> = loaded
            .keys()
            .filter(|k| !flat.contains_key(k.as_str()) && !optional.contains(k.as_str()))
            .cloned()
            .collect();
        unexpected.sort();

        let mut shape_mismatches: Vec<String> = Vec::new();
        for (key, expected) in &flat {
            let key_str: &str = key;
            if let Some(actual) = loaded.get(key_str)
                && actual.shape() != expected.shape()
            {
                shape_mismatches.push(format!(
                    "{key} (expected {:?}, got {:?})",
                    expected.shape(),
                    actual.shape()
                ));
            }
        }
        shape_mismatches.sort();

        if !missing.is_empty() || !unexpected.is_empty() || !shape_mismatches.is_empty() {
            let mut reasons = Vec::new();
            if !missing.is_empty() {
                reasons.push(format!("missing keys: [{}]", missing.join(", ")));
            }
            if !unexpected.is_empty() {
                reasons.push(format!("unexpected keys: [{}]", unexpected.join(", ")));
            }
            if !shape_mismatches.is_empty() {
                reasons.push(format!(
                    "shape mismatches: [{}]",
                    shape_mismatches.join(", ")
                ));
            }
            return Err(PretrainError::Checkpoint(format!(
                "checkpoint weight validation failed for {}: {}",
                model_path.display(),
                reasons.join("; ")
            )));
        }
    }

    // Optimizer state
    let opt_path = dir.join("optimizer.safetensors");
    let opt_loaded =
        pmetal_runtime::inline_array::load_safetensors_shard(&opt_path.to_string_lossy())
            .ok_or_else(|| {
                PretrainError::Checkpoint(format!("load optimizer: {}", opt_path.display()))
            })?;

    let mut state = OptimizerState::new("adamw");
    state.tensors = opt_loaded.into_iter().collect();
    match optimizer_meta {
        Some(m) => {
            state.kind = m.kind;
            state.scalars = m.scalars;
        }
        None => {
            // A checkpoint from before the counters were recorded: its step
            // is the optimizer's, and its moments are named `param.__m` and
            // `param.__v`.
            state.set_scalar("step", meta.step as f64);
            let renamed: Vec<(String, InlineArray)> = state
                .tensors
                .iter()
                .filter_map(|(name, array)| {
                    if let Some(param) = name.strip_suffix(".__m") {
                        Some((format!("m/{param}"), array.clone()))
                    } else {
                        name.strip_suffix(".__v")
                            .map(|param| (format!("v/{param}"), array.clone()))
                    }
                })
                .collect();
            state.tensors = renamed.into_iter().collect();
        }
    }
    optimizer
        .import_state(&state)
        .map_err(|e| PretrainError::Checkpoint(format!("restore optimizer: {e}")))?;

    // Validation and optimizer import succeeded; commit weights to `model`.
    {
        let flat = model.flatten_params_mut();
        for (key, dst) in flat {
            if let Some(arr) = loaded.get(key.as_str()) {
                *dst = arr.clone();
            }
        }
    }

    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Array, Param, optimizers::AdamW};

    struct TwoWeights {
        w1: Param<Array>,
        w2: Param<Array>,
    }
    pmetal_runtime::impl_module_params!(TwoWeights; w1, w2);

    fn make_model(a: &[f32], b: &[f32]) -> TwoWeights {
        TwoWeights {
            w1: Param::new(Array::from_f32_slice(a, &[a.len() as i32])),
            w2: Param::new(Array::from_f32_slice(b, &[b.len() as i32])),
        }
    }

    fn read_f32(a: &Array) -> Vec<f32> {
        a.eval();
        a.as_slice::<f32>().to_vec()
    }

    #[test]
    fn load_checkpoint_rejects_missing_unexpected_and_mismatched_keys() {
        let dir = tempfile::tempdir().unwrap();
        let saved_model = make_model(&[1.0, 2.0, 3.0], &[4.0, 5.0]);
        let opt = AdamW::new(1e-3, 0.01);
        let meta = CheckpointMeta {
            step: 7,
            loss: 0.42,
            learning_rate: 1e-3,
            stream_position: None,
        };
        save_checkpoint(dir.path(), &saved_model, &opt, &meta).unwrap();

        // 1. Valid round-trip loads cleanly.
        let mut target = make_model(&[0.0, 0.0, 0.0], &[0.0, 0.0]);
        let mut target_opt = AdamW::new(1e-3, 0.01);
        let loaded_meta = load_checkpoint(dir.path(), &mut target, &mut target_opt).unwrap();
        assert_eq!(loaded_meta.step, 7);
        assert_eq!(read_f32(&target.w1), vec![1.0, 2.0, 3.0]);
        assert_eq!(read_f32(&target.w2), vec![4.0, 5.0]);

        // 2. Missing key fails closed and leaves target weights untouched.
        let missing_dir = tempfile::tempdir().unwrap();
        save_checkpoint(missing_dir.path(), &saved_model, &opt, &meta).unwrap();
        let only_w1 = Array::from_f32_slice(&[9.0, 9.0, 9.0], &[3]);
        only_w1.eval();
        InlineArray::save_safetensors(
            &missing_dir
                .path()
                .join("model.safetensors")
                .to_string_lossy(),
            &[("w1", &only_w1)],
        )
        .unwrap();

        let mut untouched = make_model(&[10.0, 20.0, 30.0], &[40.0, 50.0]);
        let mut untouched_opt = AdamW::new(1e-3, 0.01);
        let err = load_checkpoint(missing_dir.path(), &mut untouched, &mut untouched_opt)
            .expect_err("missing key w2 must fail closed");
        assert!(err.to_string().contains("missing keys"), "got: {err}");
        assert!(err.to_string().contains("w2"), "got: {err}");
        assert_eq!(
            read_f32(&untouched.w1),
            vec![10.0, 20.0, 30.0],
            "rejected checkpoint must not partially mutate w1"
        );

        // Explicit optional allowlist allows missing `w2` when requested.
        load_checkpoint_with_optional_keys(
            missing_dir.path(),
            &mut untouched,
            &mut untouched_opt,
            &["w2"],
        )
        .unwrap();
        assert_eq!(read_f32(&untouched.w1), vec![9.0, 9.0, 9.0]);
        assert_eq!(read_f32(&untouched.w2), vec![40.0, 50.0]);

        // 3. Unexpected extra key fails closed.
        let extra_dir = tempfile::tempdir().unwrap();
        save_checkpoint(extra_dir.path(), &saved_model, &opt, &meta).unwrap();
        let extra = Array::from_f32_slice(&[1.0], &[1]);
        saved_model.w1.eval();
        saved_model.w2.eval();
        extra.eval();
        InlineArray::save_safetensors(
            &extra_dir.path().join("model.safetensors").to_string_lossy(),
            &[
                ("w1", &*saved_model.w1),
                ("w2", &*saved_model.w2),
                ("rogue", &extra),
            ],
        )
        .unwrap();
        let mut untouched2 = make_model(&[7.0, 7.0, 7.0], &[8.0, 8.0]);
        let mut opt2 = AdamW::new(1e-3, 0.01);
        let err = load_checkpoint(extra_dir.path(), &mut untouched2, &mut opt2)
            .expect_err("unexpected key must fail closed");
        assert!(err.to_string().contains("unexpected keys"), "got: {err}");
        assert!(err.to_string().contains("rogue"), "got: {err}");
        assert_eq!(read_f32(&untouched2.w1), vec![7.0, 7.0, 7.0]);

        // 4. Shape mismatch fails closed.
        let mut wrong_shape = make_model(&[0.0, 0.0], &[0.0, 0.0]);
        let mut opt3 = AdamW::new(1e-3, 0.01);
        let err = load_checkpoint(dir.path(), &mut wrong_shape, &mut opt3)
            .expect_err("shape mismatch on w1 must fail closed");
        assert!(err.to_string().contains("shape mismatches"), "got: {err}");
        assert!(err.to_string().contains("w1"), "got: {err}");
        assert_eq!(read_f32(&wrong_shape.w1), vec![0.0, 0.0]);
    }
}
