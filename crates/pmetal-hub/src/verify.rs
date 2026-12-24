//! Checking that a model directory is complete.
//!
//! A download interrupted after the config but before the last weight shard
//! leaves a directory that looks like a model and fails at load time, or, for
//! a file cut mid-write, mid-inference. [`verify_model_dir`] reads only
//! headers (a few kilobytes per file, however large the weights) and says what
//! is missing.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use pmetal_core::safetensors_index::ShardIndex;

use crate::select::{WeightFormat, shards_in_index};
use crate::tensors::{SafetensorsSummary, summarize_shard};

/// What [`verify_model_dir`] found.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ModelDirReport {
    /// The weight format present (`None` when there are no weights).
    pub format: Option<WeightFormat>,
    /// The weight files, in path order (for a split GGUF, all shards).
    pub weight_files: Vec<PathBuf>,
    /// Total size of the weight files in bytes.
    pub weight_bytes: u64,
    /// Tensor totals, for safetensors weights.
    pub safetensors: Option<SafetensorsSummary>,
    /// Why the directory cannot be loaded; empty when it is complete.
    pub problems: Vec<String>,
    /// What is absent but not necessarily needed: a missing `config.json`
    /// (a language model cannot load without one; other models have none).
    pub warnings: Vec<String>,
}

impl ModelDirReport {
    /// Whether nothing is missing or damaged.
    pub fn is_complete(&self) -> bool {
        self.problems.is_empty()
    }

    /// Whether this is a complete model a language-model loader can open: no
    /// problems, and a `config.json` unless the weights are GGUF (which carry
    /// their own configuration).
    pub fn is_loadable_language_model(&self) -> bool {
        self.is_complete() && self.warnings.is_empty()
    }
}

/// Check a model directory: weights of one format that are all present, each
/// safetensors file exactly as long as its header says, each GGUF set complete
/// with every tensor inside its file, and a readable `config.json` if there is
/// one (its absence is only a warning, except that a GGUF needs none).
///
/// A directory with no weights at all is incomplete. Weights are looked for
/// in the checkpoint root or its declared sentence-transformers trunk.
/// Symlinked files (the Hub cache layout) are followed. A
/// dangling link counts as missing.
pub fn verify_model_dir(root: &Path) -> ModelDirReport {
    let trunk = pmetal_core::transformer_dir(root);
    let dir = trunk.as_path();
    let mut report = ModelDirReport::default();
    if !dir.is_dir() {
        report
            .problems
            .push(format!("{} is not a directory", dir.display()));
        return report;
    }
    let names = match top_level_files(dir) {
        Ok(names) => names,
        Err(e) => {
            report
                .problems
                .push(format!("cannot read {}: {e}", dir.display()));
            return report;
        }
    };
    if dir.join("model_index.json").is_file() {
        verify_diffusers_bundle(dir, &names, &mut report);
        return report;
    }
    if is_ace_music_bundle(dir) {
        verify_ace_music_bundle(dir, &mut report);
        return report;
    }

    let has = |pred: &dyn Fn(&str) -> bool| names.iter().any(|n| pred(n));
    let has_safetensors = has(&|n| n.ends_with(".safetensors"));
    let has_gguf = has(&|n| n.ends_with(".gguf") && !n.starts_with("mmproj"));
    let has_pytorch = has(&|n| n.ends_with(".bin") && n.starts_with("pytorch_model"));

    if has_safetensors
        || (!has_gguf && !has_pytorch && has(&|n| n.ends_with(".safetensors.index.json")))
    {
        check_safetensors(dir, &names, &mut report);
    } else if has_gguf {
        check_gguf(dir, &names, &mut report);
    } else if has_pytorch || has(&|n| n == "pytorch_model.bin.index.json") {
        check_pytorch(dir, &names, &mut report);
    } else {
        // An index without any shard, or nothing at all.
        if names.iter().any(|n| n.ends_with(".index.json")) {
            report
                .problems
                .push("a weight index is present but none of its shards are".into());
        } else {
            report
                .problems
                .push("no model weights (.safetensors, .gguf or pytorch_model*.bin)".into());
        }
    }

    if report.format != Some(WeightFormat::Gguf) {
        match std::fs::read(dir.join("config.json")) {
            Ok(bytes) => {
                if serde_json::from_slice::<serde_json::Value>(&bytes).is_err() {
                    report.problems.push("config.json is not valid JSON".into());
                }
            }
            // Not every repository has one (a diffusion checkpoint's weights
            // are the whole model), but a language model cannot load without.
            Err(_) => report.warnings.push("config.json is missing".into()),
        }
    }
    if let Ok(bytes) = std::fs::read(root.join("modules.json"))
        && let Ok(modules) = serde_json::from_slice::<Vec<serde_json::Value>>(&bytes)
    {
        for module in modules {
            let kind = module["type"]
                .as_str()
                .unwrap_or_default()
                .rsplit('.')
                .next();
            if !matches!(kind, Some("Dense" | "Pooling")) {
                continue;
            }
            let Some(path) = module["path"]
                .as_str()
                .filter(|p| crate::select::is_safe_relative_path(p))
            else {
                report
                    .problems
                    .push("missing or unsafe sentence-transformers module path".into());
                continue;
            };
            let component = root.join(path);
            if !component.join("config.json").is_file() {
                report
                    .problems
                    .push(format!("{path}/config.json is missing"));
            }
            if kind == Some("Dense") {
                let file = component.join("model.safetensors");
                match summarize_shard(&file, &["linear.weight"]) {
                    Ok(summary) => {
                        report.safetensors.get_or_insert_default().merge(&summary);
                        report.weight_bytes = report
                            .weight_bytes
                            .saturating_add(size_of(&file).unwrap_or(0));
                        report.weight_files.push(file);
                    }
                    Err(err) => report
                        .problems
                        .push(format!("{path}/model.safetensors: {err}")),
                }
            }
        }
    }
    report
}

/// File names directly in `dir`, files and symlinks alike, sorted. Hidden
/// files are left out: exFAT and network volumes grow an AppleDouble stub
/// (`._model.safetensors`) beside every file, and Finder leaves `.DS_Store`.
fn top_level_files(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .filter(|e| !e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| !name.starts_with('.'))
        .collect();
    names.sort();
    Ok(names)
}

/// The size of `path`, following links; `None` when it is missing or dangling.
fn size_of(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len())
}

fn verify_diffusers_bundle(dir: &Path, top_names: &[String], report: &mut ModelDirReport) {
    match std::fs::read(dir.join("model_index.json")) {
        Ok(bytes) => {
            if serde_json::from_slice::<serde_json::Value>(&bytes).is_err() {
                report
                    .problems
                    .push("model_index.json is not valid JSON".into());
            }
        }
        Err(e) => {
            report
                .problems
                .push(format!("cannot read model_index.json: {e}"));
        }
    }

    let mut found_gguf = false;
    let mut found_safetensors = false;

    let has_top_gguf = top_names
        .iter()
        .any(|n| n.ends_with(".gguf") && !n.starts_with("mmproj"));
    if has_top_gguf {
        check_gguf(dir, top_names, report);
        found_gguf = true;
    }
    if top_names
        .iter()
        .any(|n| n.ends_with(".safetensors") || n.ends_with(".safetensors.index.json"))
    {
        check_safetensors(dir, top_names, report);
        found_safetensors = true;
    }

    let mut subdirs: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            .filter(|e| e.file_name().to_str().is_some_and(|s| !s.starts_with('.')))
            .map(|e| e.path())
            .collect(),
        Err(e) => {
            report
                .problems
                .push(format!("cannot list {}: {e}", dir.display()));
            return;
        }
    };
    subdirs.sort();

    for sub in subdirs {
        let Ok(sub_names) = top_level_files(&sub) else {
            continue;
        };
        let sub_has_st = sub_names.iter().any(|n| n.ends_with(".safetensors"));
        let sub_has_idx = sub_names
            .iter()
            .any(|n| n.ends_with(".safetensors.index.json"));
        let sub_has_gguf = sub_names
            .iter()
            .any(|n| n.ends_with(".gguf") && !n.starts_with("mmproj"));

        if sub_has_st || sub_has_idx {
            let mut sub_report = ModelDirReport::default();
            check_safetensors(&sub, &sub_names, &mut sub_report);
            report.weight_files.extend(sub_report.weight_files);
            report.weight_bytes += sub_report.weight_bytes;
            if let Some(summary) = sub_report.safetensors {
                report
                    .safetensors
                    .get_or_insert_with(SafetensorsSummary::default)
                    .merge(&summary);
            }
            let dir_name = sub
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("component");
            for prob in sub_report.problems {
                report.problems.push(format!("{dir_name}: {prob}"));
            }
            found_safetensors = true;
        }
        if sub_has_gguf {
            let mut sub_report = ModelDirReport::default();
            check_gguf(&sub, &sub_names, &mut sub_report);
            report.weight_files.extend(sub_report.weight_files);
            report.weight_bytes += sub_report.weight_bytes;
            let dir_name = sub
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("component");
            for prob in sub_report.problems {
                report.problems.push(format!("{dir_name}: {prob}"));
            }
            found_gguf = true;
        }
        let cfg_path = sub.join("config.json");
        if cfg_path.is_file()
            && let Ok(bytes) = std::fs::read(&cfg_path)
            && serde_json::from_slice::<serde_json::Value>(&bytes).is_err()
        {
            let dir_name = sub
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("component");
            report
                .problems
                .push(format!("{dir_name}/config.json is not valid JSON"));
        }
    }

    if report.weight_files.is_empty() && report.problems.is_empty() {
        report
            .problems
            .push("no model weights (.safetensors or .gguf) in Diffusers bundle".into());
    }
    report.format = if found_gguf {
        Some(WeightFormat::Gguf)
    } else if found_safetensors {
        Some(WeightFormat::Safetensors)
    } else {
        None
    };
}

fn is_ace_music_bundle(dir: &Path) -> bool {
    dir.join("dit").join("weights.safetensors").is_file()
        && dir.join("decoder").join("weights.safetensors").is_file()
        && dir.join("config.json").is_file()
}

fn verify_ace_music_bundle(dir: &Path, report: &mut ModelDirReport) {
    match std::fs::read(dir.join("config.json")) {
        Ok(bytes) => {
            if serde_json::from_slice::<serde_json::Value>(&bytes).is_err() {
                report.problems.push("config.json is not valid JSON".into());
            }
        }
        Err(e) => {
            report
                .problems
                .push(format!("cannot read config.json: {e}"));
        }
    }

    let mut check_component = |sub: &Path, label: &str| {
        let Ok(sub_names) = top_level_files(sub) else {
            report
                .problems
                .push(format!("{label}: directory is missing"));
            return;
        };
        let mut sub_report = ModelDirReport::default();
        check_safetensors(sub, &sub_names, &mut sub_report);
        report.weight_files.extend(sub_report.weight_files);
        report.weight_bytes += sub_report.weight_bytes;
        if let Some(summary) = sub_report.safetensors {
            report
                .safetensors
                .get_or_insert_with(SafetensorsSummary::default)
                .merge(&summary);
        }
        for prob in sub_report.problems {
            report.problems.push(format!("{label}: {prob}"));
        }
        let cfg = sub.join("config.json");
        if cfg.is_file()
            && let Ok(bytes) = std::fs::read(&cfg)
            && serde_json::from_slice::<serde_json::Value>(&bytes).is_err()
        {
            report
                .problems
                .push(format!("{label}/config.json is not valid JSON"));
        }
    };

    check_component(&dir.join("dit"), "dit");
    check_component(&dir.join("decoder"), "decoder");
    if dir.join("drafter").is_dir() {
        check_component(&dir.join("drafter"), "drafter");
    }

    let mut found_lm = false;
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut lm_dirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n == "lm" || n.starts_with("lm-"))
            })
            .map(|e| e.path())
            .collect();
        lm_dirs.sort();
        for lm in lm_dirs {
            let label = lm
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("lm")
                .to_owned();
            if lm.join("model.safetensors").is_file() {
                found_lm = true;
                check_component(&lm, &label);
                if lm.join("loop").is_dir() {
                    check_component(&lm.join("loop"), &format!("{label}/loop"));
                }
            }
        }
    }
    if !found_lm {
        report
            .problems
            .push("no LM component directory (lm-mlx-4bit, lm-mlx-8bit, or lm)".into());
    }
    if !report.weight_files.is_empty() {
        report.format = Some(WeightFormat::Safetensors);
    }
}

fn check_safetensors(dir: &Path, names: &[String], report: &mut ModelDirReport) {
    report.format = Some(WeightFormat::Safetensors);
    let index_name = names
        .iter()
        .find(|n| *n == "model.safetensors.index.json")
        .or_else(|| {
            names
                .iter()
                .find(|n| *n == "diffusion_pytorch_model.safetensors.index.json")
        })
        .or_else(|| {
            names
                .iter()
                .find(|n| n.ends_with(".safetensors.index.json"))
        });
    let index = if let Some(name) = index_name {
        match ShardIndex::read(&dir.join(name)) {
            Ok(index) if !index.weight_map.is_empty() => Some(index),
            Ok(_) => {
                report
                    .problems
                    .push(format!("{name}: weight index names no shards"));
                return;
            }
            Err(e) => {
                report.problems.push(format!("{name}: {e}"));
                return;
            }
        }
    } else {
        None
    };

    // Group once so verification remains linear in the number of tensor
    // names apart from ordering shards for deterministic reporting.
    let mut files: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    if let Some(index) = &index {
        for (tensor, shard) in &index.weight_map {
            files.entry(shard).or_default().push(tensor);
        }
    } else {
        for name in names.iter().filter(|n| n.ends_with(".safetensors")) {
            files.entry(name).or_default();
        }
    }
    let mut total = SafetensorsSummary::default();
    for (name, required) in files {
        let path = dir.join(name);
        let Some(size) = size_of(&path) else {
            report.problems.push(format!("shard {name} is missing"));
            continue;
        };
        report.weight_files.push(path.clone());
        report.weight_bytes += size;
        match summarize_shard(&path, &required) {
            Ok(summary) if summary.tensors == 0 => {
                report.problems.push(format!("{name} contains no tensors"))
            }
            Ok(summary) => total.merge(&summary),
            Err(e) => report.problems.push(e.to_string()),
        }
    }
    report.safetensors = Some(total);
}

fn check_gguf(dir: &Path, names: &[String], report: &mut ModelDirReport) {
    report.format = Some(WeightFormat::Gguf);
    // Open each model once: a split set opens from any of its shards.
    let mut opened_sets = HashSet::new();
    for name in names
        .iter()
        .filter(|n| n.ends_with(".gguf") && !n.starts_with("mmproj"))
    {
        let path = dir.join(name);
        let entry = pmetal_gguf::first_shard_path(&path).unwrap_or(path.clone());
        if !opened_sets.insert(entry.clone()) {
            continue;
        }
        match pmetal_gguf::GgufModel::open(&entry) {
            Ok(model) => {
                for shard in model.shard_paths() {
                    report.weight_bytes += size_of(shard).unwrap_or(0);
                    report.weight_files.push(shard.to_path_buf());
                }
            }
            Err(e) => report.problems.push(format!("{name}: {e}")),
        }
    }
}

fn check_pytorch(dir: &Path, names: &[String], report: &mut ModelDirReport) {
    report.format = Some(WeightFormat::PyTorch);
    let index_name = "pytorch_model.bin.index.json";
    let mut files: Vec<String> = names
        .iter()
        .filter(|n| n.ends_with(".bin") && n.starts_with("pytorch_model"))
        .cloned()
        .collect();
    if names.iter().any(|n| n == index_name) {
        match std::fs::read(dir.join(index_name))
            .map_err(|e| e.to_string())
            .and_then(|b| shards_in_index(&b).map_err(|e| e.to_string()))
        {
            Ok(shards) => files = shards,
            Err(e) => report.problems.push(format!("{index_name}: {e}")),
        }
    }
    for name in files {
        let path = dir.join(&name);
        match size_of(&path) {
            Some(0) => report.problems.push(format!("shard {name} is empty")),
            Some(size) => {
                report.weight_bytes += size;
                report.weight_files.push(path);
            }
            None => report.problems.push(format!("shard {name} is missing")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::write_test_safetensors;

    fn model_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        dir
    }

    fn write_index(dir: &Path, shards: &[&str]) {
        let map: serde_json::Map<_, _> = shards
            .iter()
            .enumerate()
            .map(|(i, s)| (format!("t{i}"), serde_json::json!(s)))
            .collect();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": map }).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn a_complete_single_file_model_passes() {
        let dir = model_dir();
        write_test_safetensors(
            &dir.path().join("model.safetensors"),
            &[("w", "BF16", &[8, 8])],
        );
        let report = verify_model_dir(dir.path());
        assert!(report.is_complete(), "{:?}", report.problems);
        assert_eq!(report.format, Some(WeightFormat::Safetensors));
        assert_eq!(report.safetensors.unwrap().data_bytes(), 128);
    }

    #[test]
    fn nested_transformer_and_projection_must_both_be_complete() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        for path in ["0_Transformer", "1_Pooling", "2_Dense"] {
            std::fs::create_dir(dir.join(path)).unwrap();
            std::fs::write(dir.join(path).join("config.json"), "{}").unwrap();
        }
        std::fs::write(dir.join("modules.json"),r#"[{"type":"Transformer","path":"0_Transformer"},{"type":"Pooling","path":"1_Pooling"},{"type":"Dense","path":"2_Dense"}]"#).unwrap();
        write_test_safetensors(
            &dir.join("0_Transformer/model.safetensors"),
            &[("w", "F32", &[4, 4])],
        );
        assert!(!verify_model_dir(dir).is_complete());
        write_test_safetensors(
            &dir.join("2_Dense/model.safetensors"),
            &[("linear.weight", "F32", &[2, 4])],
        );
        let report = verify_model_dir(dir);
        assert!(report.is_loadable_language_model(), "{report:?}");
        assert_eq!(report.weight_files.len(), 2);
        assert_eq!(report.safetensors.unwrap().data_bytes(), 96);
    }

    #[test]
    fn a_config_with_no_weights_is_not_a_model() {
        let dir = model_dir();
        let report = verify_model_dir(dir.path());
        assert!(!report.is_complete());
        assert!(
            report.problems[0].contains("no model weights"),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn a_missing_shard_is_named() {
        let dir = model_dir();
        write_index(dir.path(), &["s1.safetensors", "s2.safetensors"]);
        write_test_safetensors(&dir.path().join("s1.safetensors"), &[("t0", "F16", &[4])]);
        let report = verify_model_dir(dir.path());
        assert!(
            report.problems.iter().any(|p| p.contains("s2.safetensors")),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn a_dangling_cache_link_counts_as_missing() {
        let dir = model_dir();
        write_index(dir.path(), &["s1.safetensors"]);
        std::os::unix::fs::symlink(
            dir.path().join("../no-such-blob"),
            dir.path().join("s1.safetensors"),
        )
        .unwrap();
        let report = verify_model_dir(dir.path());
        assert!(!report.is_complete());
    }

    #[test]
    fn standalone_weights_must_exist_and_have_content() {
        for name in ["model.safetensors", "pytorch_model.bin"] {
            let dir = model_dir();
            let blob = dir.path().join("blob");
            std::os::unix::fs::symlink(&blob, dir.path().join(name)).unwrap();
            assert!(!verify_model_dir(dir.path()).is_complete());
            std::fs::write(&blob, []).unwrap();
            assert!(!verify_model_dir(dir.path()).is_complete());
            write_test_safetensors(&blob, &[]);
            if name.ends_with(".safetensors") {
                assert!(!verify_model_dir(dir.path()).is_complete());
            }
        }
    }

    #[test]
    fn nested_shards_must_hold_the_tensors_the_index_promises() {
        let dir = model_dir();
        let root = dir.path();
        std::fs::create_dir(root.join("weights")).unwrap();
        write_index(root, &["weights/a.safetensors", "weights/b.safetensors"]);
        for (name, tensor) in [("a", "t0"), ("b", "t1")] {
            write_test_safetensors(
                &root.join(format!("weights/{name}.safetensors")),
                &[(tensor, "F16", &[4])],
            );
        }
        assert!(verify_model_dir(root).is_complete());
        write_index(root, &["weights/b.safetensors", "weights/a.safetensors"]);
        let report = verify_model_dir(root);
        assert!(
            report
                .problems
                .iter()
                .any(|e| e.contains("missing indexed tensor"))
        );
    }

    #[test]
    fn a_shard_cut_short_is_caught_by_its_header() {
        let dir = model_dir();
        write_index(dir.path(), &["s1.safetensors"]);
        let shard = dir.path().join("s1.safetensors");
        write_test_safetensors(&shard, &[("w", "F32", &[256])]);
        let bytes = std::fs::read(&shard).unwrap();
        std::fs::write(&shard, &bytes[..bytes.len() - 100]).unwrap();
        let report = verify_model_dir(dir.path());
        assert!(
            report.problems.iter().any(|p| p.contains("cut short")),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn appledouble_and_finder_files_are_not_weights() {
        // exFAT and network volumes grow a `._name` stub beside every file.
        let dir = model_dir();
        write_test_safetensors(&dir.path().join("model.safetensors"), &[("w", "F16", &[4])]);
        std::fs::write(dir.path().join("._model.safetensors"), [0u8; 4096]).unwrap();
        std::fs::write(dir.path().join("._config.json"), [0u8; 4096]).unwrap();
        std::fs::write(dir.path().join(".DS_Store"), b"x").unwrap();
        let report = verify_model_dir(dir.path());
        assert!(report.is_complete(), "{:?}", report.problems);
        assert_eq!(report.weight_files.len(), 1);
    }

    #[test]
    fn a_second_layout_beside_an_index_is_not_the_models_problem() {
        let dir = model_dir();
        write_index(dir.path(), &["s1.safetensors"]);
        write_test_safetensors(&dir.path().join("s1.safetensors"), &[("t0", "F16", &[4])]);
        std::fs::write(dir.path().join("consolidated.safetensors"), b"junk").unwrap();
        assert!(verify_model_dir(dir.path()).is_complete());
    }

    #[test]
    fn a_missing_config_is_a_warning_and_gguf_needs_none() {
        let dir = tempfile::tempdir().unwrap();
        write_test_safetensors(&dir.path().join("model.safetensors"), &[("w", "F16", &[4])]);
        let report = verify_model_dir(dir.path());
        // Complete weights, but not something a language-model loader can open.
        assert!(report.is_complete());
        assert!(report.warnings.iter().any(|p| p.contains("config.json")));
        assert!(!report.is_loadable_language_model());

        let gguf = tempfile::tempdir().unwrap();
        write_gguf(gguf.path(), "m.gguf", None, &["a"]);
        let report = verify_model_dir(gguf.path());
        assert!(report.warnings.is_empty());
        assert!(report.is_loadable_language_model());
    }

    #[test]
    fn a_config_that_is_not_json_is_a_problem() {
        let dir = model_dir();
        write_test_safetensors(&dir.path().join("model.safetensors"), &[("w", "F16", &[4])]);
        std::fs::write(dir.path().join("config.json"), "not json").unwrap();
        let report = verify_model_dir(dir.path());
        assert!(report.problems.iter().any(|p| p.contains("config.json")));
    }

    #[test]
    fn a_missing_directory_is_reported() {
        let report = verify_model_dir(Path::new("/definitely/not/here"));
        assert!(!report.is_complete());
    }

    fn write_gguf(dir: &Path, name: &str, split: Option<(u16, u16, i32)>, tensors: &[&str]) {
        use pmetal_gguf::{GgufBuilder, MetadataValue};
        let mut builder = GgufBuilder::with_model("llama", "m");
        if let Some((no, count, total)) = split {
            builder.add_metadata("split.no", MetadataValue::Uint16(no));
            builder.add_metadata("split.count", MetadataValue::Uint16(count));
            builder.add_metadata("split.tensors.count", MetadataValue::Int32(total));
        }
        for name in tensors {
            builder.add_f32_tensor(*name, vec![4], vec![1.0; 4]);
        }
        std::fs::write(dir.join(name), builder.build_to_bytes().unwrap()).unwrap();
    }

    #[test]
    fn a_single_gguf_needs_no_config() {
        let dir = tempfile::tempdir().unwrap();
        write_gguf(dir.path(), "m-Q4_K_M.gguf", None, &["a"]);
        let report = verify_model_dir(dir.path());
        assert!(report.is_complete(), "{:?}", report.problems);
        assert_eq!(report.format, Some(WeightFormat::Gguf));
        assert_eq!(report.weight_files.len(), 1);
        assert!(report.weight_bytes > 0);
    }

    #[test]
    fn a_split_gguf_is_checked_as_one_model() {
        let dir = tempfile::tempdir().unwrap();
        write_gguf(dir.path(), "m-00001-of-00002.gguf", Some((0, 2, 2)), &["a"]);
        write_gguf(dir.path(), "m-00002-of-00002.gguf", Some((1, 2, 2)), &["b"]);
        let report = verify_model_dir(dir.path());
        assert!(report.is_complete(), "{:?}", report.problems);
        assert_eq!(report.weight_files.len(), 2);
    }

    #[test]
    fn a_split_gguf_missing_a_shard_is_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_gguf(dir.path(), "m-00001-of-00002.gguf", Some((0, 2, 2)), &["a"]);
        let report = verify_model_dir(dir.path());
        assert!(!report.is_complete());
        assert!(
            report.problems.iter().any(|p| p.contains("missing")),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn a_gguf_cut_short_is_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_gguf(dir.path(), "m.gguf", None, &["a", "b", "c"]);
        let path = dir.path().join("m.gguf");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 20]).unwrap();
        assert!(!verify_model_dir(dir.path()).is_complete());
    }

    #[test]
    fn pytorch_shards_are_checked_against_their_index() {
        let dir = model_dir();
        std::fs::write(dir.path().join("pytorch_model-00001-of-00002.bin"), b"x").unwrap();
        std::fs::write(
            dir.path().join("pytorch_model.bin.index.json"),
            r#"{"weight_map":{"a":"pytorch_model-00001-of-00002.bin","b":"pytorch_model-00002-of-00002.bin"}}"#,
        )
        .unwrap();
        let report = verify_model_dir(dir.path());
        assert_eq!(report.format, Some(WeightFormat::PyTorch));
        assert!(
            report.problems.iter().any(|p| p.contains("00002-of-00002")),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn diffusers_safetensors_and_hybrid_gguf_bundles_verify_complete() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("model_index.json"),
            r#"{"_class_name":"KandinskyImageSRPipeline"}"#,
        )
        .unwrap();
        let tx = root.join("transformer");
        let vae = root.join("vae");
        std::fs::create_dir_all(&tx).unwrap();
        std::fs::create_dir_all(&vae).unwrap();
        std::fs::write(tx.join("config.json"), r#"{"model_dim":16}"#).unwrap();
        std::fs::write(vae.join("config.json"), r#"{"in_channels":3}"#).unwrap();
        write_test_safetensors(
            &tx.join("diffusion_pytorch_model.safetensors"),
            &[("w", "BF16", &[4, 4])],
        );
        write_test_safetensors(
            &vae.join("diffusion_pytorch_model.safetensors"),
            &[("v", "BF16", &[4, 4])],
        );

        let report = verify_model_dir(root);
        assert!(report.is_complete(), "{:?}", report.problems);
        assert!(report.is_loadable_language_model());
        assert_eq!(report.format, Some(WeightFormat::Safetensors));
        assert_eq!(report.weight_files.len(), 2);

        // Hybrid Diffusers + root GGUF bundle (e.g. Kandinsky-ImageSR-2.0-GGUF):
        let hybrid = tempfile::tempdir().unwrap();
        let hroot = hybrid.path();
        std::fs::write(
            hroot.join("model_index.json"),
            r#"{"_class_name":"KandinskyImageSRPipeline"}"#,
        )
        .unwrap();
        let htx = hroot.join("transformer");
        let hvae = hroot.join("vae");
        std::fs::create_dir_all(&htx).unwrap();
        std::fs::create_dir_all(&hvae).unwrap();
        std::fs::write(htx.join("config.json"), r#"{"model_dim":16}"#).unwrap();
        std::fs::write(hvae.join("config.json"), r#"{"in_channels":3}"#).unwrap();
        write_gguf(hroot, "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf", None, &["a"]);
        write_test_safetensors(
            &hvae.join("diffusion_pytorch_model.safetensors"),
            &[("v", "BF16", &[4, 4])],
        );

        let hreport = verify_model_dir(hroot);
        assert!(hreport.is_complete(), "{:?}", hreport.problems);
        assert!(hreport.is_loadable_language_model());
        assert_eq!(hreport.format, Some(WeightFormat::Gguf));
        assert_eq!(hreport.weight_files.len(), 2);

        // Incomplete indexed Diffusers component fails verification.
        std::fs::remove_file(tx.join("diffusion_pytorch_model.safetensors")).unwrap();
        std::fs::write(
            tx.join("diffusion_pytorch_model.safetensors.index.json"),
            r#"{"weight_map":{"a":"diffusion_pytorch_model-00001-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let bad = verify_model_dir(root);
        assert!(!bad.is_complete());
        assert!(
            bad.problems.iter().any(|p| p.contains("missing")),
            "{:?}",
            bad.problems
        );
    }
}
