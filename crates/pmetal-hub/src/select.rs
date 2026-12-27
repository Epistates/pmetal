//! Deciding which files of a repository a download needs.
//!
//! A model repository lists far more than one needs to run it: weights in
//! several formats, several quantizations of the same weights, a second copy
//! of the weights in another layout, ONNX exports, sample images. This module
//! turns the file listing (names and sizes, nothing else) into the exact set
//! to fetch. It does no I/O, so every rule has a unit test.

use std::collections::HashMap;

use pmetal_core::{PMetalError, Result};

use crate::select_plan::SelectPlanError;

pub use crate::select_plan::{
    GgufVariant, ModelPlan, RepoFile, SelectedWeights, WeightFormat, gguf_quant_label,
    gguf_variants, index_files_to_read, is_ace_music_repo, is_safe_relative_path,
};

impl From<SelectPlanError> for PMetalError {
    fn from(err: SelectPlanError) -> Self {
        PMetalError::Hub(err.to_string())
    }
}

/// The shard file names a safetensors/PyTorch `*.index.json` refers to, each
/// once, in name order. `Err` if the JSON is not an index, names no shard, or
/// names a path that leaves the model directory.
pub fn shards_in_index(json: &[u8]) -> Result<Vec<String>> {
    let index = pmetal_core::safetensors_index::ShardIndex::parse(json)
        .map_err(|e| PMetalError::Hub(e.to_string()))?;
    let shards: Vec<String> = index.shards().into_iter().map(str::to_owned).collect();
    if shards.is_empty() {
        return Err(PMetalError::Hub("weight index names no shards".into()));
    }
    Ok(shards)
}

/// Choose the files of a model download.
///
/// `files` is the repository listing; `indexes` maps the path of each
/// `*.index.json` returned by [`index_files_to_read`] to the shard names it
/// lists (from [`shards_in_index`]). `gguf_quant` picks a GGUF quantization by
/// label (case-insensitive); `None` picks the best general-purpose one.
pub fn plan_model(
    files: &[RepoFile],
    indexes: &HashMap<String, Vec<String>>,
    format: WeightFormat,
    gguf_quant: Option<&str>,
) -> Result<ModelPlan> {
    crate::select_plan::plan_model(files, indexes, format, gguf_quant).map_err(Into::into)
}

/// Choose the LM directory in an ACE-Music repository, preferring Apple
/// Silicon MLX-quantized weights (`lm-mlx-4bit`, `lm-mlx-8bit`) then `lm`.
pub fn pick_ace_music_lm_dir(files: &[RepoFile], preferred: Option<&str>) -> Result<String> {
    crate::select_plan::pick_ace_music_lm_dir(files, preferred).map_err(Into::into)
}

/// Plan the minimal file set for an ACE-Music bundle: top-level metadata,
/// `dit/`, `decoder/`, optional `drafter/`, and one chosen `lm` component
/// (including its `loop/` weights).
pub fn plan_ace_music_model(
    files: &[RepoFile],
    preferred_lm_dir: Option<&str>,
    include_drafter: bool,
) -> Result<ModelPlan> {
    crate::select_plan::plan_ace_music_model(files, preferred_lm_dir, include_drafter)
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(path: &str, size: u64) -> RepoFile {
        RepoFile::new(path, size)
    }

    fn paths(plan: &ModelPlan) -> Vec<&str> {
        plan.files.iter().map(|f| f.path.as_str()).collect()
    }

    const AUX: [&str; 3] = ["config.json", "tokenizer.json", "README.md"];

    fn aux() -> Vec<RepoFile> {
        AUX.iter().map(|p| f(p, 100)).collect()
    }

    /// A sentence-transformers repository (all-MiniLM-L6-v2's layout): the
    /// files that say how the encoder is pooled and normalized come with it, and
    /// the alternative exports do not.
    #[test]
    fn a_sentence_transformers_model_comes_with_its_pipeline_files() {
        let files = [
            ("1_Pooling/config.json", 190),
            ("2_Normalize/.gitkeep", 0),
            ("config.json", 612),
            ("config_sentence_transformers.json", 116),
            ("data_config.json", 39_500),
            ("model.safetensors", 90_868_376),
            ("modules.json", 349),
            ("onnx/model.onnx", 90_405_214),
            ("openvino/openvino_model.xml", 211_000),
            ("pytorch_model.bin", 90_888_945),
            ("sentence_bert_config.json", 53),
            ("special_tokens_map.json", 112),
            ("tokenizer.json", 466_247),
            ("tokenizer_config.json", 350),
            ("vocab.txt", 231_508),
        ]
        .map(|(path, size)| f(path, size));
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        let got = paths(&plan);
        for needed in [
            "modules.json",
            "1_Pooling/config.json",
            "sentence_bert_config.json",
            "config_sentence_transformers.json",
            "model.safetensors",
            "tokenizer.json",
        ] {
            assert!(got.contains(&needed), "{needed} is not fetched: {got:?}");
        }
        assert!(!got.contains(&"onnx/model.onnx") && !got.contains(&"pytorch_model.bin"));
    }

    #[test]
    fn single_file_safetensors_takes_the_weights_and_the_configs() {
        let mut files = aux();
        files.push(f("model.safetensors", 1000));
        files.push(f(".gitattributes", 5));
        files.push(f("pytorch_model.bin", 1000));
        files.push(f("onnx/model.onnx", 1000));
        files.push(f("assets/logo.png", 10));
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        assert_eq!(plan.weights, SelectedWeights::Safetensors);
        assert_eq!(
            paths(&plan),
            [
                "README.md",
                "config.json",
                "model.safetensors",
                "tokenizer.json"
            ]
        );
    }

    #[test]
    fn an_index_names_the_shards_and_a_second_layout_is_left_behind() {
        let mut files = aux();
        files.extend([
            f("model.safetensors.index.json", 50),
            f("model-00001-of-00002.safetensors", 1000),
            f("model-00002-of-00002.safetensors", 1000),
            f("consolidated.safetensors", 2000),
        ]);
        let indexes = HashMap::from([(
            "model.safetensors.index.json".to_owned(),
            vec![
                "model-00001-of-00002.safetensors".to_owned(),
                "model-00002-of-00002.safetensors".to_owned(),
            ],
        )]);
        let plan = plan_model(&files, &indexes, WeightFormat::Auto, None).unwrap();
        assert!(!paths(&plan).contains(&"consolidated.safetensors"));
        assert!(paths(&plan).contains(&"model-00002-of-00002.safetensors"));
        assert!(paths(&plan).contains(&"model.safetensors.index.json"));
        assert_eq!(plan.weight_files().count(), 2);
    }

    #[test]
    fn an_index_naming_a_missing_shard_is_an_error() {
        let files = vec![
            f("model.safetensors.index.json", 50),
            f("model-00001-of-00002.safetensors", 1000),
        ];
        let indexes = HashMap::from([(
            "model.safetensors.index.json".to_owned(),
            vec![
                "model-00001-of-00002.safetensors".to_owned(),
                "model-00002-of-00002.safetensors".to_owned(),
            ],
        )]);
        let err = plan_model(&files, &indexes, WeightFormat::Auto, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("model-00002-of-00002.safetensors"), "{err}");
    }

    #[test]
    fn indexes_apply_per_directory() {
        let files = vec![
            f("text/model.safetensors.index.json", 50),
            f("text/model-00001-of-00001.safetensors", 1000),
            f("text/stray.safetensors", 1000),
            f("vision/model.safetensors", 500),
        ];
        let indexes = HashMap::from([(
            "text/model.safetensors.index.json".to_owned(),
            vec!["model-00001-of-00001.safetensors".to_owned()],
        )]);
        let plan = plan_model(&files, &indexes, WeightFormat::Auto, None).unwrap();
        assert_eq!(
            paths(&plan),
            [
                "text/model-00001-of-00001.safetensors",
                "text/model.safetensors.index.json",
                "vision/model.safetensors",
            ]
        );
    }

    #[test]
    fn a_gguf_only_repository_gets_one_quantization_by_preference() {
        let mut files = aux();
        files.extend([
            f("m-Q8_0.gguf", 800),
            f("m-Q4_K_M.gguf", 400),
            f("m-Q2_K.gguf", 200),
            f("mmproj-F16.gguf", 50),
        ]);
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        assert_eq!(
            plan.weights,
            SelectedWeights::Gguf {
                quant: "Q4_K_M".into()
            }
        );
        assert!(paths(&plan).contains(&"m-Q4_K_M.gguf"));
        assert!(!paths(&plan).contains(&"m-Q8_0.gguf"));
        assert!(!paths(&plan).contains(&"mmproj-F16.gguf"));
    }

    #[test]
    fn a_named_quantization_is_matched_case_insensitively() {
        let files = vec![f("m-Q8_0.gguf", 800), f("m-Q4_K_M.gguf", 400)];
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Gguf, Some("q8_0")).unwrap();
        assert_eq!(paths(&plan), ["m-Q8_0.gguf"]);
    }

    #[test]
    fn an_unavailable_quantization_lists_what_exists() {
        let files = vec![f("m-Q8_0.gguf", 800), f("m-Q4_K_M.gguf", 400)];
        let err = plan_model(&files, &HashMap::new(), WeightFormat::Gguf, Some("Q2_K"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Q2_K") && err.contains("Q4_K_M") && err.contains("Q8_0"),
            "{err}"
        );
    }

    #[test]
    fn a_split_gguf_comes_whole_and_counts_once() {
        let files = vec![
            f("m-Q4_K_M-00001-of-00003.gguf", 300),
            f("m-Q4_K_M-00002-of-00003.gguf", 300),
            f("m-Q4_K_M-00003-of-00003.gguf", 100),
            f("m-Q8_0.gguf", 900),
        ];
        let variants = gguf_variants(&files);
        assert_eq!(variants.len(), 2);
        let q4 = variants.iter().find(|v| v.quant == "Q4_K_M").unwrap();
        assert_eq!(q4.files.len(), 3);
        assert_eq!(q4.total_bytes(), 700);
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        assert_eq!(plan.weight_files().count(), 3);
    }

    #[test]
    fn a_split_gguf_with_a_shard_missing_is_not_offered() {
        let files = vec![
            f("m-Q4_K_M-00001-of-00003.gguf", 300),
            f("m-Q4_K_M-00003-of-00003.gguf", 100),
            f("m-Q8_0.gguf", 900),
        ];
        let variants = gguf_variants(&files);
        assert_eq!(variants.len(), 1);
        assert_eq!(variants[0].quant, "Q8_0");
    }

    #[test]
    fn quantizations_sorted_into_directories_are_labelled_by_directory() {
        let files = vec![
            f("Q4_K_M/model-00001-of-00002.gguf", 100),
            f("Q4_K_M/model-00002-of-00002.gguf", 100),
            f("BF16/model.gguf", 900),
        ];
        let labels: Vec<_> = gguf_variants(&files).into_iter().map(|v| v.quant).collect();
        assert_eq!(labels, ["Q4_K_M", "BF16"]);
    }

    #[test]
    fn quant_labels_are_read_from_real_file_names() {
        for (name, label) in [
            ("Qwen3-0.6B-Q4_K_M.gguf", Some("Q4_K_M")),
            ("Qwen3-0.6B-UD-Q4_K_XL.gguf", Some("Q4_K_XL")),
            ("gemma-3-1b-it-IQ4_XS.gguf", Some("IQ4_XS")),
            ("Qwen3-0.6B-BF16.gguf", Some("BF16")),
            ("llama-2-7b.Q5_K_S.gguf", Some("Q5_K_S")),
            ("model-f16.gguf", Some("F16")),
            ("Meta-Llama-3-8B.gguf", None),
            // "Q" in a model's own name is not a quantization.
            ("Qwen2.5-7B.gguf", None),
        ] {
            assert_eq!(gguf_quant_label(name).as_deref(), label, "{name}");
        }
    }

    #[test]
    fn pickles_are_the_last_resort_and_training_state_is_not_weights() {
        let mut files = aux();
        files.push(f("pytorch_model.bin", 1000));
        files.push(f("training_args.bin", 10));
        for format in [WeightFormat::Auto, WeightFormat::PyTorch] {
            let plan = plan_model(&files, &HashMap::new(), format, None).unwrap();
            assert_eq!(plan.weights, SelectedWeights::PyTorch);
            assert!(paths(&plan).contains(&"pytorch_model.bin"));
            assert!(!paths(&plan).contains(&"training_args.bin"));
        }
        // With safetensors beside them, the pickles are skipped.
        files.push(f("model.safetensors", 900));
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        assert_eq!(plan.weights, SelectedWeights::Safetensors);
        assert!(!paths(&plan).contains(&"pytorch_model.bin"));
    }

    #[test]
    fn a_repository_without_weights_is_an_error() {
        let err = plan_model(&aux(), &HashMap::new(), WeightFormat::Auto, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no model weights"), "{err}");
    }

    #[test]
    fn oversized_unknown_files_are_not_configs() {
        let files = vec![f("model.safetensors", 10), f("blob.dat", 600 * 1024 * 1024)];
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        assert_eq!(paths(&plan), ["model.safetensors"]);
    }

    #[test]
    fn indexes_are_found_and_parsed() {
        let files = vec![
            f("model.safetensors.index.json", 1),
            f("pytorch_model.bin.index.json", 1),
            f("model-00001-of-00001.safetensors", 1),
        ];
        assert_eq!(
            index_files_to_read(&files, WeightFormat::Auto),
            ["model.safetensors.index.json"]
        );
        assert_eq!(
            index_files_to_read(&files, WeightFormat::PyTorch),
            ["pytorch_model.bin.index.json"]
        );
        let shards = shards_in_index(br#"{"weight_map":{"a":"s2","b":"s1","c":"s2"}}"#).unwrap();
        assert_eq!(shards, ["s1", "s2"]);
        assert!(shards_in_index(b"{}").is_err());
        assert!(shards_in_index(b"not json").is_err());
    }

    #[test]
    fn paths_that_leave_the_directory_are_unsafe() {
        for ok in ["model.safetensors", "text/model-00001.safetensors", "a.b/c"] {
            assert!(is_safe_relative_path(ok), "{ok}");
        }
        for bad in [
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "a//b",
            "./a",
            "a/.",
            "a\\b",
            "a\0b",
        ] {
            assert!(!is_safe_relative_path(bad), "{bad:?}");
        }
        let err = shards_in_index(br#"{"weight_map":{"a":"../../victim"}}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("outside"), "{err}");
    }

    #[test]
    fn hybrid_diffusers_gguf_selects_both_gguf_and_component_safetensors() {
        let files = vec![
            f("model_index.json", 400),
            f("transformer/config.json", 700),
            f("vae/config.json", 800),
            f("vae/diffusion_pytorch_model.safetensors", 168_000_000),
            f("Kandinsky-ImageSR-2.0-x1-Q8_0.gguf", 4_200_000_000),
        ];
        for fmt in [WeightFormat::Auto, WeightFormat::Gguf] {
            let plan = plan_model(&files, &HashMap::new(), fmt, None).unwrap();
            assert_eq!(
                plan.weights,
                SelectedWeights::Gguf {
                    quant: "Q8_0".into()
                }
            );
            let chosen = paths(&plan);
            assert!(chosen.contains(&"Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"));
            assert!(chosen.contains(&"vae/diffusion_pytorch_model.safetensors"));
        }
    }

    #[test]
    fn ace_music_repo_picks_mlx_4bit_and_skips_redundant_lm_variants() {
        let files = [
            f("config.json", 1304),
            f("README.md", 12000),
            f("decoder/config.json", 144),
            f("decoder/weights.safetensors", 724_000_000),
            f("dit/config.json", 2580),
            f("dit/weights.safetensors", 5_875_000_000),
            f("dit/tokenizer/tokenizer.json", 12_800_000),
            f("drafter/config.json", 1433),
            f("drafter/model.safetensors", 3_112_000_000),
            f("lm/config.json", 2671),
            f("lm/model.safetensors", 3_896_000_000),
            f("lm/loop/config.json", 105),
            f("lm/loop/weights.safetensors", 8_397_000),
            f("lm-fp8/model.safetensors", 2_526_000_000),
            f("lm-int4/model.safetensors", 1_945_000_000),
            f("lm-mlx-4bit/config.json", 3094),
            f("lm-mlx-4bit/model.safetensors", 1_096_000_000),
            f("lm-mlx-4bit/loop/config.json", 105),
            f("lm-mlx-4bit/loop/weights.safetensors", 8_397_000),
            f("lm-mlx-8bit/config.json", 3094),
            f("lm-mlx-8bit/model.safetensors", 2_070_000_000),
        ];
        assert!(is_ace_music_repo(&files));
        let plan = plan_model(&files, &HashMap::new(), WeightFormat::Auto, None).unwrap();
        let got = paths(&plan);
        assert!(got.contains(&"dit/weights.safetensors"));
        assert!(got.contains(&"dit/tokenizer/tokenizer.json"));
        assert!(got.contains(&"decoder/weights.safetensors"));
        assert!(got.contains(&"drafter/model.safetensors"));
        assert!(got.contains(&"lm-mlx-4bit/model.safetensors"));
        assert!(got.contains(&"lm-mlx-4bit/loop/weights.safetensors"));
        assert!(!got.contains(&"lm/model.safetensors"));
        assert!(!got.contains(&"lm-fp8/model.safetensors"));
        assert!(!got.contains(&"lm-int4/model.safetensors"));
        assert!(!got.contains(&"lm-mlx-8bit/model.safetensors"));

        let plan_8bit = plan_ace_music_model(&files, Some("lm-mlx-8bit"), false).unwrap();
        let got_8bit = paths(&plan_8bit);
        assert!(got_8bit.contains(&"lm-mlx-8bit/model.safetensors"));
        assert!(!got_8bit.contains(&"lm-mlx-4bit/model.safetensors"));
        assert!(!got_8bit.contains(&"drafter/model.safetensors"));
    }
}
