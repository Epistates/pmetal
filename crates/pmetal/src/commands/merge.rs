/// The merge method a name stands for: one of `MergeSpec`'s `method` options
/// (the one list every surface offers), spelled with underscores or hyphens.
fn parse_method(name: &str) -> anyhow::Result<pmetal_merge::MergeMethodConfig> {
    use pmetal_merge::MergeMethodConfig;
    let name = name.trim().to_lowercase().replace('-', "_");
    match name.as_str() {
        // The library's name for it has an inner underscore.
        "multislerp" | "multi_slerp" => Ok(MergeMethodConfig::MultiSlerp),
        _ => serde_json::from_value(serde_json::Value::String(name.clone())).map_err(|_| {
            anyhow::anyhow!(
                "Unknown merge method '{name}'. Valid options: {}",
                merge_method_names().join(", ")
            )
        }),
    }
}

/// The method names `MergeSpec` offers.
fn merge_method_names() -> Vec<&'static str> {
    use pmetal_core::{FieldKind, JobFields};
    pmetal_core::jobs::MergeSpec::field_descriptors()
        .iter()
        .find_map(|d| match d.kind {
            FieldKind::Enum { options } if d.name == "method" => Some(options.to_vec()),
            _ => None,
        })
        .unwrap_or_default()
}

/// Merge models using the pmetal-merge crate, either from a YAML config file
/// (`--config`) or from two CLI models (`--model-a` / `--model-b`).
pub(crate) async fn run_merge_command(spec: pmetal_core::jobs::MergeSpec) -> anyhow::Result<()> {
    use pmetal_merge::{
        MergeConfig, MergeParameters, ModelConfig as MergeModelConfig, ParameterSetting,
        TokenizerConfig, VocabMismatch,
    };

    let parse_vocab_mismatch = |v: &str| -> anyhow::Result<VocabMismatch> {
        match v.trim().to_ascii_lowercase().as_str() {
            "error" => Ok(VocabMismatch::Error),
            "truncate" => Ok(VocabMismatch::Truncate),
            "extend" => Ok(VocabMismatch::Extend),
            other => anyhow::bail!(
                "unknown --vocab-mismatch '{other}'; expected error, truncate, or extend"
            ),
        }
    };

    let config = if let Some(ref config_path) = spec.config {
        println!("PMetal Model Merge (YAML config)");
        println!("================================");
        println!("Config: {config_path}");
        let mut cfg = MergeConfig::from_yaml_file(config_path)
            .map_err(|e| anyhow::anyhow!("failed to load merge config '{config_path}': {e}"))?;
        if !spec.output.trim().is_empty() {
            cfg.output_path = Some(std::path::PathBuf::from(&spec.output));
        }
        if spec.align_moe_experts {
            cfg.align_moe_experts = true;
        }
        if spec.allow_mixed_dtype {
            cfg.allow_mixed_dtype = true;
        }
        if spec.dry_run {
            cfg.dry_run = true;
        }
        if spec.vocab_mismatch != "error" {
            cfg.vocab_mismatch = parse_vocab_mismatch(&spec.vocab_mismatch)?;
        }
        // Resolve HF model IDs in flat `models` and `base_model` if they aren't local dirs.
        for entry in &mut cfg.models {
            if !std::path::Path::new(&entry.model).exists() {
                let resolved = pmetal_hub::resolve_model_path(&entry.model, None, None).await?;
                entry.model = resolved.to_string_lossy().into_owned();
            }
        }
        if let Some(ref mut base_id) = cfg.base_model
            && !std::path::Path::new(base_id.as_str()).exists()
        {
            let resolved = pmetal_hub::resolve_model_path(base_id, None, None).await?;
            *base_id = resolved.to_string_lossy().into_owned();
        }
        if let Some(ref mut slices) = cfg.slices {
            for slice in slices {
                for src in &mut slice.sources {
                    if !std::path::Path::new(&src.model).exists() {
                        let resolved =
                            pmetal_hub::resolve_model_path(&src.model, None, None).await?;
                        src.model = resolved.to_string_lossy().into_owned();
                    }
                }
            }
        }
        if let Some(ref out) = cfg.output_path {
            println!("Output: {}", out.display());
        }
        println!();
        cfg
    } else {
        println!("PMetal Model Merge");
        println!("==================");
        println!("Model A: {}", spec.model_a);
        println!("Model B: {}", spec.model_b);
        println!("Method:  {}", spec.method);
        println!("Output:  {}", spec.output);
        if spec.dry_run {
            println!("Mode:    dry-run (validation only)");
        }
        println!();

        println!("Resolving model A...");
        let path_a = pmetal_hub::resolve_model_path(&spec.model_a, None, None).await?;

        println!("Resolving model B...");
        let path_b = pmetal_hub::resolve_model_path(&spec.model_b, None, None).await?;

        let base_path = if let Some(ref base_id) = spec.base {
            println!("Resolving base model...");
            Some(
                pmetal_hub::resolve_model_path(base_id, None, None)
                    .await?
                    .to_string_lossy()
                    .to_string(),
            )
        } else {
            None
        };

        let merge_method = parse_method(&spec.method)?;
        let global_params = MergeParameters {
            lambda: spec.lambda_scale.map(ParameterSetting::Scalar),
            epsilon: spec.epsilon,
            gamma: spec.gamma,
            tall_lambda: spec.tall_lambda,
            min_tasks: spec.min_tasks,
            seed: spec.seed,
            ..Default::default()
        };

        MergeConfig {
            merge_method,
            models: vec![
                MergeModelConfig {
                    model: path_a.to_string_lossy().to_string(),
                    parameters: MergeParameters {
                        weight: Some(ParameterSetting::Scalar(spec.weight_a)),
                        density: Some(ParameterSetting::Scalar(spec.density)),
                        t: Some(ParameterSetting::Scalar(spec.t)),
                        ..Default::default()
                    },
                },
                MergeModelConfig {
                    model: path_b.to_string_lossy().to_string(),
                    parameters: MergeParameters {
                        weight: Some(ParameterSetting::Scalar(spec.weight_b)),
                        density: Some(ParameterSetting::Scalar(spec.density)),
                        t: Some(ParameterSetting::Scalar(1.0 - spec.t)),
                        ..Default::default()
                    },
                },
            ],
            base_model: base_path,
            output_path: Some(std::path::PathBuf::from(&spec.output)),
            dtype: spec.dtype.clone(),
            parameters: global_params,
            tokenizer: Some(TokenizerConfig {
                source: "first".to_string(),
            }),
            slices: None,
            allow_mixed_dtype: spec.allow_mixed_dtype,
            sanity: pmetal_merge::SanityLevel::default(),
            dry_run: spec.dry_run,
            align_moe_experts: spec.align_moe_experts,
            vocab_mismatch: parse_vocab_mismatch(&spec.vocab_mismatch)?,
            ..Default::default()
        }
    };

    println!("Running merge...");
    let result_path =
        pmetal_merge::run_merge(&config).map_err(|e| anyhow::anyhow!("Merge failed: {}", e))?;

    if config.dry_run {
        println!("\nDry-run passed! No tensors were written.");
    } else {
        println!("\nMerge complete!");
        println!("Output: {}", result_path.display());
        println!("\nNext steps:");
        println!(
            "  pmetal infer -m {} -p \"Your prompt\"",
            result_path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method the spec offers is one the command runs, and the base
    /// model rule the spec checks is the library's own.
    #[test]
    fn every_offered_method_is_a_method_the_command_runs() {
        let names = merge_method_names();
        assert_eq!(names.len(), 16);
        for name in &names {
            let config = parse_method(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            let library_needs_base =
                pmetal_merge::create_merge_method(&config).requires_base_model();
            assert_eq!(
                library_needs_base,
                !pmetal_core::jobs::merge::METHODS_WITHOUT_BASE.contains(name),
                "{name}"
            );
        }
    }

    #[test]
    fn a_method_is_spelled_with_underscores_or_hyphens_and_any_case() {
        for (typed, wanted) in [
            ("dare-ties", "dare_ties"),
            ("Task_Arithmetic", "task_arithmetic"),
            ("multi-slerp", "multislerp"),
            ("ram-plus", "ram_plus"),
        ] {
            let got = parse_method(typed).unwrap();
            assert_eq!(
                format!("{got:?}"),
                format!("{:?}", parse_method(wanted).unwrap()),
                "{typed}"
            );
        }
        let err = parse_method("fisher").unwrap_err().to_string();
        assert!(
            err.contains("Unknown merge method 'fisher'") && err.contains("ram_plus"),
            "{err}"
        );
    }
}
