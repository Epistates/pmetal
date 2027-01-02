//! Canonical preset job recipes shared across CLI, TUI, GUI, and MCP.
//!
//! Each [`JobRecipe`] carries stringified field overrides keyed by the exact
//! Rust field names declared on the corresponding spec in [`crate::jobs`], plus
//! an optional `visible_when` predicate evaluated via
//! [`crate::capabilities::evaluate_visible_when`].

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::capabilities::{ModelProfile, evaluate_visible_when};
use crate::events::JobKind;

/// Reusable preset configuration for a single job kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobRecipe {
    /// Stable kebab-case identifier (unique across all recipes).
    pub id: String,
    /// Target job kind whose spec fields `overrides` populate.
    pub job_kind: JobKind,
    /// Human-readable display name.
    pub name: String,
    /// Concise summary shown in recipe pickers.
    pub description: String,
    /// Optional short badge label (e.g. `"Recommended"`, `"Quality"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub badge: Option<String>,
    /// Free-form filter tags (e.g. `"lora"`, `"low-memory"`, `"rl"`).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional declarative capability predicate evaluated against the active [`ModelProfile`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_when: Option<String>,
    /// Field overrides keyed by spec field name with stringified form values.
    pub overrides: BTreeMap<String, String>,
}

impl JobRecipe {
    fn new(
        id: &str,
        job_kind: JobKind,
        name: &str,
        badge: Option<&str>,
        description: &str,
        tags: &[&str],
        overrides: &[(&str, &str)],
    ) -> Self {
        Self {
            id: id.to_string(),
            job_kind,
            name: name.to_string(),
            description: description.to_string(),
            badge: badge.map(str::to_string),
            tags: tags.iter().map(|t| (*t).to_string()).collect(),
            visible_when: None,
            overrides: overrides
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
        }
    }

    fn when(mut self, expr: &str) -> Self {
        self.visible_when = Some(expr.to_string());
        self
    }
}

/// Every built-in job recipe in canonical display order.
pub fn all_recipes() -> Vec<JobRecipe> {
    vec![
        // -- Train ------------------------------------------------------------
        JobRecipe::new(
            "auto-fit-lora",
            JobKind::Train,
            "Auto-Fit Fast LoRA",
            Some("Recommended"),
            "Automatic batch/sequence sizing with Cut Cross-Entropy and sequence packing.",
            &["lora", "fast", "auto-fit"],
            &[
                ("auto_fit", "true"),
                ("cut_cross_entropy", "true"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("quantization", "none"),
                ("optimizer", "adamw"),
                ("learning_rate", "0.0002"),
                ("epochs", "3"),
                ("no_sequence_packing", "false"),
                ("full_finetune", "false"),
            ],
        ),
        JobRecipe::new(
            "low-vram-qlora",
            JobKind::Train,
            "Low-Memory 4-bit QLoRA",
            Some("70% less VRAM"),
            "NF4 double-quantization with 8-bit AdamW, Cut Cross-Entropy, and checkpointing.",
            &["qlora", "nf4", "low-memory"],
            &[
                ("quantization", "nf4"),
                ("double_quant", "true"),
                ("cut_cross_entropy", "true"),
                ("no_gradient_checkpointing", "false"),
                ("optimizer", "adamw_8bit"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("batch_size", "1"),
                ("gradient_accumulation_steps", "4"),
                ("full_finetune", "false"),
            ],
        ),
        JobRecipe::new(
            "dora-loraplus",
            JobKind::Train,
            "DoRA + LoRA+ Precision",
            Some("Quality"),
            "Weight-decomposed DoRA with rsLoRA scaling and 16x LoRA+ B-matrix learning rate.",
            &["dora", "rslora", "quality"],
            &[
                ("dora", "true"),
                ("rslora", "true"),
                ("loraplus_lr_ratio", "16"),
                ("cut_cross_entropy", "true"),
                ("quantization", "none"),
                ("lora_r", "32"),
                ("lora_alpha", "64"),
                ("optimizer", "adamw"),
                ("full_finetune", "false"),
            ],
        ),
        JobRecipe::new(
            "layer-streamed-lora",
            JobKind::Train,
            "Layer-Streamed LoRA",
            Some("Large Models"),
            "Stream frozen transformer layers from safetensors shards to adapt models larger than GPU memory.",
            &["lora", "streaming", "low-memory"],
            &[
                ("stream_layers", "true"),
                ("cut_cross_entropy", "true"),
                ("no_gradient_checkpointing", "false"),
                ("quantization", "none"),
                ("optimizer", "adamw_8bit"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("batch_size", "1"),
                ("gradient_accumulation_steps", "4"),
                ("full_finetune", "false"),
            ],
        ),
        JobRecipe::new(
            "full-finetune",
            JobKind::Train,
            "Full Fine-Tune",
            Some("Max Capacity"),
            "Updates all weights directly with Cut Cross-Entropy and gradient checkpointing.",
            &["full", "capacity"],
            &[
                ("full_finetune", "true"),
                ("cut_cross_entropy", "true"),
                ("no_gradient_checkpointing", "false"),
                ("optimizer", "adamw"),
                ("learning_rate", "0.00002"),
                ("batch_size", "1"),
                ("gradient_accumulation_steps", "8"),
            ],
        )
        .when("model.full_finetune"),
        // -- GRPO -------------------------------------------------------------
        JobRecipe::new(
            "reasoning-grpo",
            JobKind::Grpo,
            "Reasoning GRPO",
            Some("Recommended"),
            "Group Relative Policy Optimization with built-in reasoning and format rewards.",
            &["rl", "reasoning", "grpo"],
            &[
                ("loss_type", "grpo"),
                ("dapo", "false"),
                ("reasoning_rewards", "true"),
                ("num_generations", "8"),
                ("beta", "0.04"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("max_seq_len", "2048"),
                ("max_completion_length", "1024"),
            ],
        ),
        JobRecipe::new(
            "dapo-clip-higher",
            JobKind::Grpo,
            "DAPO Long-CoT",
            Some("Long-CoT"),
            "Decoupled clip bounds and dynamic sampling for long chain-of-thought RL.",
            &["rl", "reasoning", "dapo"],
            &[
                ("loss_type", "dapo"),
                ("dapo", "true"),
                ("reasoning_rewards", "true"),
                ("num_generations", "8"),
                ("beta", "0.0"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("max_seq_len", "4096"),
                ("max_completion_length", "2048"),
            ],
        ),
        // -- Preference -------------------------------------------------------
        JobRecipe::new(
            "dpo-balanced",
            JobKind::Preference,
            "DPO Balanced",
            Some("Recommended"),
            "Direct Preference Optimization with LoRA and cosine learning rate schedule.",
            &["preference", "dpo", "lora"],
            &[
                ("loss", "dpo"),
                ("beta", "0.1"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("learning_rate", "0.00005"),
                ("full_finetune", "false"),
            ],
        ),
        JobRecipe::new(
            "simpo-ref-free",
            JobKind::Preference,
            "SimPO Reference-Free",
            Some("Memory-Lean"),
            "Reference-free margin optimization with lower memory footprint than DPO.",
            &["preference", "simpo", "low-memory"],
            &[
                ("loss", "simpo"),
                ("beta", "2.0"),
                ("simpo_gamma_ratio", "0.5"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("learning_rate", "0.00005"),
                ("full_finetune", "false"),
            ],
        ),
        JobRecipe::new(
            "orpo-single-stage",
            JobKind::Preference,
            "ORPO Single-Stage",
            Some("1-Stage"),
            "Combines SFT and odds-ratio preference alignment in one training run.",
            &["preference", "orpo", "single-stage"],
            &[
                ("loss", "orpo"),
                ("beta", "0.1"),
                ("lora_r", "16"),
                ("lora_alpha", "32"),
                ("learning_rate", "0.00008"),
                ("full_finetune", "false"),
            ],
        ),
        // -- Serve ------------------------------------------------------------
        JobRecipe::new(
            "production-prefix-cached",
            JobKind::Serve,
            "Production Prefix-Cached",
            Some("Recommended"),
            "Bounded GPU prefix cache tuned for repeated system prompts and multi-turn chat.",
            &["serve", "prefix-cache", "production"],
            &[
                ("continuous_batch", "false"),
                ("prefix_cache_entries", "256"),
                ("prefix_cache_mb", "4096"),
                ("max_concurrent", "16"),
                ("request_timeout", "1800"),
            ],
        ),
        JobRecipe::new(
            "continuous-batching",
            JobKind::Serve,
            "Continuous Batching",
            Some("Throughput"),
            "Paged slot scheduling for high-concurrency multi-client serving.",
            &["serve", "batching", "throughput"],
            &[
                ("continuous_batch", "true"),
                ("cb_max_slots", "8"),
                ("cb_max_queue_depth", "256"),
                ("cb_block_size", "32"),
                ("max_concurrent", "32"),
            ],
        ),
        JobRecipe::new(
            "moe-ssd-offload",
            JobKind::Serve,
            "MoE SSD Offload",
            Some("Low VRAM"),
            "Automatic layer residency with SLRU expert caching and async SSD prefetching.",
            &["serve", "moe", "low-memory"],
            &[
                ("auto_layers", "true"),
                ("expert_prefetch", "auto"),
                ("expert_cache_policy", "slru"),
                ("no_kv_quant", "false"),
                ("cache_limit", "256"),
            ],
        )
        .when("model.moe"),
    ]
}

/// Built-in recipes targeting `kind`.
pub fn recipes_for(kind: JobKind) -> Vec<JobRecipe> {
    all_recipes()
        .into_iter()
        .filter(|r| r.job_kind == kind)
        .collect()
}

/// Built-in recipes targeting `kind` whose `visible_when` predicate matches `profile`.
/// When `profile` is `None` (or `ModelCategory::Unknown`), known `model.*` predicates remain visible.
pub fn recipes_for_profile(kind: JobKind, profile: Option<&ModelProfile>) -> Vec<JobRecipe> {
    let empty = HashMap::new();
    recipes_for(kind)
        .into_iter()
        .filter(|r| evaluate_visible_when(r.visible_when.as_deref(), &empty, profile))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::capabilities::{ModelCapabilities, ModelCategory, parse_visible_when_keys};
    use crate::fields::{FieldDescriptor, FieldKind, JobFields};
    use crate::jobs::*;

    fn descriptors_for(kind: JobKind) -> &'static [FieldDescriptor] {
        match kind {
            JobKind::Train => TrainSpec::field_descriptors(),
            JobKind::Grpo => GrpoSpec::field_descriptors(),
            JobKind::Preference => PreferenceSpec::field_descriptors(),
            JobKind::Serve => ServeSpec::field_descriptors(),
            other => panic!("unexpected recipe job kind: {other:?}"),
        }
    }

    fn all_spec_descriptors() -> Vec<(&'static str, &'static [FieldDescriptor])> {
        vec![
            ("bench", BenchSpec::field_descriptors()),
            ("bench_corpus", BenchCorpusSpec::field_descriptors()),
            ("bench_gdn", BenchGdnSpec::field_descriptors()),
            ("bench_gen", BenchGenSpec::field_descriptors()),
            ("bench_workload", BenchWorkloadSpec::field_descriptors()),
            ("cluster_up", ClusterUpSpec::field_descriptors()),
            ("compose", ComposeSpec::field_descriptors()),
            ("decide", DecideSpec::field_descriptors()),
            ("dflash", DflashSpec::field_descriptors()),
            ("distill", DistillSpec::field_descriptors()),
            ("embed_train", EmbedTrainSpec::field_descriptors()),
            ("eval", EvalSpec::field_descriptors()),
            ("fuse", FuseSpec::field_descriptors()),
            ("grpo", GrpoSpec::field_descriptors()),
            ("image", ImageSpec::field_descriptors()),
            ("imatrix", ImatrixSpec::field_descriptors()),
            ("infer", InferSpec::field_descriptors()),
            ("merge", MergeSpec::field_descriptors()),
            ("ollama_modelfile", OllamaModelfileSpec::field_descriptors()),
            ("pack_experts", PackExpertsSpec::field_descriptors()),
            ("preference", PreferenceSpec::field_descriptors()),
            ("pretrain", PretrainSpec::field_descriptors()),
            ("quantize", QuantizeSpec::field_descriptors()),
            ("rlkd", RlkdSpec::field_descriptors()),
            ("serve", ServeSpec::field_descriptors()),
            ("speak", SpeakSpec::field_descriptors()),
            ("tokenize", TokenizeSpec::field_descriptors()),
            ("train", TrainSpec::field_descriptors()),
            ("train_asr", TrainAsrSpec::field_descriptors()),
            ("train_diffusion", TrainDiffusionSpec::field_descriptors()),
            ("train_draft", TrainDraftSpec::field_descriptors()),
            ("train_mtp", TrainMtpSpec::field_descriptors()),
            ("train_tts", TrainTtsSpec::field_descriptors()),
            ("transcribe", TranscribeSpec::field_descriptors()),
            ("upload", UploadSpec::field_descriptors()),
            ("upscale", UpscaleSpec::field_descriptors()),
            ("verify", VerifySpec::field_descriptors()),
            ("video", VideoSpec::field_descriptors()),
            ("vocode", VocodeSpec::field_descriptors()),
        ]
    }

    fn validate_override_value(desc: &FieldDescriptor, value: &str, recipe_id: &str) {
        match desc.kind {
            FieldKind::Toggle => {
                assert!(
                    matches!(value, "true" | "false"),
                    "recipe `{recipe_id}` field `{}` expected bool, got `{value}`",
                    desc.name
                );
            }
            FieldKind::Enum { options } => {
                assert!(
                    options.contains(&value),
                    "recipe `{recipe_id}` field `{}` value `{value}` not in {options:?}",
                    desc.name
                );
            }
            FieldKind::Integer { min, max } => {
                let n: i64 = value.parse().unwrap_or_else(|_| {
                    panic!(
                        "recipe `{recipe_id}` field `{}` expected int, got `{value}`",
                        desc.name
                    )
                });
                assert!(
                    (min..=max).contains(&n),
                    "recipe `{recipe_id}` field `{}` value {n} out of [{min}, {max}]",
                    desc.name
                );
            }
            FieldKind::Number { min, max } => {
                let n: f64 = value.parse().unwrap_or_else(|_| {
                    panic!(
                        "recipe `{recipe_id}` field `{}` expected float, got `{value}`",
                        desc.name
                    )
                });
                assert!(
                    (min..=max).contains(&n),
                    "recipe `{recipe_id}` field `{}` value {n} out of [{min}, {max}]",
                    desc.name
                );
            }
            _ => {}
        }
    }

    #[test]
    fn recipes_are_unique_and_match_spec_descriptors() {
        let recipes = all_recipes();
        assert_eq!(recipes.len(), 13);
        assert_eq!(recipes_for(JobKind::Train).len(), 5);
        assert_eq!(recipes_for(JobKind::Grpo).len(), 2);
        assert_eq!(recipes_for(JobKind::Preference).len(), 3);
        assert_eq!(recipes_for(JobKind::Serve).len(), 3);

        let mut seen_ids = HashSet::new();
        for recipe in &recipes {
            assert!(
                seen_ids.insert(recipe.id.as_str()),
                "duplicate recipe id `{}`",
                recipe.id
            );
            let roundtrip: JobRecipe =
                serde_json::from_str(&serde_json::to_string(recipe).unwrap()).unwrap();
            assert_eq!(&roundtrip, recipe);

            let descs = descriptors_for(recipe.job_kind);
            let by_name: HashMap<_, _> = descs.iter().map(|d| (d.name, d)).collect();
            for (field, val) in &recipe.overrides {
                let desc = by_name.get(field.as_str()).unwrap_or_else(|| {
                    panic!(
                        "recipe `{}` references unknown field `{field}` for {:?}",
                        recipe.id, recipe.job_kind
                    )
                });
                validate_override_value(desc, val, &recipe.id);
            }
            if let Some(expr) = &recipe.visible_when {
                let keys = parse_visible_when_keys(expr).unwrap_or_else(|e| {
                    panic!("recipe `{}` has invalid visible_when: {e}", recipe.id)
                });
                for key in keys {
                    assert!(
                        key.starts_with("model."),
                        "recipe `{}` visible_when must use model.* predicates, got `{key}`",
                        recipe.id
                    );
                }
            }
        }
    }

    #[test]
    fn recipes_for_profile_filters_by_capabilities() {
        let quant_dense = ModelProfile {
            category: ModelCategory::Llm,
            quantized: true,
            capabilities: ModelCapabilities {
                full_finetune: false,
                moe: false,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
        let train_ids: Vec<_> = recipes_for_profile(JobKind::Train, Some(&quant_dense))
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert!(!train_ids.iter().any(|id| id == "full-finetune"));
        assert!(train_ids.iter().any(|id| id == "layer-streamed-lora"));

        let serve_ids: Vec<_> = recipes_for_profile(JobKind::Serve, Some(&quant_dense))
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert!(!serve_ids.iter().any(|id| id == "moe-ssd-offload"));

        let unquant_moe = ModelProfile {
            category: ModelCategory::Llm,
            quantized: false,
            capabilities: ModelCapabilities {
                full_finetune: true,
                moe: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
        assert!(
            recipes_for_profile(JobKind::Train, Some(&unquant_moe))
                .iter()
                .any(|r| r.id == "full-finetune")
        );
        assert!(
            recipes_for_profile(JobKind::Serve, Some(&unquant_moe))
                .iter()
                .any(|r| r.id == "moe-ssd-offload")
        );
        // Unknown / missing profile remains permissive.
        assert_eq!(recipes_for_profile(JobKind::Train, None).len(), 5);
        assert_eq!(recipes_for_profile(JobKind::Serve, None).len(), 3);
    }

    #[test]
    fn all_39_job_specs_have_valid_visible_when_expressions() {
        let specs = all_spec_descriptors();
        assert_eq!(specs.len(), 39);
        for (spec_name, descs) in specs {
            let field_names: HashSet<_> = descs.iter().map(|d| d.name).collect();
            for desc in descs {
                let Some(expr) = desc.visible_when else {
                    continue;
                };
                let keys = parse_visible_when_keys(expr).unwrap_or_else(|e| {
                    panic!("{spec_name}.{} invalid visible_when: {e}", desc.name)
                });
                for key in keys {
                    if !key.starts_with("model.") {
                        assert!(
                            field_names.contains(key.as_str()),
                            "{spec_name}.{} visible_when `{expr}` references unknown field `{key}`",
                            desc.name
                        );
                    }
                }
            }
        }
    }
}
