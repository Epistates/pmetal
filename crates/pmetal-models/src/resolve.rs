//! Which architecture a `config.json` names, exactly, and the error when none.
//!
//! A `model_type` maps to one [`ModelArchitecture`] or to none. There is no
//! "close enough": a name that merely contains `qwen`, `mistral` or `deepseek`
//! used to run as that family, so a Qwen Omni, a Mistral3 wrapper or a DeepSeek
//! V4 loaded into a decoder that is not theirs, and either failed the weight
//! audit with a count of tensors nothing consumed, or loaded and computed
//! something else. A family pmetal does not implement is now declined by name
//! ([`UnsupportedModel`]), from the table in [`pmetal_core::model_type`].
//!
//! The `architectures` class names are the fallback for a config that states
//! no `model_type` pmetal knows, and they are compared whole, not searched.

use std::sync::OnceLock;

use crate::dispatcher::ModelArchitecture;
use pmetal_core::model_type::{
    architecture_spec_for_class, architecture_spec_for_model_type, canonical_model_type,
    config_architectures, effective_model_type, resolve_architecture,
};
use pmetal_runtime::compat::Exception;

/// A checkpoint of a family pmetal does not run.
///
/// Names the `model_type` (and the classes, when it states no usable type) so
/// the user can see what was read, says it is not supported yet, and lists the
/// families that are. A family pmetal knows it declines carries its name and
/// the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnsupportedModel {
    /// The canonical `model_type` the config states; empty when it states none.
    pub model_type: String,
    /// The `architectures` class names, as written.
    pub architectures: Vec<String>,
    /// The declined family, when pmetal knows it by name.
    pub family: Option<&'static str>,
    /// Why the family is declined, when it is.
    pub reason: Option<&'static str>,
}

impl std::fmt::Display for UnsupportedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let classes = if self.architectures.is_empty() {
            String::new()
        } else {
            format!(" (architectures: {})", self.architectures.join(", "))
        };
        match (self.model_type.is_empty(), self.family, self.reason) {
            (true, None, _) if self.architectures.is_empty() => write!(
                f,
                "the config.json states neither a model_type nor an architectures list, so the \
                 model family cannot be identified."
            )?,
            (_, Some(family), Some(reason)) => write!(
                f,
                "model_type {:?}{classes} is {family}, which is not supported yet: {reason}.",
                self.model_type
            )?,
            _ => write!(
                f,
                "model_type {:?}{classes} is not supported yet: pmetal has no loader for this \
                 architecture.",
                self.model_type
            )?,
        }
        write!(
            f,
            " Supported families: {}.",
            ModelArchitecture::supported_summary()
        )
    }
}

impl std::error::Error for UnsupportedModel {}

impl From<UnsupportedModel> for Exception {
    fn from(e: UnsupportedModel) -> Self {
        Exception::custom(e.to_string())
    }
}

/// Every canonical `model_type` string supported by [`ModelArchitecture`] and
/// the architecture it resolves to, derived directly from
/// [`pmetal_core::model_type::ARCHITECTURE_REGISTRY`].
pub fn supported_model_types() -> &'static [(&'static str, ModelArchitecture)] {
    static TYPES: OnceLock<Vec<(&'static str, ModelArchitecture)>> = OnceLock::new();
    TYPES.get_or_init(|| {
        let mut out = Vec::new();
        for arch in ModelArchitecture::ALL {
            for &model_type in arch.spec().model_types {
                out.push((model_type, arch));
            }
        }
        out
    })
}

impl ModelArchitecture {
    /// The architecture a `model_type` names, or `None`. Exact: the type is
    /// lower-cased and a bundled `_mtp` suffix removed, and nothing else.
    ///
    /// Callers that have to tell the user why a checkpoint is refused want
    /// [`resolve`](Self::resolve), which says so by name.
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        architecture_spec_for_model_type(model_type).and_then(|spec| Self::from_spec_id(spec.id))
    }

    /// The architecture the first recognised class name of an `architectures`
    /// array names, or `None`. Class names are compared whole (case
    /// insensitively); a name that merely contains `llama` or `qwen` is not a
    /// match.
    pub fn from_architectures(archs: &[String]) -> Option<Self> {
        archs.iter().find_map(|class| {
            architecture_spec_for_class(class).and_then(|spec| Self::from_spec_id(spec.id))
        })
    }

    /// The architecture a checkpoint's `model_type` and `architectures` name,
    /// or the error that says what it is and that pmetal does not run it.
    ///
    /// The `model_type` decides: a type of a supported family selects it, and a
    /// type of a declined one is declined, whatever the class names say (Kimi K2
    /// declares `DeepseekV3ForCausalLM`). Only a type pmetal has never heard of
    /// falls back to the class names, which are matched whole.
    ///
    pub fn resolve(model_type: &str, architectures: &[String]) -> Result<Self, UnsupportedModel> {
        let resolution = resolve_architecture(model_type, architectures);
        if let Ok(Some(spec)) = resolution
            && let Some(arch) = Self::from_spec_id(spec.id)
        {
            return Ok(arch);
        }
        let refusal = resolution.err();
        Err(UnsupportedModel {
            model_type: canonical_model_type(model_type),
            architectures: architectures.to_vec(),
            family: refusal.map(|r| r.family),
            reason: refusal.map(|r| r.reason),
        })
    }

    /// [`resolve`](Self::resolve) a parsed `config.json`: its effective
    /// `model_type` (the top level's, see [`effective_model_type`]) and its
    /// `architectures`.
    pub fn resolve_config(config: &serde_json::Value) -> Result<Self, UnsupportedModel> {
        let model_type = effective_model_type(config).unwrap_or_default();
        let architectures = config_architectures(config);
        let text = config
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(config);
        let arch = Self::resolve(&model_type, &architectures)?;
        let (family, reason) = match arch {
            Self::Step5
                if text["use_head_wise_attn_gate"] == true || text["rope_theta"].is_array() =>
            {
                (
                    "Step-5 Preview text",
                    "the released layout needs head-wise gates and per-layer rotary bases",
                )
            }
            Self::MiniMaxM3
                if model_type == "minimax_m3_vl"
                    || text["use_gemma_norm"] == true
                    || text["sparse_attention_config"].is_object()
                    || architectures
                        .iter()
                        .any(|a| a.to_ascii_lowercase().starts_with("minimaxm3sparse")) =>
            {
                if let Ok(c) = serde_json::from_value::<
                    crate::architectures::minimax_m3::MiniMaxM3Config,
                >(text.clone())
                    && c.sparse_attention_config.is_some()
                    && c.validate().is_ok()
                {
                    return Ok(arch);
                }
                (
                    "MiniMax M3 sparse text",
                    "missing or unsupported block indexer, rotary, or expert configuration",
                )
            }
            _ => return Ok(arch),
        };
        Err(UnsupportedModel {
            model_type,
            architectures,
            family: Some(family),
            reason: Some(reason),
        })
    }

    /// The architecture's own primary `model_type`, for the list of what is supported.
    pub const fn primary_model_type(self) -> &'static str {
        self.spec().primary_model_type()
    }

    /// The supported families as one sentence fragment: `Llama [llama], Llama 4
    /// [llama4], ...`.
    pub fn supported_summary() -> String {
        Self::ALL
            .iter()
            .map(|arch| format!("{arch} [{}]", arch.primary_model_type()))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn archs(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn every_architecture_is_routable_and_listed() {
        let supported = supported_model_types();
        let mut seen_aliases = std::collections::HashMap::new();
        for &(alias, arch) in supported {
            if let Some(prev) = seen_aliases.insert(alias, arch) {
                panic!("duplicate model_type alias {alias:?} for both {prev:?} and {arch:?}");
            }
            assert_eq!(ModelArchitecture::from_model_type(alias), Some(arch));
        }

        let mut seen_classes = std::collections::HashMap::new();
        for arch in ModelArchitecture::ALL {
            assert!(
                supported.iter().any(|(_, a)| *a == arch),
                "{arch:?} has no model_type"
            );
            for &class in arch.spec().classes {
                if let Some(prev) = seen_classes.insert(class, arch) {
                    panic!("duplicate class {class:?} for both {prev:?} and {arch:?}");
                }
                assert_eq!(
                    ModelArchitecture::from_architectures(&archs(&[class])),
                    Some(arch)
                );
            }
        }
        // `ALL` misses a variant if this match stops compiling.
        for arch in ModelArchitecture::ALL {
            match arch {
                ModelArchitecture::Llama
                | ModelArchitecture::Llama4
                | ModelArchitecture::Qwen2
                | ModelArchitecture::Qwen3
                | ModelArchitecture::Qwen3MoE
                | ModelArchitecture::Mixtral
                | ModelArchitecture::Olmoe
                | ModelArchitecture::Glm4Moe
                | ModelArchitecture::Gemma
                | ModelArchitecture::Mistral
                | ModelArchitecture::Phi
                | ModelArchitecture::Phi4
                | ModelArchitecture::DeepSeek
                | ModelArchitecture::Cohere
                | ModelArchitecture::Granite
                | ModelArchitecture::NemotronH
                | ModelArchitecture::Qwen3Next
                | ModelArchitecture::GptOss
                | ModelArchitecture::Gemma4
                | ModelArchitecture::Bert
                | ModelArchitecture::DiffusionGemma
                | ModelArchitecture::Mllama
                | ModelArchitecture::Qwen4Exp
                | ModelArchitecture::Inkling2
                | ModelArchitecture::MuseGlimmer
                | ModelArchitecture::Nanbeige
                | ModelArchitecture::Lfm3
                | ModelArchitecture::MiniCpm5MoE
                | ModelArchitecture::Lfm2
                | ModelArchitecture::Lfm2Moe
                | ModelArchitecture::Flint
                | ModelArchitecture::MiniMaxM3
                | ModelArchitecture::Step5
                | ModelArchitecture::DeepSeekV4
                | ModelArchitecture::KimiLinear
                | ModelArchitecture::Mistral4 => {}
            }
        }
        let distinct: std::collections::HashSet<_> = ModelArchitecture::ALL
            .iter()
            .map(|arch| arch.identifier())
            .collect();
        assert_eq!(distinct.len(), ModelArchitecture::ALL.len());
    }

    #[test]
    fn no_type_or_class_is_both_supported_and_refused() {
        let supported = supported_model_types();
        for (family, model_type) in pmetal_core::model_type::refused_model_types() {
            assert!(
                supported.iter().all(|(name, _)| *name != model_type),
                "{model_type} ({family}) is refused and routed"
            );
        }
        for (family, class) in pmetal_core::model_type::refused_classes() {
            assert!(
                ModelArchitecture::from_architectures(&archs(&[class])).is_none()
                    && !pmetal_core::model_type::is_encoder_class(class),
                "{class} ({family}) is refused and routed"
            );
        }
        // Table entries are in the spelling the lookups compare.
        for &(name, _) in supported {
            assert_eq!(name, canonical_model_type(name), "{name}");
        }
        for arch in ModelArchitecture::ALL {
            for &class in arch.spec().classes {
                assert_eq!(class, class.to_lowercase(), "{class}");
            }
        }
    }

    /// A type is a lookup, not a search: nothing that merely contains a
    /// supported family's name is routed to it.
    #[test]
    fn a_name_containing_a_family_is_not_that_family() {
        for model_type in [
            "qwen2_moe",
            "mistral_custom",
            "gemma3n",
            "phi3_v",
            "llama_custom",
            "my_qwen3",
            "cohere2_moe",
        ] {
            assert_eq!(
                ModelArchitecture::from_model_type(model_type),
                None,
                "{model_type}"
            );
        }
        for class in [
            "LlavaLlamaForCausalLM",
            "MemTQwen3_5MoeForCausalLM",
            "Phi3VForCausalLM",
            "EmbeddingGemma2Model",
            "Cohere2MoeForCausalLM",
            "AlbertModel",
            "DebertaModel",
            "FluxKontextPipeline",
        ] {
            assert_eq!(
                ModelArchitecture::from_architectures(&archs(&[class])),
                None,
                "{class}"
            );
        }
    }

    #[test]
    fn the_exact_class_names_still_route() {
        for (class, arch) in [
            ("LlamaForCausalLM", ModelArchitecture::Llama),
            (
                "Qwen3_5MoeForConditionalGeneration",
                ModelArchitecture::Qwen3Next,
            ),
            ("Gemma3ForCausalLM", ModelArchitecture::Gemma),
            ("BertForMaskedLM", ModelArchitecture::Bert),
            ("XLMRobertaModel", ModelArchitecture::Bert),
            (
                "DistilBertForSequenceClassification",
                ModelArchitecture::Bert,
            ),
            ("ModernBertModel", ModelArchitecture::Bert),
            ("GraniteMoeHybridForCausalLM", ModelArchitecture::Granite),
        ] {
            assert_eq!(
                ModelArchitecture::from_architectures(&archs(&[class])),
                Some(arch),
                "{class}"
            );
        }
    }

    #[test]
    fn a_refused_family_is_named_with_its_model_type_and_the_supported_list() {
        let err = ModelArchitecture::resolve("llava", &archs(&["LlavaForConditionalGeneration"]))
            .expect_err("refused");
        let text = err.to_string();
        assert!(text.contains("\"llava\""), "{text}");
        assert!(text.contains("LLaVA"), "{text}");
        assert!(text.contains("not supported yet"), "{text}");
        assert!(text.contains("Supported families:"), "{text}");
        assert!(text.contains("Llama [llama]"), "{text}");
        assert!(text.contains("Qwen 3 [qwen3]"), "{text}");
    }

    #[test]
    fn an_unknown_type_is_named_and_not_guessed() {
        let err = ModelArchitecture::resolve("flibbertigibbet", &archs(&["FlibbertForCausalLM"]))
            .expect_err("unknown");
        assert_eq!(err.family, None);
        let text = err.to_string();
        assert!(text.contains("\"flibbertigibbet\""), "{text}");
        assert!(text.contains("FlibbertForCausalLM"), "{text}");
        assert!(text.contains("not supported yet"), "{text}");
        assert!(text.contains("Supported families:"), "{text}");
    }

    #[test]
    fn a_config_with_no_identity_says_so() {
        let err = ModelArchitecture::resolve_config(&json!({"hidden_size": 8}))
            .expect_err("nothing to go on");
        assert!(err.to_string().contains("neither a model_type"), "{err}");
    }

    #[test]
    fn the_model_type_decides_over_the_class_names() {
        // Kimi K2 text routes to DeepSeek MLA+MoE trunk.
        let kimi = json!({"model_type": "kimi_k2", "architectures": ["DeepseekV3ForCausalLM"]});
        assert_eq!(
            ModelArchitecture::resolve_config(&kimi).unwrap(),
            ModelArchitecture::DeepSeek
        );
        // A wrapper routes to its top-level type (Kimi K2.5 -> DeepSeek with MoonViT).
        let wrapped = json!({
            "model_type": "kimi_k25",
            "architectures": ["KimiK25ForConditionalGeneration"],
            "text_config": {"model_type": "kimi_k2"},
        });
        assert_eq!(
            ModelArchitecture::resolve_config(&wrapped).unwrap(),
            ModelArchitecture::DeepSeek
        );
        // A refused wrapper is still declined by its top-level type.
        let refused_wrapped = json!({
            "model_type": "llava",
            "architectures": ["LlavaForConditionalGeneration"],
            "text_config": {"model_type": "llama"},
        });
        assert_eq!(
            ModelArchitecture::resolve_config(&refused_wrapped)
                .expect_err("refused")
                .model_type,
            "llava"
        );
        // An unknown type with a class pmetal knows whole still resolves.
        let custom = json!({"model_type": "my_finetune", "architectures": ["LlamaForCausalLM"]});
        assert_eq!(
            ModelArchitecture::resolve_config(&custom).unwrap(),
            ModelArchitecture::Llama
        );
    }

    #[test]
    fn deepseek_v3_with_a_sparse_indexer_is_v3_2() {
        let dense =
            json!({"model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"]});
        assert_eq!(
            ModelArchitecture::resolve_config(&dense).unwrap(),
            ModelArchitecture::DeepSeek
        );
        let sparse = json!({
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "index_topk": 2048,
        });
        assert_eq!(
            ModelArchitecture::resolve_config(&sparse).unwrap(),
            ModelArchitecture::DeepSeek
        );
        let v32 = json!({
            "model_type": "deepseek_v32",
            "architectures": ["DeepseekV32ForCausalLM"],
            "index_topk": 2048,
        });
        assert_eq!(
            ModelArchitecture::resolve_config(&v32).unwrap(),
            ModelArchitecture::DeepSeek
        );
        let glm5 = json!({
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "index_topk": 2048,
        });
        assert_eq!(
            ModelArchitecture::resolve_config(&glm5).unwrap(),
            ModelArchitecture::DeepSeek
        );
    }

    /// The native Qwen 3.5 engine keeps its own table, since it chooses
    /// per-family config defaults and sits below this crate; the two must name
    /// the same types.
    #[test]
    fn the_native_qwen35_engine_and_the_dispatcher_name_the_same_types() {
        use pmetal_native_models::qwen3_native::family::is_qwen35_family;
        for &(name, arch) in supported_model_types() {
            assert_eq!(
                is_qwen35_family(name),
                arch == ModelArchitecture::Qwen3Next,
                "{name}"
            );
        }
    }

    #[test]
    fn glm_moe_dsa_alias_accepts_deepseek_mla_and_dsa_config_keys() {
        let cfg = json!({
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "vocab_size": 154880,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "n_shared_experts": 1,
            "n_routed_experts": 16,
            "routed_scaling_factor": 2.5,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "qk_nope_head_dim": 128,
            "norm_topk_prob": true,
            "n_group": 8,
            "topk_group": 4,
            "num_experts_per_tok": 4,
            "moe_layer_freq": 1,
            "first_k_dense_replace": 1,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0,
            "attention_bias": false,
            "tie_word_embeddings": false,
            "index_topk": 2048,
            "index_n_heads": 64,
            "index_head_dim": 128,
        });
        assert_eq!(
            ModelArchitecture::resolve_config(&cfg).unwrap(),
            ModelArchitecture::DeepSeek
        );
        let parsed: crate::architectures::deepseek::DeepSeekConfig =
            serde_json::from_value(cfg).expect("glm_moe_dsa config must parse as DeepSeekConfig");
        assert_eq!(parsed.kv_lora_rank, 512);
        assert_eq!(parsed.index_topk, Some(2048));
        assert_eq!(parsed.index_n_heads, Some(64));
        assert_eq!(parsed.index_head_dim, Some(128));
    }

    #[test]
    fn a_bundled_mtp_head_runs_as_its_target() {
        assert_eq!(
            ModelArchitecture::resolve("qwen3_5_mtp", &[]).unwrap(),
            ModelArchitecture::Qwen3Next
        );
    }
}
