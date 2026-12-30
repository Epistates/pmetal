//! What a checkpoint's `config.json` says it is, the declarative registry of
//! supported architectures, and which families pmetal refuses by name.
//!
//! Every surface that has to decide whether it can run a checkpoint (the
//! loader, the native engines, the sampling presets, the Hub fit estimate, and
//! `ModelProfile` capability discovery) starts from the same two facts: the
//! `model_type`, and the `architectures` class names. This module holds:
//! - Canonical parsing helpers ([`canonical_model_type`], [`effective_model_type`],
//!   [`config_architectures`], [`index_topk`])
//! - The single source-of-truth declarative [`ARCHITECTURE_REGISTRY`] mapping
//!   every supported architecture to its canonical `model_type` aliases, exact
//!   HuggingFace class names, display label, loader/offload/vision/LoRA flags,
//!   and static capability metadata
//! - The explicit refusal table ([`unsupported_family`], [`declined_family`]) so
//!   unsupported families are declined by name rather than guessed.

use serde_json::Value;

/// A `model_type` in the one spelling every table compares: lower case, with
/// the `_mtp` suffix removed.
///
/// A `*_mtp` checkpoint is the base architecture plus bundled multi-token
/// prediction layers, which `--mtp` loads separately as a speculative draft.
/// `Qwen3.8-27B-MTP-4bit` states `qwen3_5_mtp` and carries no `architectures`
/// array; it runs as its target model.
pub fn canonical_model_type(model_type: &str) -> String {
    let lower = model_type.trim().to_lowercase();
    match lower.strip_suffix("_mtp") {
        Some(base) => base.to_string(),
        None => lower,
    }
}

/// The `model_type` that names the checkpoint, canonicalised: the one at the
/// top level of the config.
///
/// The top level is authoritative. A multimodal wrapper nests its language
/// tower under `text_config`, with a `model_type` of its own that is the tower's
/// and not the checkpoint's: Kimi-K2.5 says `kimi_k25` outside and `kimi_k2`
/// inside, Mistral Small 3.2 says `mistral3` and `mistral`, a LLaVA says
/// `llava` and `llama`. Reading the inner one first ran each of them as the
/// text model it wraps, minus the vision tower and the projector. The nested
/// type is consulted only when the config states none of its own.
pub fn effective_model_type(config: &Value) -> Option<String> {
    let stated = |value: &Value| {
        value
            .get("model_type")
            .and_then(Value::as_str)
            .map(canonical_model_type)
            .filter(|t| !t.is_empty())
    };
    stated(config).or_else(|| config.get("text_config").and_then(stated))
}

/// Resolve the text tower's token window for inference and memory planning.
/// Architecture-specific aliases take precedence over wrapper defaults.
/// A static YaRN extension is measured from its original context so a
/// checkpoint which already declares the stretched length is not scaled twice.
pub fn context_window_from_config(config: &Value) -> Option<u32> {
    fn positive(value: &Value) -> Option<u32> {
        u32::try_from(value.as_u64()?).ok().filter(|&n| n > 0)
    }
    let text = ["text_config", "language_config", "llm_config"]
        .into_iter()
        .find_map(|key| config.get(key).filter(|v| v.is_object()));
    let sources = text.into_iter().chain(std::iter::once(config));
    let declared = sources.clone().find_map(|c| {
        [
            "max_position_embeddings",
            "max_sequence_length",
            "max_seq_len",
            "max_seq_length",
            "seq_length",
            "n_positions",
            "n_ctx",
            "context_length",
        ]
        .into_iter()
        .find_map(|key| positive(c.get(key)?))
    });
    let rope = sources.clone().find_map(|c| {
        ["rope_parameters", "rope_scaling"]
            .into_iter()
            .find_map(|key| {
                let params = c.get(key)?;
                let rope = params.get("full_attention").unwrap_or(params);
                let kind = rope
                    .get("rope_type")
                    .and_then(Value::as_str)
                    .or_else(|| rope.get("type")?.as_str())?;
                Some((kind, rope))
            })
    });
    let stretched = rope.and_then(|(kind, rope)| {
        if kind != "yarn" {
            return None;
        }
        let original = rope
            .get("original_max_position_embeddings")
            .and_then(positive)
            .or_else(|| {
                sources
                    .clone()
                    .find_map(|c| positive(c.get("original_max_position_embeddings")?))
            })
            .or(declared)?;
        let factor = rope.get("factor")?.as_f64()?;
        let size = f64::from(original) * factor;
        (factor >= 1.0 && size <= f64::from(u32::MAX)).then_some(size as u32)
    });
    declared.max(stretched)
}

/// The class names in the config's `architectures` array, as written.
pub fn config_architectures(config: &Value) -> Vec<String> {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// The sparse-attention top-k a DeepSeek-V3.2 family config carries, wherever
/// the config states it. Present on `deepseek_v32` and on every checkpoint
/// that reuses the `deepseek_v3` type with the V3.2 indexer, so the type alone
/// does not tell them from V3.
pub fn index_topk(config: &Value) -> Option<u64> {
    config
        .get("index_topk")
        .or_else(|| config.get("text_config")?.get("index_topk"))
        .and_then(Value::as_u64)
}

/// A family pmetal declines, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnsupportedFamily {
    /// The family as people name it.
    pub family: &'static str,
    /// What is missing, as a clause that follows "not supported yet:".
    pub reason: &'static str,
}

/// One row of the refusal table.
struct Refusal {
    family: &'static str,
    reason: &'static str,
    /// Canonical `model_type`s of the family.
    model_types: &'static [&'static str],
    /// Class names of the family, lower case. Consulted when the config names
    /// no `model_type` pmetal knows, because a checkpoint rewrapped under a
    /// custom type still declares its class.
    classes: &'static [&'static str],
}

const VISION_WRAPPER: &str =
    "it is a vision-language model and pmetal does not run its vision tower or projector";
const AUDIO_MODEL: &str = "it is a speech or audio model, not a text decoder";

/// Every family declined by name. Where a refused type is spelled like a
/// supported one (`qwen2_moe` beside `qwen2`, `deepseek` beside
/// `deepseek_v3`) it stays here so a rename of either side cannot quietly
/// route it to the neighbour: the tests hold the two tables disjoint.
const REFUSALS: &[Refusal] = &[
    // Qwen: standalone speech and Qwen2-MoE beside the supported Qwen 2/2.5-VL/3/3-VL/3.5/Omni decoders.
    Refusal {
        family: "Qwen Omni and speech",
        reason: "it is a multimodal speech and audio model; pmetal runs the Qwen text decoders only",
        model_types: &["qwen3_asr", "qwen3_tts"],
        classes: &[
            "qwen3asrforconditionalgeneration",
            "qwen3ttsforconditionalgeneration",
        ],
    },
    Refusal {
        family: "Qwen2-MoE",
        reason: "the Qwen 1.5 / Qwen2 mixture-of-experts layout (shared expert gate) is not \
                 implemented; pmetal runs Qwen3-MoE",
        model_types: &["qwen2_moe"],
        classes: &["qwen2moeforcausallm"],
    },
    Refusal {
        family: "Qwen (first generation)",
        reason: "the original Qwen architecture (`QWenLMHeadModel`) is not implemented",
        model_types: &["qwen"],
        classes: &["qwenlmheadmodel"],
    },
    Refusal {
        family: "Qwen3.5 with a memory-tuning head",
        reason: "its added memory-tuning layers are not implemented; the plain Qwen3.5 \
                 checkpoint it derives from is supported",
        model_types: &["memt_qwen3_5_moe"],
        classes: &["memtqwen3_5moeforcausallm"],
    },
    // Mistral / OCR.
    Refusal {
        family: "LightOnOCR",
        reason: VISION_WRAPPER,
        model_types: &[],
        classes: &["lightonocrforconditionalgeneration"],
    },
    Refusal {
        family: "LLaVA",
        reason: VISION_WRAPPER,
        model_types: &["llava", "llava_next", "llava_next_video", "llava_onevision"],
        classes: &[
            "llavaforconditionalgeneration",
            "llavallamaforcausallm",
            "llavanextforconditionalgeneration",
        ],
    },
    Refusal {
        family: "Voxtral",
        reason: AUDIO_MODEL,
        model_types: &["voxtral", "voxtral_realtime"],
        classes: &[
            "voxtralforconditionalgeneration",
            "voxtralrealtimeforconditionalgeneration",
        ],
    },
    // DeepSeek.
    Refusal {
        family: "DeepSeek V1",
        reason: "the first-generation DeepSeek MoE uses plain multi-head attention, not the \
                 multi-head latent attention pmetal implements (DeepSeek V2 and V3)",
        model_types: &["deepseek"],
        classes: &["deepseekforcausallm"],
    },
    Refusal {
        family: "DeepSeek vision-language",
        reason: VISION_WRAPPER,
        model_types: &[
            "deepseek_vl",
            "deepseek_vl_v2",
            "deepseek_vl_hybrid",
            "deepseek_ocr",
            "deepseek_ocr2",
        ],
        classes: &[
            "deepseekvlforconditionalgeneration",
            "deepseekvlv2forcausallm",
            "deepseekocrforcausallm",
        ],
    },
    // GLM.
    Refusal {
        family: "GLM-4",
        reason: "the GLM-4 decoder is not implemented",
        model_types: &["glm", "glm4", "chatglm"],
        classes: &["glmforcausallm", "glm4forcausallm", "chatglmmodel"],
    },
    Refusal {
        family: "GLM-5",
        reason: "the next-generation GLM5-Next conditional generation decoder is not \
                 implemented",
        model_types: &["glm5_next"],
        classes: &["glm5nextforconditionalgeneration"],
    },
    Refusal {
        family: "GLM vision-language and OCR",
        reason: VISION_WRAPPER,
        model_types: &[
            "glm4v",
            "glm4v_moe",
            "glm4v_text",
            "glm4v_moe_text",
            "glm_ocr",
        ],
        classes: &[
            "glm4vforconditionalgeneration",
            "glm4vmoeforconditionalgeneration",
            "glmocrforconditionalgeneration",
        ],
    },
    // MiniMax.
    Refusal {
        family: "MiniMax-M2",
        reason: "the MiniMax mixture-of-experts decoder is not implemented",
        model_types: &["minimax_m2", "minimax_m25"],
        classes: &["minimaxm2forcausallm"],
    },
    Refusal {
        family: "MiniMax-01",
        reason: "the MiniMax-01 decoder is not implemented",
        model_types: &["minimax", "minimax_text_01"],
        classes: &["minimaxtext01forcausallm", "minimaxforcausallm"],
    },
    // Gemma beside the Gemma 1-4 text decoders.
    Refusal {
        family: "Gemma 3n",
        reason: "its MatFormer decoder and its audio and vision towers are not implemented",
        model_types: &["gemma3n", "gemma3n_text", "gemma3n_audio", "gemma3n_vision"],
        classes: &["gemma3nforconditionalgeneration", "gemma3nforcausallm"],
    },
    Refusal {
        family: "Gemma 4 assistant (MTP drafter)",
        reason: "it is a drafter for speculative decoding and loads through `--draft-model`, \
                 not as a standalone model",
        model_types: &["gemma4_assistant", "gemma4_unified_assistant"],
        classes: &[
            "gemma4assistantforcausallm",
            "gemma4unifiedassistantforcausallm",
        ],
    },
    Refusal {
        family: "Gemma embedding and PaliGemma",
        reason: "it is an embedding or vision-language variant pmetal does not implement",
        model_types: &[
            "embedding_gemma2",
            "paligemma",
            "t5gemma",
            "t5gemma2",
            "recurrent_gemma",
        ],
        classes: &[
            "embeddinggemma2model",
            "paligemmaforconditionalgeneration",
            "t5gemmaforconditionalgeneration",
            "recurrentgemmaforcausallm",
        ],
    },
    // Phi beside Phi-3 and Phi-4-mini.
    Refusal {
        family: "Phi-1 / Phi-1.5 / Phi-2",
        reason: "its parallel-block architecture (LayerNorm with bias, a single GELU MLP, no \
                 post-attention norm) is not the Phi-3 one pmetal implements",
        model_types: &["phi"],
        classes: &["phiforcausallm"],
    },
    Refusal {
        family: "Phi-3.5-MoE and Phi multimodal",
        reason: "the Phi mixture-of-experts layers and the Phi vision and audio towers are not \
                 implemented",
        model_types: &["phimoe", "phi3small", "phi3_v", "phi4mm", "phi4_multimodal"],
        classes: &[
            "phimoeforcausallm",
            "phi3smallforcausallm",
            "phi3vforcausallm",
            "phi4mmforcausallm",
            "phi4multimodalforcausallm",
        ],
    },
    // Cohere beside Command R and Command R+.
    Refusal {
        family: "Cohere2 MoE and vision",
        reason: "the Cohere mixture-of-experts and vision variants are not implemented",
        model_types: &["cohere2_moe", "cohere2_vision"],
        classes: &[
            "cohere2moeforcausallm",
            "cohere2visionforconditionalgeneration",
        ],
    },
    Refusal {
        family: "Cohere Transcribe",
        reason: "it is a speech recognition model, not a causal text decoder; use `pmetal transcribe` or `pmetal serve --stt-model`",
        model_types: &["cohere_asr", "cohere_asr_v2"],
        classes: &[
            "cohereasrforconditionalgeneration",
            "cohereasrv2forconditionalgeneration",
        ],
    },
    // Granite beside the four text families.
    Refusal {
        family: "Granite sliding-window",
        reason: "its sliding-window attention layers are not implemented",
        model_types: &["granite_swa", "granitemoe_swa"],
        classes: &["graniteswaforcausallm"],
    },
    Refusal {
        family: "Granite Switch",
        reason: "the granite_switch architecture is not implemented",
        model_types: &["granite_switch"],
        classes: &["graniteswitchforcausallm"],
    },
    Refusal {
        family: "Granite vision",
        reason: "it is a vision-language wrapper; pmetal runs Granite text models only",
        model_types: &[
            "granite4_vision",
            "granite_vision",
            "granite_docling",
            "granite_docling_text",
        ],
        classes: &["granitedoclingforconditionalgeneration"],
    },
    Refusal {
        family: "Granite speech",
        reason: "it is a speech model; pmetal runs Granite text models only",
        model_types: &["granite_speech", "granite_speech_plus"],
        classes: &["granitespeechforconditionalgeneration"],
    },
    // NVIDIA Nemotron beside Nemotron-H.
    Refusal {
        family: "Nemotron-H Omni and Puzzle",
        reason: "the multimodal Nemotron-H wrapper and the heterogeneous Puzzle variant are not \
                 implemented; plain Nemotron-H is supported",
        model_types: &["nemotron_h_omni", "nemotron_h_puzzle"],
        classes: &["nemotronhpuzzleforcausallm"],
    },
    Refusal {
        family: "Nemotron",
        reason: "the dense Nemotron-4 architecture is not implemented",
        model_types: &["nemotron"],
        classes: &["nemotronforcausallm"],
    },
    // The rest of what the Hub's trending list carries.
    Refusal {
        family: "LFM2 / LFM3 multimodal",
        reason: "only the LFM2, LFM2-MoE and LFM3 text architectures are implemented",
        model_types: &["lfm2_vl", "lfm3_vl", "lfm3_omni", "lfm3_audio"],
        classes: &[
            "lfm2vlforconditionalgeneration",
            "lfm3vlforconditionalgeneration",
            "lfm3omniforconditionalgeneration",
            "lfm3audioforconditionalgeneration",
        ],
    },
    Refusal {
        family: "MiMo",
        reason: "the MiMo decoders are not implemented",
        model_types: &["mimo", "mimo_v2"],
        classes: &["mimoforcausallm", "mimov2forcausallm"],
    },
    Refusal {
        family: "Hunyuan",
        reason: "the Hunyuan decoders are not implemented",
        model_types: &["hunyuan_v1_dense", "hunyuan_v1_moe", "hy_v3", "hy_v4"],
        classes: &[
            "hunyuandensev1forcausallm",
            "hunyuanmoev1forcausallm",
            "hyv3forcausallm",
            "hyv4forcausallm",
        ],
    },
    Refusal {
        family: "Ling / Ring (Bailing)",
        reason: "the Bailing mixture-of-experts and hybrid linear-attention decoders are not \
                 implemented",
        model_types: &[
            "bailing_moe",
            "bailing_moe_v2",
            "bailing_hybrid",
            "bailing_moe_v3_audio",
            "bailing_moe_v3_vl",
        ],
        classes: &[
            "bailingmoeforcausallm",
            "bailingmoev2forcausallm",
            "bailingmoev3forcausallm",
            "bailingmoev3vlforconditionalgeneration",
        ],
    },
    Refusal {
        family: "Step",
        reason: "the Step decoders are not implemented",
        model_types: &["step3p5", "step5_vl"],
        classes: &["step3p5forcausallm", "step5forconditionalgeneration"],
    },
    Refusal {
        family: "Step-5-Preview",
        reason: "requires unimplemented mechanisms: head-wise gates, per-layer RoPE, sparse attention, router bias, and clipped SwiGLU",
        model_types: &["step5_preview"],
        classes: &[],
    },
    Refusal {
        family: "OLMo",
        reason: "the OLMo dense decoders are not implemented (OLMoE is supported)",
        model_types: &["olmo", "olmo2", "olmo3"],
        classes: &["olmoforcausallm", "olmo2forcausallm", "olmo3forcausallm"],
    },
    Refusal {
        family: "SmolLM3",
        reason: "the SmolLM3 decoder is not implemented",
        model_types: &["smollm3"],
        classes: &["smollm3forcausallm"],
    },
    Refusal {
        family: "EXAONE",
        reason: "the EXAONE decoders are not implemented",
        model_types: &["exaone", "exaone4"],
        classes: &["exaoneforcausallm", "exaone4forcausallm"],
    },
    Refusal {
        family: "Apertus",
        reason: "the Apertus decoders are not implemented",
        model_types: &["apertus", "apertus1p5"],
        classes: &["apertusforcausallm", "apertus1p5forconditionalgeneration"],
    },
    Refusal {
        family: "Falcon",
        reason: "the Falcon and Falcon-H1 decoders are not implemented",
        model_types: &["falcon", "falcon_h1", "falcon_mamba"],
        classes: &["falconforcausallm", "falconh1forcausallm"],
    },
    Refusal {
        family: "ERNIE 4.5",
        reason: "the ERNIE decoders are not implemented",
        model_types: &["ernie4_5", "ernie4_5_moe"],
        classes: &["ernie4_5forcausallm", "ernie4_5_moeforcausallm"],
    },
    Refusal {
        family: "Mamba and Jamba",
        reason: "the pure state-space and Jamba hybrid decoders are not implemented",
        model_types: &["mamba", "mamba2", "jamba"],
        classes: &["mambaforcausallm", "mamba2forcausallm", "jambaforcausallm"],
    },
    Refusal {
        family: "GPT-2 family",
        reason: "the GPT-2, GPT-J, GPT-NeoX, OPT and BLOOM decoders are not implemented",
        model_types: &["gpt2", "gptj", "gpt_neo", "gpt_neox", "opt", "bloom"],
        classes: &[
            "gpt2lmheadmodel",
            "gptjforcausallm",
            "gptneoforcausallm",
            "gptneoxforcausallm",
            "optforcausallm",
            "bloomforcausallm",
        ],
    },
    Refusal {
        family: "Amazon Ergo",
        reason: "the Ergo MoE architecture is not implemented",
        model_types: &["ergo"],
        classes: &["ergoforcausallm"],
    },
    Refusal {
        family: "Molmo 3",
        reason: VISION_WRAPPER,
        model_types: &["molmo3"],
        classes: &["molmo3forconditionalgeneration"],
    },
    Refusal {
        family: "Mistral Multimodal Embed",
        reason: "multimodal contrastive embedding models are not implemented",
        model_types: &["mistral_contrastive"],
        classes: &["mistralcontrastivemodel"],
    },
    Refusal {
        family: "Encoder-decoder and speech models",
        reason: "it is an encoder-decoder or speech model, not a causal language model",
        model_types: &[
            "t5",
            "mt5",
            "bart",
            "whisper",
            "wav2vec2",
            "albert",
            "deberta",
            "deberta-v2",
        ],
        classes: &[
            "t5forconditionalgeneration",
            "t5withlmheadmodel",
            "whisperforconditionalgeneration",
            "albertmodel",
            "debertamodel",
            "debertav2model",
        ],
    },
];

fn canonical_model_type_slice(model_type: &str) -> &str {
    let trimmed = model_type.trim();
    if trimmed.len() >= 4 && trimmed[trimmed.len() - 4..].eq_ignore_ascii_case("_mtp") {
        &trimmed[..trimmed.len() - 4]
    } else {
        trimmed
    }
}

/// Supported non-LLM speech/audio checkpoints that PMetal serves/transcribes/
/// trains through dedicated speech engines rather than causal LLM loaders.
///
/// These stay in [`REFUSALS`] so causal-LLM routing (`unsupported_family` /
/// `resolve_architecture`) refuses to run them as text decoders, while
/// [`declined_family`] skips them so Hub/fit inspection does not mark
/// supported speech models as refused.
const SUPPORTED_NON_LLM_TYPES: &[&str] = &[
    "qwen3_asr",
    "qwen3_tts",
    "cohere_asr",
    "cohere_asr_v2",
    "whisper",
];

const SUPPORTED_NON_LLM_CLASSES: &[&str] = &[
    "qwen3asrforconditionalgeneration",
    "qwen3ttsforconditionalgeneration",
    "cohereasrforconditionalgeneration",
    "cohereasrv2forconditionalgeneration",
    "whisperforconditionalgeneration",
];

/// Whether `model_type` or `architectures` identifies a speech/audio model
/// supported by PMetal's dedicated non-LLM engines.
pub fn is_supported_non_llm(model_type: &str, architectures: &[String]) -> bool {
    let mt = canonical_model_type_slice(model_type);
    if SUPPORTED_NON_LLM_TYPES
        .iter()
        .any(|t| mt.eq_ignore_ascii_case(t))
    {
        return true;
    }
    architectures.iter().any(|class| {
        SUPPORTED_NON_LLM_CLASSES
            .iter()
            .any(|c| class.eq_ignore_ascii_case(c))
    })
}

/// The family `model_type` or one of `architectures` names, if pmetal declines
/// it as a causal text decoder. `model_type` is compared canonicalised; class
/// names are compared case insensitively and whole.
///
/// The `model_type` is consulted first, and a class name only when no row
/// carries it: a type pmetal has never heard of may still declare a class.
pub fn unsupported_family(model_type: &str, architectures: &[String]) -> Option<UnsupportedFamily> {
    let mt = canonical_model_type_slice(model_type);
    let row = REFUSALS
        .iter()
        .find(|row| row.model_types.iter().any(|t| mt.eq_ignore_ascii_case(t)))
        .or_else(|| {
            architectures.iter().find_map(|class| {
                REFUSALS
                    .iter()
                    .find(|row| row.classes.iter().any(|c| class.eq_ignore_ascii_case(c)))
            })
        })
        .or_else(|| {
            // `granite_speech_*` and the like: a family with a numbered or
            // suffixed type is declined by its stem.
            ["granite_speech"]
                .iter()
                .find(|stem| mt.len() >= stem.len() && mt[..stem.len()].eq_ignore_ascii_case(stem))
                .and_then(|stem| REFUSALS.iter().find(|row| row.model_types.contains(stem)))
        })?;
    Some(UnsupportedFamily {
        family: row.family,
        reason: row.reason,
    })
}

/// Resolve the checkpoint identity shared by capability discovery, the Hub
/// and the loader. A known type (supported or refused) always wins. For
/// unknown types use the first supported class, then a named refusal. An
/// unknown identity is distinct from a family explicitly declined.
pub fn resolve_architecture(
    model_type: &str,
    architectures: &[String],
) -> Result<Option<&'static ArchitectureSpec>, UnsupportedFamily> {
    if let Some(spec) = architecture_spec_for_model_type(model_type) {
        return Ok(Some(spec));
    }
    if let Some(reason) = unsupported_family(model_type, &[]) {
        return Err(reason);
    }
    if let Some(spec) = architectures
        .iter()
        .find_map(|class| architecture_spec_for_class(class))
    {
        return Ok(Some(spec));
    }
    match unsupported_family("", architectures) {
        Some(reason) => Err(reason),
        None => Ok(None),
    }
}

/// The named refusal for Hub / capability discovery. Returns `None` for
/// speech/audio checkpoints supported by PMetal's dedicated non-LLM engines
/// (`qwen3_asr`, `qwen3_tts`, `cohere_asr`, `cohere_asr_v2`, `whisper`);
/// causal-LLM loaders continue to use [`resolve_architecture`] /
/// [`unsupported_family`].
pub fn declined_family(config: &Value) -> Option<UnsupportedFamily> {
    let model_type = effective_model_type(config).unwrap_or_default();
    let architectures = config_architectures(config);
    if is_supported_non_llm(&model_type, &architectures) {
        return None;
    }
    resolve_architecture(&model_type, &architectures).err()
}

/// DeepSeek V3.2 under the `deepseek_v3` type (`index_topk`) is supported by
/// the sparse-attention indexer in `pmetal-models`, so it is no longer refused.
pub fn sparse_deepseek_v3(_model_type: &str, _config: &Value) -> Option<UnsupportedFamily> {
    None
}

/// Every `model_type` and class name the refusal table lists, for the tests
/// that hold it against the supported table.
#[doc(hidden)]
pub fn refused_model_types() -> impl Iterator<Item = (&'static str, &'static str)> {
    REFUSALS
        .iter()
        .flat_map(|row| row.model_types.iter().map(|t| (row.family, *t)))
}

/// The refused class names, as [`refused_model_types`] is the refused types.
#[doc(hidden)]
pub fn refused_classes() -> impl Iterator<Item = (&'static str, &'static str)> {
    REFUSALS
        .iter()
        .flat_map(|row| row.classes.iter().map(|c| (row.family, *c)))
}

// ============================================================================
// Declarative Architecture Registry (Single Source of Truth)
// ============================================================================

/// Static capability profile of a supported model architecture.
///
/// Consumed by [`crate::capabilities`] to derive [`crate::ModelCapabilities`]
/// and by `pmetal-models` to expose uniform architecture metadata without
/// duplicating per-family tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ArchitectureCapabilities {
    /// Usable in interactive chat (`pmetal infer`).
    pub chat: bool,
    /// Usable as a `pmetal serve` endpoint.
    pub serve: bool,
    /// Supports LoRA / QLoRA SFT (`pmetal train`).
    pub sft: bool,
    /// Compatible with Apple Neural Engine (`--ane` / `--backend ane`) when non-GGUF.
    pub ane: bool,
    /// Always a Mixture-of-Experts architecture (even when `num_experts` is omitted).
    pub moe: bool,
    /// Supports Per-Layer Embedding disk offload (`--ple-model`, `--ple-offload`).
    pub ple: bool,
    /// Supports Multi-Token Prediction (`--mtp`, `train-mtp`).
    pub mtp: bool,
    /// Compatible target/drafter for DFlash speculative decoding.
    pub dflash: bool,
    /// Supports looped-depth execution (`--loop-layers`).
    pub looped_depth: bool,
    /// Supports packed sequences during training.
    pub packed_seq: bool,
    /// Supports GGUF / MLX causal quantization (`pmetal quantize`).
    pub gguf_export: bool,
    /// Supports `reasoning_effort` control in chat template.
    pub reasoning_effort: bool,
    /// Bidirectional embedding encoder.
    pub embedding: bool,
    /// Block-diffusion language model.
    pub diffusion_lm: bool,
}

impl ArchitectureCapabilities {
    /// Default capability baseline for a causal LLM decoder.
    pub const fn causal_llm() -> Self {
        Self {
            chat: true,
            serve: true,
            sft: true,
            ane: false,
            moe: false,
            ple: false,
            mtp: false,
            dflash: false,
            looped_depth: false,
            packed_seq: true,
            gguf_export: true,
            reasoning_effort: false,
            embedding: false,
            diffusion_lm: false,
        }
    }

    /// Default capability baseline for a bidirectional encoder embedding model.
    pub const fn encoder() -> Self {
        Self {
            chat: false,
            serve: true,
            sft: false,
            ane: false,
            moe: false,
            ple: false,
            mtp: false,
            dflash: false,
            looped_depth: false,
            packed_seq: true,
            gguf_export: false,
            reasoning_effort: false,
            embedding: true,
            diffusion_lm: false,
        }
    }

    /// Default capability baseline for a block-diffusion language model.
    pub const fn diffusion_lm() -> Self {
        Self {
            chat: false,
            serve: false,
            sft: false,
            ane: false,
            moe: false,
            ple: false,
            mtp: false,
            dflash: false,
            looped_depth: false,
            packed_seq: false,
            gguf_export: false,
            reasoning_effort: false,
            embedding: false,
            diffusion_lm: true,
        }
    }

    /// Set ANE compatibility.
    pub const fn with_ane(mut self, ane: bool) -> Self {
        self.ane = ane;
        self
    }

    /// Mark architecture as always-MoE.
    pub const fn with_moe(mut self, moe: bool) -> Self {
        self.moe = moe;
        self
    }

    /// Set Per-Layer Embedding offload support.
    pub const fn with_ple(mut self, ple: bool) -> Self {
        self.ple = ple;
        self
    }

    /// Set Multi-Token Prediction support.
    pub const fn with_mtp(mut self, mtp: bool) -> Self {
        self.mtp = mtp;
        self
    }

    /// Set DFlash speculative decoding support.
    pub const fn with_dflash(mut self, dflash: bool) -> Self {
        self.dflash = dflash;
        self
    }

    /// Set looped-depth execution support.
    pub const fn with_looped_depth(mut self, looped_depth: bool) -> Self {
        self.looped_depth = looped_depth;
        self
    }

    /// Set packed sequence training support.
    pub const fn with_packed_seq(mut self, packed_seq: bool) -> Self {
        self.packed_seq = packed_seq;
        self
    }

    /// Set `reasoning_effort` chat template support.
    pub const fn with_reasoning_effort(mut self, reasoning_effort: bool) -> Self {
        self.reasoning_effort = reasoning_effort;
        self
    }
}

/// Declarative specification for one supported PMetal architecture.
///
/// Serves as the single source of truth shared between `pmetal-core`
/// (`capabilities`) and `pmetal-models` (`ModelArchitecture`, `resolve`,
/// `DynamicModel`, and `MoeOffloadable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchitectureSpec {
    /// Bare Rust variant identifier (e.g. `"Llama"`, `"Qwen3Next"`).
    pub id: &'static str,
    /// Human-readable display name used by `ModelArchitecture`'s `Display`.
    pub display_name: &'static str,
    /// Family label reported by [`crate::ModelProfile::family`].
    pub profile_family: &'static str,
    /// Canonical `model_type` aliases routed to this architecture; index `0` is
    /// the primary `model_type`.
    pub model_types: &'static [&'static str],
    /// Exact lower-cased HuggingFace `architectures` class names routed to this
    /// architecture.
    pub classes: &'static [&'static str],
    /// Whether the loader honours `DynamicModelLoadOptions::keep_quantized`.
    pub keeps_quantized_packed: bool,
    /// Whether SSD/NVMe routed-expert offloading (`MoeOffloadable`) is wired up.
    pub supports_moe_offload: bool,
    /// Whether this architecture family supports vision / multimodal inputs.
    pub supports_vision: bool,
    /// Whether LoRA / QLoRA adapter attachment is supported on this architecture.
    pub supports_lora: bool,
    /// Static capability metadata for surfaces and job pickers.
    pub capabilities: ArchitectureCapabilities,
}

impl ArchitectureSpec {
    /// The architecture's primary canonical `model_type` string.
    pub const fn primary_model_type(&self) -> &'static str {
        self.model_types[0]
    }
}

/// Encoder family prefixes recognised by [`is_encoder_class`].
///
/// Paired with [`ENCODER_CLASS_HEADS`] so `BertForMaskedLM`, `RobertaModel`,
/// `XLMRobertaForTokenClassification`, and `ModernBertModel` route to `Bert`
/// while `AlbertModel` and `DebertaModel` do not.
pub const ENCODER_CLASS_PREFIXES: &[&str] = &[
    "bert",
    "roberta",
    "xlmroberta",
    "camembert",
    "distilbert",
    "modernbert",
];

/// Encoder task-head suffixes paired with [`ENCODER_CLASS_PREFIXES`].
pub const ENCODER_CLASS_HEADS: &[&str] = &[
    "model",
    "formaskedlm",
    "forsequenceclassification",
    "fortokenclassification",
    "forquestionanswering",
    "formultiplechoice",
    "forpretraining",
    "fornextsentenceprediction",
    "lmheadmodel",
];

/// Whether a lower-cased HuggingFace class name is a supported BERT / RoBERTa /
/// ModernBERT encoder class.
pub fn is_encoder_class(lower: &str) -> bool {
    ENCODER_CLASS_PREFIXES.iter().any(|prefix| {
        lower
            .strip_prefix(prefix)
            .is_some_and(|head| ENCODER_CLASS_HEADS.contains(&head))
    })
}

/// Const string equality helper for compile-time sync assertions between
/// [`ARCHITECTURE_REGISTRY`] and downstream architecture enums.
pub const fn const_str_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Single source-of-truth declarative registry of every architecture supported
/// by PMetal, ordered identically to `pmetal_models::ModelArchitecture::ALL`.
pub const ARCHITECTURE_REGISTRY: &[ArchitectureSpec] = &[
    ArchitectureSpec {
        id: "Llama",
        display_name: "Llama",
        profile_family: "Llama",
        model_types: &["llama", "llama3"],
        classes: &["llamaforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_ane(true),
    },
    ArchitectureSpec {
        id: "Llama4",
        display_name: "Llama 4",
        profile_family: "Llama 4",
        model_types: &["llama4", "llama4_text"],
        classes: &["llama4forcausallm", "llama4forconditionalgeneration"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Qwen2",
        display_name: "Qwen 2",
        profile_family: "Qwen 2 / 2.5",
        model_types: &[
            "qwen2",
            "qwen2_5",
            "qwen2_vl",
            "qwen2_vl_text",
            "qwen2_5_vl",
            "qwen2_5_vl_text",
            "qwen2_5_omni",
            "qwen2_audio",
        ],
        classes: &[
            "qwen2forcausallm",
            "qwen2vlforconditionalgeneration",
            "qwen2_5_vlforconditionalgeneration",
            "qwen2_5omniforconditionalgeneration",
            "qwen2audioforconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_ane(true),
    },
    ArchitectureSpec {
        id: "Qwen3",
        display_name: "Qwen 3",
        profile_family: "Qwen 3",
        model_types: &["qwen3", "qwen3_vl", "qwen3_vl_text"],
        classes: &["qwen3forcausallm", "qwen3vlforconditionalgeneration"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_ane(true)
            .with_dflash(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "Qwen3MoE",
        display_name: "Qwen 3 MoE",
        profile_family: "Qwen 3 MoE",
        model_types: &[
            "qwen3_moe",
            "qwen3moe",
            "qwen3_vl_moe",
            "qwen3_vl_moe_text",
            "qwen3_omni_moe",
        ],
        classes: &[
            "qwen3moeforcausallm",
            "qwen3vlmoeforconditionalgeneration",
            "qwen3omnimoeforconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_moe(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "Mixtral",
        display_name: "Mixtral",
        profile_family: "Mixtral",
        model_types: &["mixtral"],
        classes: &["mixtralforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Olmoe",
        display_name: "OLMoE",
        profile_family: "OLMoE",
        model_types: &["olmoe"],
        classes: &["olmoeforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Glm4Moe",
        display_name: "GLM-4.5 MoE",
        profile_family: "GLM-4.5 MoE",
        model_types: &["glm4_moe", "glm4moe", "glm4_moe_lite", "glm4moelite"],
        classes: &["glm4moeforcausallm", "glm4moeliteforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Gemma",
        display_name: "Gemma",
        profile_family: "Gemma",
        model_types: &["gemma", "gemma2", "gemma3", "gemma3_text"],
        classes: &[
            "gemmaforcausallm",
            "gemma2forcausallm",
            "gemma3forcausallm",
            "gemma3forconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_ane(true),
    },
    ArchitectureSpec {
        id: "Mistral",
        display_name: "Mistral",
        profile_family: "Mistral",
        model_types: &["mistral", "mistral3", "ministral", "ministral3", "pixtral"],
        classes: &[
            "mistralforcausallm",
            "mistral3forconditionalgeneration",
            "mistral3model",
            "ministral3forcausallm",
            "pixtralforconditionalgeneration",
            "pixtralvisionmodel",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_ane(true),
    },
    ArchitectureSpec {
        id: "Phi",
        display_name: "Phi",
        profile_family: "Phi",
        // `ModelArchitecture::Phi` is a Phi-3 implementation; `model_type: "phi"`
        // is Phi-1 / Phi-1.5 / Phi-2 and is explicitly declined in `REFUSALS`.
        model_types: &["phi3"],
        classes: &["phi3forcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_ane(true),
    },
    ArchitectureSpec {
        id: "Phi4",
        display_name: "Phi 4",
        profile_family: "Phi",
        model_types: &["phi4"],
        classes: &[],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_ane(true),
    },
    ArchitectureSpec {
        id: "DeepSeek",
        display_name: "DeepSeek",
        profile_family: "DeepSeek",
        model_types: &[
            "deepseek_v2",
            "deepseek_v3",
            "deepseek_v32",
            // GGUF spelling of V2 and V3.
            "deepseek2",
            // GLM-5 DSA shares DeepSeek-V3 MLA + Lightning Indexer + group-routed MoE.
            "glm_moe_dsa",
            // Kimi K2 / K2.5 / VL use DeepSeek-V3 MLA + MoE trunk.
            "kimi_k2",
            "kimi_k25",
            "kimi_vl",
        ],
        classes: &[
            "deepseekv2forcausallm",
            "deepseekv3forcausallm",
            "deepseekv32forcausallm",
            "glmmoedsaforcausallm",
            "kimik2forcausallm",
            "kimik25forconditionalgeneration",
            "kimivlforconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Cohere",
        display_name: "Cohere",
        profile_family: "Cohere Command",
        model_types: &["cohere", "cohere2", "command_r", "command-r"],
        classes: &["cohereforcausallm", "cohere2forcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm(),
    },
    ArchitectureSpec {
        id: "Granite",
        display_name: "Granite",
        profile_family: "Granite",
        model_types: &[
            "granite",
            "granitemoe",
            "granitemoeshared",
            "granitemoehybrid",
        ],
        classes: &[
            "graniteforcausallm",
            "granitemoeforcausallm",
            "granitemoesharedforcausallm",
            "granitemoehybridforcausallm",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm(),
    },
    ArchitectureSpec {
        id: "NemotronH",
        display_name: "NemotronH",
        profile_family: "Nemotron-H",
        model_types: &["nemotron_h", "nemotronh", "nemotron-h"],
        classes: &["nemotronhforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm(),
    },
    ArchitectureSpec {
        id: "Qwen3Next",
        display_name: "Qwen 3.5 / 3.6",
        profile_family: "Qwen 3.5 / 3.6",
        model_types: &[
            "qwen3_next",
            "qwen3next",
            "qwen3_5",
            "qwen3.5",
            "qwen35",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen35moe",
            "qwen3_5_moe_text",
            "qwen3_6",
            "qwen3.6",
            "qwen3_6_text",
            "qwen3_6_moe",
            "qwen3_6_moe_text",
            "fish_omni",
            "fish_omni_text",
            "fish_qwen3_omni",
            "minicpmo",
        ],
        classes: &[
            "qwen3nextforcausallm",
            "qwen3_5forconditionalgeneration",
            "qwen3_5forcausallm",
            "qwen3_5model",
            "qwen3_5moeforconditionalgeneration",
            "qwen3_5moeforcausallm",
            "qwen3_6forconditionalgeneration",
            "qwen3_6forcausallm",
            "qwen3_6moeforconditionalgeneration",
            "qwen3_6moeforcausallm",
            "fishomnimodel",
            "fishqwen3omniforconditionalgeneration",
            "minicpmo",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_packed_seq(false)
            .with_mtp(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "GptOss",
        display_name: "GPT-OSS",
        profile_family: "GPT-OSS",
        model_types: &["gpt_oss", "gptoss", "gpt-oss"],
        classes: &["gptossforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_moe(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "Gemma4",
        display_name: "Gemma 4",
        profile_family: "Gemma 4",
        model_types: &[
            "gemma4",
            "gemma4_text",
            "gemma4_unified",
            "gemma4_unified_text",
        ],
        classes: &[
            "gemma4forcausallm",
            "gemma4forconditionalgeneration",
            "gemma4unifiedforconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_ple(true)
            .with_mtp(true),
    },
    ArchitectureSpec {
        id: "Bert",
        display_name: "BERT",
        profile_family: "Encoder Embedding",
        model_types: &[
            "bert",
            "roberta",
            "xlm-roberta",
            "xlm_roberta",
            "camembert",
            "distilbert",
            "modernbert",
        ],
        // Encoder class names match via `is_encoder_class`.
        classes: &[],
        keeps_quantized_packed: false,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::encoder(),
    },
    ArchitectureSpec {
        id: "DiffusionGemma",
        display_name: "DiffusionGemma",
        profile_family: "DiffusionGemma",
        model_types: &["diffusion_gemma", "diffusion_gemma_text"],
        classes: &["diffusiongemmaforblockdiffusion"],
        keeps_quantized_packed: false,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::diffusion_lm(),
    },
    ArchitectureSpec {
        id: "Mllama",
        display_name: "Llama 3.2 Vision (Mllama)",
        profile_family: "Llama 3.2 Vision",
        model_types: &["mllama", "mllama_text_model"],
        classes: &["mllamaforconditionalgeneration", "mllamaforcausallm"],
        keeps_quantized_packed: false,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm(),
    },
    ArchitectureSpec {
        id: "Qwen4Exp",
        display_name: "Qwen4 (Qwen4-MoE / Qwen3.8-Flash-Next)",
        profile_family: "Qwen 4 / 3.8 Next",
        model_types: &[
            "qwen4_exp",
            "qwen4_exp_text",
            "qwen4_moe",
            "qwen4_moe_text",
            "qwen4exp",
            "qwen4moe",
        ],
        classes: &[
            "qwen4expforconditionalgeneration",
            "qwen4expforcausallm",
            "qwen4moeforconditionalgeneration",
            "qwen4moeforcausallm",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_packed_seq(false)
            .with_ple(true)
            .with_looped_depth(true)
            .with_mtp(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "Inkling2",
        display_name: "Inkling 2",
        profile_family: "Inkling 2",
        model_types: &[
            "inkling2",
            "inkling2_text",
            "inkling2_loop",
            "inkling2_loop_text",
        ],
        classes: &[
            "inkling2forcausallm",
            "inkling2forconditionalgeneration",
            "inkling2loopforcausallm",
            "inkling2loopforconditionalgeneration",
            "inkling2model",
            "inkling2loopmodel",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_looped_depth(true),
    },
    ArchitectureSpec {
        id: "MuseGlimmer",
        display_name: "Muse Glimmer",
        profile_family: "MuseGlimmer",
        model_types: &["muse_glimmer", "muse_glimmer_text"],
        classes: &[
            "museglimmerforconditionalgeneration",
            "museglimmerforcausallm",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: true,
        supports_lora: false,
        capabilities: ArchitectureCapabilities::causal_llm(),
    },
    ArchitectureSpec {
        id: "Nanbeige",
        display_name: "Nanbeige",
        profile_family: "Nanbeige",
        model_types: &["nanbeige"],
        classes: &["nanbeigeforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_looped_depth(true),
    },
    ArchitectureSpec {
        id: "Lfm3",
        display_name: "LFM3",
        profile_family: "LFM3",
        model_types: &["lfm3"],
        classes: &["lfm3forcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm(),
    },
    ArchitectureSpec {
        id: "MiniCpm5MoE",
        display_name: "MiniCPM5 MoE",
        profile_family: "MiniCPM5 MoE",
        model_types: &["minicpm5_moe"],
        classes: &["minicpm5moeforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Lfm2",
        display_name: "LFM2 / LFM2.5",
        profile_family: "LFM2",
        model_types: &["lfm2"],
        classes: &["lfm2forcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: false,
        supports_vision: false,
        supports_lora: false,
        capabilities: ArchitectureCapabilities::causal_llm().with_packed_seq(false),
    },
    ArchitectureSpec {
        id: "Lfm2Moe",
        display_name: "LFM2 MoE",
        profile_family: "LFM2 MoE",
        model_types: &["lfm2_moe", "lfm2moe", "lfm2_5_moe"],
        classes: &["lfm2moeforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_packed_seq(false)
            .with_moe(true),
    },
    ArchitectureSpec {
        id: "Flint",
        display_name: "Flint",
        profile_family: "Flint",
        model_types: &["flint", "flint_moe"],
        classes: &["flintforcausallm", "flintmoeforcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "MiniMaxM3",
        display_name: "MiniMax M3",
        profile_family: "MiniMax M3",
        model_types: &[
            "minimax_m3",
            "minimax_m3_text",
            "minimax_m3_flash",
            "minimax_m3_vl",
        ],
        classes: &[
            "minimaxm3forcausallm",
            "minimaxm3flashforcausallm",
            "minimaxm3sparseforconditionalgeneration",
            "minimaxm3sparseforcausallm",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_moe(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "Step5",
        display_name: "Step 5",
        profile_family: "Step 5",
        model_types: &["step5", "step5_text"],
        classes: &["step5forcausallm"],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_moe(true)
            .with_reasoning_effort(true),
    },
    ArchitectureSpec {
        id: "DeepSeekV4",
        display_name: "DeepSeek V4 / V4.1",
        profile_family: "DeepSeek",
        model_types: &[
            "deepseek_v4",
            "deepseek_v41",
            "deepseek_v41_text",
            "memt_deepseek_v4",
        ],
        classes: &[
            "deepseekv4forcausallm",
            "deepseekv41forcausallm",
            "memtdeepseekv4forcausallm",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: false,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm()
            .with_moe(true)
            .with_ple(true)
            .with_mtp(true),
    },
    ArchitectureSpec {
        id: "KimiLinear",
        display_name: "Kimi Linear / K3",
        profile_family: "Kimi",
        model_types: &["kimi_linear", "kimi_k3", "kimi_k31"],
        classes: &[
            "kimilinearforcausallm",
            "kimik3forconditionalgeneration",
            "kimik31forconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
    ArchitectureSpec {
        id: "Mistral4",
        display_name: "Mistral 4",
        profile_family: "Mistral",
        model_types: &["mistral4", "mistral_large4"],
        classes: &[
            "mistral4forcausallm",
            "mistrallarge4forconditionalgeneration",
        ],
        keeps_quantized_packed: true,
        supports_moe_offload: true,
        supports_vision: true,
        supports_lora: true,
        capabilities: ArchitectureCapabilities::causal_llm().with_moe(true),
    },
];

/// Look up an [`ArchitectureSpec`] by its bare variant identifier (e.g. `"Llama"`).
pub fn architecture_spec_by_id(id: &str) -> Option<&'static ArchitectureSpec> {
    ARCHITECTURE_REGISTRY.iter().find(|spec| spec.id == id)
}

/// Look up the [`ArchitectureSpec`] for a `model_type` (canonicalised via
/// [`canonical_model_type`], without heap allocation).
pub fn architecture_spec_for_model_type(model_type: &str) -> Option<&'static ArchitectureSpec> {
    let canonical = canonical_model_type_slice(model_type);
    ARCHITECTURE_REGISTRY.iter().find(|spec| {
        spec.model_types
            .iter()
            .any(|t| canonical.eq_ignore_ascii_case(t))
    })
}

fn is_encoder_class_ascii(class: &str) -> bool {
    ENCODER_CLASS_PREFIXES.iter().any(|prefix| {
        class.len() >= prefix.len() && class[..prefix.len()].eq_ignore_ascii_case(prefix) && {
            let head = &class[prefix.len()..];
            ENCODER_CLASS_HEADS
                .iter()
                .any(|h| head.eq_ignore_ascii_case(h))
        }
    })
}

/// Look up the [`ArchitectureSpec`] for a HuggingFace `architectures` class
/// name (matched whole, case-insensitively, including encoder prefix/head pairs).
pub fn architecture_spec_for_class(class: &str) -> Option<&'static ArchitectureSpec> {
    ARCHITECTURE_REGISTRY
        .iter()
        .find(|spec| spec.classes.iter().any(|c| class.eq_ignore_ascii_case(c)))
        .or_else(|| {
            is_encoder_class_ascii(class)
                .then(|| architecture_spec_by_id("Bert"))
                .flatten()
        })
}

/// Primary `model_type` strings of every architecture that supports SSD/NVMe
/// MoE expert offloading, in registry order.
pub fn moe_offload_primary_types() -> impl Iterator<Item = &'static str> {
    ARCHITECTURE_REGISTRY
        .iter()
        .filter(|spec| spec.supports_moe_offload)
        .map(ArchitectureSpec::primary_model_type)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_top_level_type_decides_not_the_wrapped_tower() {
        let kimi = json!({"model_type": "kimi_k25", "text_config": {"model_type": "kimi_k2"}});
        assert_eq!(effective_model_type(&kimi).as_deref(), Some("kimi_k25"));
        let nested_only = json!({"text_config": {"model_type": "Qwen3_5_Text"}});
        assert_eq!(
            effective_model_type(&nested_only).as_deref(),
            Some("qwen3_5_text")
        );
        assert_eq!(effective_model_type(&json!({"model_type": ""})), None);
    }

    #[test]
    fn a_bundled_mtp_head_is_the_base_type() {
        assert_eq!(canonical_model_type("Qwen3_6_MoE_MTP"), "qwen3_6_moe");
        assert_eq!(canonical_model_type("llama"), "llama");
    }

    #[test]
    fn classes_are_read_as_written() {
        let config = json!({"architectures": ["LlamaForCausalLM", 7, "X"]});
        assert_eq!(config_architectures(&config), ["LlamaForCausalLM", "X"]);
        assert!(config_architectures(&json!({})).is_empty());
    }

    #[test]
    fn index_topk_is_found_on_the_wrapper_or_the_tower() {
        assert_eq!(index_topk(&json!({"index_topk": 2048})), Some(2048));
        assert_eq!(
            index_topk(&json!({"text_config": {"index_topk": 512}})),
            Some(512)
        );
        assert_eq!(index_topk(&json!({"model_type": "deepseek_v3"})), None);
    }

    #[test]
    fn a_refusal_names_its_family_by_type_or_by_class() {
        let by_type = unsupported_family("llava", &[]).expect("refused");
        assert_eq!(by_type.family, "LLaVA");
        let by_class = unsupported_family(
            "a_custom_type",
            &["LightOnOCRForConditionalGeneration".to_string()],
        )
        .expect("refused");
        assert_eq!(by_class.family, "LightOnOCR");
        let glm5 = unsupported_family(
            "a_custom_type",
            &["Glm5NextForConditionalGeneration".to_string()],
        )
        .expect("refused");
        assert_eq!(glm5.family, "GLM-5");
        assert!(unsupported_family("llama", &["LlamaForCausalLM".to_string()]).is_none());
        // Supported aliases no longer appear in REFUSALS.
        for supported in [
            "kimi_k2",
            "kimi_k25",
            "kimi_k3",
            "kimi_k31",
            "kimi_vl",
            "kimi_linear",
            "deepseek_v4",
            "deepseek_v41",
            "deepseek_v41_text",
            "memt_deepseek_v4",
            "mistral3",
            "mistral4",
            "mistral_large4",
            "ministral",
            "ministral3",
            "pixtral",
            "qwen2_audio",
            "qwen2_5_omni",
            "qwen3_omni_moe",
            "fish_qwen3_omni",
        ] {
            assert!(
                unsupported_family(supported, &[]).is_none(),
                "{supported} should be supported"
            );
        }
        // A refused type wins over a supported-looking class.
        assert_eq!(
            unsupported_family("glm5_next", &["DeepseekV3ForCausalLM".to_string()])
                .expect("refused")
                .family,
            "GLM-5"
        );
    }

    #[test]
    fn hub_refusals_follow_type_then_class_resolution() {
        for (model_type, classes, refused) in [
            ("vendor", vec!["LlavaForConditionalGeneration"], true),
            ("qwen3", vec!["LlavaForConditionalGeneration"], false),
            ("llava", vec!["Qwen3ForCausalLM"], true),
            (
                "vendor",
                vec!["LlavaForConditionalGeneration", "Qwen3ForCausalLM"],
                false,
            ),
        ] {
            let cfg = json!({"model_type": model_type, "architectures": classes});
            assert_eq!(declined_family(&cfg).is_some(), refused, "{cfg}");
        }
    }

    #[test]
    fn trending_2026_refusals_report_exact_family_names() {
        let cases = [
            ("lfm3_vl", "LFM2 / LFM3 multimodal"),
            ("lfm3_omni", "LFM2 / LFM3 multimodal"),
            ("lfm3_audio", "LFM2 / LFM3 multimodal"),
            ("glm5_next", "GLM-5"),
            ("gemma3n", "Gemma 3n"),
            ("deepseek_vl", "DeepSeek vision-language"),
            ("voxtral", "Voxtral"),
            ("minimax_m2", "MiniMax-M2"),
            ("granite_docling", "Granite vision"),
            ("granite_docling_text", "Granite vision"),
            ("bailing_moe_v3_vl", "Ling / Ring (Bailing)"),
            (
                "gemma4_unified_assistant",
                "Gemma 4 assistant (MTP drafter)",
            ),
            ("ergo", "Amazon Ergo"),
            ("molmo3", "Molmo 3"),
            ("mistral_contrastive", "Mistral Multimodal Embed"),
        ];
        for (model_type, want_family) in cases {
            let got = unsupported_family(model_type, &[])
                .unwrap_or_else(|| panic!("{model_type} should be refused"));
            assert_eq!(got.family, want_family, "model_type={model_type}");
        }
    }

    #[test]
    fn no_type_or_class_is_listed_twice() {
        let mut seen = std::collections::HashMap::new();
        for (family, model_type) in refused_model_types() {
            if let Some(other) = seen.insert(model_type, family) {
                assert_eq!(other, family, "{model_type} is in two refusal rows");
            }
        }
        let mut classes = std::collections::HashMap::new();
        for (family, class) in refused_classes() {
            assert_eq!(class, class.to_lowercase(), "{class} must be lower case");
            if let Some(other) = classes.insert(class, family) {
                assert_eq!(other, family, "{class} is in two refusal rows");
            }
        }
    }

    #[test]
    fn architecture_registry_is_complete_canonical_and_collision_free() {
        let mut seen_ids = std::collections::HashSet::new();
        let mut seen_aliases = std::collections::HashMap::new();
        let mut seen_classes = std::collections::HashMap::new();

        for spec in ARCHITECTURE_REGISTRY {
            assert!(!spec.id.is_empty(), "spec id must not be empty");
            assert!(
                !spec.display_name.is_empty(),
                "{}: display_name must not be empty",
                spec.id
            );
            assert!(
                !spec.profile_family.is_empty(),
                "{}: profile_family must not be empty",
                spec.id
            );
            assert!(
                !spec.model_types.is_empty(),
                "{}: must declare at least one model_type",
                spec.id
            );
            assert!(
                seen_ids.insert(spec.id),
                "duplicate architecture spec id: {}",
                spec.id
            );

            for &alias in spec.model_types {
                assert_eq!(
                    alias,
                    canonical_model_type(alias),
                    "{}: alias {alias:?} is not canonical",
                    spec.id
                );
                if let Some(prev) = seen_aliases.insert(alias, spec.id) {
                    panic!(
                        "duplicate model_type alias {alias:?} claimed by both {prev} and {}",
                        spec.id
                    );
                }
                assert_eq!(
                    architecture_spec_for_model_type(alias).map(|s| s.id),
                    Some(spec.id),
                    "lookup mismatch for alias {alias:?}"
                );
            }

            for &class in spec.classes {
                assert_eq!(
                    class,
                    class.to_lowercase(),
                    "{}: class {class:?} must be lower case",
                    spec.id
                );
                if let Some(prev) = seen_classes.insert(class, spec.id) {
                    panic!(
                        "duplicate class name {class:?} claimed by both {prev} and {}",
                        spec.id
                    );
                }
                assert_eq!(
                    architecture_spec_for_class(class).map(|s| s.id),
                    Some(spec.id),
                    "lookup mismatch for class {class:?}"
                );
            }
        }

        // Exactly 36 architectures and 20 MoE-offloadable architectures.
        assert_eq!(ARCHITECTURE_REGISTRY.len(), 36);
        assert_eq!(moe_offload_primary_types().count(), 20);
    }

    #[test]
    fn architecture_registry_is_disjoint_from_refusals() {
        for (family, model_type) in refused_model_types() {
            assert!(
                architecture_spec_for_model_type(model_type).is_none(),
                "{model_type} ({family}) is in both ARCHITECTURE_REGISTRY and REFUSALS"
            );
        }
        for (family, class) in refused_classes() {
            assert!(
                architecture_spec_for_class(class).is_none(),
                "{class} ({family}) is in both ARCHITECTURE_REGISTRY and REFUSALS"
            );
        }
    }

    #[test]
    fn architecture_spec_lookup_canonicalizes_mtp_and_case() {
        assert_eq!(
            architecture_spec_for_model_type("Qwen3_5_MoE_MTP").map(|s| s.id),
            Some("Qwen3Next")
        );
        assert_eq!(
            architecture_spec_for_class("ModernBertModel").map(|s| s.id),
            Some("Bert")
        );
    }

    #[test]
    fn frontier_apple_silicon_families_are_registered_and_vl_variants_stay_refused() {
        for (mt, class, expected_id) in [
            ("lfm2_moe", "Lfm2MoeForCausalLM", "Lfm2Moe"),
            ("flint", "FlintForCausalLM", "Flint"),
            ("minimax_m3", "MiniMaxM3ForCausalLM", "MiniMaxM3"),
            (
                "minimax_m3_vl",
                "MiniMaxM3SparseForConditionalGeneration",
                "MiniMaxM3",
            ),
            ("step5", "Step5ForCausalLM", "Step5"),
        ] {
            let spec = architecture_spec_for_model_type(mt)
                .unwrap_or_else(|| panic!("{mt} must be registered"));
            assert_eq!(spec.id, expected_id);
            assert!(spec.supports_moe_offload);
            assert!(spec.capabilities.moe);
            assert_eq!(
                architecture_spec_for_class(class).map(|s| s.id),
                Some(expected_id)
            );
            assert!(unsupported_family(mt, &[]).is_none());
        }
        // Multimodal and unsupported preview variants remain explicitly refused.
        for refused in ["lfm2_vl", "step5_vl", "step5_preview"] {
            assert!(
                unsupported_family(refused, &[]).is_some(),
                "{refused} must remain refused"
            );
        }
        let preview = unsupported_family("step5_preview", &[]).unwrap();
        for mechanism in [
            "head-wise gates",
            "per-layer RoPE",
            "sparse attention",
            "router bias",
            "clipped SwiGLU",
        ] {
            assert!(
                preview.reason.contains(mechanism),
                "step5_preview refusal missing {mechanism:?}: {}",
                preview.reason
            );
        }
        assert!(architecture_spec_for_model_type("step5_preview").is_none());
    }

    #[test]
    fn supported_speech_models_are_not_declined_by_hub_fit() {
        for mt in [
            "qwen3_asr",
            "qwen3_tts",
            "cohere_asr",
            "cohere_asr_v2",
            "whisper",
        ] {
            let cfg = json!({ "model_type": mt });
            assert!(
                declined_family(&cfg).is_none(),
                "{mt} must not be rejected by declined_family"
            );
            assert!(
                unsupported_family(mt, &[]).is_some(),
                "{mt} must still be refused for causal-LLM routing"
            );
        }
        assert!(declined_family(&json!({ "model_type": "mistral4" })).is_none());
        assert!(declined_family(&json!({ "model_type": "mistral3" })).is_none());
        assert!(declined_family(&json!({ "model_type": "kimi_k2" })).is_none());
        assert!(declined_family(&json!({ "model_type": "kimi_k25" })).is_none());
        assert!(declined_family(&json!({ "model_type": "kimi_linear" })).is_none());
        assert!(declined_family(&json!({ "model_type": "deepseek_v4" })).is_none());
        assert!(declined_family(&json!({ "model_type": "qwen3_omni_moe" })).is_none());
        assert!(declined_family(&json!({ "model_type": "fish_omni" })).is_none());
        assert!(declined_family(&json!({ "model_type": "fish_qwen3_omni" })).is_none());
        assert!(declined_family(&json!({ "model_type": "minicpmo" })).is_none());
        for refused in [
            "glm5_next",
            "gemma3n",
            "deepseek_vl",
            "voxtral",
            "minimax_m2",
        ] {
            assert!(
                declined_family(&json!({ "model_type": refused })).is_some(),
                "{refused} must remain declined"
            );
        }
        assert!(
            declined_family(&json!({
                "model_type": "custom_ocr",
                "architectures": ["LightOnOCRForConditionalGeneration"]
            }))
            .is_some()
        );
    }

    #[test]
    fn wave_e_families_are_registered_and_lightonocr_remains_refused() {
        for (mt, class, expected_id, expect_vision, expect_moe_offload) in [
            (
                "qwen2_5_omni",
                "Qwen2_5OmniForConditionalGeneration",
                "Qwen2",
                true,
                false,
            ),
            (
                "qwen2_audio",
                "Qwen2AudioForConditionalGeneration",
                "Qwen2",
                true,
                false,
            ),
            (
                "qwen3_omni_moe",
                "Qwen3OmniMoeForConditionalGeneration",
                "Qwen3MoE",
                true,
                true,
            ),
            (
                "fish_qwen3_omni",
                "FishQwen3OmniForConditionalGeneration",
                "Qwen3Next",
                true,
                true,
            ),
            ("minicpmo", "MiniCPMO", "Qwen3Next", true, true),
            (
                "kimi_k25",
                "KimiK25ForConditionalGeneration",
                "DeepSeek",
                true,
                true,
            ),
            (
                "kimi_vl",
                "KimiVlForConditionalGeneration",
                "DeepSeek",
                true,
                true,
            ),
            (
                "deepseek_v4",
                "DeepseekV4ForCausalLM",
                "DeepSeekV4",
                false,
                true,
            ),
            (
                "deepseek_v41",
                "DeepseekV41ForCausalLM",
                "DeepSeekV4",
                false,
                true,
            ),
            (
                "deepseek_v41_text",
                "DeepseekV41ForCausalLM",
                "DeepSeekV4",
                false,
                true,
            ),
            (
                "memt_deepseek_v4",
                "MemtDeepseekV4ForCausalLM",
                "DeepSeekV4",
                false,
                true,
            ),
            (
                "kimi_linear",
                "KimiLinearForCausalLM",
                "KimiLinear",
                true,
                true,
            ),
            (
                "kimi_k3",
                "KimiK3ForConditionalGeneration",
                "KimiLinear",
                true,
                true,
            ),
            (
                "kimi_k31",
                "KimiK31ForConditionalGeneration",
                "KimiLinear",
                true,
                true,
            ),
            ("mistral4", "Mistral4ForCausalLM", "Mistral4", true, true),
            (
                "mistral_large4",
                "MistralLarge4ForConditionalGeneration",
                "Mistral4",
                true,
                true,
            ),
        ] {
            let spec = architecture_spec_for_model_type(mt)
                .unwrap_or_else(|| panic!("{mt} must be registered"));
            assert_eq!(spec.id, expected_id, "model_type={mt}");
            assert_eq!(spec.supports_vision, expect_vision, "model_type={mt}");
            assert_eq!(
                spec.supports_moe_offload, expect_moe_offload,
                "model_type={mt}"
            );
            assert_eq!(
                architecture_spec_for_class(class).map(|s| s.id),
                Some(expected_id),
                "class={class}"
            );
            assert!(unsupported_family(mt, &[]).is_none(), "model_type={mt}");
            assert!(
                unsupported_family("", &[class.to_string()]).is_none(),
                "class={class}"
            );
        }

        let ds4 = architecture_spec_by_id("DeepSeekV4").unwrap();
        assert!(ds4.capabilities.moe);
        assert!(ds4.capabilities.ple);
        assert!(ds4.capabilities.mtp);
        assert!(
            architecture_spec_by_id("MiniMaxM3")
                .unwrap()
                .supports_vision
        );
        assert!(architecture_spec_by_id("DeepSeek").unwrap().supports_vision);
        assert!(architecture_spec_by_id("Qwen3MoE").unwrap().supports_vision);

        let ocr = unsupported_family(
            "custom",
            &["LightOnOCRForConditionalGeneration".to_string()],
        )
        .expect("LightOnOCR must stay refused");
        assert_eq!(ocr.family, "LightOnOCR");
        assert!(architecture_spec_for_class("LightOnOCRForConditionalGeneration").is_none());
    }
}
