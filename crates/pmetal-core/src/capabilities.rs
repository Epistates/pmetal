//! Unified model capability & compatibility inspection (`ModelProfile`).
//!
//! Reads a checkpoint directory's manifests (`config.json`, `model_index.json`,
//! `speech_tokenizer/config.json`, `voices/*.safetensors`, `adapter_config.json`,
//! `training_info.json`, `*.gguf`) once, so CLI, GUI, TUI, and MCP agree on:
//! - Which category & sub-variant a model belongs to (`kokoro`, `qwen3_tts`
//!   `CustomVoice`/`VoiceDesign`/`Base`, `qwen3_asr`, `cohere_asr_v2`, `flux`,
//!   `kandinsky_sr`, `wan22_ti2v_5b`, `wan22_a14b`, `ltx_video`, `ace_music`,
//!   `qwen3_next`, `gemma4`, `bert`, `diffusion_gemma`, `clef`, etc.)
//! - Whether a family is explicitly declined by [`crate::model_type::declined_family`]
//! - Which jobs and per-model options are valid for that checkpoint.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model_type::{
    canonical_model_type, config_architectures, declined_family, effective_model_type,
    resolve_architecture,
};

/// Glimmer placeholder IDs advertised by config.json. Local processor files
/// and tower weights are checked separately when the modality is requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlimmerTokens {
    /// Still image placeholder.
    pub image: u32,
    /// Usable video placeholder, if distinct from the still image token.
    pub video: Option<u32>,
}

impl GlimmerTokens {
    /// Read the optional video ID independently so malformed video metadata
    /// cannot disable still images.
    pub fn from_config(config: &Value) -> Option<Self> {
        if !config["vision_config"].is_object()
            || config["model_type"]
                .as_str()
                .is_some_and(|t| canonical_model_type(t) == "muse_glimmer_text")
        {
            return None;
        }
        let id = |key: &str| u32::try_from(config[key].as_u64()?).ok();
        let image = id("image_token_id")?;
        let video = id("video_token_id").filter(|&v| v != image);
        Some(Self { image, video })
    }

    /// Require a video-capable checkpoint before reading any frames.
    pub fn require_video(self) -> Result<u32, &'static str> {
        self.video
            .ok_or("Glimmer video requires a u32 video_token_id distinct from image_token_id")
    }
}

/// High-level modality / task category of a model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCategory {
    /// Causal text decoder LLM.
    Llm,
    /// Vision-language (or omni) multimodal decoder.
    Vlm,
    /// Bidirectional encoder (BERT / RoBERTa / ModernBERT) for embeddings.
    Embedding,
    /// Discrete block-diffusion LM (DiffusionGemma).
    DiffusionLm,
    /// Text-to-speech synthesizer (Qwen3-TTS / Kokoro-82M).
    Tts,
    /// Speech-to-text / ASR recognizer (Qwen3-ASR, Cohere Transcribe 2.0, FishOmni, Whisper).
    Asr,
    /// Forced word aligner companion (`Qwen3-ForcedAligner`).
    ForcedAligner,
    /// Neural audio vocoder (`BigVGAN`).
    Vocoder,
    /// Text-to-song music generator (`ACE-Music-V1-Flash`).
    Music,
    /// Text-to-image / img2img diffusion generator (`FLUX.1`).
    ImageGen,
    /// Image & video super-resolution (`Kandinsky ImageSR 2.0`).
    ImageSr,
    /// Video generation diffusion model (`Wan2.2`, `Wan2.1`, `LTX-Video`).
    Video,
    /// System-One structured decision model (`Clef`).
    Decision,
    /// Speculative decoding draft model (`DFlash`, `Gemma4Assistant`).
    Drafter,
    /// LoRA / PEFT adapter referencing a base model.
    Adapter,
    /// Explicitly refused family (unsupported architecture).
    Refused,
    /// Unrecognized checkpoint layout.
    Unknown,
}

/// Text-to-speech sub-variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsVariant {
    /// Kokoro-82M acoustic StyleTTS2 + iSTFTNet.
    Kokoro,
    /// Qwen3-TTS named-speaker CustomVoice checkpoint.
    Qwen3CustomVoice,
    /// Qwen3-TTS prompt-described VoiceDesign checkpoint.
    Qwen3VoiceDesign,
    /// Qwen3-TTS reference-cloning Base checkpoint.
    Qwen3Base,
}

/// Speech-to-text sub-variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrVariant {
    /// Qwen3-ASR recognizer.
    Qwen3Asr,
    /// Cohere Transcribe 2.0 with built-in alignment heads.
    CohereAsrV2,
    /// Fish Audio Realtime1-Mini-Thinker omni audio model.
    FishOmni,
    /// OpenAI Whisper encoder-decoder recognizer.
    Whisper,
}

/// Image generation sub-variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageGenVariant {
    /// FLUX.1-schnell (distilled, guidance embeddings off).
    FluxSchnell,
    /// FLUX.1-dev (embedded CFG guidance).
    FluxDev,
}

/// Video generation sub-variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoVariant {
    /// Wan2.2 TI2V-5B (single dense 48-ch VAE, mod-32 grid).
    Wan22Ti2v5b,
    /// Wan2.2 T2V-A14B (dual MoE experts, text-only, mod-16 grid).
    Wan22T2vA14b,
    /// Wan2.2 I2V-A14B (dual MoE experts, image+last_image, mod-16 grid).
    Wan22I2vA14b,
    /// Wan2.1 T2V.
    Wan21T2v,
    /// Wan2.1 I2V.
    Wan21I2v,
    /// Lightricks LTX-Video.
    LtxVideo,
}

/// Fine-grained boolean flags and dynamic choices supported by a model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// Usable in interactive chat (`pmetal infer`).
    pub chat: bool,
    /// Usable as a `pmetal serve` endpoint.
    pub serve: bool,
    /// Supports LoRA / QLoRA SFT (`pmetal train`).
    pub sft: bool,
    /// Supports `--full` fine-tuning (`pmetal train --full`).
    pub full_finetune: bool,
    /// Compatible with Apple Neural Engine (`--ane` / `--backend ane`).
    pub ane: bool,
    /// Accepts `--image` vision inputs in `pmetal serve`.
    pub vision: bool,
    /// Accepts `--image` vision inputs directly in standalone `pmetal infer` / GUI Chat.
    pub chat_vision: bool,
    /// Accepts `--video` frame inputs in VLM chat/serve.
    pub video_input: bool,
    /// Accepts streaming/chunked audio input (`FishOmni`).
    pub audio_input: bool,
    /// Mixture-of-Experts architecture (supports SSD expert offload / routing flags / pack-experts).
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
    /// Decision / System-One model.
    pub decision: bool,
    /// Block-diffusion language model.
    pub diffusion_lm: bool,

    // -- TTS --
    /// Specific TTS family variant when `category == Tts`.
    pub tts_variant: Option<TtsVariant>,
    /// Qwen3-TTS model size tag (`"0b6"` / `"1b7"`), if known.
    pub tts_size: Option<String>,
    /// Whether style/voice `instructions` apply.
    pub takes_instructions: bool,
    /// Whether named speaker / voice packs apply (`--voice`).
    pub takes_voice: bool,
    /// Whether reference audio cloning applies (`--reference`).
    pub takes_reference: bool,
    /// Whether synthesis playback `speed` applies (Kokoro).
    pub takes_speed: bool,
    /// Whether sampling knobs (`seed`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_frames`, `text_input`) apply.
    pub takes_tts_sampling: bool,
    /// Whether `language` selection applies beyond default English/auto.
    pub takes_tts_language: bool,
    /// Discovered voice pack or speaker names (sorted).
    pub voices: Vec<String>,
    /// Supported language names (when advertised by config).
    pub languages: Vec<String>,

    // -- ASR --
    /// Specific ASR family variant when `category == Asr`.
    pub asr_variant: Option<AsrVariant>,
    /// Built-in word alignment without needing an external aligner.
    pub native_alignment: bool,
    /// Honors `--prompt` vocabulary hints.
    pub supports_prompt: bool,
    /// Accepts companion `--aligner` (`Qwen3-ForcedAligner`).
    pub supports_aligner: bool,
    /// Supports Cohere dictation formatting (`--mode`, `--no-punctuation`).
    pub supports_dictation_mode: bool,
    /// Eligible for `train-asr` (unquantized Qwen3-ASR).
    pub supports_asr_train: bool,

    // -- Image Gen --
    /// Specific image generator variant when `category == ImageGen`.
    pub image_variant: Option<ImageGenVariant>,
    /// Supports img2img editing (`--input` + `--strength`).
    pub supports_img2img: bool,
    /// Transformer uses embedded CFG guidance (`--guidance-scale`).
    pub supports_guidance_embeds: bool,

    // -- Video --
    /// Specific video generator variant when `category == Video`.
    pub video_variant: Option<VideoVariant>,
    /// Required spatial width/height divisor (`32` for Wan2.2-5B, `16` otherwise).
    pub dimension_divisor: Option<u32>,
    /// Supports optional first-frame conditioning image (`--image`).
    pub supports_image_cond: bool,
    /// Requires conditioning image (`Wan2.2-I2V-A14B`).
    pub requires_image_cond: bool,
    /// Supports last-frame interpolation (`--last-image`).
    pub supports_last_image: bool,
    /// Supports dual high/low-noise CFG (`--guidance-scale-2`).
    pub dual_guidance: bool,
}

/// Complete resolved profile of a local or Hub model checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Primary category used to filter pickers and workspace actions.
    pub category: ModelCategory,
    /// Human-readable family name (e.g. `"Kokoro-82M"`, `"Qwen 3.5"`, `"Wan2.2 TI2V-5B"`).
    pub family: String,
    /// Raw architecture / `model_type` identifier if present.
    pub architecture: Option<String>,
    /// Primary weight container format (`SafeTensors`, `GGUF`, `PyTorch`, ...).
    pub weights: Option<String>,
    /// Whether checkpoint carries quantization metadata.
    pub quantized: bool,
    /// Exact job keys in `pmetal-gui` / `pmetal-core` that this checkpoint can run.
    pub supported_jobs: Vec<String>,
    /// Structured capability flags and dynamic options.
    pub capabilities: ModelCapabilities,
    /// Refusal explanation when `category == ModelCategory::Refused`.
    pub unsupported_reason: Option<String>,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            category: ModelCategory::Unknown,
            family: "Unknown".to_string(),
            architecture: None,
            weights: None,
            quantized: false,
            supported_jobs: Vec::new(),
            capabilities: ModelCapabilities::default(),
            unsupported_reason: None,
        }
    }
}

fn read_json_file(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|v| (*v).to_string()).collect()
}

fn build_llm_profile(
    canon_type: &str,
    archs: &[String],
    config: &Value,
    weights: Option<&str>,
    quantized: bool,
) -> Option<ModelProfile> {
    let mut caps = ModelCapabilities {
        chat: true,
        serve: true,
        sft: true,
        full_finetune: !quantized,
        gguf_export: true,
        packed_seq: true,
        ..ModelCapabilities::default()
    };

    let arch_lower: Vec<String> = archs.iter().map(|a| a.to_lowercase()).collect();
    let has_class = |needle: &str| arch_lower.iter().any(|a| a == needle);

    // Clef / System-One decision models pair JointSchemaHead or model_type "clef"/"decision".
    if canon_type.starts_with("clef")
        || canon_type == "decision"
        || config.get("schema_heads").is_some()
        || has_class("decisionmodel")
    {
        caps.chat = false;
        caps.sft = false;
        caps.full_finetune = false;
        caps.gguf_export = false;
        caps.packed_seq = false;
        caps.decision = true;
        caps.vision = true;
        caps.video_input = true;
        return Some(ModelProfile {
            category: ModelCategory::Decision,
            family: "Clef Decision".to_string(),
            architecture: Some(canon_type.to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["decide", "serve"]),
            capabilities: caps,
            unsupported_reason: None,
        });
    }

    // DFlash draft models (drafter only).
    if canon_type.contains("dflash")
        || has_class("dflashdraftmodel")
        || has_class("dflash2draftmodel")
    {
        caps.chat = false;
        caps.serve = false;
        caps.sft = false;
        caps.full_finetune = false;
        caps.gguf_export = false;
        caps.dflash = true;
        return Some(ModelProfile {
            category: ModelCategory::Drafter,
            family: "DFlash Drafter".to_string(),
            architecture: Some(canon_type.to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["dflash", "train_draft"]),
            capabilities: caps,
            unsupported_reason: None,
        });
    }

    let matched_spec = match resolve_architecture(canon_type, archs) {
        Ok(spec) => spec,
        Err(refused) => {
            return Some(ModelProfile {
                category: ModelCategory::Refused,
                family: refused.family.to_string(),
                architecture: (!canon_type.is_empty()).then(|| canon_type.to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: Vec::new(),
                capabilities: ModelCapabilities::default(),
                unsupported_reason: Some(format!("{} — {}", refused.family, refused.reason)),
            });
        }
    };

    // DiffusionGemma discrete block diffusion LM.
    if matched_spec.is_some_and(|s| s.capabilities.diffusion_lm) {
        caps.chat = false;
        caps.serve = false;
        caps.sft = false;
        caps.full_finetune = false;
        caps.gguf_export = false;
        caps.packed_seq = false;
        caps.diffusion_lm = true;
        return Some(ModelProfile {
            category: ModelCategory::DiffusionLm,
            family: "DiffusionGemma".to_string(),
            architecture: Some(canon_type.to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["train_diffusion"]),
            capabilities: caps,
            unsupported_reason: None,
        });
    }

    // Bidirectional encoder family.
    if matched_spec.is_some_and(|s| s.capabilities.embedding) {
        caps.chat = false;
        caps.sft = false;
        caps.full_finetune = false;
        caps.gguf_export = false;
        caps.embedding = true;
        return Some(ModelProfile {
            category: ModelCategory::Embedding,
            family: if canon_type.is_empty() {
                "Encoder Embedding".to_string()
            } else {
                canon_type.to_string()
            },
            architecture: Some(canon_type.to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["embed_train", "serve"]),
            capabilities: caps,
            unsupported_reason: None,
        });
    }

    // A class-only Qwen VL config resolves to the same registry row as
    // its text-only sibling. Use the exact class that selected that row.
    let qwen_vl = matched_spec.is_some_and(|spec| {
        if spec.model_types.contains(&canon_type) {
            canon_type.contains("_vl")
        } else {
            arch_lower
                .iter()
                .find(|name| spec.classes.contains(&name.as_str()))
                .is_some_and(|name| name.ends_with("forconditionalgeneration"))
        }
    });
    let is_gguf = weights == Some("GGUF");
    let num_experts = config
        .get("num_local_experts")
        .or_else(|| config.get("num_experts"))
        .or_else(|| config.get("text_config").and_then(|t| t.get("num_experts")))
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|t| t.get("num_local_experts"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if num_experts > 1 {
        caps.moe = true;
    }

    let (family, matched) = if let Some(spec) = matched_spec {
        let sc = spec.capabilities;
        caps.chat = sc.chat;
        caps.serve = sc.serve;
        caps.sft = sc.sft;
        caps.packed_seq = sc.packed_seq;
        caps.gguf_export = sc.gguf_export;
        caps.ple = sc.ple;
        caps.mtp = sc.mtp;
        caps.dflash = sc.dflash;
        caps.looped_depth = sc.looped_depth;
        caps.reasoning_effort = sc.reasoning_effort;
        if sc.moe {
            caps.moe = true;
        }
        caps.ane = sc.ane && !is_gguf;

        // Per-alias and per-config capability refinements driven off the
        // declarative registry spec.
        let family = match spec.id {
            "Mllama" => {
                caps.vision = true;
                caps.chat_vision = false; // serve only until infer supports mllama
                spec.profile_family
            }
            "MuseGlimmer" => {
                let tokens = GlimmerTokens::from_config(config);
                caps.vision = tokens.is_some();
                caps.chat_vision = caps.vision;
                caps.video_input = tokens.is_some_and(|ids| ids.video.is_some());
                spec.profile_family
            }
            "Qwen2" if qwen_vl => {
                caps.ane = false;
                caps.vision = true;
                caps.video_input = true;
                caps.chat_vision = false; // pmetal serve VLM only currently
                "Qwen 2/2.5 VL"
            }
            "Qwen3" if qwen_vl => {
                caps.ane = false;
                caps.dflash = false;
                caps.vision = true;
                caps.video_input = true;
                caps.chat_vision = false;
                "Qwen 3 VL"
            }
            "Qwen3MoE" if qwen_vl => {
                caps.vision = true;
                caps.video_input = true;
                caps.chat_vision = false;
                "Qwen 3 VL MoE"
            }
            "Qwen3Next" => {
                let vision_enabled =
                    config.get("init_vision").and_then(Value::as_bool) != Some(false);
                let has_vision_cfg = vision_enabled
                    && (config.get("vision_config").is_some()
                        || config
                            .get("architectures")
                            .and_then(Value::as_array)
                            .is_some_and(|a| {
                                a.iter()
                                    .filter_map(Value::as_str)
                                    .any(|n| n.contains("ConditionalGeneration"))
                            }));
                if has_vision_cfg {
                    caps.vision = true;
                    caps.chat_vision = true;
                    caps.video_input = true;
                }
                if config.get("audio_config").is_some_and(Value::is_object)
                    && config.get("init_audio").and_then(Value::as_bool) != Some(false)
                {
                    caps.audio_input = true;
                }
                if canon_type.contains("moe")
                    || config
                        .get("num_experts")
                        .and_then(Value::as_u64)
                        .is_some_and(|n| n > 0)
                {
                    caps.moe = true;
                }
                if canon_type == "minicpmo" {
                    "MiniCPM-o 5.5"
                } else {
                    spec.profile_family
                }
            }
            "Qwen4Exp" => {
                if config.get("vision_config").is_some() {
                    caps.vision = true;
                    caps.chat_vision = true;
                    caps.video_input = true;
                }
                if canon_type.contains("moe") {
                    caps.moe = true;
                }
                spec.profile_family
            }
            "Gemma" => {
                caps.ane = canon_type == "gemma" && !is_gguf;
                spec.profile_family
            }
            "Gemma4" | "Inkling2" => {
                if config.get("vision_config").is_some() {
                    caps.vision = true;
                    caps.chat_vision = true;
                }
                spec.profile_family
            }
            "Granite" => {
                if canon_type.contains("moe") {
                    caps.moe = true;
                }
                spec.profile_family
            }
            _ => spec.profile_family,
        };
        (family, true)
    } else {
        ("", false)
    };

    if !matched && !is_gguf {
        return None;
    }
    let resolved_family = if matched {
        family.to_string()
    } else if !canon_type.is_empty() {
        canon_type.to_string()
    } else {
        "GGUF Model".to_string()
    };

    let supports_lora =
        matched_spec.is_some_and(|spec| spec.supports_lora) || (!matched && is_gguf);
    let mut jobs = vec!["serve"];
    if supports_lora {
        jobs.extend(["train", "grpo", "rlkd", "preference", "distill"]);
    } else {
        caps.sft = false;
    }
    jobs.extend([
        "eval",
        "bench",
        "bench_workload",
        "quantize",
        "imatrix",
        "merge",
        "tokenize",
        "ollama_modelfile",
    ]);
    if caps.moe {
        jobs.push("pack_experts");
    }
    if caps.dflash {
        jobs.extend(["dflash", "train_draft"]);
    }
    if caps.mtp {
        jobs.push("train_mtp");
    }

    Some(ModelProfile {
        category: if caps.vision {
            ModelCategory::Vlm
        } else {
            ModelCategory::Llm
        },
        family: resolved_family,
        architecture: (!canon_type.is_empty()).then(|| canon_type.to_string()),
        weights: weights.map(str::to_string),
        quantized,
        supported_jobs: s(&jobs),
        capabilities: caps,
        unsupported_reason: None,
    })
}

/// Locate the transformer trunk of a sentence-transformers directory.
/// Other checkpoints, including a standalone GGUF, keep their original path.
/// The pipeline loader validates all modules before projection.
pub fn transformer_dir(dir: &Path) -> std::path::PathBuf {
    let nested = || {
        let bytes = std::fs::read(dir.join("modules.json")).ok()?;
        let modules: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let first = modules.as_array()?.first()?;
        let path = first["path"].as_str()?;
        if first["type"].as_str()?.rsplit('.').next()? != "Transformer"
            || path.is_empty()
            || !crate::safetensors_index::is_safe_relative_path(path)
        {
            return None;
        }
        Some(dir.join(path))
    };
    nested().unwrap_or_else(|| dir.to_path_buf())
}

/// Inspect a checkpoint directory and resolve its exact [`ModelProfile`].
pub fn inspect_model_dir(
    dir: &Path,
    is_adapter: bool,
    weights: Option<&str>,
    quantized: bool,
    fallback_arch: Option<&str>,
) -> ModelProfile {
    if is_adapter {
        return ModelProfile {
            category: ModelCategory::Adapter,
            family: "LoRA Adapter".to_string(),
            architecture: fallback_arch.map(str::to_string),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["fuse", "eval", "quantize", "serve"]),
            capabilities: ModelCapabilities::default(),
            unsupported_reason: None,
        };
    }

    let trunk = transformer_dir(dir);
    let dir = trunk.as_path();
    // 1. Check ACE-Music bundle (`dit/` + `lm/` or `lm-mlx-*` or `audio_decoder/`).
    if dir.join("dit").is_dir()
        && (dir.join("lm").is_dir()
            || dir.join("lm-mlx-4bit").is_dir()
            || dir.join("lm-mlx-8bit").is_dir()
            || dir.join("audio_decoder").is_dir())
    {
        return ModelProfile {
            category: ModelCategory::Music,
            family: "ACE-Music-V1-Flash".to_string(),
            architecture: Some("ace_music".to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["compose", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                ..ModelCapabilities::default()
            },
            unsupported_reason: None,
        };
    }

    // 2. Check Diffusers `model_index.json` bundles (FLUX.1, Kandinsky ImageSR, Wan2.1/2.2, LTX-Video).
    if let Some(idx) = read_json_file(&dir.join("model_index.json")) {
        let class_name = idx
            .get("_class_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();

        if class_name.contains("flux") {
            let te_cfg = read_json_file(&dir.join("transformer").join("config.json"));
            let guidance_embeds = te_cfg
                .as_ref()
                .and_then(|c| c.get("guidance_embeds"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let variant = if guidance_embeds {
                ImageGenVariant::FluxDev
            } else {
                ImageGenVariant::FluxSchnell
            };
            return ModelProfile {
                category: ModelCategory::ImageGen,
                family: if guidance_embeds {
                    "FLUX.1-dev"
                } else {
                    "FLUX.1-schnell"
                }
                .to_string(),
                architecture: Some("flux".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["image", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    image_variant: Some(variant),
                    supports_img2img: true,
                    supports_guidance_embeds: guidance_embeds,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if class_name.contains("kandinsky") || class_name.contains("imagesr") {
            return ModelProfile {
                category: ModelCategory::ImageSr,
                family: "Kandinsky ImageSR 2.0".to_string(),
                architecture: Some("kandinsky_sr".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["upscale", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if class_name.contains("ltx") {
            return ModelProfile {
                category: ModelCategory::Video,
                family: "LTX-Video".to_string(),
                architecture: Some("ltx_video".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["video", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    video_variant: Some(VideoVariant::LtxVideo),
                    dimension_divisor: Some(32),
                    supports_image_cond: true,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if class_name.contains("wan") {
            let expand = idx
                .get("expand_timesteps")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let has_second = idx.get("transformer_2").is_some_and(|v| !v.is_null());
            let vae_cfg = read_json_file(&dir.join("vae").join("config.json"));
            let dit_cfg = read_json_file(&dir.join("transformer").join("config.json"));
            let z_dim = vae_cfg
                .as_ref()
                .and_then(|v| v.get("z_dim"))
                .and_then(Value::as_u64)
                .unwrap_or(16);
            let is_residual = vae_cfg
                .as_ref()
                .and_then(|v| v.get("is_residual"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let in_ch = dit_cfg
                .as_ref()
                .and_then(|v| v.get("in_channels"))
                .and_then(Value::as_u64)
                .unwrap_or(z_dim);

            let (variant, fam, div, img, req_img, last_img, dual) =
                if expand || (is_residual && z_dim == 48) {
                    (
                        VideoVariant::Wan22Ti2v5b,
                        "Wan2.2 TI2V-5B",
                        32,
                        true,
                        false,
                        false,
                        false,
                    )
                } else if has_second {
                    if in_ch > z_dim {
                        (
                            VideoVariant::Wan22I2vA14b,
                            "Wan2.2 I2V-A14B",
                            16,
                            true,
                            true,
                            true,
                            true,
                        )
                    } else {
                        (
                            VideoVariant::Wan22T2vA14b,
                            "Wan2.2 T2V-A14B",
                            16,
                            false,
                            false,
                            false,
                            true,
                        )
                    }
                } else if in_ch > z_dim {
                    (
                        VideoVariant::Wan21I2v,
                        "Wan2.1 I2V",
                        16,
                        true,
                        false,
                        true,
                        false,
                    )
                } else {
                    (
                        VideoVariant::Wan21T2v,
                        "Wan2.1 T2V",
                        16,
                        false,
                        false,
                        false,
                        false,
                    )
                };

            return ModelProfile {
                category: ModelCategory::Video,
                family: fam.to_string(),
                architecture: Some("wan".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["video", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    video_variant: Some(variant),
                    dimension_divisor: Some(div),
                    supports_image_cond: img,
                    requires_image_cond: req_img,
                    supports_last_image: last_img,
                    dual_guidance: dual,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }
    }

    // Also detect standalone Kandinsky ImageSR safetensors/config without model_index.json.
    if let Some(cfg) = read_json_file(&dir.join("transformer").join("config.json"))
        && cfg.get("in_visual_channels").is_some()
        && cfg.get("axes_dims").is_some()
    {
        return ModelProfile {
            category: ModelCategory::ImageSr,
            family: "Kandinsky ImageSR 2.0".to_string(),
            architecture: Some("kandinsky_sr".to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&["upscale", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                ..ModelCapabilities::default()
            },
            unsupported_reason: None,
        };
    }

    let config = read_json_file(&dir.join("config.json"));

    // 3. Kokoro-82M TTS (`model_type == "kokoro"` or `istftnet` + `plbert`).
    if let Some(cfg) = &config {
        let is_kokoro = cfg
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("kokoro"))
            || (cfg.get("istftnet").is_some() && cfg.get("plbert").is_some());
        if is_kokoro {
            let mut voices = Vec::new();
            let voices_dir = dir.join("voices");
            if let Ok(entries) = std::fs::read_dir(&voices_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                        && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    {
                        voices.push(stem.to_string());
                    }
                }
            }
            voices.sort();
            return ModelProfile {
                category: ModelCategory::Tts,
                family: "Kokoro-82M".to_string(),
                architecture: Some("kokoro".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["speak", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    tts_variant: Some(TtsVariant::Kokoro),
                    takes_voice: true,
                    takes_speed: true,
                    voices,
                    languages: s(&["auto", "en"]),
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }
    }

    // 4. Qwen3-TTS (`speech_tokenizer/config.json` + `talker_config`).
    if dir.join("speech_tokenizer").join("config.json").is_file()
        && let Some(cfg) = &config
    {
        let tts_kind = cfg
            .get("tts_model_type")
            .and_then(Value::as_str)
            .unwrap_or("custom_voice");
        let tts_size = cfg
            .get("tts_model_size")
            .and_then(Value::as_str)
            .map(str::to_string);
        let is_0b6 = tts_size.as_deref() == Some("0b6");

        let mut voices = cfg
            .get("talker_config")
            .and_then(|t| t.get("spk_id"))
            .and_then(Value::as_object)
            .map(|m| m.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        voices.sort();

        let mut languages = vec!["auto".to_string()];
        if let Some(langs) = cfg
            .get("talker_config")
            .and_then(|t| t.get("codec_language_id"))
            .and_then(Value::as_object)
        {
            let mut extra: Vec<String> = langs
                .keys()
                .filter(|k| !k.contains("dialect"))
                .cloned()
                .collect();
            extra.sort();
            languages.extend(extra);
        }

        let (variant, fam, takes_voice, takes_instructions, takes_ref, jobs) = match tts_kind {
            "voice_design" => (
                TtsVariant::Qwen3VoiceDesign,
                "Qwen3-TTS VoiceDesign",
                false,
                true,
                false,
                vec!["speak", "serve"],
            ),
            "base" => (
                TtsVariant::Qwen3Base,
                "Qwen3-TTS Base",
                false,
                false,
                true,
                vec!["speak", "train_tts", "serve"],
            ),
            _ => (
                TtsVariant::Qwen3CustomVoice,
                "Qwen3-TTS CustomVoice",
                true,
                !is_0b6,
                false,
                vec!["speak", "serve"],
            ),
        };

        return ModelProfile {
            category: ModelCategory::Tts,
            family: fam.to_string(),
            architecture: Some("qwen3_tts".to_string()),
            weights: weights.map(str::to_string),
            quantized,
            supported_jobs: s(&jobs),
            capabilities: ModelCapabilities {
                serve: true,
                tts_variant: Some(variant),
                tts_size,
                takes_instructions,
                takes_voice,
                takes_reference: takes_ref,
                takes_tts_sampling: true,
                takes_tts_language: true,
                voices,
                languages,
                ..ModelCapabilities::default()
            },
            unsupported_reason: None,
        };
    }

    // 5. Inspect `config.json` for ASR, ForcedAligner, Vocoder, LLM, VLM, Encoder, DiffusionLM, Decision, Refused.
    if let Some(cfg) = &config {
        let mt = effective_model_type(cfg).unwrap_or_default();
        let archs = config_architectures(cfg);
        let arch_lower: Vec<String> = archs.iter().map(|a| a.to_lowercase()).collect();

        // Forced Aligner (`Qwen3-ForcedAligner`)
        if mt == "qwen3_forced_aligner"
            || cfg
                .get("thinker_config")
                .and_then(|t| t.get("classify_num"))
                .is_some()
            || arch_lower.iter().any(|a| a.contains("forcedaligner"))
        {
            return ModelProfile {
                category: ModelCategory::ForcedAligner,
                family: "Qwen3 ForcedAligner".to_string(),
                architecture: Some(if mt.is_empty() {
                    "qwen3_forced_aligner".to_string()
                } else {
                    mt
                }),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["transcribe", "serve"]),
                capabilities: ModelCapabilities::default(),
                unsupported_reason: None,
            };
        }

        // ASR Models (Cohere Transcribe 2.0, FishOmni ASR/Thinker, Whisper, Qwen3-ASR)
        if matches!(mt.as_str(), "cohere_asr_v2" | "cohere_asr")
            || arch_lower
                .iter()
                .any(|a| a.contains("cohereasrv2") || a.contains("cohereasr"))
        {
            return ModelProfile {
                category: ModelCategory::Asr,
                family: "Cohere Transcribe 2.0".to_string(),
                architecture: Some(mt),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["transcribe", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    asr_variant: Some(AsrVariant::CohereAsrV2),
                    native_alignment: true,
                    supports_dictation_mode: true,
                    languages: s(&[
                        "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl",
                        "pt", "vi", "zh",
                    ]),
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if mt == "whisper"
            || arch_lower
                .iter()
                .any(|a| a == "whisperforconditionalgeneration")
        {
            return ModelProfile {
                category: ModelCategory::Asr,
                family: "Whisper ASR".to_string(),
                architecture: Some("whisper".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["transcribe", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    asr_variant: Some(AsrVariant::Whisper),
                    native_alignment: true,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if mt == "fish_omni" || arch_lower.iter().any(|a| a == "fishomnimodel") {
            return ModelProfile {
                category: ModelCategory::Asr,
                family: "Fish Audio Realtime1-Mini".to_string(),
                architecture: Some("fish_omni".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["transcribe", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    asr_variant: Some(AsrVariant::FishOmni),
                    supports_prompt: true,
                    audio_input: true,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if mt == "qwen3_asr"
            || arch_lower
                .iter()
                .any(|a| a == "qwen3asrforconditionalgeneration")
        {
            let mut jobs = vec!["transcribe", "serve"];
            if !quantized {
                jobs.push("train_asr");
            }
            return ModelProfile {
                category: ModelCategory::Asr,
                family: "Qwen3-ASR".to_string(),
                architecture: Some("qwen3_asr".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&jobs),
                capabilities: ModelCapabilities {
                    serve: true,
                    asr_variant: Some(AsrVariant::Qwen3Asr),
                    supports_prompt: true,
                    supports_aligner: true,
                    supports_asr_train: !quantized,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        // BigVGAN neural vocoder (`upsample_rates` + `resblock` without `istftnet`).
        if cfg.get("upsample_rates").is_some()
            && cfg.get("resblock").is_some()
            && cfg.get("istftnet").is_none()
        {
            return ModelProfile {
                category: ModelCategory::Vocoder,
                family: "BigVGAN Vocoder".to_string(),
                architecture: Some("bigvgan".to_string()),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["vocode"]),
                capabilities: ModelCapabilities::default(),
                unsupported_reason: None,
            };
        }

        // Gemma 4 assistant drafter (drafter only, declined as standalone).
        if matches!(mt.as_str(), "gemma4_assistant" | "gemma4_unified_assistant") {
            return ModelProfile {
                category: ModelCategory::Drafter,
                family: "Gemma 4 Assistant Drafter".to_string(),
                architecture: Some(mt),
                weights: weights.map(str::to_string),
                quantized,
                supported_jobs: s(&["train_mtp"]),
                capabilities: ModelCapabilities {
                    mtp: true,
                    ..ModelCapabilities::default()
                },
                unsupported_reason: None,
            };
        }

        if let Some(profile) = build_llm_profile(&mt, &archs, cfg, weights, quantized) {
            return profile;
        }
    }

    // 6. GGUF single-file or folder without config.json.
    if weights == Some("GGUF") {
        let mut caps = ModelCapabilities {
            chat: true,
            serve: true,
            gguf_export: false,
            ..ModelCapabilities::default()
        };
        let canon = fallback_arch.map(canonical_model_type).unwrap_or_default();
        if !canon.is_empty() && canon.contains("moe") {
            caps.moe = true;
        }
        return ModelProfile {
            category: ModelCategory::Llm,
            family: fallback_arch.unwrap_or("GGUF Checkpoint").to_string(),
            architecture: fallback_arch.map(str::to_string),
            weights: Some("GGUF".to_string()),
            quantized: true,
            supported_jobs: s(&["serve", "eval", "ollama_modelfile"]),
            capabilities: caps,
            unsupported_reason: None,
        };
    }

    ModelProfile {
        architecture: fallback_arch.map(str::to_string),
        weights: weights.map(str::to_string),
        quantized,
        ..ModelProfile::default()
    }
}

/// Infer a best-effort [`ModelProfile`] from a Hub repository id or local
/// reference string before the weights are downloaded to disk.
pub fn inspect_model_id(id: &str) -> ModelProfile {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return ModelProfile::default();
    }
    let path = Path::new(trimmed);
    if path.is_dir() {
        return inspect_model_dir(path, false, None, false, None);
    }

    let lower = trimmed.to_ascii_lowercase();
    let refused_hint = {
        let normalized = lower.replace(['-', '/'], "_");
        let tokens: Vec<&str> = normalized.split('_').collect();
        let matches_tokens = |mt: &str| {
            tokens
                .windows(mt.split('_').count())
                .any(|w| w.iter().copied().eq(mt.split('_')))
        };
        let best_refused = crate::model_type::refused_model_types()
            .map(|(_, mt)| mt)
            .filter(|mt| {
                // Skip short generic tokens (`t5`, `qwen`, `bart`, ...) that
                // commonly appear as substrings of unrelated supported IDs.
                mt.len() >= 6
                    && !crate::model_type::is_supported_non_llm(mt, &[])
                    && matches_tokens(mt)
            })
            .max_by_key(|mt| (mt.split('_').count(), mt.len()));
        best_refused.filter(|r_mt| {
            let r_key = (r_mt.split('_').count(), r_mt.len());
            // Do not let a shorter refused prefix (`deepseek`, `minimax`,
            // `nemotron`) shadow a more specific supported alias (`deepseek_v4`,
            // `minimax_m3`, `nemotron_h`).
            !crate::model_type::ARCHITECTURE_REGISTRY
                .iter()
                .flat_map(|spec| spec.model_types.iter().copied())
                .any(|s_mt| (s_mt.split('_').count(), s_mt.len()) > r_key && matches_tokens(s_mt))
        })
    };
    if let Some(hint) = refused_hint
        && let Some(refused) = declined_family(&serde_json::json!({ "model_type": hint }))
    {
        return ModelProfile {
            category: ModelCategory::Refused,
            family: refused.family.to_string(),
            architecture: Some(hint.to_string()),
            supported_jobs: Vec::new(),
            capabilities: ModelCapabilities::default(),
            unsupported_reason: Some(refused.reason.to_string()),
            ..ModelProfile::default()
        };
    }

    if lower.contains("kokoro") {
        return ModelProfile {
            category: ModelCategory::Tts,
            family: "Kokoro-82M".to_string(),
            architecture: Some("kokoro".to_string()),
            supported_jobs: s(&["speak", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                tts_variant: Some(TtsVariant::Kokoro),
                takes_voice: true,
                takes_speed: true,
                voices: s(&[
                    "af_alloy",
                    "af_aoede",
                    "af_bella",
                    "af_heart",
                    "af_jessica",
                    "af_kore",
                    "af_nicole",
                    "af_nova",
                    "af_river",
                    "af_sarah",
                    "af_sky",
                    "am_adam",
                    "am_echo",
                    "am_eric",
                    "am_fenrir",
                    "am_liam",
                    "am_michael",
                    "am_onyx",
                    "am_puck",
                    "bf_alice",
                    "bf_emma",
                    "bf_isabella",
                    "bf_lily",
                    "bm_daniel",
                    "bm_fable",
                    "bm_george",
                    "bm_lewis",
                ]),
                languages: s(&["auto", "en"]),
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("qwen3-tts") || lower.contains("qwen3_tts") {
        let size = lower
            .contains("0.6b")
            .then(|| "0b6".to_string())
            .or_else(|| lower.contains("1.7b").then(|| "1b7".to_string()));
        let (variant, jobs, takes_voice, takes_ref, takes_instr) =
            if lower.contains("voicedesign") || lower.contains("voice-design") {
                (
                    TtsVariant::Qwen3VoiceDesign,
                    s(&["speak", "serve"]),
                    false,
                    false,
                    true,
                )
            } else if lower.contains("customvoice") || lower.contains("custom-voice") {
                (
                    TtsVariant::Qwen3CustomVoice,
                    s(&["speak", "serve"]),
                    true,
                    false,
                    size.as_deref() != Some("0b6"),
                )
            } else {
                (
                    TtsVariant::Qwen3Base,
                    s(&["speak", "train_tts", "serve"]),
                    false,
                    true,
                    false,
                )
            };
        return ModelProfile {
            category: ModelCategory::Tts,
            family: format!(
                "Qwen3-TTS{}",
                size.as_deref().map(|z| format!(" {z}")).unwrap_or_default()
            ),
            architecture: Some("qwen3_tts".to_string()),
            supported_jobs: jobs,
            capabilities: ModelCapabilities {
                serve: true,
                tts_variant: Some(variant),
                tts_size: size,
                takes_instructions: takes_instr,
                takes_voice,
                takes_reference: takes_ref,
                takes_tts_sampling: true,
                takes_tts_language: true,
                voices: if takes_voice {
                    s(&[
                        "aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee",
                        "uncle_fu", "vivian",
                    ])
                } else {
                    Vec::new()
                },
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("forcedaligner") || lower.contains("forced-aligner") {
        return ModelProfile {
            category: ModelCategory::ForcedAligner,
            family: "Qwen3 ForcedAligner".to_string(),
            architecture: Some("qwen3_forced_aligner".to_string()),
            supported_jobs: s(&["transcribe", "serve"]),
            ..ModelProfile::default()
        };
    }

    if lower.contains("cohere") && lower.contains("transcribe") {
        return ModelProfile {
            category: ModelCategory::Asr,
            family: "Cohere Transcribe 2.0".to_string(),
            architecture: Some("cohere_asr_v2".to_string()),
            supported_jobs: s(&["transcribe", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                asr_variant: Some(AsrVariant::CohereAsrV2),
                native_alignment: true,
                supports_dictation_mode: true,
                languages: s(&[
                    "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt",
                    "vi", "zh",
                ]),
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("qwen3-asr") || lower.contains("qwen3_asr") {
        return ModelProfile {
            category: ModelCategory::Asr,
            family: "Qwen3-ASR".to_string(),
            architecture: Some("qwen3_asr".to_string()),
            supported_jobs: s(&["transcribe", "train_asr", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                asr_variant: Some(AsrVariant::Qwen3Asr),
                supports_prompt: true,
                supports_aligner: true,
                supports_asr_train: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("whisper") {
        return ModelProfile {
            category: ModelCategory::Asr,
            family: "Whisper ASR".to_string(),
            architecture: Some("whisper".to_string()),
            supported_jobs: s(&["transcribe", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                asr_variant: Some(AsrVariant::Whisper),
                native_alignment: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("bigvgan") {
        return ModelProfile {
            category: ModelCategory::Vocoder,
            family: "BigVGAN".to_string(),
            architecture: Some("bigvgan".to_string()),
            supported_jobs: s(&["vocode"]),
            ..ModelProfile::default()
        };
    }

    if lower.contains("ace-music") || lower.contains("acemusic") {
        return ModelProfile {
            category: ModelCategory::Music,
            family: "ACE-Music-V1-Flash".to_string(),
            architecture: Some("ace_music".to_string()),
            supported_jobs: s(&["compose", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("imagesr") || lower.contains("image-sr") {
        return ModelProfile {
            category: ModelCategory::ImageSr,
            family: "Kandinsky ImageSR 2.0".to_string(),
            architecture: Some("kandinsky_sr".to_string()),
            supported_jobs: s(&["upscale", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("flux") {
        let is_schnell = lower.contains("schnell");
        return ModelProfile {
            category: ModelCategory::ImageGen,
            family: if is_schnell {
                "FLUX.1-schnell"
            } else {
                "FLUX.1-dev"
            }
            .to_string(),
            architecture: Some("flux".to_string()),
            supported_jobs: s(&["image", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                image_variant: Some(if is_schnell {
                    ImageGenVariant::FluxSchnell
                } else {
                    ImageGenVariant::FluxDev
                }),
                supports_img2img: true,
                supports_guidance_embeds: !is_schnell,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("wan2") || lower.contains("wan-") || lower.contains("ltx-video") {
        if lower.contains("ltx-video") {
            return ModelProfile {
                category: ModelCategory::Video,
                family: "LTX-Video".to_string(),
                architecture: Some("ltx_video".to_string()),
                supported_jobs: s(&["video", "serve"]),
                capabilities: ModelCapabilities {
                    serve: true,
                    video_variant: Some(VideoVariant::LtxVideo),
                    dimension_divisor: Some(32),
                    supports_image_cond: true,
                    ..ModelCapabilities::default()
                },
                ..ModelProfile::default()
            };
        }
        let is_a14b = lower.contains("a14b");
        let is_i2v = lower.contains("i2v") && !lower.contains("ti2v");
        let is_ti2v = lower.contains("ti2v");
        return ModelProfile {
            category: ModelCategory::Video,
            family: if is_a14b {
                if is_i2v {
                    "Wan2.2 I2V-A14B"
                } else {
                    "Wan2.2 T2V-A14B"
                }
            } else if is_ti2v {
                "Wan2.2 TI2V-5B"
            } else {
                "Wan Video"
            }
            .to_string(),
            architecture: Some("wan".to_string()),
            supported_jobs: s(&["video", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                video_variant: Some(if is_a14b && is_i2v {
                    VideoVariant::Wan22I2vA14b
                } else if is_a14b {
                    VideoVariant::Wan22T2vA14b
                } else {
                    VideoVariant::Wan22Ti2v5b
                }),
                dimension_divisor: Some(if is_a14b { 16 } else { 32 }),
                supports_image_cond: is_ti2v || is_i2v,
                requires_image_cond: is_a14b && is_i2v,
                supports_last_image: is_i2v,
                dual_guidance: is_a14b,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("qwen3-embedding") || lower.contains("qwen3_embedding") {
        return ModelProfile {
            category: ModelCategory::Embedding,
            family: "Qwen3 Embedding".to_string(),
            architecture: Some("qwen3_embedding".to_string()),
            supported_jobs: s(&["embed_train", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                embedding: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    if lower.contains("embed")
        || lower.contains("bge-")
        || lower.contains("e5-")
        || lower.contains("nomic-embed")
    {
        return ModelProfile {
            category: ModelCategory::Embedding,
            family: "Sentence Embedder".to_string(),
            architecture: Some("bert".to_string()),
            supported_jobs: s(&["embed_train", "serve"]),
            capabilities: ModelCapabilities {
                serve: true,
                embedding: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
    }

    ModelProfile::default()
}

/// Whether `profile` matches a [`crate::FieldDescriptor::accepts`] role token
/// (returns `false` for explicitly refused families and mismatched categories;
/// remains permissive when `category == ModelCategory::Unknown` so uncached Hub
/// IDs still pass form pickers).
pub fn profile_matches_accepts(profile: &ModelProfile, accepts: Option<&str>) -> bool {
    if profile.category == ModelCategory::Refused {
        return false;
    }
    let Some(role) = accepts else {
        return true;
    };
    if profile.category == ModelCategory::Unknown {
        return true;
    }
    let cat = profile.category;
    let caps = &profile.capabilities;
    match role {
        "tts" => cat == ModelCategory::Tts,
        "qwen3_tts_base" => {
            cat == ModelCategory::Tts && caps.tts_variant == Some(TtsVariant::Qwen3Base)
        }
        "asr" => cat == ModelCategory::Asr,
        "qwen3_asr" => cat == ModelCategory::Asr && caps.asr_variant == Some(AsrVariant::Qwen3Asr),
        "aligner" => cat == ModelCategory::ForcedAligner,
        "vocoder" => cat == ModelCategory::Vocoder,
        "music" => cat == ModelCategory::Music,
        "image_gen" => cat == ModelCategory::ImageGen,
        "image_sr" => cat == ModelCategory::ImageSr,
        "video" => cat == ModelCategory::Video,
        "decision" => cat == ModelCategory::Decision,
        "drafter" => cat == ModelCategory::Drafter,
        "embedding" => cat == ModelCategory::Embedding,
        "diffusion_lm" => cat == ModelCategory::DiffusionLm,
        "causal" => cat == ModelCategory::Llm,
        "causal_or_vlm" => matches!(cat, ModelCategory::Llm | ModelCategory::Vlm),
        "any_chat" => matches!(
            cat,
            ModelCategory::Llm | ModelCategory::Vlm | ModelCategory::DiffusionLm
        ),
        "moe" => matches!(cat, ModelCategory::Llm | ModelCategory::Vlm) && caps.moe,
        "ple_donor" => matches!(cat, ModelCategory::Llm | ModelCategory::Vlm) && caps.ple,
        "dflash_target" => matches!(cat, ModelCategory::Llm | ModelCategory::Vlm) && caps.dflash,
        "mtp_target" => matches!(cat, ModelCategory::Llm | ModelCategory::Vlm) && caps.mtp,
        "serve" => matches!(
            cat,
            ModelCategory::Llm
                | ModelCategory::Vlm
                | ModelCategory::Decision
                | ModelCategory::Embedding
        ),
        "eval" => matches!(
            cat,
            ModelCategory::Llm | ModelCategory::Vlm | ModelCategory::Decision
        ),
        "quantizable" => matches!(cat, ModelCategory::Llm | ModelCategory::Vlm) && caps.gguf_export,
        // Fail closed on unknown `accepts` role tokens.
        _ => false,
    }
}

/// Evaluate a [`crate::FieldDescriptor::visible_when`] expression against current
/// form values and an optional active [`ModelProfile`].
///
/// Grammar:
/// ```text
/// expr    := or_expr EOF
/// or_expr := and_expr ("||" and_expr)*
/// and_expr := unary ("&&" unary)*
/// unary   := "!" unary | primary
/// primary := "(" or_expr ")" | atom
/// ```
///
/// Malformed expressions and unknown `model.*` capability keys fail closed (`false`).
pub fn evaluate_visible_when(
    expr: Option<&str>,
    values: &std::collections::HashMap<String, String>,
    profile: Option<&ModelProfile>,
) -> bool {
    let Some(raw) = expr.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let mut parser = VisibleWhenParser {
        input: raw,
        pos: 0,
        values,
        profile,
    };
    let Some(result) = parser.parse_or() else {
        return false;
    };
    parser.skip_ws();
    if parser.pos != parser.input.len() {
        return false;
    }
    result
}

struct VisibleWhenParser<'a> {
    input: &'a str,
    pos: usize,
    values: &'a std::collections::HashMap<String, String>,
    profile: Option<&'a ModelProfile>,
}

impl<'a> VisibleWhenParser<'a> {
    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn skip_ws(&mut self) {
        let rest = self.rest();
        let trimmed = rest.trim_start();
        self.pos += rest.len() - trimmed.len();
    }

    fn eat(&mut self, token: &str) -> bool {
        self.skip_ws();
        if self.rest().starts_with(token) {
            self.pos += token.len();
            true
        } else {
            false
        }
    }

    fn parse_or(&mut self) -> Option<bool> {
        let mut lhs = self.parse_and()?;
        while self.eat("||") {
            let rhs = self.parse_and()?;
            lhs = lhs || rhs;
        }
        Some(lhs)
    }

    fn parse_and(&mut self) -> Option<bool> {
        let mut lhs = self.parse_unary()?;
        while self.eat("&&") {
            let rhs = self.parse_unary()?;
            lhs = lhs && rhs;
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<bool> {
        self.skip_ws();
        let rest = self.rest();
        if rest.starts_with('!') && !rest.starts_with("!=") {
            self.pos += 1;
            return Some(!self.parse_unary()?);
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Option<bool> {
        self.skip_ws();
        if self.eat("(") {
            let val = self.parse_or()?;
            if !self.eat(")") {
                return None;
            }
            return Some(val);
        }
        let start = self.pos;
        let bytes = self.input.as_bytes();
        let mut quote: Option<u8> = None;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if let Some(q) = quote {
                if b == q && (self.pos == 0 || bytes[self.pos - 1] != b'\\') {
                    quote = None;
                }
                self.pos += 1;
                continue;
            }
            if b == b'"' || b == b'\'' {
                quote = Some(b);
                self.pos += 1;
                continue;
            }
            if b == b')' || self.rest().starts_with("&&") || self.rest().starts_with("||") {
                break;
            }
            self.pos += 1;
        }
        if quote.is_some() {
            return None;
        }
        let atom = self.input[start..self.pos].trim();
        if atom.is_empty() {
            return None;
        }
        Some(eval_atom(atom, self.values, self.profile))
    }
}

fn unquote_literal(s: &str) -> &str {
    let s = s.trim();
    if ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
        && s.len() >= 2
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn model_capability_flag(caps: &ModelCapabilities, prop: &str) -> bool {
    match prop {
        "chat" => caps.chat,
        "serve" => caps.serve,
        "sft" => caps.sft,
        "full_finetune" => caps.full_finetune,
        "ane" => caps.ane,
        "vision" => caps.vision,
        "chat_vision" => caps.chat_vision,
        "video_input" => caps.video_input,
        "audio_input" => caps.audio_input,
        "moe" => caps.moe,
        "ple" => caps.ple,
        "mtp" => caps.mtp,
        "dflash" => caps.dflash,
        "looped_depth" => caps.looped_depth,
        "packed_seq" => caps.packed_seq,
        "gguf_export" => caps.gguf_export,
        "reasoning_effort" => caps.reasoning_effort,
        "embedding" => caps.embedding,
        "decision" => caps.decision,
        "diffusion_lm" => caps.diffusion_lm,
        "takes_instructions" => caps.takes_instructions,
        "takes_voice" => caps.takes_voice,
        "takes_reference" => caps.takes_reference,
        "takes_speed" => caps.takes_speed,
        "takes_tts_sampling" => caps.takes_tts_sampling,
        "takes_tts_language" => caps.takes_tts_language,
        "native_alignment" => caps.native_alignment,
        "supports_prompt" => caps.supports_prompt,
        "supports_aligner" => caps.supports_aligner,
        "supports_dictation_mode" => caps.supports_dictation_mode,
        "supports_asr_train" => caps.supports_asr_train,
        "supports_img2img" => caps.supports_img2img,
        "supports_guidance_embeds" => caps.supports_guidance_embeds,
        "supports_image_cond" => caps.supports_image_cond,
        "requires_image_cond" => caps.requires_image_cond,
        "supports_last_image" => caps.supports_last_image,
        "dual_guidance" => caps.dual_guidance,
        // Fail closed on unknown `model.*` capability keys.
        _ => false,
    }
}

fn eval_atom(
    atom: &str,
    values: &std::collections::HashMap<String, String>,
    profile: Option<&ModelProfile>,
) -> bool {
    let atom = atom.trim();
    if let Some((lhs, rhs)) = atom.split_once(" in ") {
        let lhs = lhs.trim();
        let current = values.get(lhs).map(|s| s.trim()).unwrap_or("");
        return rhs
            .split(',')
            .map(unquote_literal)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .any(|opt| opt == current);
    }
    if let Some((lhs, rhs)) = atom.split_once("!=") {
        let current = values.get(lhs.trim()).map(|s| s.trim()).unwrap_or("");
        return current != unquote_literal(rhs);
    }
    if let Some((lhs, rhs)) = atom.split_once("==") {
        let current = values.get(lhs.trim()).map(|s| s.trim()).unwrap_or("");
        return current == unquote_literal(rhs);
    }
    if let Some(prop) = atom.strip_prefix("model.") {
        let Some(p) = profile.filter(|p| p.category != ModelCategory::Unknown) else {
            return true;
        };
        return model_capability_flag(&p.capabilities, prop.trim());
    }
    let val = values
        .get(atom)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    val == "true" || (!val.is_empty() && val != "false" && val != "0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_video_requires_distinct_u32() {
        let mut cfg = serde_json::json!({"vision_config":{}, "image_token_id":30});
        for (value, expected) in [
            (None, None),
            (Some(30), None),
            (Some(-1), None),
            (Some(4294967296i64), None),
            (Some(4294967295), Some(u32::MAX)),
        ] {
            cfg["video_token_id"] = serde_json::json!(value);
            let tokens = GlimmerTokens::from_config(&cfg).unwrap();
            assert_eq!(tokens.video, expected);
            assert_eq!(tokens.require_video().ok(), expected);
        }
        cfg["image_token_id"] = serde_json::json!(4294967296u64);
        assert!(GlimmerTokens::from_config(&cfg).is_none());
    }

    #[test]
    fn glimmer_tokens_ignores_text_model_type_case_insensitively() {
        for mt in [
            "muse_glimmer_text",
            "Muse_Glimmer_Text",
            "MUSE_GLIMMER_TEXT",
        ] {
            let cfg = serde_json::json!({
                "model_type": mt,
                "vision_config": {},
                "image_token_id": 30,
                "video_token_id": 31,
            });
            assert!(
                GlimmerTokens::from_config(&cfg).is_none(),
                "{mt} must be treated as text-only"
            );
        }
    }

    #[test]
    fn glimmer_vision_capabilities_follow_checkpoint() {
        let tmp = tempfile::tempdir().unwrap();
        for (ty, vision) in [("muse_glimmer", true), ("muse_glimmer_text", false)] {
            let mut cfg = serde_json::json!({"model_type":ty});
            if vision {
                cfg["vision_config"] = serde_json::json!({});
                cfg["image_token_id"] = serde_json::json!(200092);
                cfg["video_token_id"] = serde_json::json!(200091);
            }
            std::fs::write(tmp.path().join("config.json"), cfg.to_string()).unwrap();
            let caps =
                inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None).capabilities;
            assert_eq!(caps.chat_vision, vision);
            assert_eq!(caps.video_input, vision);
        }
    }

    #[test]
    fn kokoro_dir_is_classified_with_voices_and_speed() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("config.json"),
            r#"{"model_type":"kokoro","istftnet":{},"plbert":{}}"#,
        )
        .unwrap();
        std::fs::create_dir_all(tmp.path().join("voices")).unwrap();
        std::fs::write(tmp.path().join("voices/af_heart.safetensors"), b"x").unwrap();
        std::fs::write(tmp.path().join("voices/bm_george.safetensors"), b"x").unwrap();

        let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
        assert_eq!(profile.category, ModelCategory::Tts);
        assert_eq!(profile.family, "Kokoro-82M");
        assert_eq!(profile.capabilities.tts_variant, Some(TtsVariant::Kokoro));
        assert!(profile.capabilities.takes_voice);
        assert!(profile.capabilities.takes_speed);
        assert!(!profile.capabilities.takes_instructions);
        assert!(!profile.capabilities.takes_reference);
        assert!(!profile.capabilities.chat);
        assert_eq!(profile.capabilities.voices, vec!["af_heart", "bm_george"]);
        assert_eq!(profile.supported_jobs, vec!["speak", "serve"]);
    }

    #[test]
    fn qwen3_tts_0b6_custom_voice_hides_instructions_and_reference() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("speech_tokenizer")).unwrap();
        std::fs::write(tmp.path().join("speech_tokenizer/config.json"), "{}").unwrap();
        std::fs::write(
            tmp.path().join("config.json"),
            r#"{
                "tts_model_type": "custom_voice",
                "tts_model_size": "0b6",
                "talker_config": {
                    "spk_id": {"ryan": 0, "serena": 1},
                    "codec_language_id": {"english": 1, "sichuan_dialect": 2}
                }
            }"#,
        )
        .unwrap();

        let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
        assert_eq!(profile.category, ModelCategory::Tts);
        assert_eq!(
            profile.capabilities.tts_variant,
            Some(TtsVariant::Qwen3CustomVoice)
        );
        assert!(profile.capabilities.takes_voice);
        assert!(!profile.capabilities.takes_instructions);
        assert!(!profile.capabilities.takes_reference);
        assert_eq!(profile.capabilities.voices, vec!["ryan", "serena"]);
        assert_eq!(profile.capabilities.languages, vec!["auto", "english"]);
    }

    #[test]
    fn wan22_ti2v_5b_and_i2v_a14b_report_distinct_constraints() {
        let tmp5b = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp5b.path().join("model_index.json"),
            r#"{"_class_name":"WanPipeline","expand_timesteps":true}"#,
        )
        .unwrap();
        let p5b = inspect_model_dir(tmp5b.path(), false, Some("SafeTensors"), false, None);
        assert_eq!(p5b.category, ModelCategory::Video);
        assert_eq!(
            p5b.capabilities.video_variant,
            Some(VideoVariant::Wan22Ti2v5b)
        );
        assert_eq!(p5b.capabilities.dimension_divisor, Some(32));
        assert!(!p5b.capabilities.dual_guidance);
        assert!(!p5b.capabilities.supports_last_image);

        let tmp14b = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp14b.path().join("model_index.json"),
            r#"{"_class_name":"WanImageToVideoPipeline","transformer_2":["diffusers","WanTransformer3DModel"]}"#,
        )
        .unwrap();
        std::fs::create_dir_all(tmp14b.path().join("transformer")).unwrap();
        std::fs::create_dir_all(tmp14b.path().join("vae")).unwrap();
        std::fs::write(
            tmp14b.path().join("transformer/config.json"),
            r#"{"in_channels":36}"#,
        )
        .unwrap();
        std::fs::write(tmp14b.path().join("vae/config.json"), r#"{"z_dim":16}"#).unwrap();
        let p14b = inspect_model_dir(tmp14b.path(), false, Some("SafeTensors"), false, None);
        assert_eq!(
            p14b.capabilities.video_variant,
            Some(VideoVariant::Wan22I2vA14b)
        );
        assert_eq!(p14b.capabilities.dimension_divisor, Some(16));
        assert!(p14b.capabilities.requires_image_cond);
        assert!(p14b.capabilities.supports_last_image);
        assert!(p14b.capabilities.dual_guidance);
    }

    #[test]
    fn refused_family_is_marked_refused_with_reason() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("config.json"),
            r#"{"model_type":"llava","architectures":["LlavaForConditionalGeneration"]}"#,
        )
        .unwrap();
        let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
        assert_eq!(profile.category, ModelCategory::Refused);
        assert!(profile.unsupported_reason.is_some());
        assert!(profile.supported_jobs.is_empty());
    }

    #[test]
    fn serving_accepts_nested_encoders_without_enabling_text_evaluation() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let trunk = dir.join("0_Transformer");
        std::fs::create_dir(&trunk).unwrap();
        std::fs::write(
            trunk.join("config.json"),
            r#"{"model_type":"bert","architectures":["BertForSequenceClassification"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("modules.json"),
            r#"[{"path":"0_Transformer","type":"sentence_transformers.models.Transformer"}]"#,
        )
        .unwrap();
        assert_eq!(transformer_dir(dir), trunk);
        let profile = inspect_model_dir(dir, false, None, false, None);
        assert_eq!(profile.category, ModelCategory::Embedding);
        assert!(profile_matches_accepts(&profile, Some("serve")));
        assert!(!profile_matches_accepts(&profile, Some("eval")));
        std::fs::write(
            dir.join("modules.json"),
            r#"[{"path":"../other","type":"Transformer"}]"#,
        )
        .unwrap();
        assert_eq!(transformer_dir(dir), dir);
    }

    #[test]
    fn profile_matches_dispatch_for_classes_and_refusals() {
        for (mt, class, category) in [
            (
                "custom",
                "Qwen3VLForConditionalGeneration",
                ModelCategory::Vlm,
            ),
            ("", "Qwen3ForCausalLM", ModelCategory::Llm),
            (
                "custom",
                "LlavaForConditionalGeneration",
                ModelCategory::Refused,
            ),
            ("llava", "BertModel", ModelCategory::Refused),
            ("llama", "BertModel", ModelCategory::Llm),
        ] {
            let cfg = serde_json::json!({"model_type": mt, "architectures": [class]});
            let profile = build_llm_profile(mt, &[class.to_string()], &cfg, None, false).unwrap();
            assert_eq!(profile.category, category, "{cfg}");
        }
        assert!(
            build_llm_profile(
                "",
                &["BertUnrelated".into()],
                &serde_json::json!({}),
                None,
                false
            )
            .is_none()
        );
    }

    #[test]
    fn every_registered_architecture_builds_a_valid_profile() {
        for spec in crate::model_type::ARCHITECTURE_REGISTRY {
            let tmp = tempfile::tempdir().unwrap();
            let cfg = serde_json::json!({ "model_type": spec.primary_model_type() });
            std::fs::write(tmp.path().join("config.json"), cfg.to_string()).unwrap();

            let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
            assert_ne!(
                profile.category,
                ModelCategory::Unknown,
                "{} ({}) resolved to Unknown",
                spec.id,
                spec.primary_model_type()
            );
            assert_ne!(
                profile.category,
                ModelCategory::Refused,
                "{} ({}) resolved to Refused",
                spec.id,
                spec.primary_model_type()
            );
            assert_eq!(
                profile.capabilities.embedding, spec.capabilities.embedding,
                "{}: embedding mismatch",
                spec.id
            );
            assert_eq!(
                profile.capabilities.diffusion_lm, spec.capabilities.diffusion_lm,
                "{}: diffusion_lm mismatch",
                spec.id
            );
            assert_eq!(
                profile.capabilities.ple, spec.capabilities.ple,
                "{}: ple mismatch",
                spec.id
            );
            assert_eq!(
                profile.capabilities.mtp, spec.capabilities.mtp,
                "{}: mtp mismatch",
                spec.id
            );
            assert_eq!(
                profile.capabilities.looped_depth, spec.capabilities.looped_depth,
                "{}: looped_depth mismatch",
                spec.id
            );
            if spec.capabilities.moe {
                assert!(profile.capabilities.moe, "{}: expected moe=true", spec.id);
            }
        }
    }

    #[test]
    fn non_lora_architectures_do_not_advertise_lora_training_jobs() {
        let tmp = tempfile::tempdir().unwrap();
        for mt in ["muse_glimmer_text", "lfm2"] {
            std::fs::write(
                tmp.path().join("config.json"),
                serde_json::json!({ "model_type": mt }).to_string(),
            )
            .unwrap();
            let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
            assert!(!profile.capabilities.sft, "{mt} must set sft=false");
            for job in ["train", "grpo", "rlkd", "preference", "distill"] {
                assert!(
                    !profile.supported_jobs.iter().any(|j| j == job),
                    "{mt} must not advertise LoRA job {job}: {:?}",
                    profile.supported_jobs
                );
            }
        }
    }

    #[test]
    fn diffusers_wan_requires_explicit_class_name() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("transformer")).unwrap();
        std::fs::write(
            tmp.path().join("transformer").join("config.json"),
            r#"{"in_channels": 16}"#,
        )
        .unwrap();
        std::fs::write(
            tmp.path().join("model_index.json"),
            r#"{"_class_name": "SomeCustomDiffusersPipeline"}"#,
        )
        .unwrap();
        let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
        assert_ne!(
            profile.capabilities.video_variant,
            Some(VideoVariant::Wan22Ti2v5b)
        );
        assert_ne!(profile.category, ModelCategory::Video);
    }

    #[test]
    fn inspect_model_id_distinguishes_embedders_and_checks_refusals() {
        // `embedding_gemma2` is explicitly refused in `REFUSALS` and must not
        // fall through to the generic `bert` embedder heuristic.
        let eg = inspect_model_id("google/embedding_gemma2-300m");
        assert_eq!(eg.category, ModelCategory::Refused);
        assert_eq!(eg.architecture.as_deref(), Some("embedding_gemma2"));

        let qe = inspect_model_id("Qwen/Qwen3-Embedding-0.6B");
        assert_eq!(qe.category, ModelCategory::Embedding);
        assert_eq!(qe.architecture.as_deref(), Some("qwen3_embedding"));

        // Still-refused families remain rejected by `inspect_model_id`.
        for id in [
            "zai-org/glm5_next-preview",
            "google/gemma3n-e4b",
            "deepseek-ai/deepseek_vl-7b",
            "mistralai/voxtral-small",
            "MiniMaxAI/minimax_m2-preview",
        ] {
            let refused = inspect_model_id(id);
            assert_eq!(
                refused.category,
                ModelCategory::Refused,
                "{id} must remain refused"
            );
        }

        // Newly-supported families are no longer refused by `inspect_model_id`.
        for id in [
            "deepseek-ai/deepseek_v4-preview",
            "moonshotai/kimi_k25",
            "moonshotai/kimi_linear",
            "mistralai/mistral4",
            "Qwen/qwen3_omni_moe",
        ] {
            let profile = inspect_model_id(id);
            assert_ne!(
                profile.category,
                ModelCategory::Refused,
                "{id} must not be refused"
            );
        }
    }

    #[test]
    fn newly_supported_wave_e_families_resolve_cleanly_in_dir_inspection() {
        let tmp = tempfile::tempdir().unwrap();
        for (mt, expected_family, expect_moe) in [
            ("deepseek_v4", "DeepSeek", true),
            ("deepseek_v41", "DeepSeek", true),
            ("kimi_linear", "Kimi", true),
            ("kimi_k3", "Kimi", true),
            ("kimi_k25", "DeepSeek", true),
            ("mistral4", "Mistral", true),
            ("qwen2_5_omni", "Qwen 2 / 2.5", false),
            ("qwen2_audio", "Qwen 2 / 2.5", false),
            ("qwen3_omni_moe", "Qwen 3 MoE", true),
            ("fish_qwen3_omni", "Qwen 3.5 / 3.6", false),
        ] {
            std::fs::write(
                tmp.path().join("config.json"),
                serde_json::json!({ "model_type": mt }).to_string(),
            )
            .unwrap();
            let profile = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
            assert_ne!(
                profile.category,
                ModelCategory::Refused,
                "{mt} must not be refused"
            );
            assert_ne!(
                profile.category,
                ModelCategory::Unknown,
                "{mt} must resolve cleanly"
            );
            assert_eq!(profile.family, expected_family, "model_type={mt}");
            assert_eq!(profile.capabilities.moe, expect_moe, "model_type={mt}");
        }

        // LightOnOCR remains refused.
        std::fs::write(
            tmp.path().join("config.json"),
            serde_json::json!({
                "model_type": "custom_ocr",
                "architectures": ["LightOnOCRForConditionalGeneration"]
            })
            .to_string(),
        )
        .unwrap();
        let ocr = inspect_model_dir(tmp.path(), false, Some("SafeTensors"), false, None);
        assert_eq!(ocr.category, ModelCategory::Refused);
        assert_eq!(ocr.family, "LightOnOCR");
    }

    #[test]
    fn accepts_and_visible_when_fail_closed_and_support_negation() {
        let profile = ModelProfile {
            category: ModelCategory::Llm,
            capabilities: ModelCapabilities {
                moe: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
        assert!(!profile_matches_accepts(&profile, Some("unknown_role_xyz")));
        assert!(profile_matches_accepts(&profile, Some("moe")));

        let mut vals = std::collections::HashMap::new();
        vals.insert("mode".to_string(), "fast".to_string());
        vals.insert("flag".to_string(), "true".to_string());

        assert!(!evaluate_visible_when(
            Some("model.nonexistent_flag"),
            &vals,
            Some(&profile)
        ));
        assert!(!evaluate_visible_when(
            Some("!(model.moe && flag == true)"),
            &vals,
            Some(&profile)
        ));
        assert!(evaluate_visible_when(
            Some("!(mode == slow || !flag)"),
            &vals,
            Some(&profile)
        ));
        assert!(!evaluate_visible_when(
            Some("(flag == true"),
            &vals,
            Some(&profile)
        ));
    }
}
