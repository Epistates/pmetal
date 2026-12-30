//! Config parsing, multimodal unwrapping, and architecture resolution helpers.

use std::path::Path;

use crate::architectures::*;
use crate::loader::{Exemption, LoadPolicy};
use pmetal_runtime::compat::Exception;

use super::ModelArchitecture;

/// Name the text trunk gives a Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Omni
/// checkpoint key, or `None` for vision, audio, talker, or vocoder tower keys.
pub(super) fn qwen_vl_text_key(key: &str) -> Option<String> {
    if key.starts_with("visual.")
        || key.starts_with("model.visual.")
        || key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("thinker.visual.")
        || key.starts_with("thinker.audio_tower.")
        || key.starts_with("audio_tower.")
        || key.starts_with("model.audio_tower.")
        || key.starts_with("talker.")
        || key.starts_with("code2wav.")
        || key.starts_with("token2wav.")
    {
        return None;
    }
    Some(pmetal_native_models::qwen3_native::family::canonical_checkpoint_key(key))
}

pub(super) fn has_vision_config(config_content: &str) -> bool {
    config_value(config_content)
        .map(|v| {
            v.get("vision_config").is_some_and(|vc| vc.is_object())
                || v.get("thinker_config")
                    .and_then(|t| t.get("vision_config"))
                    .is_some_and(|vc| vc.is_object())
        })
        .unwrap_or(false)
}

pub(super) fn has_omni_config(config_content: &str) -> bool {
    config_value(config_content)
        .map(|v| {
            v.get("thinker_config").is_some_and(|t| t.is_object())
                || v.get("audio_config").is_some_and(|a| a.is_object())
                || v.get("model_type")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|mt| {
                        matches!(
                            mt.trim().to_ascii_lowercase().as_str(),
                            "qwen3_omni_moe"
                                | "qwen2_5_omni"
                                | "qwen2_audio"
                                | "fish_qwen3_omni"
                                | "minicpmo"
                        )
                    })
        })
        .unwrap_or(false)
}

/// The name the text tower's model tree gives a Gemma checkpoint key, or `None`
/// for a key of another tower (vision, audio).
///
/// A multimodal wrapper nests the language model: `model.language_model.…` in
/// Hugging Face's save, `language_model.model.…` in an MLX conversion.
pub fn gemma_text_key(key: &str) -> Option<String> {
    const OTHER_TOWERS: [&str; 8] = [
        "model.embed_vision.",
        "model.vision_tower.",
        "model.audio_tower.",
        "model.multi_modal_projector.",
        "embed_vision.",
        "vision_tower.",
        "audio_tower.",
        "multi_modal_projector.",
    ];
    if OTHER_TOWERS.iter().any(|tower| key.starts_with(tower)) {
        return None;
    }
    if let Some(rest) = key.strip_prefix("model.language_model.") {
        return Some(format!("model.{rest}"));
    }
    if let Some(rest) = key.strip_prefix("language_model.") {
        return Some(rest.to_string());
    }
    Some(key.to_string())
}

/// Rewrite the bare `Infinity` / `NaN` literals some released configs contain
/// into `null`.
///
/// Python's `json.dump` emits `Infinity` and `NaN` unquoted, which round-trips
/// through Python but is not valid JSON — `serde_json` rejects it, and
/// `serde_json::Value` could not hold the value anyway (`Number::from_f64`
/// refuses non-finite floats). `nvidia/Nemotron-H-8B-Base-8K` ships
/// `"time_step_limit": [0.0, Infinity]`, which was enough to make every
/// Nemotron-H checkpoint undetectable: `detect` failed on the JSON parse before
/// it ever reached the architecture's own `json5` deserialization, which
/// accepts the literal and keeps the real value.
///
/// Only the `serde_json::Value` view is affected, and that view is read for
/// `model_type`, `architectures`, and `text_config` — never for a numeric
/// field — so flattening these to `null` loses nothing.
pub(super) fn sanitize_non_finite(src: &str) -> String {
    const TOKENS: [&str; 4] = ["-Infinity", "Infinity", "-NaN", "NaN"];
    let mut out = String::with_capacity(src.len());
    let mut chars = src.char_indices();
    let mut in_string = false;
    let mut escaped = false;
    while let Some((idx, ch)) = chars.next() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            out.push(ch);
            continue;
        }
        if let Some(token) = TOKENS.into_iter().find(|t| src[idx..].starts_with(t)) {
            out.push_str("null");
            for _ in 1..token.len() {
                chars.next();
            }
            continue;
        }
        out.push(ch);
    }
    out
}

/// Parse a `config.json` into a `serde_json::Value`, tolerating the non-finite
/// literals described on `sanitize_non_finite`.
///
/// Strict parsing is tried first so a well-formed config never pays for the
/// rewrite, and so a genuinely malformed one still reports its original error.
///
/// Public because anything reading a released config needs this tolerance, not
/// just the loader — `serde_json::from_str` on a Nemotron-H config fails, and
/// failing that way looks like a corrupt file rather than a dialect mismatch.
pub fn config_value(config_content: &str) -> Result<serde_json::Value, Exception> {
    match serde_json::from_str(config_content) {
        Ok(value) => Ok(value),
        Err(strict_err) => serde_json::from_str(&sanitize_non_finite(config_content))
            .map_err(|_| Exception::custom(strict_err.to_string())),
    }
}

/// Unwrap a multimodal wrapper config down to its text tower.
///
/// Llama 4, Gemma 3/4, Qwen 3.5 and Gemma 4 all ship released configs where the
/// language-model fields live under `text_config` and the top level carries
/// only the wrapper (vision config, projector, token ids). The guard is
/// `text_config` present *and* no top-level `hidden_size`, so a text-only
/// checkpoint of the same family passes through byte-identical.
///
/// This was copy-pasted into four `load_with_options` arms; it is shared so
/// [`ModelArchitecture::parse_config_json`] cannot disagree with the loader
/// about what a wrapper config means.
pub(super) fn unwrap_text_config(
    config_content: &str,
) -> Result<std::borrow::Cow<'_, str>, Exception> {
    let config_json = config_value(config_content)?;
    if config_json.get("hidden_size").is_none() {
        let thinker = config_json.get("thinker_config").filter(|v| v.is_object());
        let text_source = thinker
            .and_then(|t| t.get("text_config"))
            .filter(|v| v.is_object())
            .or_else(|| config_json.get("text_config").filter(|v| v.is_object()))
            .or_else(|| thinker.filter(|t| t.get("hidden_size").is_some()));
        if let Some(source) = text_source {
            // `tie_word_embeddings` of a wrapper sits beside `text_config` (or
            // on `thinker_config`), and governs the text model's head when the
            // text config says nothing.
            let mut text = source.clone();
            if let Some(obj) = text.as_object_mut() {
                if let Some(tie) = thinker
                    .and_then(|t| t.get("tie_word_embeddings"))
                    .or_else(|| config_json.get("tie_word_embeddings"))
                {
                    obj.entry("tie_word_embeddings")
                        .or_insert_with(|| tie.clone());
                }
                // Preserve MiniMax-M3-VL wrapper identity and multimodal fields
                // across serialization so `parse_config_json` and `load` keep
                // vision config intact.
                if config_json["model_type"] == "minimax_m3_vl" {
                    obj.entry("model_type")
                        .or_insert_with(|| config_json["model_type"].clone());
                    for field in [
                        "vision_config",
                        "image_token_index",
                        "spatial_merge_size",
                        "projector_hidden_size",
                    ] {
                        if let Some(val) = config_json.get(field) {
                            obj.entry(field).or_insert_with(|| val.clone());
                        }
                    }
                    if !obj.contains_key("image_token_index")
                        && let Some(val) = config_json.get("image_token_id")
                    {
                        obj.entry("image_token_index")
                            .or_insert_with(|| val.clone());
                    }
                }
            }
            let inner =
                serde_json::to_string(&text).map_err(|e| Exception::custom(e.to_string()))?;
            return Ok(std::borrow::Cow::Owned(inner));
        }
    }
    Ok(std::borrow::Cow::Borrowed(config_content))
}

impl ModelArchitecture {
    /// What a load of this architecture may leave unmatched, beyond the buffers
    /// no architecture takes from a checkpoint.
    ///
    /// Every exemption is a claim that the model is right without the tensor
    /// or parameter, so each says why. The default is nothing: a checkpoint
    /// that does not fit the model it names is an error, not a model with a
    /// few random weights.
    pub fn load_policy(self) -> LoadPolicy {
        let policy = LoadPolicy::strict();
        match self {
            Self::NemotronH => policy.allowing_unused_tensors(&[Exemption::new(
                "mtp.*",
                "the multi-token-prediction head some Nemotron 3 releases bundle; the model \
                 does not run it",
            )]),
            Self::DeepSeekV4 => policy.allowing_unused_tensors(&[
                Exemption::new(
                    "memt.*",
                    "memory-tuning head tensors bundled with memt_deepseek_v4 checkpoints",
                ),
                Exemption::new(
                    "memory_tuning.*",
                    "memory-tuning head tensors bundled with memt_deepseek_v4 checkpoints",
                ),
            ]),
            Self::Qwen3MoE | Self::Qwen2 | Self::Qwen3Next => policy.allowing_unused_tensors(&[
                Exemption::new(
                    "thinker.audio_tower.*",
                    "Omni audio encoder tower is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "audio_tower.*",
                    "audio encoder tower is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "talker.*",
                    "Omni speech talker is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "code2wav.*",
                    "Omni speech vocoder is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "token2wav.*",
                    "Omni speech vocoder is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "vpm.*",
                    "MiniCPM-o vision tower is loaded by MiniCpmOVision, not DynamicModel",
                ),
                Exemption::new(
                    "vit_merger.*",
                    "MiniCPM-o vision merger is loaded by MiniCpmOVision, not DynamicModel",
                ),
                Exemption::new(
                    "resampler.*",
                    "MiniCPM-o vision resampler is loaded by MiniCpmOVision, not DynamicModel",
                ),
                Exemption::new(
                    "apm.*",
                    "MiniCPM-o audio encoder is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "audio_projection_layer.*",
                    "MiniCPM-o audio projector is loaded by pmetal-speech, not DynamicModel",
                ),
                Exemption::new(
                    "tts.*",
                    "MiniCPM-o TTS decoder is loaded by pmetal-speech, not DynamicModel",
                ),
            ]),
            _ => policy,
        }
    }

    /// Deserialize a `config.json` into this architecture's config struct and
    /// hand back the round-tripped JSON, without reading a single weight.
    ///
    /// [`DynamicModel::load_with_options`](crate::dispatcher::DynamicModel::load_with_options) fuses config deserialization into
    /// the weight load, so the only way to discover whether pmetal can parse a
    /// released `config.json` used to be to download the whole checkpoint.
    /// That is how a stock Phi-2 config sat unparseable: nothing cheap ever
    /// tried it. This runs the same deserialization on the config alone, which
    /// lets a caller reject an unsupported checkpoint before paying for it —
    /// and lets `real_config_parity` hold every architecture against its real
    /// released config for the price of a few kilobytes.
    ///
    /// The returned value is `serde_json::to_value` of the parsed struct, so a
    /// caller can compare it field-by-field against the raw config. That
    /// comparison is the point: most of these structs are `#[serde(default)]`,
    /// so a field pmetal spells differently than the checkpoint does not fail
    /// to parse — it silently takes pmetal's default.
    pub fn parse_config_json(self, config_content: &str) -> Result<serde_json::Value, Exception> {
        /// Deserialize into `$ty` exactly as the matching `load` arm does, then
        /// re-serialize. `$content` is the (possibly text-config-unwrapped)
        /// source.
        macro_rules! round_trip {
            ($ty:ty, $content:expr) => {{
                let parsed: $ty =
                    json5::from_str($content).map_err(|e| Exception::custom(e.to_string()))?;
                serde_json::to_value(&parsed).map_err(|e| Exception::custom(e.to_string()))
            }};
        }

        let nested = unwrap_text_config(config_content)?;
        match self {
            Self::Llama => round_trip!(LlamaConfig, config_content),
            Self::Llama4 => round_trip!(Llama4TextConfig, &nested),
            Self::Qwen2 => round_trip!(Qwen2Config, &nested),
            Self::Qwen3 => round_trip!(Qwen3Config, &nested),
            Self::Qwen3MoE => round_trip!(Qwen3MoEConfig, &nested),
            Self::Mixtral => round_trip!(MixtralConfig, config_content),
            Self::Olmoe => round_trip!(OlmoeConfig, config_content),
            Self::Glm4Moe => round_trip!(Glm4MoeConfig, config_content),
            Self::Gemma => {
                let parsed = parse_gemma_config(config_content)?;
                serde_json::to_value(&parsed).map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Mistral => {
                let parsed = parse_mistral_config(config_content)?;
                serde_json::to_value(&parsed).map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Phi | Self::Phi4 => round_trip!(PhiConfig, config_content),
            Self::DeepSeek => {
                serde_json::to_value(DeepSeekConfig::from_config_json(config_content)?)
                    .map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Cohere => round_trip!(CohereConfig, config_content),
            Self::Granite => serde_json::to_value(GraniteConfig::from_config_json(config_content)?)
                .map_err(|e| Exception::custom(e.to_string())),
            Self::NemotronH => round_trip!(NemotronHConfig, config_content),
            Self::Qwen3Next => {
                serde_json::to_value(Qwen3NextConfig::from_config_json(config_content)?)
                    .map_err(|e| Exception::custom(e.to_string()))
            }
            Self::GptOss => round_trip!(GptOssConfig, config_content),
            Self::Gemma4 => round_trip!(crate::architectures::gemma4::Gemma4Config, &nested),
            Self::Bert => {
                let model_type = json5::from_str::<serde_json::Value>(config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                if model_type.get("model_type").and_then(|t| t.as_str()) == Some("modernbert") {
                    round_trip!(ModernBertConfig, config_content)
                } else {
                    round_trip!(BertConfig, config_content)
                }
            }
            Self::DiffusionGemma => {
                let parsed = crate::architectures::diffusion_gemma::parse_diffusion_gemma_config(
                    config_content,
                )?;
                serde_json::to_value(&parsed).map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Mllama => round_trip!(MllamaConfig, config_content),
            Self::Qwen4Exp => {
                let parsed = Qwen4ExpConfig::from_json(&nested)?;
                serde_json::to_value(&parsed).map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Inkling2 => {
                let parsed = Inkling2Config::from_config_json(config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                serde_json::to_value(&parsed).map_err(|e| Exception::custom(e.to_string()))
            }
            Self::MuseGlimmer => {
                let c: MuseGlimmerConfig =
                    json5::from_str(&nested).map_err(|e| Exception::custom(e.to_string()))?;
                c.validate()?;
                serde_json::to_value(c).map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Nanbeige => round_trip!(NanbeigeConfig, config_content),
            Self::Lfm3 => round_trip!(Lfm3Config, config_content),
            Self::MiniCpm5MoE => round_trip!(MiniCpm5MoeConfig, config_content),
            Self::Lfm2 => {
                let mut normalized =
                    serde_json::to_value(Lfm2MoeConfig::from_dense_json(config_content)?)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                // Re-reading the effective width must not apply SwiGLU rounding twice.
                normalized["block_auto_adjust_ff_dim"] = false.into();
                Ok(normalized)
            }
            Self::Lfm2Moe => round_trip!(Lfm2MoeConfig, config_content),
            Self::Flint => round_trip!(FlintConfig, config_content),
            Self::MiniMaxM3 => round_trip!(MiniMaxM3Config, &nested),
            Self::Step5 => round_trip!(Step5Config, &nested),
            Self::DeepSeekV4 => {
                serde_json::to_value(DeepSeekV4Config::from_config_json(config_content)?)
                    .map_err(|e| Exception::custom(e.to_string()))
            }
            Self::KimiLinear => {
                serde_json::to_value(KimiLinearConfig::from_config_json(config_content)?)
                    .map_err(|e| Exception::custom(e.to_string()))
            }
            Self::Mistral4 => {
                serde_json::to_value(Mistral4Config::from_config_json(config_content)?)
                    .map_err(|e| Exception::custom(e.to_string()))
            }
        }
    }

    pub fn detect<P: AsRef<Path>>(model_dir: P) -> Result<Self, Exception> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        if !config_path.exists() {
            if let Ok(pmetal_gguf::GgufPathResolution::Found(gguf_path)) =
                pmetal_gguf::resolve_gguf_path(model_dir)
                && let Ok(content) = pmetal_gguf::GgufContent::from_file(&gguf_path)
                && let Some(arch) = content.architecture()
            {
                return Self::resolve(arch, &[]).map_err(Into::into);
            }
            return Err(Exception::custom(format!(
                "Config file not found: {:?}",
                config_path
            )));
        }
        let config_content = std::fs::read_to_string(config_path)
            .map_err(|e| Exception::custom(format!("{}", e)))?;
        resolve_architecture(&config_content)
    }
}

/// Resolve a `config.json` body to the architecture that should run it.
///
/// `model_type` decides; the `architectures` class names are the fallback
/// for one that states no type pmetal knows, and a family pmetal does not
/// implement is an [`UnsupportedModel`](crate::resolve::UnsupportedModel) naming it, never the nearest family
/// that is. Shared by [`DynamicModel::load_with_options`](crate::dispatcher::DynamicModel::load_with_options) and
/// [`DynamicModel::from_config`] so the two cannot disagree about what a
/// checkpoint is.
pub(super) fn resolve_architecture(config_content: &str) -> Result<ModelArchitecture, Exception> {
    let config = config_value(config_content)?;
    Ok(ModelArchitecture::resolve_config(&config)?)
}

/// Give a Gemma 3 text config the values `transformers` fills in for the keys
/// it leaves out.
///
/// The text config nested in a Gemma 3 multimodal checkpoint released by the
/// authors (`Gemma3ForConditionalGeneration`) states only what differs from
/// `Gemma3TextConfig`'s defaults: the 4B model's lists `hidden_size`,
/// `intermediate_size`, `num_hidden_layers`, `rope_scaling` and
/// `sliding_window`, and nothing of its heads, vocabulary or rope bases. A
/// config of another `model_type`, or a key that is present, is left alone.
pub fn with_gemma3_text_defaults(text: &mut serde_json::Value) {
    use serde_json::json;
    let Some(object) = text.as_object_mut() else {
        return;
    };
    if object.get("model_type").and_then(|t| t.as_str()) != Some("gemma3_text") {
        return;
    }
    if !object.contains_key("hidden_act") {
        object
            .entry("hidden_activation")
            .or_insert(json!("gelu_pytorch_tanh"));
    }
    for (key, default) in [
        ("vocab_size", json!(262_208)),
        ("hidden_size", json!(2304)),
        ("intermediate_size", json!(9216)),
        ("num_hidden_layers", json!(26)),
        ("num_attention_heads", json!(8)),
        ("num_key_value_heads", json!(4)),
        ("head_dim", json!(256)),
        ("max_position_embeddings", json!(131_072)),
        ("rms_norm_eps", json!(1e-6)),
        ("rope_theta", json!(1_000_000.0)),
        ("rope_local_base_freq", json!(10_000.0)),
        ("sliding_window", json!(4096)),
        ("sliding_window_pattern", json!(6)),
        ("query_pre_attn_scalar", json!(256)),
        ("tie_word_embeddings", json!(true)),
    ] {
        object.entry(key).or_insert(default);
    }
}

/// Parse a Gemma config, deriving the generation flags from `model_type`.
///
/// `is_gemma2` / `is_gemma3` are not fields any checkpoint sets; they are
/// pmetal's own switches for the 4-norm block, the attention and final-logit
/// softcaps, and the local/global window interleave. Deriving them in one place
/// keeps a construction path from silently running the Gemma-v1 math.
///
/// Public because `pmetal-lora`'s dispatcher builds the same config and needs
/// the same flags. Deserializing `GemmaConfig` straight from the checkpoint
/// leaves both `false`, which is a Gemma 1 model wearing a Gemma 3 checkpoint.
pub fn parse_gemma_config(config_content: &str) -> Result<GemmaConfig, Exception> {
    use pmetal_core::model_type::{config_architectures, effective_model_type};
    let mut root = config_value(config_content)?;
    // Unwrapping first loses the only generation identifier in a compact
    // wrapper. Resolve the parent using the same precedence as dispatch.
    let stated = effective_model_type(&root).unwrap_or_default();
    let model_type = match stated.as_str() {
        "gemma" | "gemma2" | "gemma3_text" | "gemma4" | "gemma4_text" => stated.as_str(),
        "gemma3" => "gemma3_text",
        _ => config_architectures(&root)
            .iter()
            .find_map(|class| match class.to_ascii_lowercase().as_str() {
                "gemmaforcausallm" => Some("gemma"),
                "gemma2forcausallm" => Some("gemma2"),
                "gemma3forcausallm" | "gemma3forconditionalgeneration" => Some("gemma3_text"),
                _ => None,
            })
            .unwrap_or(&stated),
    };
    let vision_cfg = root.get("vision_config").filter(|v| v.is_object()).cloned();
    let image_token_index = root.get("image_token_index").cloned();
    let mm_tokens_per_image = root.get("mm_tokens_per_image").cloned();
    let mut text = if root.get("hidden_size").is_none() && root.get("text_config").is_some() {
        root["text_config"].take()
    } else {
        root
    };
    let obj = text
        .as_object_mut()
        .ok_or_else(|| Exception::custom("expected a Gemma text configuration object"))?;
    if !model_type.is_empty() {
        obj.insert("model_type".into(), model_type.into());
    }
    if let Some(vc) = vision_cfg {
        obj.entry("vision_config").or_insert(vc);
    }
    if let Some(idx) = image_token_index {
        obj.entry("image_token_index").or_insert(idx);
    }
    if let Some(toks) = mm_tokens_per_image {
        obj.entry("mm_tokens_per_image").or_insert(toks);
    }
    // Upstream uses hidden_activation. Converted checkpoints can also
    // carry the old hidden_act alias. Serde rejects both together.
    if let Some(activation) = obj.remove("hidden_activation").filter(|v| !v.is_null()) {
        obj.insert("hidden_act".into(), activation);
    }
    if model_type == "gemma2" {
        // Missing settings inherit the HF Gemma2Config defaults. Explicit
        // null softcaps/windows intentionally turn those features off.
        let defaults = GemmaConfig::gemma2_2b();
        for (key, value) in [
            (
                "num_key_value_heads",
                serde_json::json!(defaults.num_key_value_heads),
            ),
            ("head_dim", serde_json::json!(defaults.head_dim)),
            (
                "query_pre_attn_scalar",
                serde_json::json!(defaults.query_pre_attn_scalar),
            ),
            ("sliding_window", serde_json::json!(defaults.sliding_window)),
            (
                "attn_logit_softcapping",
                serde_json::json!(defaults.attn_logit_softcapping),
            ),
            (
                "final_logit_softcapping",
                serde_json::json!(defaults.final_logit_softcapping),
            ),
            ("hidden_act", serde_json::json!("gelu_pytorch_tanh")),
        ] {
            obj.entry(key).or_insert(value);
        }
    }
    with_gemma3_text_defaults(&mut text);
    let mut config: GemmaConfig =
        serde_json::from_value(text).map_err(|e| Exception::custom(e.to_string()))?;
    config.is_gemma3 = matches!(model_type, "gemma3_text" | "gemma4" | "gemma4_text");
    config.is_gemma2 = model_type == "gemma2";
    if config.is_gemma3 && config.sliding_window_pattern <= 0 {
        return Err(Exception::custom(
            "Gemma sliding_window_pattern must be positive",
        ));
    }
    Ok(config)
}

/// Parse a Mistral / Ministral 3 / Mistral 3 / Pixtral configuration,
/// unwrapping `text_config` when wrapped while preserving `vision_config`,
/// `image_token_index`, and `spatial_merge_size`.
pub fn parse_mistral_config(config_content: &str) -> Result<MistralConfig, Exception> {
    let mut root = config_value(config_content)?;
    let vision_cfg = root.get("vision_config").filter(|v| v.is_object()).cloned();
    let image_token_index = root.get("image_token_index").cloned();
    let spatial_merge_size = root.get("spatial_merge_size").cloned();
    let tie = root.get("tie_word_embeddings").cloned();
    let mut text = if root.get("hidden_size").is_none() && root.get("text_config").is_some() {
        root["text_config"].take()
    } else {
        root
    };
    if let Some(obj) = text.as_object_mut() {
        if let Some(vc) = vision_cfg {
            obj.entry("vision_config").or_insert(vc);
        }
        if let Some(idx) = image_token_index {
            obj.entry("image_token_index").or_insert(idx);
        }
        if let Some(m) = spatial_merge_size {
            obj.entry("spatial_merge_size").or_insert(m);
        }
        if let Some(t) = tie {
            obj.entry("tie_word_embeddings").or_insert(t);
        }
    }
    serde_json::from_value(text).map_err(|e| Exception::custom(e.to_string()))
}
