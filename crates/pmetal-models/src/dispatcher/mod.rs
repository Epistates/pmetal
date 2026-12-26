//! Dynamic model dispatch based on config.json model_type.
//!
//! This module provides automatic architecture detection and model loading,
//! eliminating the need for hardcoded model types in application code.

use crate::architectures::*;
use crate::generation::{GenerationConfig, GenerationOutput};
use crate::loader::{
    Exemption, LoadPolicy, ParamSnapshot, Qwen3NextLoadOptions, assign_weights,
    load_encoder_weights, load_generic_weights_with, load_qwen3_next_weights_with_options,
    load_weights,
};
use crate::traits::ModelConfig;
use crate::weight_format::{GgufModelConfig, WeightFormat, WeightLoader};
use pmetal_cache::kv_cache::{
    CacheMode, FusedBatchKVCache, KVCache, KVCacheConfig, MambaCache,
    sanitize_cache_mode_for_config,
};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParameters, ModuleParametersExt, VisitLinears, nn, ops,
};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::distributed::Group;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

const PARAM_EVAL_BATCH_SIZE: usize = 64;
const PARAM_EVAL_MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DynamicModelLoadOptions {
    pub prefer_expert_offload: bool,
    /// Keep a quantized (MLX) checkpoint's projections, embedding tables and
    /// stacked experts packed on their layers, run by MLX's quantized (gather)
    /// matmul, instead of unpacking them to a dense copy: a quarter of the
    /// memory and of the bytes a decode step reads. For inference; training
    /// wants the dense base (or QLoRA, asked for).
    ///
    /// Honoured by every decoder architecture except Mllama, plus the
    /// encoder and diffusion models (`Bert`, `DiffusionGemma`)
    /// ([`ModelArchitecture::keeps_quantized_packed`]); those unpack, and log
    /// that they did.
    pub keep_quantized: bool,
    /// Optional donor checkpoint directory supplying higher-precision or BF16
    /// Per-Layer Embedding (PLE) / n-gram weights (`--ple-model`).
    pub ple_model_dir: Option<std::path::PathBuf>,
    /// Policy for streaming large PLE / n-gram embedding tables from SSD/NVMe
    /// (`auto`, `on`, `off`, `disable`).
    pub ple_offload: pmetal_runtime::disk_embedding::PleOffloadMode,
    /// Runtime MoE top-k override and optional Eq. 4 per-token α rescaling.
    pub moe_routing: crate::moe_routing::MoeRoutingOverride,
    /// Optional recurrent / looped-depth configuration (for Qwen4-Exp).
    pub looped_depth: Option<crate::looped_depth::LoopedDepthConfig>,
    /// Optional in-situ quantization mode applied after loading weights
    /// (`off`, `q4`, `q6`, `q8`, `mxfp4`, `nvfp4`, `dynamic-q4`, `dynamic-q8`, `auto`).
    pub isq: crate::isq::IsqMode,
}

fn is_quantized_gguf_linear(proj_path: &str, quantized_tensors: &HashSet<String>) -> bool {
    if quantized_tensors.contains(&format!("{proj_path}.weight")) {
        return true;
    }
    if let Some(prefix) = proj_path
        .strip_suffix(".q_proj")
        .or_else(|| proj_path.strip_suffix(".k_proj"))
        .or_else(|| proj_path.strip_suffix(".v_proj"))
        && quantized_tensors.contains(&format!("{prefix}.qkv_proj.weight"))
    {
        return true;
    }
    if let Some(prefix) = proj_path
        .strip_suffix(".gate_proj")
        .or_else(|| proj_path.strip_suffix(".up_proj"))
        && quantized_tensors.contains(&format!("{prefix}.gate_up_proj.weight"))
    {
        return true;
    }
    false
}

fn eval_module_parameters_batched(module: &impl ModuleParametersExt) -> Result<(), Exception> {
    let params = module.flatten_params();
    let mut batch: Vec<Array> = Vec::with_capacity(PARAM_EVAL_BATCH_SIZE);
    let mut batch_bytes = 0usize;

    for arr in params.into_values() {
        let arr_bytes = arr.nbytes();
        if !batch.is_empty()
            && (batch.len() >= PARAM_EVAL_BATCH_SIZE
                || batch_bytes.saturating_add(arr_bytes) > PARAM_EVAL_MAX_BYTES)
        {
            pmetal_runtime::compat::transforms::eval(batch.iter())?;
            batch.clear();
            batch_bytes = 0;
        }
        batch.push(arr);
        batch_bytes = batch_bytes.saturating_add(arr_bytes);
    }

    if !batch.is_empty() {
        pmetal_runtime::compat::transforms::eval(batch.iter())?;
    }

    Ok(())
}

/// Run an architecture's own weight loader on `model`, then fail unless every
/// parameter was assigned (bar what `policy` exempts).
///
/// The generic loader audits itself; this is for the architectures that fill
/// their parameters by hand. A parameter such a loader forgets keeps the value
/// it was constructed with, which looks like a model and computes noise.
fn load_checked<M: ModuleParametersExt, T>(
    model: &mut M,
    model_dir: &Path,
    policy: &LoadPolicy,
    load: impl FnOnce(&mut M) -> Result<T, Exception>,
) -> Result<T, Exception> {
    let snapshot = ParamSnapshot::of(model);
    let out = load(model)?;
    snapshot
        .require_complete(model, policy, Vec::new())
        .map_err(|e| Exception::custom(e.with_quantization_hint(model_dir).to_string()))?;
    Ok(out)
}

/// Load a checkpoint into a routed-expert model: its experts stacked into the
/// `mlp.switch_mlp` layout the model holds
/// ([`stack_experts`](crate::loader::experts::stack_experts)), then assigned
/// under `policy`, which fails unless checkpoint and model account for each
/// other.
///
/// With `policy.keep_quantized`, the experts of an MLX-quantized checkpoint
/// (already stacked, as a conversion stores them) stay packed for the gather
/// matmuls, as do its projections.
/// Name the text trunk gives a Qwen2-VL / Qwen2.5-VL / Qwen3-VL checkpoint key,
/// or `None` for vision tower keys (`visual.*`, `model.visual.*`).
fn qwen_vl_text_key(key: &str) -> Option<String> {
    if key.starts_with("visual.")
        || key.starts_with("model.visual.")
        || key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
    {
        return None;
    }
    Some(pmetal_runtime::qwen3_native::family::canonical_checkpoint_key(key))
}

fn has_vision_config(config_content: &str) -> bool {
    config_value(config_content)
        .map(|v| v.get("vision_config").is_some_and(|vc| vc.is_object()))
        .unwrap_or(false)
}

fn load_qwen_dense_or_vl<M>(
    arch: ModelArchitecture,
    model: &mut M,
    model_dir: &Path,
    options: &DynamicModelLoadOptions,
    has_vision: bool,
) -> Result<(), Exception>
where
    M: ModuleParametersExt + pmetal_runtime::compat::VisitLinears,
{
    let mut policy = arch.load_policy().keeping_quantized(options.keep_quantized);
    if !has_vision {
        return load_generic_weights_with(model, model_dir, &policy)
            .map_err(|e| Exception::custom(e.to_string()));
    }
    for pat in [
        "visual.*",
        "model.visual.*",
        "vision_tower.*",
        "model.vision_tower.*",
    ] {
        policy.unused_tensors.push(Exemption::new(
            pat,
            "vision tower tensors are loaded separately by Qwen3_5Vision",
        ));
    }
    crate::loader::load_prepared(model, model_dir, &policy, |weights, packed| {
        packed.rename(|module| qwen_vl_text_key(module).unwrap_or_else(|| module.to_string()))?;
        Ok(weights
            .into_iter()
            .filter_map(|(k, v)| qwen_vl_text_key(&k).map(|nk| (nk, v)))
            .collect())
    })
    .map_err(|e| Exception::custom(e.to_string()))
}

fn load_with_stacked_experts_filtered<M: ModuleParametersExt + VisitLinears>(
    family: &str,
    model: &mut M,
    model_dir: &Path,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), Exception> {
    load_with_stacked_experts_filtered_vl(
        family,
        model,
        model_dir,
        policy,
        skip_routed_experts,
        false,
    )
}

fn load_with_stacked_experts_filtered_vl<M: ModuleParametersExt + VisitLinears>(
    family: &str,
    model: &mut M,
    model_dir: &Path,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
    remap_vl_keys: bool,
) -> Result<(), Exception> {
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &[],
        |key| {
            !(skip_routed_experts
                && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
        },
        |weights, packed| {
            let weights = if remap_vl_keys {
                packed.rename(|module| {
                    qwen_vl_text_key(module).unwrap_or_else(|| module.to_string())
                })?;
                weights
                    .into_iter()
                    .filter_map(|(k, v)| qwen_vl_text_key(&k).map(|nk| (nk, v)))
                    .collect()
            } else {
                weights
            };
            crate::loader::experts::stack_experts(family, weights)
                .map_err(|e| crate::loader::LoadError::SafeTensors(e.to_string()))
        },
    )
    .map_err(|e| Exception::custom(e.to_string()))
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
fn sanitize_non_finite(src: &str) -> String {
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
fn unwrap_text_config(config_content: &str) -> Result<std::borrow::Cow<'_, str>, Exception> {
    let config_json = config_value(config_content)?;
    if config_json.get("text_config").is_some() && config_json.get("hidden_size").is_none() {
        // `tie_word_embeddings` of a wrapper sits beside `text_config`, and
        // governs the text model's head when the text config says nothing: a
        // model that read only the inner config would build an untied head the
        // checkpoint has no tensor for.
        let mut text = config_json["text_config"].clone();
        if let (Some(obj), Some(tie)) =
            (text.as_object_mut(), config_json.get("tie_word_embeddings"))
        {
            obj.entry("tie_word_embeddings")
                .or_insert_with(|| tie.clone());
        }
        // MiniMax's sparse tower declares only a class. Retain the wrapper
        // identity across serialization instead of defaulting to hybrid M3.
        if config_json["model_type"] == "minimax_m3_vl"
            && let Some(obj) = text.as_object_mut()
        {
            obj.entry("model_type")
                .or_insert_with(|| config_json["model_type"].clone());
        }
        let inner = serde_json::to_string(&text).map_err(|e| Exception::custom(e.to_string()))?;
        Ok(std::borrow::Cow::Owned(inner))
    } else {
        Ok(std::borrow::Cow::Borrowed(config_content))
    }
}

/// Helper expanding a `DynamicModel` variant to `Some(m as &dyn MoeOffloadable)`
/// or `None` according to its declarative `moe_offload` flag.
macro_rules! moe_offload_ref_arm {
    (true, $m:ident) => {
        Some($m as &dyn crate::common::MoeOffloadable)
    };
    (false, $m:ident) => {{
        let _ = $m;
        None
    }};
}

/// Mutable counterpart to [`moe_offload_ref_arm!`].
macro_rules! moe_offload_mut_arm {
    (true, $m:ident) => {
        Some($m as &mut dyn crate::common::MoeOffloadable)
    };
    (false, $m:ident) => {{
        let _ = $m;
        None
    }};
}

/// Single source-of-truth macro defining [`ModelArchitecture`], [`DynamicModel`],
/// their 1-to-1 registry link to [`pmetal_core::model_type::ARCHITECTURE_REGISTRY`],
/// uniform 27-arm trait delegations (`VisitLinears`, `ModuleParameters`),
/// `MoeOffloadable` downcasting, and compile-time registry sync assertions.
macro_rules! define_dynamic_model {
    (
        $(
            $(#[$meta:meta])*
            $Variant:ident ( $Inner:ty ) { moe_offload: $moe:tt }
        ),+ $(,)?
    ) => {
        /// Model architecture types supported by PMetal.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        #[non_exhaustive]
        pub enum ModelArchitecture {
            $(
                $(#[$meta])*
                $Variant,
            )+
        }

        impl ModelArchitecture {
            /// Every architecture the dispatcher routes to, in exact
            /// [`pmetal_core::model_type::ARCHITECTURE_REGISTRY`] order.
            pub const ALL: [Self; pmetal_core::model_type::ARCHITECTURE_REGISTRY.len()] = [
                $( Self::$Variant, )+
            ];

            /// Declarative [`pmetal_core::model_type::ArchitectureSpec`] for this architecture.
            pub const fn spec(self) -> &'static pmetal_core::model_type::ArchitectureSpec {
                &pmetal_core::model_type::ARCHITECTURE_REGISTRY[self as usize]
            }

            /// Look up a [`ModelArchitecture`] from its canonical
            /// [`ArchitectureSpec::id`](pmetal_core::model_type::ArchitectureSpec::id).
            pub fn from_spec_id(id: &str) -> Option<Self> {
                match id {
                    $( stringify!($Variant) => Some(Self::$Variant), )+
                    _ => None,
                }
            }

            /// Whether the loader of this architecture honours
            /// [`DynamicModelLoadOptions::keep_quantized`], keeping an MLX-quantized
            /// checkpoint's weights packed. The others unpack every quantized tensor to
            /// dense, and say so when they were asked not to.
            pub const fn keeps_quantized_packed(self) -> bool {
                self.spec().keeps_quantized_packed
            }

            /// Whether this architecture supports SSD/NVMe routed-expert offloading
            /// via [`crate::common::MoeOffloadable`].
            pub const fn supports_moe_offload(self) -> bool {
                self.spec().supports_moe_offload
            }

            /// Whether this architecture family supports vision / multimodal inputs.
            pub const fn supports_vision(self) -> bool {
                self.spec().supports_vision
            }

            /// Whether LoRA / QLoRA adapter attachment is supported on this architecture.
            pub const fn supports_lora(self) -> bool {
                self.spec().supports_lora
            }

            /// Static capability metadata declared for this architecture in the registry.
            pub const fn capabilities(self) -> pmetal_core::model_type::ArchitectureCapabilities {
                self.spec().capabilities
            }

            /// The variant's name as a bare identifier, with no spacing or branding.
            ///
            /// Distinct from `Display`, which is prose for a human ("Qwen 3.5 / 3.6").
            /// Callers compare this against a literal, so a spelling here is part of
            /// the contract rather than a label.
            pub const fn identifier(self) -> &'static str {
                self.spec().id
            }
        }

        impl std::fmt::Display for ModelArchitecture {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.spec().display_name)
            }
        }

        const _: () = {
            let mut i = 0usize;
            $(
                assert!(
                    ModelArchitecture::$Variant as usize == i,
                    "ModelArchitecture discriminant out of sync with registry index"
                );
                let spec = &pmetal_core::model_type::ARCHITECTURE_REGISTRY[i];
                assert!(
                    pmetal_core::model_type::const_str_eq(spec.id, stringify!($Variant)),
                    "ARCHITECTURE_REGISTRY id mismatch with define_dynamic_model! variant order"
                );
                assert!(
                    spec.supports_moe_offload == $moe,
                    "ARCHITECTURE_REGISTRY supports_moe_offload mismatch with define_dynamic_model!"
                );
                i += 1;
            )+
            assert!(
                i == pmetal_core::model_type::ARCHITECTURE_REGISTRY.len(),
                "define_dynamic_model! variant count mismatch with ARCHITECTURE_REGISTRY"
            );
        };

        /// A model whose architecture is dispatched at runtime.
        #[expect(
            clippy::large_enum_variant,
            reason = "one per loaded model; the size difference is irrelevant next to its weights"
        )]
        #[non_exhaustive]
        pub enum DynamicModel {
            $(
                $(#[$meta])*
                $Variant($Inner),
            )+
        }

        impl DynamicModel {
            /// The runtime architecture variant of this loaded model.
            pub fn architecture(&self) -> ModelArchitecture {
                match self {
                    $( Self::$Variant(_) => ModelArchitecture::$Variant, )+
                }
            }

            /// Access this model as a [`crate::common::MoeOffloadable`] when its
            /// architecture supports SSD/NVMe routed-expert offloading.
            pub fn as_moe_offloadable(&self) -> Option<&dyn crate::common::MoeOffloadable> {
                match self {
                    $( Self::$Variant(m) => moe_offload_ref_arm!($moe, m), )+
                }
            }

            /// Mutably access this model as a [`crate::common::MoeOffloadable`] when
            /// its architecture supports SSD/NVMe routed-expert offloading.
            pub fn as_moe_offloadable_mut(
                &mut self,
            ) -> Option<&mut dyn crate::common::MoeOffloadable> {
                match self {
                    $( Self::$Variant(m) => moe_offload_mut_arm!($moe, m), )+
                }
            }

            /// Quantize every eligible linear projection in the model to FP8.
            pub fn quantize_fp8(&mut self) -> Result<(), Exception> {
                match self {
                    $( Self::$Variant(m) => crate::fp8_utils::quantize_model_linears(m), )+
                }
            }

            /// Materialise every parameter on the compute device.
            pub fn eval(&self) -> Result<(), Exception> {
                if let Self::Inkling2(m) = self {
                    return m.eval();
                }
                match self {
                    $( Self::$Variant(m) => eval_module_parameters_batched(m), )+
                }
            }

            /// Every parameter a gradient can move, a MoE router's included: what a
            /// full fine-tune trains. Buffers (a router's load-balancing bias) are
            /// absent, as they are from [`trainable_parameters`], which also leaves
            /// out the routers.
            ///
            /// [`trainable_parameters`]: ModuleParameters::trainable_parameters
            pub fn trainable_parameters_with_routers(
                &self,
            ) -> pmetal_runtime::compat::module::ModuleParamRef<'_> {
                match self {
                    $( Self::$Variant(m) => m.trainable_parameters(), )+
                }
            }
        }

        /// Walk every projection in whichever architecture is loaded.
        ///
        /// This is what lets `pmetal-lora` attach adapters to a model it did not build
        /// and does not have the concrete type of.
        impl pmetal_runtime::compat::VisitLinears for DynamicModel {
            fn visit_linears_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::Linear),
            ) {
                match self {
                    $( Self::$Variant(m) => m.visit_linears_mut(prefix, f), )+
                }
            }

            fn visit_embeddings_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::Embedding),
            ) {
                match self {
                    $( Self::$Variant(m) => m.visit_embeddings_mut(prefix, f), )+
                }
            }

            fn visit_experts_mut(
                &mut self,
                prefix: &str,
                top_k: usize,
                f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
            ) {
                match self {
                    $( Self::$Variant(m) => m.visit_experts_mut(prefix, top_k, f), )+
                }
            }
        }

        impl ModuleParameters for DynamicModel {
            fn parameters(&self) -> pmetal_runtime::compat::module::ModuleParamRef<'_> {
                match self {
                    $( Self::$Variant(m) => m.parameters(), )+
                }
            }

            /// Everything an optimizer may move, which is every parameter but a MoE
            /// router's: its argmax picks which computation runs, and a gradient step
            /// (or weight decay) on it reroutes tokens the experts were never tuned
            /// for. Buffers and parameter-free layers are absent from the tree already.
            fn trainable_parameters(&self) -> pmetal_runtime::compat::module::ModuleParamRef<'_> {
                let mut tree = self.trainable_parameters_with_routers();
                drop_routers(&mut tree, "");
                tree
            }

            fn parameters_mut(&mut self) -> pmetal_runtime::compat::module::ModuleParamMut<'_> {
                match self {
                    $( Self::$Variant(m) => m.parameters_mut(), )+
                }
            }

            fn num_parameters(&self) -> usize {
                match self {
                    $( Self::$Variant(m) => m.num_parameters(), )+
                }
            }

            fn freeze_parameters(&mut self, recurse: bool) {
                match self {
                    $( Self::$Variant(m) => m.freeze_parameters(recurse), )+
                }
            }

            fn unfreeze_parameters(&mut self, recurse: bool) {
                match self {
                    $( Self::$Variant(m) => m.unfreeze_parameters(recurse), )+
                }
            }

            fn all_frozen(&self) -> Option<bool> {
                match self {
                    $( Self::$Variant(m) => m.all_frozen(), )+
                }
            }

            fn any_frozen(&self) -> Option<bool> {
                match self {
                    $( Self::$Variant(m) => m.any_frozen(), )+
                }
            }
        }
    };
}

define_dynamic_model! {
    Llama(LlamaForCausalLM) { moe_offload: false },
    Llama4(Llama4ForCausalLM) { moe_offload: true },
    Qwen2(Qwen2ForCausalLM) { moe_offload: false },
    Qwen3(Qwen3ForCausalLM) { moe_offload: false },
    Qwen3MoE(Qwen3MoE) { moe_offload: true },
    Mixtral(MixtralForCausalLM) { moe_offload: true },
    Olmoe(OlmoeForCausalLM) { moe_offload: true },
    Glm4Moe(Glm4MoeForCausalLM) { moe_offload: true },
    Gemma(GemmaForCausalLM) { moe_offload: false },
    Mistral(MistralForCausalLM) { moe_offload: false },
    Phi(PhiForCausalLM) { moe_offload: false },
    Phi4(PhiForCausalLM) { moe_offload: false },
    DeepSeek(DeepSeek) { moe_offload: true },
    Cohere(CohereForCausalLM) { moe_offload: false },
    Granite(GraniteForCausalLM) { moe_offload: true },
    NemotronH(NemotronHForCausalLM) { moe_offload: true },
    Qwen3Next(Qwen3NextForCausalLM) { moe_offload: true },
    GptOss(GptOssForCausalLM) { moe_offload: false },
    Gemma4(Gemma4ForCausalLM) { moe_offload: true },
    /// BERT / RoBERTa / DistilBERT encoder-only model.
    Bert(EncoderModel) { moe_offload: false },
    /// DiffusionGemma block-autoregressive discrete-diffusion encoder–decoder LM.
    DiffusionGemma(DiffusionGemmaForBlockDiffusion) { moe_offload: false },
    /// Mllama (Llama 3.2 Vision) — tiled vision tower + cross-attending text decoder.
    Mllama(MllamaForConditionalGeneration) { moe_offload: false },
    /// Qwen4-Exp (Qwen3.8-Flash-Next): hybrid GDN / indexed attention with
    /// hyper-connections and PLE n-gram embeddings. Text tower.
    Qwen4Exp(Qwen4ExpForCausalLM) { moe_offload: true },
    /// Thinking Machines Inkling 2 / Inkling 2 Loop (`inkling2`, `inkling2_loop`).
    Inkling2(Inkling2ForCausalLM) { moe_offload: true },
    /// Muse Glimmer text tower.
    MuseGlimmer(MuseGlimmerForCausalLM) { moe_offload: false },
    /// Nanbeige looped GQA decoder (`nanbeige`).
    Nanbeige(NanbeigeForCausalLM) { moe_offload: false },
    /// Liquid AI LFM3 hybrid short-convolution and sliding/full attention (`lfm3`).
    Lfm3(Lfm3ForCausalLM) { moe_offload: false },
    /// OpenBMB MiniCPM5-MoE gated-attention sparse MoE decoder (`minicpm5_moe`).
    MiniCpm5MoE(MiniCpm5MoeForCausalLM) { moe_offload: true },
    /// Dense LFM2 and LFM2.5 share the conv/GQA stack without routers.
    Lfm2(Lfm2MoeForCausalLM) { moe_offload: false },
    /// Liquid AI LFM2-MoE / LFM2.5-24B-A2B hybrid conv/attention + sparse MoE (`lfm2_moe`).
    Lfm2Moe(Lfm2MoeForCausalLM) { moe_offload: true },
    /// Flint 40B-A2.5B sparse MoE + GQA decoder (`flint`).
    Flint(FlintForCausalLM) { moe_offload: true },
    /// MiniMax-M3 / M3.1-Flash hybrid lightning/GQA attention + MoE + QK-norm (`minimax_m3`).
    MiniMaxM3(MiniMaxM3ForCausalLM) { moe_offload: true },
    /// StepFun Step-5-Preview GQA + sparse MoE + optional sliding window (`step5`).
    Step5(Step5ForCausalLM) { moe_offload: true },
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
            _ => policy,
        }
    }

    /// Deserialize a `config.json` into this architecture's config struct and
    /// hand back the round-tripped JSON, without reading a single weight.
    ///
    /// [`DynamicModel::load_with_options`] fuses config deserialization into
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
            Self::Mistral => round_trip!(MistralConfig, config_content),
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

/// Dispatch grouped `DynamicModel` variant subsets that share identical arm
/// bodies, followed by any per-variant override or fallback arms.
macro_rules! dispatch_groups {
    (
        $self:expr;
        $( [ $($Variant:ident),+ $(,)? ] => |$m:ident| $body:expr ),+ $(,)?
        $( ; $($rest:tt)* )?
    ) => {
        match $self {
            $(
                $( Self::$Variant($m) => $body, )+
            )+
            $( $($rest)* )?
        }
    };
}

/// Dispatch shared/mutable access to the `grad_checkpoint` flag from one single
/// variant list so `supports_gradient_checkpointing` and
/// `set_gradient_checkpointing` cannot drift.
macro_rules! dispatch_grad_checkpoint_models {
    (ref $self:expr) => {
        dispatch_grad_checkpoint_models!(@inner $self, |f| Some(*f), &)
    };
    (mut $self:expr) => {
        dispatch_grad_checkpoint_models!(@inner $self, |f| Some(f), &mut)
    };
    (@inner $self:expr, |$f:ident| $res:expr, $($borrow:tt)+) => {
        dispatch_groups!($self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next,
                Gemma, Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss, MuseGlimmer, Nanbeige,
                Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| {
                let $f = $($borrow)+ m.model.grad_checkpoint;
                $res
            };
            Self::NemotronH(m) => {
                let $f = $($borrow)+ m.backbone.grad_checkpoint;
                $res
            }
            // Gemma 4 (cross-layer KV sharing) and Mllama have cross-layer state
            // that cannot be replayed by stateless layer checkpointing.
            _ => None,
        )
    };
}

/// Resolve a `config.json` body to the architecture that should run it.
///
/// `model_type` decides; the `architectures` class names are the fallback
/// for one that states no type pmetal knows, and a family pmetal does not
/// implement is an [`UnsupportedModel`](crate::resolve::UnsupportedModel) naming it, never the nearest family
/// that is. Shared by [`DynamicModel::load_with_options`] and
/// [`DynamicModel::from_config`] so the two cannot disagree about what a
/// checkpoint is.
fn resolve_architecture(config_content: &str) -> Result<ModelArchitecture, Exception> {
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

/// Construct a model from a parsed config, with no weights to load.
///
/// The counterpart to [`simple_load!`]: same config deserialization, but the
/// architecture's *sized* constructor rather than the placeholder one, because
/// nothing is coming along afterwards to give the parameters their shapes.
macro_rules! simple_new {
    ($config_ty:ty, $new:expr, $content:expr, $variant:ident) => {{
        let config: $config_ty =
            json5::from_str($content).map_err(|e| Exception::custom(e.to_string()))?;
        Ok(Self::$variant(($new)(config)?))
    }};
}

/// Shared body for the common architecture load path:
///
/// 1. Parse config JSON into the architecture's config type.
/// 2. Construct the model via the provided constructor expression.
/// 3. Run the HuggingFace-style generic weight loader.
/// 4. Batched-eval every `ModuleParameters` so weights materialise on GPU.
/// 5. Wrap in the given `DynamicModel` variant and return.
///
/// Used for architectures that don't need config unwrapping, custom weight
/// remapping, or post-load fast-path initialisation. Replaces ~13 hand-rolled
/// copy-paste match arms in `DynamicModel::load_with_options`.
///
/// `$new` accepts any callable returning `Result<Model, Exception>` — most
/// architectures pass `TypeName::new`; Qwen3 passes `Qwen3ForCausalLM::new_for_loading`.
macro_rules! simple_load {
    ($config_ty:ty, $new:expr, $content:expr, $model_dir:expr, $variant:ident, $options:expr) => {{
        let config: $config_ty =
            json5::from_str($content).map_err(|e| Exception::custom(e.to_string()))?;
        let mut model = ($new)(config)?;
        load_generic_weights_with(
            &mut model,
            $model_dir,
            &ModelArchitecture::$variant
                .load_policy()
                .keeping_quantized($options.keep_quantized),
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        eval_module_parameters_batched(&model)?;
        Ok(Self::$variant(model))
    }};
}

/// An LM head in the form cut cross-entropy computes a loss from: the logits
/// of hidden states `h` are `softcap(logit_scale · (h·Wᵀ + b))`, never
/// materialised. See [`DynamicModel::lm_head`].
#[derive(Debug, Clone)]
pub struct LmHead {
    /// `[vocab, hidden]`, dense, with any adapter on the head folded in.
    pub weight: Array,
    /// `[vocab]`, when the head has a bias.
    pub bias: Option<Array>,
    /// Multiplies the logits: Cohere's `logit_scale`, Granite's
    /// `1 / logits_scaling`, 1 elsewhere.
    pub logit_scale: f32,
    /// `cap · tanh(logits / cap)` after the scale, for Gemma 2 and Gemma 4.
    pub softcap: Option<f32>,
}

/// What a cut cross-entropy loss computes besides the plain mean negative
/// log-likelihood.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CceLoss {
    /// Targets equal to this are not scored.
    pub ignore_index: i32,
    /// Smooth the target distribution toward uniform by this share, in
    /// `[0, 1)`: `(1 - eps)(lse - z_y) + eps(lse - mean z)`, as PyTorch's
    /// `label_smoothing` defines it.
    pub label_smoothing: f32,
    /// Add `weight * lse^2` to each token's loss (the z-loss that keeps the
    /// softmax normaliser near 1), finite and non-negative.
    pub z_loss: f32,
}

impl CceLoss {
    /// The plain loss, skipping `ignore_index`.
    pub const fn new(ignore_index: i32) -> Self {
        Self {
            ignore_index,
            label_smoothing: 0.0,
            z_loss: 0.0,
        }
    }

    /// With label smoothing `epsilon`.
    #[must_use]
    pub const fn with_label_smoothing(mut self, epsilon: f32) -> Self {
        self.label_smoothing = epsilon;
        self
    }

    /// With z-loss `weight`.
    #[must_use]
    pub const fn with_z_loss(mut self, weight: f32) -> Self {
        self.z_loss = weight;
        self
    }
}

impl LmHead {
    /// Mean cross-entropy of `targets` (`[n]`, `loss.ignore_index` skipped)
    /// under the logits of `hidden` (`[n, hidden]`, or any leading shape that
    /// flattens to it), computed a vocabulary chunk at a time, with label
    /// smoothing and z-loss as `loss` asks.
    ///
    /// # Errors
    /// A label smoothing outside `[0, 1)` or a z-loss weight that is negative
    /// or not finite, or the loss kernel failing.
    pub fn cut_cross_entropy(
        &self,
        hidden: &Array,
        targets: &Array,
        loss: CceLoss,
    ) -> Result<Array, Exception> {
        use pmetal_runtime::nn::loss::{CutCrossEntropy, CutCrossEntropyConfig};

        // The runtime's builders assert; a bad value from a config file is an
        // error to report, not a panic.
        if !(0.0..1.0).contains(&loss.label_smoothing) {
            return Err(Exception::custom(format!(
                "label smoothing must be in [0, 1), got {}",
                loss.label_smoothing
            )));
        }
        if !loss.z_loss.is_finite() || loss.z_loss < 0.0 {
            return Err(Exception::custom(format!(
                "z-loss weight must be finite and non-negative, got {}",
                loss.z_loss
            )));
        }

        let width = hidden.dim(-1);
        let flat = hidden.reshape(&[-1, width]);
        let mut config = CutCrossEntropyConfig::new()
            .with_ignore_index(loss.ignore_index)
            .with_logit_scale(self.logit_scale)
            .with_label_smoothing(loss.label_smoothing)
            .with_z_loss(loss.z_loss);
        if let Some(cap) = self.softcap {
            config = config.with_softcap(cap);
        }
        CutCrossEntropy::new(config).forward(&flat, &self.weight, targets, self.bias.as_ref())
    }

    /// Next-token-shifted per-token log-probabilities (`[B, S - 1]` f32) and
    /// valid mask (`[B, S - 1]` f32) computed chunkwise via CutCrossEntropy
    /// without materializing `[B, S - 1, vocab]` logits.
    ///
    /// Returns `Ok(None)` when `temperature` cannot be folded into pre-softcap
    /// logit scaling (i.e. `softcap.is_some()` with `temperature != 1.0`) or
    /// when `S <= 1`, signaling callers to fall back to the full-logits path.
    pub fn shifted_per_token_logps(
        &self,
        hidden: &Array,
        labels: &Array,
        temperature: Option<f32>,
    ) -> Result<Option<(Array, Array)>, Exception> {
        use pmetal_runtime::nn::loss::{CutCrossEntropy, CutCrossEntropyConfig};

        if hidden.ndim() != 3 || labels.ndim() != 2 {
            return Err(Exception::custom(format!(
                "shifted_per_token_logps expects hidden [B, S, H] and labels [B, S], got {:?} and {:?}",
                hidden.shape(),
                labels.shape()
            )));
        }
        let batch = hidden.dim(0);
        let seq_len = hidden.dim(1);
        let width = hidden.dim(2);
        if seq_len <= 1 || labels.dim(0) != batch || labels.dim(1) != seq_len {
            return Ok(None);
        }

        let effective_scale = match temperature {
            Some(t) if (t - 1.0).abs() > 1e-8 && t > 0.0 => {
                if self.softcap.is_some() {
                    return Ok(None);
                }
                self.logit_scale / t
            }
            _ => self.logit_scale,
        };

        let pred_hidden = hidden
            .slice(&[0, 0, 0], &[batch, seq_len - 1, width])
            .reshape(&[-1, width]);
        let target_labels = labels.slice(&[0, 1], &[batch, seq_len]).reshape(&[-1]);

        let mut config = CutCrossEntropyConfig::new()
            .with_ignore_index(-100)
            .with_logit_scale(effective_scale);
        if let Some(cap) = self.softcap {
            config = config.with_softcap(cap);
        }

        let (logps, valid) = CutCrossEntropy::new(config).per_token_logps(
            &pred_hidden,
            &self.weight,
            &target_labels,
            self.bias.as_ref(),
        )?;
        Ok(Some((
            logps.reshape(&[batch, seq_len - 1]),
            valid.reshape(&[batch, seq_len - 1]),
        )))
    }

    /// Next-token-shifted student log-probabilities (`[B, S - 1, K]` f32)
    /// gathered at `indices` (`[B, S, K]` or `[B, S - 1, K]`), computed a
    /// vocabulary chunk at a time via
    /// [`pmetal_runtime::nn::loss::CutCrossEntropy::chunked_lse_and_gathered_logits`] without
    /// materializing `[B, S - 1, vocab]` logits.
    ///
    /// Returns `Ok(None)` when `S <= 1`.
    pub fn shifted_sparse_logps(
        &self,
        hidden: &Array,
        indices: &Array,
        temperature: f32,
    ) -> Result<Option<Array>, Exception> {
        use pmetal_runtime::nn::loss::{CutCrossEntropy, CutCrossEntropyConfig};

        if hidden.ndim() != 3 || indices.ndim() != 3 {
            return Err(Exception::custom(format!(
                "shifted_sparse_logps expects hidden [B, S, H] and indices [B, S|S-1, K], got {:?} and {:?}",
                hidden.shape(),
                indices.shape()
            )));
        }
        let batch = hidden.dim(0);
        let seq_len = hidden.dim(1);
        let width = hidden.dim(2);
        let k = indices.dim(2);
        if seq_len <= 1 || indices.dim(0) != batch {
            return Ok(None);
        }
        let idx_seq = indices.dim(1);
        let pred_indices = if idx_seq == seq_len {
            indices.slice(&[0, 0, 0], &[batch, seq_len - 1, k])
        } else if idx_seq == seq_len - 1 {
            indices.clone()
        } else {
            return Err(Exception::custom(format!(
                "shifted_sparse_logps: indices seq dim {idx_seq} incompatible with hidden seq dim {seq_len}"
            )));
        };

        let pred_hidden = hidden
            .slice(&[0, 0, 0], &[batch, seq_len - 1, width])
            .reshape(&[-1, width]);
        let flat_indices = pred_indices.reshape(&[-1, k]);

        let mut config = CutCrossEntropyConfig::new().with_logit_scale(self.logit_scale);
        if let Some(cap) = self.softcap {
            config = config.with_softcap(cap);
        }
        let (lse, gathered) = CutCrossEntropy::new(config).chunked_lse_and_gathered_logits(
            &pred_hidden,
            &self.weight,
            self.bias.as_ref(),
            &flat_indices,
            temperature,
        )?;
        let logps = gathered
            .subtract(&lse.expand_dims(-1))
            .reshape(&[batch, seq_len - 1, k]);
        Ok(Some(logps))
    }
}

impl std::fmt::Debug for DynamicModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DynamicModel::{}", self.architecture().identifier())
    }
}

impl DynamicModel {
    /// Load a text decoder with the first `resident` layers in memory and
    /// the remaining layers read from local safetensors on every forward.
    /// This model is for serial inference only. Its streamed parameters are
    /// placeholders outside forward calls and cannot be saved or fine-tuned.
    pub fn load_layer_streamed(dir: impl AsRef<Path>, resident: usize) -> Result<Self, Exception> {
        let dir = dir.as_ref();
        let (model, reader) = Self::open_dense_decoder(dir)?;
        model.install_dense_stream(dir, reader, resident)
    }

    fn open_dense_decoder(
        dir: &Path,
    ) -> Result<(Self, crate::SafetensorsLayerStreamer), Exception> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| Exception::custom(e.to_string()))?;
        let arch = resolve_architecture(&raw)?;
        let supported = match arch {
            ModelArchitecture::MuseGlimmer => true,
            ModelArchitecture::Llama
            | ModelArchitecture::Mistral
            | ModelArchitecture::Qwen2
            | ModelArchitecture::Qwen3 => !has_vision_config(&raw),
            _ => false,
        };
        if !supported {
            return Err(Exception::custom(format!(
                "layer streaming requires a supported dense text decoder, got {arch}"
            )));
        }
        let reader = if arch == ModelArchitecture::MuseGlimmer {
            crate::SafetensorsLayerStreamer::open_filtered(
                dir,
                MuseGlimmerForCausalLM::is_text_tensor,
            )
        } else {
            crate::SafetensorsLayerStreamer::open(dir)
        }
        .map_err(|e| Exception::custom(e.to_string()))?;
        Ok((Self::from_config(&raw)?, reader))
    }

    /// Load a dense safetensors decoder under an estimated working-set budget.
    /// Reserve full-precision cache capacity for each active sequence and 20%
    /// headroom. If all layers fit, use ordinary packed resident inference.
    pub fn load_with_layer_budget(
        dir: impl AsRef<Path>,
        budget_bytes: u64,
        context: usize,
        sequences: usize,
    ) -> Result<(Self, crate::LayerResidencyPlan), Exception> {
        Self::load_budgeted_decoder(dir.as_ref(), budget_bytes, context, sequences, false)
    }

    pub(crate) fn load_budgeted_decoder(
        dir: &Path,
        budget_bytes: u64,
        context: usize,
        sequences: usize,
        reserve_vision: bool,
    ) -> Result<(Self, crate::LayerResidencyPlan), Exception> {
        Self::prepare_budgeted_decoder(dir, budget_bytes, context, sequences, reserve_vision)?()
    }

    // Keep the validated split, shard index and lazy template together. A
    // serial encoder can run and drop its weights before this loader executes.
    pub(crate) fn prepare_budgeted_decoder(
        dir: &Path,
        budget_bytes: u64,
        context: usize,
        sequences: usize,
        reserve_vision: bool,
    ) -> Result<impl FnOnce() -> Result<(Self, crate::LayerResidencyPlan), Exception> + '_, Exception>
    {
        if context == 0 || sequences == 0 || budget_bytes == 0 {
            return Err(Exception::custom(
                "layer budget, context and sequence count must be positive",
            ));
        }
        let (model, reader) = Self::open_dense_decoder(dir)?;
        let cache = model.decode_cache_config(context);
        // Use the unquantized cache layout, even if a later policy selects
        // compressed KV. The lazy model template has F32 parameters.
        let mut kv = 0u64;
        for i in 0..cache.num_layers {
            let (heads, k, v) = cache.layer_shape(i);
            let len = cache.sliding_window_for(i).unwrap_or(context).min(context);
            let bytes = [heads, len, sequences, 4]
                .into_iter()
                .try_fold(k as u64 + v as u64, |n, m| n.checked_mul(m as u64));
            kv = bytes
                .and_then(|n| n.checked_add(kv))
                .ok_or_else(|| Exception::custom("decoder KV budget overflow"))?;
        }
        let vision = if reserve_vision && matches!(model, Self::MuseGlimmer(_)) {
            let raw = std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| Exception::custom(e.to_string()))?;
            if has_vision_config(&raw) {
                crate::architectures::glimmer_vision::VisionFootprint::for_server(dir, context)?
            } else {
                Default::default()
            }
        } else {
            Default::default()
        };
        // Decoder layers are used every token. Prefer the split keeping
        // more of those resident, then avoid image I/O on ties.
        let mut plan = reader.plan_residency(kv.saturating_add(vision.resident), budget_bytes);
        let mut stream_vision = false;
        if vision.streamed < vision.resident && (!plan.fits() || plan.streamed_layers > 0) {
            let alt = reader.plan_residency(kv.saturating_add(vision.streamed), budget_bytes);
            if !plan.fits() || (alt.fits() && alt.resident_layers > plan.resident_layers) {
                plan = alt;
                stream_vision = true;
            }
        }
        let vision_bytes = if stream_vision {
            vision.streamed
        } else {
            vision.resident
        };
        if !plan.fits() {
            return Err(Exception::custom(format!(
                "no layer split fits: minimum {} bytes including {} bytes of KV and {vision_bytes} bytes for vision, usable {} bytes after headroom. Reduce context or concurrent slots, or increase the memory budget",
                plan.peak_working_set_bytes, kv, plan.usable_budget_bytes
            )));
        }
        tracing::info!(
            resident_layers = plan.resident_layers,
            streamed_layers = plan.streamed_layers,
            kv_bytes = kv,
            stream_vision,
            vision_bytes,
            estimated_peak_bytes = plan.peak_working_set_bytes,
            usable_bytes = plan.usable_budget_bytes,
            ssd_bytes_per_pass = plan.ssd_bytes_per_pass,
            "Dense decoder residency plan"
        );
        Ok(move || {
            let mut loaded = if plan.streamed_layers == 0 {
                drop(reader);
                drop(model);
                Self::load_with_options(
                    dir,
                    DynamicModelLoadOptions {
                        keep_quantized: true,
                        ..Default::default()
                    },
                )?
            } else {
                model.install_dense_stream(dir, reader, plan.resident_layers)?
            };
            if let Self::MuseGlimmer(m) = &mut loaded {
                m.model.stream_vision = stream_vision;
            }
            Ok((loaded, plan))
        })
    }

    fn install_dense_stream(
        mut self,
        dir: &Path,
        reader: crate::SafetensorsLayerStreamer,
        resident: usize,
    ) -> Result<Self, Exception> {
        let policy = self.architecture().load_policy().keeping_quantized(true);
        macro_rules! install {
            ($model:ident) => {{
                let stream = crate::dense_stream::DenseStream::prepare(
                    dir,
                    reader,
                    &mut $model.model.layers,
                    resident,
                    &policy,
                )?;
                let tail = $model.model.layers.split_off(resident);
                crate::loader::load_prepared_filtered(
                    $model,
                    dir,
                    &policy,
                    &[],
                    |k| stream.keep(k),
                    |w, _| Ok(w),
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                $model.model.layers.extend(tail);
                $model.model.stream = Some(stream);
            }};
        }
        match &mut self {
            Self::Llama(m) => install!(m),
            Self::Mistral(m) => install!(m),
            Self::Qwen2(m) => install!(m),
            Self::Qwen3(m) => install!(m),
            Self::MuseGlimmer(m) => m.load_streamed_weights(dir, &policy, reader, resident)?,
            _ => return Err(Exception::custom("unsupported streamed decoder")),
        }
        Ok(self)
    }

    /// Completed decoder-layer reads since this streamed model was opened.
    pub fn layer_stream_stats(&self) -> Option<crate::LayerStreamStats> {
        let stream = match self {
            Self::Llama(m) => &m.model.stream,
            Self::Mistral(m) => &m.model.stream,
            Self::Qwen2(m) => &m.model.stream,
            Self::Qwen3(m) => &m.model.stream,
            Self::MuseGlimmer(m) => &m.model.stream,
            _ => return None,
        };
        stream.as_ref().map(|s| s.reader.stats())
    }
}

impl DynamicModel {
    fn init_post_load_fast_paths(&mut self) -> Result<(), Exception> {
        match self {
            Self::GptOss(model) => model.init_stacked_moe(),
            _ => Ok(()),
        }
    }

    /// Load a model from a directory, automatically detecting its architecture.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, Exception> {
        Self::load_with_options(model_dir, DynamicModelLoadOptions::default())
    }

    /// Build a randomly initialised model from a `config.json` body, with no
    /// checkpoint.
    ///
    /// [`load`](Self::load) exists to put a checkpoint into a model, and several
    /// architectures exploit that by constructing one-element placeholder
    /// parameters and letting the loader size them (`Qwen3ForCausalLM::new_for_loading`
    /// is the clearest case). That is the right trade when weights are coming,
    /// and useless when they are not: the parameters never acquire a shape and
    /// the first forward pass indexes into an empty dimension.
    ///
    /// This is the other half — every architecture's *sized* constructor, behind
    /// the same `model_type` resolution `load` uses — for pretraining from
    /// scratch and for tests that need a model without a checkpoint.
    ///
    /// Architectures that are not causal language models, or whose construction
    /// is inseparable from their checkpoint layout, return an error naming the
    /// reason rather than a half-built model.
    pub fn from_config(config_content: &str) -> Result<Self, Exception> {
        let arch = resolve_architecture(config_content)?;
        match arch {
            ModelArchitecture::Llama => {
                simple_new!(LlamaConfig, LlamaForCausalLM::new, config_content, Llama)
            }
            ModelArchitecture::Llama4 => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(Llama4TextConfig, Llama4ForCausalLM::new, &effective, Llama4)
            }
            ModelArchitecture::Qwen2 => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(Qwen2Config, Qwen2ForCausalLM::new, &effective, Qwen2)
            }
            // `Qwen3ForCausalLM::new`, deliberately, where `load` takes
            // `new_for_loading`.
            ModelArchitecture::Qwen3 => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(Qwen3Config, Qwen3ForCausalLM::new, &effective, Qwen3)
            }
            ModelArchitecture::Qwen3MoE => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(Qwen3MoEConfig, Qwen3MoE::new, &effective, Qwen3MoE)
            }
            ModelArchitecture::Mixtral => {
                simple_new!(
                    MixtralConfig,
                    MixtralForCausalLM::new,
                    config_content,
                    Mixtral
                )
            }
            ModelArchitecture::Olmoe => {
                simple_new!(OlmoeConfig, OlmoeForCausalLM::new, config_content, Olmoe)
            }
            ModelArchitecture::Glm4Moe => {
                simple_new!(
                    Glm4MoeConfig,
                    Glm4MoeForCausalLM::new,
                    config_content,
                    Glm4Moe
                )
            }
            ModelArchitecture::Gemma => Ok(Self::Gemma(GemmaForCausalLM::new(
                parse_gemma_config(config_content)?,
            )?)),
            ModelArchitecture::Mistral => {
                simple_new!(
                    MistralConfig,
                    MistralForCausalLM::new,
                    config_content,
                    Mistral
                )
            }
            ModelArchitecture::Phi => {
                simple_new!(PhiConfig, PhiForCausalLM::new, config_content, Phi)
            }
            ModelArchitecture::Phi4 => {
                simple_new!(PhiConfig, PhiForCausalLM::new, config_content, Phi4)
            }
            ModelArchitecture::DeepSeek => Ok(Self::DeepSeek(DeepSeek::new(
                DeepSeekConfig::from_config_json(config_content)?,
            )?)),
            ModelArchitecture::Cohere => {
                simple_new!(CohereConfig, CohereForCausalLM::new, config_content, Cohere)
            }
            ModelArchitecture::Granite => Ok(Self::Granite(GraniteForCausalLM::new(
                GraniteConfig::from_config_json(config_content)?,
            )?)),
            ModelArchitecture::NemotronH => {
                simple_new!(
                    NemotronHConfig,
                    NemotronHForCausalLM::new,
                    config_content,
                    NemotronH
                )
            }
            ModelArchitecture::Qwen3Next => Ok(Self::Qwen3Next(Qwen3NextForCausalLM::new(
                Qwen3NextConfig::from_config_json(config_content)?,
            )?)),
            ModelArchitecture::GptOss => {
                simple_new!(GptOssConfig, GptOssForCausalLM::new, config_content, GptOss)
            }
            ModelArchitecture::Gemma4 => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(
                    crate::architectures::gemma4::Gemma4Config,
                    crate::architectures::gemma4::Gemma4ForCausalLM::new,
                    &effective,
                    Gemma4
                )
            }
            ModelArchitecture::Bert => {
                Ok(Self::Bert(EncoderModel::from_config_str(config_content)?))
            }
            ModelArchitecture::DiffusionGemma => {
                let config = crate::architectures::diffusion_gemma::parse_diffusion_gemma_config(
                    config_content,
                )?;
                Ok(Self::DiffusionGemma(DiffusionGemmaForBlockDiffusion::new(
                    config,
                )?))
            }
            ModelArchitecture::Mllama => {
                simple_new!(
                    MllamaConfig,
                    MllamaForConditionalGeneration::new,
                    config_content,
                    Mllama
                )
            }
            ModelArchitecture::Qwen4Exp => {
                let config = Qwen4ExpConfig::from_json(&unwrap_text_config(config_content)?)?;
                Ok(Self::Qwen4Exp(Qwen4ExpForCausalLM::new(config)?))
            }
            ModelArchitecture::Inkling2 => {
                let cfg = Inkling2Config::from_config_json(config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let text_cfg = cfg.text_config.unwrap_or_default();
                Ok(Self::Inkling2(Inkling2ForCausalLM::new(text_cfg)?))
            }
            ModelArchitecture::MuseGlimmer => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(
                    MuseGlimmerConfig,
                    MuseGlimmerForCausalLM::new,
                    &effective,
                    MuseGlimmer
                )
            }
            ModelArchitecture::Nanbeige => {
                simple_new!(
                    NanbeigeConfig,
                    NanbeigeForCausalLM::new,
                    config_content,
                    Nanbeige
                )
            }
            ModelArchitecture::Lfm3 => {
                simple_new!(Lfm3Config, Lfm3ForCausalLM::new, config_content, Lfm3)
            }
            ModelArchitecture::MiniCpm5MoE => {
                simple_new!(
                    MiniCpm5MoeConfig,
                    MiniCpm5MoeForCausalLM::new,
                    config_content,
                    MiniCpm5MoE
                )
            }
            ModelArchitecture::Lfm2 => Ok(Self::Lfm2(Lfm2MoeForCausalLM::new(
                Lfm2MoeConfig::from_dense_json(config_content)?,
            )?)),
            ModelArchitecture::Lfm2Moe => {
                simple_new!(
                    Lfm2MoeConfig,
                    Lfm2MoeForCausalLM::new,
                    config_content,
                    Lfm2Moe
                )
            }
            ModelArchitecture::Flint => {
                simple_new!(FlintConfig, FlintForCausalLM::new, config_content, Flint)
            }
            ModelArchitecture::MiniMaxM3 => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(
                    MiniMaxM3Config,
                    MiniMaxM3ForCausalLM::new,
                    &effective,
                    MiniMaxM3
                )
            }
            ModelArchitecture::Step5 => {
                let effective = unwrap_text_config(config_content)?;
                simple_new!(Step5Config, Step5ForCausalLM::new, &effective, Step5)
            }
        }
    }

    /// Load a model from a directory with caller-controlled load behavior.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        options: DynamicModelLoadOptions,
    ) -> Result<Self, Exception> {
        let model_dir = model_dir.as_ref();

        // GGUF checkpoints carry their config in metadata, not a config.json.
        // A `.gguf` file path, or a directory whose only weights are GGUF,
        // routes to the GGUF loader. `WeightFormat::detect` prefers safetensors
        // when both are present, so canonical HF dirs fall through unchanged.
        if matches!(WeightFormat::detect(model_dir), Some(WeightFormat::Gguf)) {
            return Self::load_gguf(model_dir, options);
        }

        let config_path = model_dir.join("config.json");
        if !config_path.exists() {
            return Err(Exception::custom(format!(
                "Config file not found: {:?}",
                config_path
            )));
        }
        let config_content = std::fs::read_to_string(&config_path)
            .map_err(|e| Exception::custom(format!("{}", e)))?;
        let arch = resolve_architecture(&config_content)?;
        if options.keep_quantized
            && !arch.keeps_quantized_packed()
            && crate::loader::is_mlx_quantized(model_dir)
        {
            tracing::warn!(
                architecture = %arch,
                "keep_quantized: this architecture's loader unpacks an MLX-quantized checkpoint \
                 to dense weights, which take several times the memory and read several times \
                 the bytes per token"
            );
        }

        let moe_routing = options.moe_routing;
        let looped_depth = options.looped_depth.clone();
        let isq = options.isq;
        let mut model: Self = match arch {
            ModelArchitecture::Llama => simple_load!(
                LlamaConfig,
                LlamaForCausalLM::new,
                &config_content,
                model_dir,
                Llama,
                options
            ),
            ModelArchitecture::Llama4 => {
                let effective = unwrap_text_config(&config_content)?;
                let config: Llama4TextConfig =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts =
                    options.prefer_expert_offload && config.num_local_experts > 0;
                let mut model = Llama4ForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Llama4
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.feed_forward.experts.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                // The fused experts are in transformers' layout, which an MLX
                // conversion does not use, so they are dense either way; the
                // projections and tables of a quantized checkpoint stay packed.
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |key| !(skip_routed_experts && key.contains(".feed_forward.experts.")),
                    |weights, packed| {
                        packed.rename(|module| {
                            crate::architectures::llama4::sanitize_key(&format!("{module}.weight"))
                                .and_then(|key| key.strip_suffix(".weight").map(str::to_owned))
                                .unwrap_or_else(|| module.to_string())
                        })?;
                        Ok(crate::architectures::llama4::sanitize_checkpoint(weights))
                    },
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Llama4(model))
            }
            ModelArchitecture::Qwen2 => {
                let has_vision = has_vision_config(&config_content);
                let effective = unwrap_text_config(&config_content)?;
                let config: Qwen2Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = Qwen2ForCausalLM::new(config)?;
                load_qwen_dense_or_vl(arch, &mut model, model_dir, &options, has_vision)?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen2(model))
            }
            ModelArchitecture::Qwen3 => {
                let has_vision = has_vision_config(&config_content);
                let effective = unwrap_text_config(&config_content)?;
                let config: Qwen3Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = Qwen3ForCausalLM::new_for_loading(config)?;
                load_qwen_dense_or_vl(arch, &mut model, model_dir, &options, has_vision)?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen3(model))
            }
            // The parameter tree is the checkpoint's layout with each layer's
            // experts stacked: a released checkpoint's expert-per-key tensors
            // and transformers 5's fused `gate_up_proj` are stacked at load,
            // an MLX conversion's `mlp.switch_mlp` is held as it is.
            ModelArchitecture::Qwen3MoE => {
                let has_vision = has_vision_config(&config_content);
                let effective = unwrap_text_config(&config_content)?;
                let config: Qwen3MoEConfig =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let mut model = Qwen3MoE::new(config)?;
                let mut policy = ModelArchitecture::Qwen3MoE
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if has_vision {
                    for pat in [
                        "visual.*",
                        "model.visual.*",
                        "vision_tower.*",
                        "model.vision_tower.*",
                    ] {
                        policy.unused_tensors.push(Exemption::new(
                            pat,
                            "vision tower tensors are loaded separately by Qwen3_5Vision",
                        ));
                    }
                }
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_with_stacked_experts_filtered_vl(
                    "qwen3_moe",
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                    has_vision,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen3MoE(model))
            }
            ModelArchitecture::Mixtral => {
                let config: MixtralConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts =
                    options.prefer_expert_offload && config.num_local_experts > 0;
                let mut model = MixtralForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Mixtral
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.block_sparse_moe.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_with_stacked_experts_filtered(
                    "mixtral",
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Mixtral(model))
            }
            ModelArchitecture::Olmoe => {
                let config: OlmoeConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let mut model = OlmoeForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Olmoe
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_with_stacked_experts_filtered(
                    "olmoe",
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Olmoe(model))
            }
            ModelArchitecture::Glm4Moe => {
                let config: Glm4MoeConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts() > 0;
                let mut model = Glm4MoeForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Glm4Moe
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_with_stacked_experts_filtered(
                    "glm4_moe",
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Glm4Moe(model))
            }
            ModelArchitecture::Gemma => {
                let config = parse_gemma_config(&config_content)?;
                let mut model = GemmaForCausalLM::new(config)?;
                // With `keep_quantized`, an MLX-quantized checkpoint's projections
                // and embedding table come back still packed. Their words stand
                // in the tensors under the name the loader looks for, and
                // `PackedLinears::install` gives them their scales.
                // The model's tree holds the layers under `gemma1` or `gemma2`
                // (`model.layers.gemma2.3.…`), which a checkpoint does not name.
                let layer_kind = if model.model.layers.gemma1.is_some() {
                    "gemma1"
                } else {
                    "gemma2"
                };
                let paths = options.keep_quantized.then(|| {
                    let mut paths: Vec<String> = crate::loader::packable_paths(&mut model)
                        .into_iter()
                        .map(|p| p.replace(&format!("layers.{layer_kind}."), "layers."))
                        .collect();
                    // The HF multimodal wrapper nests the text tower one level
                    // deeper than the model's tree does.
                    let nested: Vec<String> = paths
                        .iter()
                        .filter_map(|p| p.strip_prefix("model."))
                        .map(|rest| format!("model.language_model.{rest}"))
                        .collect();
                    paths.extend(nested);
                    paths
                });
                let (mut weights, mut packed) =
                    crate::loader::load_weights_keeping_packed(model_dir, paths.as_deref())
                        .map_err(|e| Exception::custom(e.to_string()))?;
                weights.extend(packed.words());
                // Drop the vision and audio towers (pmetal runs the language
                // stack) and bring the text tower's names to the model's.
                let weights_effective: std::collections::HashMap<String, Array> = weights
                    .into_iter()
                    .filter_map(|(key, value)| Some((gemma_text_key(&key)?, value)))
                    .collect();
                packed
                    .rename(|module| {
                        let module = gemma_text_key(&format!("{module}.weight"))
                            .and_then(|key| key.strip_suffix(".weight").map(str::to_owned))
                            .unwrap_or_else(|| module.to_string());
                        // `model.layers.3.…` is `model.layers.gemma2.3.…` in the tree.
                        match module.strip_prefix("model.layers.") {
                            Some(rest) if rest.starts_with(|c: char| c.is_ascii_digit()) => {
                                format!("model.layers.{layer_kind}.{rest}")
                            }
                            _ => module,
                        }
                    })
                    .map_err(|e| Exception::custom(e.to_string()))?;
                load_checked(&mut model, model_dir, &LoadPolicy::strict(), |model| {
                    crate::loader::load_gemma_weights(model, &weights_effective)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    if !packed.is_empty() {
                        let count = packed
                            .install(model)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                        tracing::info!("{count} projections and tables stay packed");
                    }
                    Ok(())
                })?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Gemma(model))
            }
            ModelArchitecture::Mistral => simple_load!(
                MistralConfig,
                MistralForCausalLM::new,
                &config_content,
                model_dir,
                Mistral,
                options
            ),
            // Phi cannot use `simple_load!`: Phi-3 fuses q/k/v into a single
            // `self_attn.qkv_proj`, which the generic name-matching loader has
            // no parameter for and therefore discards without a word.
            ModelArchitecture::Phi => {
                Self::load_phi_variant(&config_content, model_dir, false, options.keep_quantized)
            }
            ModelArchitecture::Phi4 => {
                Self::load_phi_variant(&config_content, model_dir, true, options.keep_quantized)
            }
            // The parameter tree is the checkpoint's layout (router and
            // `e_score_correction_bias` under `mlp.gate`, `mlp.shared_experts`)
            // with each layer's experts stacked, which is how a released
            // expert-per-key checkpoint is held (`stack_experts`) and how an
            // MLX conversion stores them (`mlp.switch_mlp`). The tensors of a
            // multi-token-prediction layer the config does not enable have no
            // parameter and are left unread.
            ModelArchitecture::DeepSeek => {
                let config = DeepSeekConfig::from_config_json(&config_content)?;
                let mut policy = LoadPolicy::strict().keeping_quantized(options.keep_quantized);
                // V3 ships its multi-token-prediction layers after the trunk, as
                // `model.layers.{num_hidden_layers + i}.*`. They are a separate
                // draft head, not part of the model that decodes.
                for i in 0..config.num_nextn_predict_layers.max(0) {
                    policy.unused_tensors.push(Exemption::owned(
                        format!("model.layers.{}.*", config.num_hidden_layers + i),
                        "a multi-token-prediction layer: a draft head, not part of the trunk",
                    ));
                }
                // Only V3's bias-corrected routing selects on the bias; V2
                // checkpoints do not carry one and the router never reads it.
                if config.routing().method != pmetal_runtime::deepseek_native::TopkMethod::NoauxTc {
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.gate.e_score_correction_bias",
                        "this routing method selects experts on the scores alone, with no bias",
                    ));
                }
                let skip_routed_experts =
                    options.prefer_expert_offload && config.n_routed_experts.unwrap_or(0) > 0;
                let mut model = DeepSeek::new(config)?;
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_with_stacked_experts_filtered(
                    "deepseek",
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::DeepSeek(model))
            }
            ModelArchitecture::Cohere => simple_load!(
                CohereConfig,
                CohereForCausalLM::new,
                &config_content,
                model_dir,
                Cohere,
                options
            ),
            // All of the checkpoint or none of it: see `load_granite_weights`.
            ModelArchitecture::Granite => {
                let config = GraniteConfig::from_config_json(&config_content)?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts() > 0;
                let mut model = GraniteForCausalLM::new(config)?;
                if skip_routed_experts {
                    model.use_placeholder_experts();
                }
                let report =
                    crate::architectures::granite_hybrid::load_granite_weights_with_options(
                        &mut model,
                        model_dir,
                        options.keep_quantized,
                        skip_routed_experts,
                    )?;
                tracing::debug!(
                    "Granite weight load: {} loaded, {} ignored by design",
                    report.loaded,
                    report.ignored.len()
                );
                eval_module_parameters_batched(&model)?;
                Ok(Self::Granite(model))
            }
            // The parameter tree is the checkpoint's layout with each MoE
            // layer's experts stacked and the convolutions in the runtime's
            // layout; see `nemotron_h::assign_nemotron_h_weights`.
            ModelArchitecture::NemotronH => {
                let config: NemotronHConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts =
                    options.prefer_expert_offload && config.n_routed_experts.unwrap_or(0) > 0;
                let mut model = NemotronHForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::NemotronH
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mixer.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                crate::architectures::nemotron_h::load_nemotron_h_weights_with_options(
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::NemotronH(model))
            }
            ModelArchitecture::Qwen3Next => {
                let config = Qwen3NextConfig::from_config_json(&config_content)?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let routed_expert_mode = if skip_routed_experts {
                    Qwen3NextRoutedExpertMode::Placeholder
                } else {
                    Qwen3NextRoutedExpertMode::Resident
                };
                let mut model = Qwen3NextForCausalLM::new_with_routed_expert_mode(
                    config.clone(),
                    routed_expert_mode,
                )?;
                let load_options = Qwen3NextLoadOptions {
                    skip_routed_experts,
                    keep_quantized: options.keep_quantized,
                    ..Default::default()
                };
                load_qwen3_next_weights_with_options(&mut model, model_dir, &config, load_options)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let loop_dir = model_dir.join("loop");
                if loop_dir.join("config.json").is_file() {
                    model.load_ace_loop(&loop_dir, None)?;
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen3Next(model))
            }
            ModelArchitecture::Qwen4Exp => {
                let mut config = Qwen4ExpConfig::from_json(&unwrap_text_config(&config_content)?)?;
                if options.ple_offload == pmetal_runtime::disk_embedding::PleOffloadMode::Disable {
                    config.ple_layer_ids.clear();
                }
                let skip_routed_experts = options.prefer_expert_offload;
                let mut model = Qwen4ExpForCausalLM::new_for_loading(
                    config,
                    if skip_routed_experts {
                        Qwen3NextRoutedExpertMode::Placeholder
                    } else {
                        Qwen3NextRoutedExpertMode::Resident
                    },
                )?;
                let ngram_rows_on_disk = match options.ple_offload {
                    pmetal_runtime::disk_embedding::PleOffloadMode::On => true,
                    pmetal_runtime::disk_embedding::PleOffloadMode::Off
                    | pmetal_runtime::disk_embedding::PleOffloadMode::Disable => false,
                    pmetal_runtime::disk_embedding::PleOffloadMode::Auto | _ => {
                        model.config.ngram_table_bytes()
                            > Qwen4ExpLoadOptions::RESIDENT_NGRAM_LIMIT_BYTES
                    }
                };
                let load_options = Qwen4ExpLoadOptions {
                    skip_routed_experts,
                    ngram_rows_on_disk,
                    // NVFP4 experts stay packed.
                    unpack_quantized_experts: false,
                    keep_quantized: options.keep_quantized,
                    ple_dir: options.ple_model_dir,
                    ple_offload: Some(options.ple_offload),
                };
                let report = load_qwen4_exp_weights(&mut model, model_dir, load_options)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                tracing::info!(
                    ngram_rows_on_disk = ngram_rows_on_disk,
                    "Qwen4-Exp weight load: {} loaded, {} skipped by design (vision tower, MTP)",
                    report.loaded,
                    report.skipped.len()
                );
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen4Exp(model))
            }
            ModelArchitecture::Inkling2 => {
                let cfg = Inkling2Config::from_config_json(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let text_cfg = cfg.text_config.unwrap_or_default();
                let mut model = Inkling2ForCausalLM::new(text_cfg)?;
                load_inkling2_weights_with_options(
                    &mut model,
                    model_dir,
                    options.prefer_expert_offload,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                model.eval()?;
                Ok(Self::Inkling2(model))
            }
            ModelArchitecture::MuseGlimmer => {
                let config: MuseGlimmerConfig =
                    json5::from_str(&unwrap_text_config(&config_content)?)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = MuseGlimmerForCausalLM::new(config)?;
                let policy = ModelArchitecture::MuseGlimmer
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                model
                    .load_weights(model_dir, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(Self::MuseGlimmer(model))
            }
            ModelArchitecture::Nanbeige => simple_load!(
                NanbeigeConfig,
                NanbeigeForCausalLM::new,
                &config_content,
                model_dir,
                Nanbeige,
                options
            ),
            ModelArchitecture::Lfm3 => {
                let config: Lfm3Config = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = Lfm3ForCausalLM::new(config)?;
                let policy = ModelArchitecture::Lfm3
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                load_lfm3_weights(&mut model, model_dir, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Lfm3(model))
            }
            ModelArchitecture::MiniCpm5MoE => {
                let config: MiniCpm5MoeConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts =
                    options.prefer_expert_offload && config.n_routed_experts > 0;
                let mut model = MiniCpm5MoeForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::MiniCpm5MoE
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_minicpm5_moe_weights_with_options(
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::MiniCpm5MoE(model))
            }
            ModelArchitecture::Lfm2 => {
                let mut model =
                    Lfm2MoeForCausalLM::new(Lfm2MoeConfig::from_dense_json(&config_content)?)?;
                let policy = ModelArchitecture::Lfm2
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                load_lfm2_moe_weights_with_options(&mut model, model_dir, &policy, false)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Lfm2(model))
            }
            ModelArchitecture::Lfm2Moe => {
                let config: Lfm2MoeConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let mut model = Lfm2MoeForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Lfm2Moe
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.feed_forward.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_lfm2_moe_weights_with_options(
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Lfm2Moe(model))
            }
            ModelArchitecture::Flint => {
                let config: FlintConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let mut model = FlintForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Flint
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_flint_weights_with_options(
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Flint(model))
            }
            ModelArchitecture::MiniMaxM3 => {
                let effective = unwrap_text_config(&config_content)?;
                let config: MiniMaxM3Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts =
                    options.prefer_expert_offload && config.num_local_experts > 0;
                let mut model = MiniMaxM3ForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::MiniMaxM3
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_minimax_m3_weights_with_options(
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::MiniMaxM3(model))
            }
            ModelArchitecture::Step5 => {
                let effective = unwrap_text_config(&config_content)?;
                let config: Step5Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let mut model = Step5ForCausalLM::new(config)?;
                let mut policy = ModelArchitecture::Step5
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if skip_routed_experts {
                    model.use_placeholder_experts();
                    policy.unloaded_params.push(Exemption::new(
                        "*.mlp.switch_mlp.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                load_step5_weights_with_options(
                    &mut model,
                    model_dir,
                    &policy,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Step5(model))
            }
            ModelArchitecture::GptOss => {
                let config: GptOssConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = GptOssForCausalLM::new(config)?;
                // The release (MXFP4) and transformers' own layout ship the
                // experts fused; a per-expert `Linear` checkpoint takes the
                // generic loader.
                let policy = ModelArchitecture::GptOss
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                let snapshot = ParamSnapshot::of(&model);
                if model.load_fused_checkpoint_with(model_dir, options.keep_quantized)? {
                    snapshot
                        .require_complete(&model, &policy, Vec::new())
                        .map_err(|e| {
                            Exception::custom(e.with_quantization_hint(model_dir).to_string())
                        })?;
                } else {
                    load_generic_weights_with(&mut model, model_dir, &policy)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                }
                eval_module_parameters_batched(&model)?;
                let mut model = Self::GptOss(model);
                model.init_post_load_fast_paths()?;
                Ok(model)
            }
            ModelArchitecture::Gemma4 => {
                let effective = unwrap_text_config(&config_content)?;
                let config: crate::architectures::gemma4::Gemma4Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                // A layer that shares another's keys and values reads them from
                // its source and has no K/V projections of its own; checkpoints
                // omit them, and the layer never reads them.
                let mut policy = ModelArchitecture::Gemma4.load_policy();
                for layer in config.first_kv_shared_layer_idx()..config.num_hidden_layers as usize {
                    for tensor in ["k_proj.weight", "v_proj.weight", "k_norm.weight"] {
                        policy.unloaded_params.push(Exemption::owned(
                            format!("model.layers.{layer}.self_attn.{tensor}"),
                            "a KV-shared layer reads its source layer's keys and values",
                        ));
                    }
                }
                let ple_dir = options.ple_model_dir.as_deref().unwrap_or(model_dir);
                let ple_candidates = [
                    "model.embed_tokens_per_layer".to_string(),
                    "model.language_model.embed_tokens_per_layer".to_string(),
                    "language_model.model.embed_tokens_per_layer".to_string(),
                ];
                let stream_ple_from_disk = if config.uses_per_layer_inputs() {
                    match options.ple_offload {
                        pmetal_runtime::disk_embedding::PleOffloadMode::On => true,
                        pmetal_runtime::disk_embedding::PleOffloadMode::Off
                        | pmetal_runtime::disk_embedding::PleOffloadMode::Disable => false,
                        pmetal_runtime::disk_embedding::PleOffloadMode::Auto | _ => {
                            pmetal_runtime::disk_embedding::DiskEmbeddingTable::estimate_safetensors_single_bytes(
                                ple_dir,
                                &ple_candidates,
                            )
                            .map_err(|e| Exception::custom(e.to_string()))?
                            .unwrap_or(0)
                                > pmetal_runtime::disk_embedding::DEFAULT_PLE_OFFLOAD_LIMIT_BYTES
                        }
                    }
                } else {
                    false
                };
                if stream_ple_from_disk {
                    policy.unloaded_params.push(Exemption::new(
                        "model.per_layer_inputs.embed_tokens.weight",
                        "PLE embedding table is streamed from NVMe/SSD",
                    ));
                }
                let skip_routed_experts =
                    options.prefer_expert_offload && config.enable_moe_block.unwrap_or(false);
                if skip_routed_experts {
                    policy.unloaded_params.push(Exemption::new(
                        "*.moe.experts.*",
                        "routed experts are offloaded to SSD/NVMe",
                    ));
                }
                let mut model = crate::architectures::gemma4::Gemma4ForCausalLM::new(config)?;
                if skip_routed_experts {
                    model.use_placeholder_experts();
                }
                // With `keep_quantized`, an MLX-quantized checkpoint's
                // projections, tables and experts come back still packed.
                let (weights, packed) = crate::loader::read_gemma4_checkpoint_with(
                    &mut model,
                    model_dir,
                    options.keep_quantized,
                    options.ple_model_dir.as_deref(),
                    stream_ple_from_disk,
                    skip_routed_experts,
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                if stream_ple_from_disk
                    && let Some(ref mut per_layer) = model.model.per_layer_inputs
                {
                    let out_dtype = weights
                        .iter()
                        .find(|(k, _)| k.ends_with(".norm.weight") && !k.contains("layers."))
                        .map(|(_, w)| w.dtype())
                        .unwrap_or_else(|| model.model.norm.weight.as_ref().dtype());
                    let table = pmetal_runtime::disk_embedding::DiskEmbeddingTable::open_safetensors_single(
                        ple_dir,
                        &ple_candidates,
                        out_dtype,
                        pmetal_runtime::gemma4_native::normalize_checkpoint_key,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?
                    .ok_or_else(|| {
                        Exception::custom(format!(
                            "Gemma 4: missing model.embed_tokens_per_layer.weight in {}",
                            ple_dir.display()
                        ))
                    })?;
                    tracing::info!(
                        rows = table.rows(),
                        dim = table.dim,
                        encoding = ?table.encoding,
                        source = %ple_dir.display(),
                        "Gemma 4: streaming embed_tokens_per_layer from NVMe/SSD"
                    );
                    per_layer.set_disk_embed_tokens(Arc::new(table));
                }
                let report = load_checked(&mut model, model_dir, &policy, |model| {
                    let report = crate::architectures::gemma4::load_gemma4_weights(model, &weights)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    crate::loader::install_gemma4_packed(model, packed)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    Ok(report)
                })?;
                if !report.skipped.is_empty() {
                    tracing::info!(
                        "Gemma 4 weight load: {} loaded, {} skipped (first: {:?})",
                        report.loaded,
                        report.skipped.len(),
                        report.skipped.first()
                    );
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::Gemma4(model))
            }
            ModelArchitecture::Bert => {
                let mut model = EncoderModel::from_config_str(&config_content)?;
                // `transformers` spells the encoder's parameters differently
                // from the model (`encoder.layer.0.attention.self.query` for
                // `layers.0.attention.query`); the loader maps them, and fails
                // unless the checkpoint and the model account for each other.
                let weights =
                    load_weights(model_dir).map_err(|e| Exception::custom(e.to_string()))?;
                load_encoder_weights(&mut model, weights).map_err(|e| {
                    Exception::custom(e.with_quantization_hint(model_dir).to_string())
                })?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Bert(model))
            }
            ModelArchitecture::DiffusionGemma => {
                // DiffusionGemma nests the text tower under `text_config` and
                // carries `canvas_length` at the top level; the parser folds
                // both into the text config. The checkpoint ties the encoder
                // trunk, decoder trunk, and `lm_head` to a single physical
                // copy of each tensor, so a bespoke remapper resolves every
                // trunk slot before the per-tower loaders run.
                let config = crate::architectures::diffusion_gemma::parse_diffusion_gemma_config(
                    &config_content,
                )?;
                let mut model = DiffusionGemmaForBlockDiffusion::new(config)?;
                // Multimodal checkpoints carry a `vision_config`; attach the
                // vision tower + projector so `load_diffusion_gemma_weights`
                // populates `vision_tower.*` / `embed_vision.*`. Text-only
                // checkpoints leave the encoder byte-identical.
                if let Some((vision_config, image_token_id)) =
                    crate::architectures::diffusion_gemma::parse_diffusion_gemma_vision_config(
                        &config_content,
                    )?
                {
                    model.attach_vision(&vision_config, image_token_id)?;
                }
                let weights = crate::loader::load_weights(model_dir)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let report = load_checked(
                    &mut model,
                    model_dir,
                    &ModelArchitecture::DiffusionGemma.load_policy(),
                    |model| {
                        crate::architectures::diffusion_gemma::load_diffusion_gemma_weights(
                            model, &weights,
                        )
                    },
                )?;
                if !report.skipped.is_empty() {
                    tracing::info!(
                        "DiffusionGemma weight load: {} loaded, {} skipped (first: {:?})",
                        report.loaded,
                        report.skipped.len(),
                        report.skipped.first()
                    );
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::DiffusionGemma(model))
            }
            ModelArchitecture::Mllama => {
                // Mllama's checkpoint layout needs a hand-written loader: the
                // patch-embedding convolution has to be transposed to MLX's
                // NHWC weight order, and the text decoder lives under a
                // `language_model.model.` prefix that the generic loader can't
                // express. `load_mllama_weights` also accepts the newer
                // `model.{vision,language}_model.` layout.
                let config: MllamaConfig = json5::from_str(&config_content)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = MllamaForConditionalGeneration::new(config)?;
                let weights = crate::loader::load_weights(model_dir)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let report = load_checked(
                    &mut model,
                    model_dir,
                    &ModelArchitecture::Mllama.load_policy(),
                    |model| crate::architectures::mllama::load_mllama_weights(model, &weights),
                )?;
                if !report.skipped.is_empty() {
                    tracing::info!(
                        "Mllama weight load: {} loaded, {} skipped (first: {:?})",
                        report.loaded,
                        report.skipped.len(),
                        report.skipped.first()
                    );
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::Mllama(model))
            }
        }?;
        if moe_routing.is_active() {
            model.set_moe_routing_override(moe_routing)?;
        }
        if let Some(loop_cfg) = looped_depth {
            model.set_looped_depth(loop_cfg)?;
        }
        if isq.is_active() {
            let report = crate::isq::apply_isq(&mut model, isq, None)?;
            tracing::info!(
                requested = %report.requested_mode,
                resolved = %report.resolved_mode,
                quantized_layers = report.quantized_layers,
                protected_layers = report.protected_layers,
                skipped_layers = report.skipped_layers,
                bytes_before = report.bytes_before,
                bytes_after = report.bytes_after,
                "Applied in-situ quantization"
            );
        }
        Ok(model)
    }

    /// Load Phi-3 (`is_phi4 = false`) or Phi-4 (`true`), splitting a fused
    /// `self_attn.qkv_proj` first if the checkpoint ships one.
    ///
    /// Both variants are the same `PhiForCausalLM`; they differ only in which
    /// `DynamicModel` arm they land in. Microsoft’s Phi-3 and Phi-4 Mini fuse
    /// q/k/v. Converted checkpoints may already store separate projections.
    fn load_phi_variant(
        config_content: &str,
        model_dir: &Path,
        is_phi4: bool,
        keep_quantized: bool,
    ) -> Result<Self, Exception> {
        let config: PhiConfig =
            json5::from_str(config_content).map_err(|e| Exception::custom(e.to_string()))?;
        let mut model = PhiForCausalLM::new(config.clone())?;
        // A quantized fused projection stays packed too: it splits by rows,
        // each of which is quantized on its own.
        let fused: Vec<String> = (0..config.num_hidden_layers)
            .map(|layer| format!("model.layers.{layer}.self_attn.qkv_proj"))
            .collect();
        let q_rows = config.num_attention_heads * config.head_dim();
        let kv_rows = config.num_key_value_heads * config.head_dim();
        crate::loader::load_prepared_with(
            &mut model,
            model_dir,
            &LoadPolicy::strict().keeping_quantized(keep_quantized),
            &fused,
            |mut weights, packed| {
                packed.split_rows(
                    ".self_attn.qkv_proj",
                    &[
                        (".self_attn.q_proj", 0, q_rows),
                        (".self_attn.k_proj", q_rows, q_rows + kv_rows),
                        (".self_attn.v_proj", q_rows + kv_rows, q_rows + 2 * kv_rows),
                    ],
                );
                crate::loader::split_phi_fused_qkv(&mut weights, &config);
                Ok(weights)
            },
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        eval_module_parameters_batched(&model)?;
        Ok(if is_phi4 {
            Self::Phi4(model)
        } else {
            Self::Phi(model)
        })
    }

    /// Load a model from a GGUF checkpoint (file path or directory).
    ///
    /// Reads the model config from GGUF metadata, constructs the matching
    /// architecture, then assigns the dequantized (F32), HuggingFace-named
    /// weights produced by [`WeightLoader::load_gguf`].
    ///
    /// The dense decoders whose HuggingFace parameter trees map one to one onto
    /// GGUF tensor names load: Llama, Qwen2, Qwen3, Mistral and Phi-3 / Phi-4.
    /// Gemma, Gemma 2 and Gemma 3 load too ([`WeightLoader::gguf_to_hf_name_gemma`],
    /// [`GgufModelConfig::to_gemma_config`]), and so does the dense Gemma 4
    /// text model ([`gemma4_config_from_path`](crate::weight_format::gemma4_config_from_path)).
    /// Every other architecture returns a typed error naming it: the
    /// mixture-of-experts and hybrid architectures have no GGUF artifact to
    /// verify their config and weight wiring against.
    pub fn load_gguf(
        path: impl AsRef<Path>,
        options: DynamicModelLoadOptions,
    ) -> Result<Self, Exception> {
        let path = path.as_ref();
        if let Ok(pmetal_gguf::GgufPathResolution::Found(gguf_path)) =
            pmetal_gguf::resolve_gguf_path(path)
            && let Ok(content) = pmetal_gguf::GgufContent::from_file(&gguf_path)
            && let Some(arch_name) = content.architecture()
            && matches!(
                ModelArchitecture::resolve(arch_name, &[]),
                Ok(ModelArchitecture::Qwen4Exp)
            )
        {
            if options.ple_model_dir.is_some() {
                return Err(Exception::custom(
                    "GGUF qwen4exp loader does not support --ple-model donor overrides",
                ));
            }
            let load_options = Qwen4ExpLoadOptions {
                skip_routed_experts: options.prefer_expert_offload,
                ngram_rows_on_disk: matches!(
                    options.ple_offload,
                    pmetal_runtime::disk_embedding::PleOffloadMode::On
                ),
                unpack_quantized_experts: false,
                keep_quantized: options.keep_quantized,
                ple_dir: None,
                ple_offload: Some(options.ple_offload),
            };
            let inner =
                crate::architectures::qwen4_exp::gguf::load_qwen4_exp_gguf(path, load_options)
                    .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
            eval_module_parameters_batched(&inner)?;
            let mut model = Self::Qwen4Exp(inner);
            if options.moe_routing.is_active() {
                model.set_moe_routing_override(options.moe_routing)?;
            }
            if let Some(loop_cfg) = options.looped_depth {
                model.set_looped_depth(loop_cfg)?;
            }
            if options.isq.is_active() {
                let report = crate::isq::apply_isq(&mut model, options.isq, None)?;
                tracing::info!(
                    requested = %report.requested_mode,
                    resolved = %report.resolved_mode,
                    quantized_layers = report.quantized_layers,
                    protected_layers = report.protected_layers,
                    skipped_layers = report.skipped_layers,
                    bytes_before = report.bytes_before,
                    bytes_after = report.bytes_after,
                    "Applied in-situ quantization"
                );
            }
            return Ok(model);
        }

        let gguf_config = GgufModelConfig::from_path(path)
            .map_err(|e| Exception::custom(format!("GGUF config: {e}")))?;
        let mut arch = ModelArchitecture::resolve(&gguf_config.architecture, &[])
            .map_err(|e| Exception::custom(format!("GGUF architecture: {e}")))?;
        // llama.cpp exports Mixtral under `general.architecture = "llama"` with `llama.expert_count > 0`.
        if arch == ModelArchitecture::Llama && gguf_config.num_experts.unwrap_or(0) > 0 {
            arch = ModelArchitecture::Mixtral;
        }

        let (mut weights, quantized_tensors) = WeightLoader::load_gguf_with_quantized_set(path)
            .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;

        crate::weight_format::remap_gguf_moe_weights(arch, &mut weights);

        // A GGUF with no `output.weight` ties its head to the embedding; one
        // with it has an untied head, which the model has to hold. The configs
        // default to tied, so left alone every untied head was dropped and the
        // embedding matrix was used in its place.
        let tied = !weights.contains_key("lm_head.weight");
        let policy = LoadPolicy::strict();
        // The converter's precomputed RoPE frequency factors (Llama 3.x's
        // banded scaling) are the model's rotary scaling: part of the config,
        // not a weight.
        let mut gguf_config = gguf_config;
        if let Some(mut factors) = weights.remove("rope_freqs.weight") {
            let count = factors.size();
            let factors = factors
                .to_f32_vec(count)
                .ok_or_else(|| Exception::custom("GGUF: could not read rope_freqs.weight"))?;
            gguf_config
                .set_rope_frequency_factors(&factors)
                .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
        }

        let mut model = match arch {
            ModelArchitecture::Llama => {
                let mut config = gguf_config.to_llama_config();
                config.tie_word_embeddings = tied;
                let num_heads = config.num_attention_heads;
                let num_kv_heads = config.num_key_value_heads.unwrap_or(num_heads);
                // `llama` GGUFs store q/k rows permuted for the GGUF converter's
                // interleaved RoPE; the other families are stored as published.
                crate::weight_format::unpermute_llama_qk(&mut weights, num_heads, num_kv_heads)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = LlamaForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Llama(model)
            }
            ModelArchitecture::Qwen2 => {
                let mut config = gguf_config.to_qwen2_config();
                config.tie_word_embeddings = tied;
                let mut model = Qwen2ForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Qwen2(model)
            }
            ModelArchitecture::Qwen3 => {
                let mut config = gguf_config.to_qwen3_config();
                config.tie_word_embeddings = tied;
                let mut model = Qwen3ForCausalLM::new_for_loading(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Qwen3(model)
            }
            ModelArchitecture::Mistral => {
                let mut config = gguf_config.to_mistral_config();
                config.tie_word_embeddings = tied;
                let mut model = MistralForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Mistral(model)
            }
            ModelArchitecture::Phi | ModelArchitecture::Phi4 => {
                // LongRoPE's two factor tables ride beside the weights.
                let mut table = |name: &str| -> Result<Option<Vec<f32>>, Exception> {
                    weights
                        .remove(name)
                        .map(|mut t| {
                            let n = t.size();
                            t.to_f32_vec(n).ok_or_else(|| {
                                Exception::custom(format!("GGUF: could not read {name}"))
                            })
                        })
                        .transpose()
                };
                let short = table("rope_factors_short.weight")?;
                let long = table("rope_factors_long.weight")?;
                gguf_config
                    .set_longrope_factors(short.as_deref(), long.as_deref())
                    .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
                let mut config = gguf_config.to_phi_config();
                config.tie_word_embeddings = tied;

                crate::weight_format::name_phi3_fused_tensors(&mut weights);
                crate::loader::split_phi_fused_qkv(&mut weights, &config);
                let mut model = PhiForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                if arch == ModelArchitecture::Phi4 {
                    Self::Phi4(model)
                } else {
                    Self::Phi(model)
                }
            }
            ModelArchitecture::Gemma => {
                // Gemma's head is its embedding. A file that carries a head of
                // its own is not a Gemma this model can run, and an embedding
                // standing in for it would answer wrongly without a word.
                if weights.contains_key("lm_head.weight") {
                    return Err(Exception::custom(format!(
                        "GGUF: a {} file with an output.weight of its own is not a Gemma \
                         checkpoint (Gemma ties its head to the embedding)",
                        gguf_config.architecture
                    )));
                }
                let unread = crate::loader::unread_gemma_weights(&weights);
                if !unread.is_empty() {
                    return Err(Exception::custom(format!(
                        "GGUF: {} tensor(s) of the {} file match no weight of the model \
                         (first 10): {:?}",
                        unread.len(),
                        gguf_config.architecture,
                        &unread[..unread.len().min(10)]
                    )));
                }
                let mut model = GemmaForCausalLM::new(gguf_config.to_gemma_config())?;
                let policy = ModelArchitecture::Gemma.load_policy();
                load_checked(&mut model, path, &policy, |model| {
                    crate::loader::load_gemma_weights(model, &weights)
                        .map_err(|e| Exception::custom(e.to_string()))
                })?;
                eval_module_parameters_batched(&model)?;
                Self::Gemma(model)
            }
            ModelArchitecture::Gemma4 => {
                if weights.contains_key("lm_head.weight") {
                    return Err(Exception::custom(
                        "GGUF: a gemma4 file with an output.weight of its own is not a Gemma 4 \
                         checkpoint (Gemma 4 ties its head to the embedding)",
                    ));
                }
                let config = crate::weight_format::gemma4_config_from_path(path)
                    .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
                let mut model = crate::architectures::gemma4::Gemma4ForCausalLM::new(config)?;
                crate::architectures::gemma4::load_gemma4_weights(&mut model, &weights)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Self::Gemma4(model)
            }
            ModelArchitecture::Mixtral => {
                let mut config = gguf_config.to_mixtral_config();
                config.tie_word_embeddings = tied;
                let num_heads = config.num_attention_heads;
                let num_kv_heads = config.num_key_value_heads.unwrap_or(num_heads);
                crate::weight_format::unpermute_llama_qk(&mut weights, num_heads, num_kv_heads)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = MixtralForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Mixtral(model)
            }
            ModelArchitecture::Olmoe => {
                let mut config = gguf_config.to_olmoe_config();
                config.tie_word_embeddings = tied;
                let mut model = OlmoeForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Olmoe(model)
            }
            ModelArchitecture::Qwen3MoE => {
                let mut config = gguf_config.to_qwen3_moe_config();
                config.tie_word_embeddings = tied;
                let mut model = Qwen3MoE::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Qwen3MoE(model)
            }
            ModelArchitecture::Glm4Moe => {
                let mut config = gguf_config.to_glm4_moe_config();
                config.tie_word_embeddings = tied;
                let mut model = Glm4MoeForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Glm4Moe(model)
            }
            ModelArchitecture::DeepSeek => {
                let mut config = gguf_config.to_deepseek_config();
                config.tie_word_embeddings = tied;
                let mut model = DeepSeek::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::DeepSeek(model)
            }
            ModelArchitecture::Qwen3Next => {
                let mut config = gguf_config.to_qwen3_next_config();
                config.tie_word_embeddings = tied;
                crate::weight_format::remap_gguf_qwen3_next_gdn_weights(&config, &mut weights)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                crate::architectures::qwen3_next::sanitize_weights(
                    &mut weights,
                    &config,
                    crate::architectures::qwen3_next::Qwen3NextSanitizeOptions {
                        skip_routed_experts: options.prefer_expert_offload,
                    },
                )?;
                let mut model = if options.prefer_expert_offload && config.num_experts > 0 {
                    Qwen3NextForCausalLM::new_with_routed_expert_mode(
                        config,
                        crate::architectures::qwen3_next::Qwen3NextRoutedExpertMode::Placeholder,
                    )?
                } else {
                    Qwen3NextForCausalLM::new(config)?
                };
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Qwen3Next(model)
            }
            other => {
                return Err(Exception::custom(format!(
                    "GGUF architecture {:?} ({other}) cannot be loaded from a GGUF file; \
                     load the {other} checkpoint from its safetensors weights.",
                    gguf_config.architecture
                )));
            }
        };

        if options.keep_quantized && !options.isq.is_active() && !quantized_tensors.is_empty() {
            let output_path = model.output_projection_path();
            let mut pack_err: Option<Exception> = None;
            model.visit_linears_mut("", &mut |proj_path, linear| {
                if pack_err.is_some()
                    || linear.quant.is_some()
                    || output_path.as_deref() == Some(proj_path)
                    || linear.shape().1 % 64 != 0
                    || !is_quantized_gguf_linear(proj_path, &quantized_tensors)
                {
                    return;
                }
                let params = pmetal_runtime::native_weight::QuantParams {
                    group_size: 64,
                    bits: 8,
                    mode: pmetal_runtime::QuantizedMode::Affine,
                };
                match linear.quantize(params) {
                    Ok(()) => {
                        let arrays: Vec<&Array> = linear
                            .parameters()
                            .into_values()
                            .filter_map(|v| match v {
                                pmetal_runtime::compat::NestedValue::Value(a) => Some(a),
                                _ => None,
                            })
                            .collect();
                        if let Err(e) = pmetal_runtime::compat::transforms::eval(arrays) {
                            pack_err = Some(e);
                        }
                    }
                    Err(e) => pack_err = Some(e),
                }
            });
            if let Some(err) = pack_err {
                return Err(err);
            }
        }

        if options.moe_routing.is_active() {
            model.set_moe_routing_override(options.moe_routing)?;
        }
        if let Some(loop_cfg) = options.looped_depth {
            model.set_looped_depth(loop_cfg)?;
        }
        if options.isq.is_active() {
            let report = crate::isq::apply_isq(&mut model, options.isq, None)?;
            tracing::info!(
                requested = %report.requested_mode,
                resolved = %report.resolved_mode,
                quantized_layers = report.quantized_layers,
                protected_layers = report.protected_layers,
                skipped_layers = report.skipped_layers,
                bytes_before = report.bytes_before,
                bytes_after = report.bytes_after,
                "Applied in-situ quantization"
            );
        }

        Ok(model)
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [Llama, Qwen2, Qwen3, Gemma, Mistral, Phi, Phi4, NemotronH, Qwen3Next, Qwen4Exp, Gemma4, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5]
                => |m| m.forward(input_ids, mask),
            [Llama4, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, DeepSeek, Cohere, Granite, GptOss]
                => |m| m.forward(input_ids, mask, None);
            // Text-only: this signature carries no images, so the cross-attention
            // layers are skipped. Image conditioning goes through `as_mllama_mut()`.
            Self::Mllama(m) => m.forward_with_cache(input_ids, mask, None),
            // BERT encoder: forward returns hidden states [batch, seq, hidden], not logits.
            Self::Bert(m) => EncoderModel::forward(m, input_ids, mask),
            // DiffusionGemma is a block-autoregressive discrete-diffusion model.
            Self::DiffusionGemma(_) => Err(Exception::custom(
                "DiffusionGemma has no causal forward(input_ids, mask). Use \
                 DynamicModel::as_diffusion_gemma_mut().generate(...) for block-diffusion \
                 sampling, or forward_hidden() for the encoder trunk.",
            )),
        )
    }

    /// Forward pass with one rotary position per token, `[seq_len]`.
    ///
    /// Sequence packing concatenates several training records into one row.
    /// The block-diagonal mask stops one record attending to another, but
    /// nothing stops the positions running straight through the boundary
    /// unless they are given explicitly, which is what this takes.
    /// [`supports_packed_positions`] answers for the architecture *before* a
    /// caller relies on it.
    ///
    /// Plain RoPE rotates by the difference between positions, so the shift a
    /// packed row introduces cancels inside a sealed-off block. What it does
    /// reach is everything reading the absolute position — Llama 4's attention
    /// temperature tuning, Phi-3's LongRoPE table selection — and positions
    /// running past the trained window. `tests/packed_positions.rs` holds
    /// every architecture to the equivalence this is for.
    ///
    /// [`supports_packed_positions`]: Self::supports_packed_positions
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next, Gemma, Gemma4,
                Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, NemotronH, GptOss, Mllama,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| m.forward_with_positions(input_ids, mask, positions);
            // BERT / DiffusionGemma / Qwen4Exp are not packed-position causal LMs.
            other => Err(Exception::custom(format!(
                "forward_with_positions is not implemented for {other:?}; \
                 check supports_packed_positions() before calling"
            ))),
        )
    }

    /// Forward conditioned on **already projected** vision features,
    /// `[batch · images · tiles, patches, hidden]`.
    ///
    /// Raw pixels do not come through here. Mllama's tower needs its
    /// processor's tile geometry — `aspect_ratio_ids` and `aspect_ratio_mask`
    /// — which no uniform batch shape carries;
    /// [`as_mllama_mut`](Self::as_mllama_mut) plus
    /// `prepare_cross_attention` is the path that runs the tower from pixels.
    /// This is the adapter-training shape, where the features are computed
    /// once and reused.
    ///
    /// Errors for an architecture with no cross-attention rather than
    /// quietly running text-only, which is the difference between a VLM run
    /// that failed and one that trained on nothing it was given.
    pub fn forward_with_cross_states(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cross_states: &Array,
    ) -> Result<Array, Exception> {
        match self {
            Self::Mllama(m) => {
                let hidden = m.config.text_config.llama.hidden_size;
                let last = cross_states.shape().last().copied().unwrap_or(0);
                if last != hidden {
                    return Err(Exception::custom(format!(
                        "cross states must already be projected to the text hidden size \
                         ({hidden}), got a last dimension of {last}. Run the vision tower \
                         through as_mllama_mut().prepare_cross_attention(..) first."
                    )));
                }
                let cross = crate::architectures::mllama::CrossAttentionInputs {
                    states: cross_states.clone(),
                    mask: None,
                    full_text_row_mask: None,
                };
                m.forward_full(input_ids, Some(&cross), mask, None)
            }
            other => Err(Exception::custom(format!(
                "{other:?} has no cross-attention layers, so there is nothing for vision \
                 features to condition; check supports_cross_attention() before calling"
            ))),
        }
    }

    /// Whether [`forward_with_cross_states`] conditions on vision features for
    /// this architecture.
    ///
    /// [`forward_with_cross_states`]: Self::forward_with_cross_states
    pub fn supports_cross_attention(&self) -> bool {
        matches!(self, Self::Mllama(_))
    }

    /// Shard supported architectures (`Llama`, `Qwen3`, dense `Gemma4`) across
    /// Megatron-style tensor-parallel `group`.
    ///
    /// Returns `Ok(true)` when the model was sharded, `Ok(false)` when this
    /// architecture has no TP sharding pass yet, or `Err` on invalid head/dim
    /// divisibility or unsupported MoE layers.
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<bool, Exception> {
        match self {
            Self::Llama(m) => {
                m.shard_for_tensor_parallel(group)?;
                Ok(true)
            }
            Self::Qwen3(m) => {
                m.shard_for_tensor_parallel(group)?;
                Ok(true)
            }
            Self::Gemma4(m) => {
                m.shard_for_tensor_parallel(group)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Whether [`forward_with_positions`] actually applies the positions for
    /// this architecture, rather than accepting and dropping them.
    ///
    /// [`forward_with_positions`]: Self::forward_with_positions
    pub fn supports_packed_positions(&self) -> bool {
        // A Granite hybrid's attention layers carry no positions (NoPE); its
        // Mamba layers read them to reset where a packed sequence restarts.
        if let Self::Granite(m) = self {
            return m.config.uses_rope() || m.config.has_mamba_layers();
        }
        if let Self::MiniMaxM3(m) = self {
            return !m.config().has_lightning_layers();
        }
        matches!(
            self,
            Self::Llama(_)
                | Self::Llama4(_)
                | Self::Qwen2(_)
                | Self::Qwen3(_)
                | Self::Qwen3MoE(_)
                | Self::Mixtral(_)
                | Self::Olmoe(_)
                | Self::Glm4Moe(_)
                | Self::Qwen3Next(_)
                | Self::Gemma(_)
                | Self::Gemma4(_)
                | Self::Mistral(_)
                | Self::Phi(_)
                | Self::Phi4(_)
                | Self::DeepSeek(_)
                | Self::Cohere(_)
                | Self::GptOss(_)
                | Self::Mllama(_)
                | Self::MuseGlimmer(_) | Self::Nanbeige(_)
                | Self::MiniCpm5MoE(_)
                | Self::Flint(_)
                | Self::Step5(_)
                // Its Mamba layers reset where the positions restart.
                | Self::NemotronH(_)
        )
    }

    /// Whether this is an encoder-only model, whose `mask` argument is a
    /// `[batch, seq]` padding mask (non-zero for real tokens) rather than the
    /// additive attention mask the causal models take.
    ///
    /// A bidirectional encoder attends over the whole row, so a batch padded to
    /// its longest member embeds each row differently from the same row alone
    /// unless the padding is hidden; a causal model's right-padding is already
    /// out of reach of the real tokens and needs no mask.
    pub fn takes_padding_mask(&self) -> bool {
        matches!(self, Self::Bert(_))
    }

    /// Whether some layer carries recurrent state that two sequences packed
    /// into one row would share. The block-diagonal mask of a packed batch
    /// only reaches attention; a recurrent layer has to reset at the
    /// boundary itself. The Mamba-2 layers of Nemotron-H and Granite do (they
    /// read the position ids, see [`forward_with_positions`]); the gated delta
    /// net of Qwen 3.5 and Qwen4-Exp does not, and those models are trained on
    /// unpacked batches.
    ///
    /// [`forward_with_positions`]: Self::forward_with_positions
    pub fn has_unresettable_recurrent_layers(&self) -> bool {
        self.create_mamba_cache().is_some()
            && !matches!(self, Self::NemotronH(_) | Self::Granite(_))
    }

    /// Forward pass returning last-layer hidden states `[batch, seq, hidden]`
    /// — the pre-lm-head representation used for sentence embeddings and
    /// `/v1/embeddings`-style pooling endpoints.
    ///
    /// Coverage: every dense decoder arch whose `ForCausalLM` wraps a
    /// `pub model: *Model` field routes through that inner trunk. BERT's
    /// canonical `forward` already returns hidden states so it's a
    /// pass-through (its `mask` is a padding mask, see
    /// [`takes_padding_mask`](Self::takes_padding_mask)).
    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [Llama, Qwen2, Qwen3Next, Qwen4Exp, Mistral, Gemma, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5]
                => |m| m.model.forward(input_ids, mask),
            [Llama4, Qwen3, Qwen3MoE, DeepSeek, Cohere, Granite, GptOss]
                => |m| m.model.forward(input_ids, mask, None),
            [Gemma4, Phi, Phi4]
                => |m| m.model.forward_with_cache(input_ids, mask, None);
            Self::Mixtral(m) => m.model.forward_with_capture(input_ids, mask, None, None, None),
            Self::Olmoe(m) => m.model.forward_with_capture(input_ids, mask, None, None, None),
            Self::Glm4Moe(m) => m.model.forward_with_capture(input_ids, mask, None, None, None),
            Self::NemotronH(m) => m.backbone.forward(input_ids, mask),
            Self::Bert(m) => EncoderModel::forward(m, input_ids, mask),
            // DiffusionGemma: the causal encoder trunk is the pre-LM-head representation.
            Self::DiffusionGemma(m) => m.encode_hidden(input_ids),
            // Text-only trunk, as for `forward`.
            Self::Mllama(m) => m.forward_hidden(input_ids, mask),
            Self::Inkling2(m) => m.forward_hidden(input_ids, mask, None, None),
        )
    }

    /// [`forward_hidden`] with one rotary position per token, `[seq_len]`:
    /// the trunk [`forward_with_positions`] runs before its LM head, which is
    /// what cut cross-entropy needs from a packed batch.
    ///
    /// `None` is [`forward_hidden`]. With positions, the architectures are
    /// those of [`supports_packed_positions`], and any other errors as
    /// [`forward_with_positions`] does.
    ///
    /// [`forward_hidden`]: Self::forward_hidden
    /// [`forward_with_positions`]: Self::forward_with_positions
    /// [`supports_packed_positions`]: Self::supports_packed_positions
    pub fn forward_hidden_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let Some(p) = positions else {
            return self.forward_hidden(input_ids, mask);
        };
        let p = Some(p);
        dispatch_groups!(self;
            [
                Llama, Qwen2, Qwen3, Qwen3MoE, Qwen3Next, Gemma, Gemma4,
                Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| m.model.forward_with_positions(input_ids, mask, p);
            Self::Mixtral(m) => m.model.forward_with_capture(input_ids, mask, None, p, None),
            Self::Olmoe(m) => m.model.forward_with_capture(input_ids, mask, None, p, None),
            Self::Glm4Moe(m) => m.model.forward_with_capture(input_ids, mask, None, p, None),
            Self::Llama4(m) => m.model.forward(input_ids, mask, p),
            Self::NemotronH(m) => m.backbone.forward_with_positions(input_ids, mask, p),
            Self::Mllama(m) => m
                .language_model
                .forward_with_positions(input_ids, None, mask, p),
            other => Err(Exception::custom(format!(
                "forward_hidden_with_positions is not implemented for {other:?}; \
                 check supports_packed_positions() before calling"
            ))),
        )
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning the last
    /// position's logits, `[B, 1, vocab]`, for a caller that samples from them
    /// alone: a prefill, or a decode step.
    ///
    /// The LM head runs on that one position, so a long prompt never
    /// materialises the `[B, T, vocab]` logits. The cache is filled as the full
    /// forward fills it. The hybrid architectures answer through
    /// [`forward_with_hybrid_cache_last`](Self::forward_with_hybrid_cache_last),
    /// and the encoder, diffusion and image architectures have no cached
    /// decode, so they take the error [`forward_with_cache`](Self::forward_with_cache)
    /// gives (BERT's last hidden state, which is not logits).
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Gemma, Mistral, Phi, Phi4,
                DeepSeek, Cohere, Granite, GptOss, Gemma4, Mllama, MuseGlimmer, Nanbeige, MiniCpm5MoE, Flint, MiniMaxM3, Step5
            ] => |m| m.forward_with_cache_last(input_ids, mask, cache);
            Self::NemotronH(_)
            | Self::Qwen3Next(_)
            | Self::Qwen4Exp(_)
            | Self::Inkling2(_)
            | Self::Lfm3(_)
            | Self::Lfm2(_) | Self::Lfm2Moe(_)
            | Self::Bert(_)
            | Self::DiffusionGemma(_) => Ok(last_token_hidden(
                &self.forward_with_cache(input_ids, mask, cache)?,
            )),
        )
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Gemma, Mistral, Phi, Phi4,
                DeepSeek, Cohere, Granite, GptOss, Gemma4, Mllama, MuseGlimmer, Nanbeige, MiniCpm5MoE, Flint, MiniMaxM3, Step5
            ] => |m| m.forward_with_cache(input_ids, mask, cache);
            // Hybrid recurrent+attention models require both a KV cache and a
            // Mamba/GDN state cache. Use `forward_with_hybrid_cache` instead.
            Self::NemotronH(_)
            | Self::Qwen3Next(_)
            | Self::Qwen4Exp(_)
            | Self::Inkling2(_)
            | Self::Lfm3(_)
            | Self::Lfm2(_) | Self::Lfm2Moe(_) => {
                Err(Exception::custom(
                    "Hybrid architecture requires both KV and Mamba caches. \
                     Use DynamicModel::forward_with_hybrid_cache with both \
                     create_cache() and create_mamba_cache().",
                ))
            }
            // BERT is encoder-only (no autoregressive cache) — delegate to standard forward.
            Self::Bert(m) => EncoderModel::forward(m, input_ids, mask),
            // DiffusionGemma's KV cache is internal to its encoder–decoder
            // generate loop and is not a standard causal KV cache.
            Self::DiffusionGemma(_) => Err(Exception::custom(
                "DiffusionGemma does not support forward_with_cache. Use \
                 DynamicModel::as_diffusion_gemma_mut().generate(...).",
            )),
        )
    }

    /// Recompute each decoder layer's activations during the backward pass
    /// instead of holding them for it.
    ///
    /// Peak activation memory stops scaling with depth, at the cost of one
    /// extra forward per step. Training only: the flag is ignored on any
    /// forward that carries a KV cache, since generation has no backward pass
    /// for the recompute to pay for.
    ///
    /// Returns `false` when this architecture's trunk does not implement it, so
    /// a caller can report that honestly rather than assume it took effect.
    pub fn set_gradient_checkpointing(&mut self, enabled: bool) -> bool {
        match self.grad_checkpoint_flag_mut() {
            Some(flag) => {
                *flag = enabled;
                true
            }
            None => false,
        }
    }

    /// Whether this architecture's trunk can checkpoint its layers.
    ///
    /// Callers have to ask before enabling, and enabling needs `&mut self`,
    /// which is why this is separate from [`set_gradient_checkpointing`].
    ///
    /// [`set_gradient_checkpointing`]: Self::set_gradient_checkpointing
    pub fn supports_gradient_checkpointing(&self) -> bool {
        self.grad_checkpoint_flag().is_some()
    }

    /// Whether checkpointing is currently on.
    pub fn is_gradient_checkpointing(&self) -> bool {
        self.grad_checkpoint_flag() == Some(true)
    }

    /// The trunk's checkpointing flag, for architectures that have one.
    ///
    /// Both this and its shared-reference twin expand from
    /// `dispatch_grad_checkpoint_models!`, so `supports_gradient_checkpointing`
    /// and `set_gradient_checkpointing` cannot drift.
    fn grad_checkpoint_flag_mut(&mut self) -> Option<&mut bool> {
        dispatch_grad_checkpoint_models!(mut self)
    }

    fn grad_checkpoint_flag(&self) -> Option<bool> {
        dispatch_grad_checkpoint_models!(ref self)
    }

    /// The token-embedding layer, for architectures that have a single one.
    ///
    /// The input embedding is where NEFTune noise goes, and where a caller that
    /// wants to run the trunk on embeddings it built itself (multimodal, soft
    /// prompts) has to reach. Excludes Flux, which has no token embedding.
    pub fn token_embedding_mut(&mut self) -> Option<&mut nn::Embedding> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next, Qwen4Exp, Gemma,
                Gemma4, Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss, Inkling2,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| Some(&mut m.model.embed_tokens);
            Self::NemotronH(m) => Some(&mut m.backbone.embeddings),
            Self::Mllama(m) => Some(&mut m.language_model.embed_tokens),
            Self::Bert(_) | Self::DiffusionGemma(_) => None,
        )
    }

    /// The untied LM head, when this architecture has one.
    fn lm_head_layer(&self) -> Option<&nn::Linear> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next, Qwen4Exp,
                Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss, NemotronH,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| m.lm_head.as_ref();
            Self::Mllama(m) => Some(&m.lm_head),
            Self::Inkling2(m) => Some(&m.lm_head),
            Self::Gemma(_)
            | Self::Gemma4(_)
            | Self::Bert(_)
            | Self::DiffusionGemma(_) => None,
        )
    }

    /// Where the projection onto the vocabulary sits in the walk
    /// [`VisitLinears`] makes, when it is
    /// a layer of its own; `None` when the model ties it to the token
    /// embedding or has none.
    ///
    /// Found by identity rather than by name, so it holds whatever the layer
    /// is called. This is the layer an empty LoRA `target_modules` leaves
    /// out, as the model's output embedding is in PEFT's `all-linear`.
    pub fn output_projection_path(&mut self) -> Option<String> {
        let head: *const nn::Linear = self.lm_head_layer()?;
        let mut found = None;
        pmetal_runtime::compat::VisitLinears::visit_linears_mut(self, "", &mut |path, linear| {
            if std::ptr::eq(linear, head) {
                found = Some(path.to_string());
            }
        });
        found
    }

    /// The LM head as cut cross-entropy computes the loss from it: the
    /// logits of `hidden`, what [`forward_hidden`](Self::forward_hidden)
    /// returns, are `softcap(logit_scale · (hidden·Wᵀ + b))`.
    ///
    /// The weight is the one [`Linear::forward`](nn::Linear::forward) would
    /// multiply by, adapter folded in, so a loss built on it trains an adapter
    /// on the head as the forward pass would; take it inside the function
    /// being differentiated, where the adapter's parameters are the traced
    /// ones. A model that ties its embeddings uses the embedding matrix.
    ///
    /// `None` when the logits are not of that form, or when no single weight
    /// reproduces the head (an adapter on it applying dropout).
    pub fn lm_head(&self) -> Option<LmHead> {
        let (logit_scale, softcap) = match self {
            // `logits * logit_scale`.
            Self::Cohere(m) => (m.config.logit_scale, None),
            // `logits / logits_scaling`.
            Self::Granite(m) => (m.config.logits_scaling.recip(), None),
            // `cap · tanh(logits / cap)`.
            Self::Gemma(m) => (1.0, m.model.config.final_logit_softcapping),
            Self::Gemma4(m) => (1.0, m.config.final_logit_softcapping),
            Self::Inkling2(m) => (1.0, Some(m.config.final_logit_softcapping)),
            Self::Bert(_) | Self::DiffusionGemma(_) => return None,
            _ => (1.0, None),
        };
        let (weight, bias) = match self.lm_head_layer() {
            Some(linear) => (linear.effective_weight()?, linear.bias.value.clone()),
            None => {
                let params = self.flatten_params();
                let tied = params
                    .get("model.embed_tokens.weight")
                    .or_else(|| params.get("backbone.embeddings.weight"))?;
                let tied = if tied.dtype() == Dtype::Uint8 {
                    ops::from_fp8(tied, Dtype::Bfloat16).ok()?
                } else {
                    tied.clone()
                };
                (tied, None)
            }
        };
        Some(LmHead {
            weight,
            bias,
            logit_scale,
            softcap: softcap.filter(|cap| *cap != 0.0),
        })
    }

    /// The matrix that projects hidden states onto the vocabulary,
    /// `[vocab, hidden]` and dense. See [`lm_head`](Self::lm_head).
    pub fn lm_head_weight(&self) -> Option<Array> {
        self.lm_head().map(|head| head.weight)
    }

    /// Set the NEFTune noise scale on the token embedding, or clear it.
    ///
    /// NEFTune (Jain et al., 2023) perturbs the embedding output during
    /// training. `alpha` is typically 5 to 15; `None` turns it off.
    ///
    /// Returns `false` when this architecture has no single token embedding to
    /// put it on, so a caller can say so rather than assume it took.
    pub fn set_neftune_alpha(&mut self, alpha: Option<f32>) -> bool {
        match self.token_embedding_mut() {
            Some(embedding) => {
                embedding.neftune_alpha = alpha;
                true
            }
            None => false,
        }
    }

    /// The dtype the model computes in: that of its floating-point parameters.
    ///
    /// Read from a one-dimensional parameter (a norm weight, which no quantizer
    /// touches), falling back to any floating-point one, never from a packed
    /// weight: a `uint32` payload read as the model dtype is silent noise.
    /// `Float32` for a model with no floating-point parameter at all.
    pub fn compute_dtype(&self) -> Dtype {
        if let Self::MuseGlimmer(m) = self {
            return m.activation_dtype();
        }
        let params = self.flatten_params();
        params
            .iter()
            .filter(|(_, array)| {
                matches!(
                    array.dtype(),
                    Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32
                )
            })
            .min_by_key(|(name, array)| (array.ndim() != 1, name.to_string()))
            .map_or(Dtype::Float32, |(_, array)| array.dtype())
    }

    /// A KV cache for `max_seq_len` tokens, holding keys and values in the
    /// model's [`compute_dtype`](Self::compute_dtype).
    ///
    /// The layout (layers, heads, head size) is the architecture's own. The
    /// dtype used to be `KVCacheConfig`'s default of f32 whatever the model ran
    /// in, which doubled every memory estimate made from the cache's config and
    /// allocated a fused batch cache twice the size of the one the model fills.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let layout = self.create_cache_layout(max_seq_len);
        let config = layout.config().clone().with_dtype(self.compute_dtype());
        KVCache::new(config)
    }

    /// Cache layout for sequential generation, including a linear speculative
    /// verification pass. Each update retains the preceding window minus one
    /// key, so the entire most recent append can be rewound. Use create_cache
    /// for arbitrary historical edits, tree masks or full-prefix sharing.
    pub fn decode_cache_config(&self, max_seq_len: usize) -> KVCacheConfig {
        if let Self::MuseGlimmer(model) = self {
            return model.decode_cache_config(max_seq_len);
        }
        let base = self
            .create_cache_layout(max_seq_len)
            .config()
            .clone()
            .with_dtype(self.compute_dtype());
        match self {
            Self::GptOss(model) if model.config().sliding_window > 0 => {
                let c = model.config();
                base.with_layer_windows(|i| {
                    (c.attention_type_at(i)
                        == crate::architectures::gpt_oss::AttentionType::SlidingAttention)
                        .then_some(c.sliding_window as usize)
                })
            }
            Self::Gemma4(model) if model.config.sliding_window > 0 => {
                let c = &model.config;
                base.with_layer_shapes(|i| {
                    let dim = c.layer_head_dim(i) as usize;
                    let heads = if c.kv_shared_source_layer(i).is_some() {
                        0
                    } else {
                        c.layer_num_kv_heads(i) as usize
                    };
                    (heads, dim, dim)
                })
                .with_layer_windows(|i| {
                    (!c.is_full_attention(i)).then_some(c.sliding_window as usize)
                })
            }
            _ => base,
        }
    }

    /// Build a sequential cache with the requested storage precision.
    pub fn create_decode_cache_with_mode(&self, max_seq_len: usize, mode: CacheMode) -> KVCache {
        Self::cache_from_config(self.decode_cache_config(max_seq_len), mode)
    }

    fn create_cache_layout(&self, max_seq_len: usize) -> KVCache {
        dispatch_groups!(self;
            [Llama, Gemma, Mistral, Phi, Phi4, DeepSeek, Granite, Qwen4Exp, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5, Qwen3Next]
                => |m| m.create_cache(max_seq_len),
            [Qwen2, Qwen3, NemotronH] => |m| KVCache::new(KVCacheConfig::new(
                m.config().num_hidden_layers() as usize,
                max_seq_len,
                m.config().num_kv_heads() as usize,
                m.config().head_dim() as usize,
            )),
            [Llama4, Gemma4] => |m| KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_key_value_heads as usize,
                m.config.head_dim as usize,
            ));
            Self::Qwen3MoE(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim as usize,
            )),
            Self::Mixtral(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim() as usize,
            )),
            Self::Olmoe(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim() as usize,
            )),
            Self::Glm4Moe(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim() as usize,
            )),
            Self::Cohere(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_key_value_heads as usize,
                m.config.head_dim() as usize,
            )),
            Self::GptOss(m) => KVCache::new(KVCacheConfig::new(
                m.config().num_hidden_layers as usize,
                max_seq_len,
                m.config().num_key_value_heads as usize,
                m.config().head_dim as usize,
            )),
            Self::Bert(_) | Self::DiffusionGemma(_) => {
                KVCache::new(KVCacheConfig::new(0, 0, 0, 0))
            }
            // Sized for the text decoder; cross-attention layers hold unused slots
            // so slot indices stay equal to layer indices.
            Self::Mllama(m) => {
                let tc = &m.config.text_config.llama;
                KVCache::new(KVCacheConfig::new(
                    tc.num_hidden_layers as usize,
                    max_seq_len,
                    tc.num_kv_heads() as usize,
                    tc.get_head_dim() as usize,
                ))
            }
        )
    }

    /// Create a KV cache with a specific cache mode (e.g., quantized).
    ///
    /// This builds the same cache configuration as `create_cache` but applies
    /// the specified mode. Use `CacheMode::Quantized { bits: 8, group_size: 64 }`
    /// for the recommended q8_0 "free lunch" (< 0.4% PPL loss, 12-38% throughput gain).
    pub fn create_cache_with_mode(&self, max_seq_len: usize, mode: CacheMode) -> KVCache {
        Self::cache_from_config(self.create_cache(max_seq_len).config().clone(), mode)
    }

    /// Apply a storage policy to a previously sized model layout.
    pub fn cache_from_config(base_config: KVCacheConfig, mode: CacheMode) -> KVCache {
        let safe_mode = sanitize_cache_mode_for_config(&base_config, mode);
        if safe_mode != mode {
            tracing::info!(
                requested = %mode.describe(),
                normalized = %safe_mode.describe(),
                key_head_dim = base_config.head_dim,
                value_head_dim = base_config.value_head_dim,
                "KV cache: normalized requested cache mode"
            );
        }

        let config = base_config.with_mode(safe_mode);
        KVCache::new(config)
    }

    pub fn create_mamba_cache(&self) -> Option<MambaCache> {
        match self {
            Self::NemotronH(m) => Some(MambaCache::new(m.config().num_hidden_layers() as usize)),
            Self::Qwen3Next(m) => Some(m.create_mamba_cache()),
            // GDN state plus the indexer and PLE states; see `Qwen4ExpCacheLayout`.
            Self::Qwen4Exp(m) => Some(m.create_mamba_cache()),
            // 4 short-conv slots per logical layer execution (kv + post_attn + post_mlp).
            Self::Inkling2(m) => Some(m.create_mamba_cache()),
            Self::Lfm3(m) => Some(m.create_mamba_cache()),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => Some(m.create_mamba_cache()),
            Self::MiniMaxM3(m) => m.create_mamba_cache(),
            // Only a Granite with Mamba layers; plain and MoE Granite are
            // attention-only.
            Self::Granite(m) => m.create_mamba_cache(),
            _ => None,
        }
    }

    pub fn forward_with_hybrid_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        match self {
            Self::NemotronH(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Qwen3Next(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Qwen4Exp(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Inkling2(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm3(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => {
                m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::MiniMaxM3(m) => {
                m.forward_with_hybrid_cache(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::Granite(m) => m.forward_with_hybrid_cache(input_ids, mask, kv_cache, mamba_cache),
            _ => self.forward_with_cache(input_ids, mask, kv_cache),
        }
    }

    /// [`forward_with_hybrid_cache`](Self::forward_with_hybrid_cache) returning
    /// the last position's logits, `[B, 1, vocab]`, for a caller that samples
    /// from them alone: a prefill, or a decode step. Every causal architecture
    /// runs its head on that one position: the hybrids (Qwen 3.5, Qwen4-Exp,
    /// Nemotron-H, and Granite with Mamba layers) here, the rest through
    /// [`forward_with_cache_last`](Self::forward_with_cache_last).
    pub fn forward_with_hybrid_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        match self {
            Self::Qwen3Next(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Granite(m) => {
                m.forward_with_hybrid_cache_last(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::NemotronH(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Qwen4Exp(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Inkling2(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm3(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => {
                m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::MiniMaxM3(m) => {
                m.forward_with_hybrid_cache_last(input_ids, mask, kv_cache, mamba_cache)
            }
            _ => self.forward_with_cache_last(input_ids, mask, kv_cache),
        }
    }

    /// Generate from `ids` with the model's own caches (the attention KV cache
    /// and, for a hybrid architecture, the recurrent state), as `pmetal infer`
    /// does: the pipelined decode loop, calling `on_token` with each token as
    /// it is read back. `on_token` returns `false` to stop.
    ///
    /// The one call every in-process caller that has a model in hand makes
    /// (the Python bindings, task evaluation), so the cache sizing and the
    /// hybrid wiring are written once.
    pub fn generate_streaming(
        &mut self,
        ids: &[u32],
        config: GenerationConfig,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<GenerationOutput, Exception> {
        let mut cache =
            KVCache::new(self.decode_cache_config(ids.len() + config.max_new_tokens + 64));
        let mut mamba = self.create_mamba_cache();
        crate::generation::generate_cached_async_streaming(
            |input, cache| {
                self.forward_with_hybrid_cache_last(input, None, Some(cache), mamba.as_mut())
            },
            ids,
            config,
            &mut cache,
            on_token,
        )
    }

    /// Whether this architecture has a fused `[N, 1]` batched-decode
    /// implementation. Continuous batching falls back to the per-slot
    /// serial path when this is `false`. Hybrid attn+recurrent archs
    /// (Mamba/GDN) and bespoke attention variants (MLA, MoD) stay on
    /// the fallback until dedicated fused designs land.
    ///
    /// Per-arch gates reject configs the fused path can't currently
    /// handle (sliding-window attention, softcapping variants that
    /// haven't been plumbed through, etc.). When adding a new arch,
    /// default to `false` and expose `true` only after a parity test.
    pub fn supports_fused_batched(&self) -> bool {
        if self.layer_stream_stats().is_some() {
            return false;
        }
        match self {
            // Every arch below gates on `has_scalar_rope`: `BatchedGqaAttnCfg`
            // is scalar-only by design, carrying one `rope_base` and position
            // scale, so a scaled RoPE (Llama 3 bands, YaRN, LongRoPE, dynamic
            // NTK) takes the serial fallback. The fused path would rotate it
            // as plain RoPE and disagree with the model's own serial decode;
            // `BatchedGqaAttnCfg::for_rotary` refuses if one slips through.
            Self::Llama(m) => m.has_scalar_rope(),
            Self::Mistral(m) => m.config().sliding_window.is_none() && m.has_scalar_rope(),
            Self::Qwen2(m) => !m.config().use_sliding_window && m.has_scalar_rope(),
            Self::Qwen3(m) => !m.config.use_sliding_window && m.has_scalar_rope(),
            // Qwen3-MoE reuses the GQA attention block (with qk-norm); the
            // token-level MoE router already flattens `[N, 1, H]` cleanly
            // via `forward_stacked`.
            Self::Qwen3MoE(m) => m.has_scalar_rope(),
            // GPT-OSS: takes the serial decode path. Its attention has learned
            // per-head *sinks* (an extra softmax-denominator term) and YARN
            // per-dim RoPE frequencies, neither of which the shared scalar
            // `BatchedGqaAttnCfg` + `fused_sdpa` block can express. The serial
            // `GptOssAttention::forward` applies both correctly; enabling the
            // fused path would silently drop the sink term. Re-enable only
            // after threading sinks through `batched_gqa_attn`.
            Self::GptOss(_) => false,
            // Gemma1 uses `batched_prenorm_layer`. Gemma2 uses the 4-norm
            // peri-norm helper plus optional per-layer sliding window and
            // attention logit softcap.
            //
            // Gemma 3 takes the serial fallback. Two things the fused skeleton
            // cannot express: its QK-norm, which the `BatchedGqaAttnCfg` path
            // has no slot for between projection and RoPE, and its two RoPE
            // bases — the cfg carries one scalar `rope_base`, read from
            // `layers[0]`, which for Gemma 3 is a *sliding* layer, so every
            // global layer would get the local base. Correct and serial beats
            // fast and wrong.
            Self::Gemma(m) => !m.config().is_gemma3 && m.has_scalar_rope(),
            // Phi/Phi4: partial RoPE handled by `BatchedGqaAttnCfg::with_rope_dims`.
            // LongRoPE configs take the serial fallback like every scaled RoPE.
            // Sliding-window Phi configs likewise stay on serial until the
            // per-layer overlay is wired into the arch loop.
            Self::Phi(m) | Self::Phi4(m) => {
                m.config().sliding_window.is_none() && m.has_scalar_rope()
            }
            // Cohere: parallel decoder block via `batched_parallel_block`.
            // Sliding-window-with-non-global-layers configs need a per-layer
            // sliding overlay; defer those to a follow-up.
            Self::Cohere(m) => {
                // The fused block is one global, rotated, un-normalized
                // attention shape: Cohere2 layers and Command R+'s query/key
                // norm take the serial path.
                !m.config.has_cohere2_layers() && !m.config.use_qk_norm && m.has_scalar_rope()
            }
            // Granite: plain `granite` configs route through
            // `batched_prenorm_layer`. The MoE and hybrid families (experts,
            // shared MLP, Mamba state) stay on serial.
            //
            // So do configs with a non-unit `residual_multiplier` — which is
            // every released Granite. `batched_prenorm_layer` adds both
            // residual branches unscaled and has no channel for the scale, so
            // taking the fused path would silently drop it. Lifting this means
            // threading the multiplier into that helper.
            Self::Granite(m) => m.supports_fused_batched(),
            _ => false,
        }
    }

    /// Fused batched-decode forward: runs one `[N_active, 1, V]` forward
    /// per tick against a shared [`FusedBatchKVCache`].
    ///
    /// # Arguments
    /// * `input_ids` — `[N_active, 1]` int32 token ids, one per active slot.
    /// * `active_indices` — batch rows in the fused cache corresponding to
    ///   each row of `input_ids`, in the same order.
    /// * `cache` — fused per-layer KV store shared across all slots.
    ///
    /// Returns logits of shape `[N_active, 1, vocab_size]`.
    ///
    /// Architectures that opt in must override via a dedicated match arm
    /// populated by the Tier-1 / Tier-2 rollouts. The default path returns
    /// a typed error so callers gate on [`Self::supports_fused_batched`].
    pub fn forward_batched(
        &mut self,
        input_ids: &Array,
        active_indices: &[usize],
        cache: &mut FusedBatchKVCache,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            // GPT-OSS intentionally omitted — `supports_fused_batched` returns false.
            [Llama, Mistral, Qwen2, Qwen3, Qwen3MoE, Gemma, Phi, Phi4, Cohere, Granite]
                => |m| m.forward_batched_impl(input_ids, active_indices, cache);
            other => Err(Exception::custom(format!(
                "forward_batched not implemented for {:?} — check supports_fused_batched first",
                other.architecture()
            ))),
        )
    }

    /// Access the underlying Qwen2ForCausalLM if this is a Qwen2 / Qwen2.5-VL model.
    pub fn as_qwen2_mut(&mut self) -> Option<&mut Qwen2ForCausalLM> {
        match self {
            Self::Qwen2(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen3ForCausalLM if this is a Qwen3 / Qwen3-VL model.
    pub fn as_qwen3_mut(&mut self) -> Option<&mut Qwen3ForCausalLM> {
        match self {
            Self::Qwen3(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen3MoE if this is a Qwen3-MoE / Qwen3-VL-MoE model.
    pub fn as_qwen3_moe_mut(&mut self) -> Option<&mut Qwen3MoE> {
        match self {
            Self::Qwen3MoE(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen3NextForCausalLM if this is a Qwen3.5 model.
    pub fn as_qwen3_next_mut(&mut self) -> Option<&mut Qwen3NextForCausalLM> {
        match self {
            Self::Qwen3Next(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen4ExpForCausalLM if this is a Qwen4 / Qwen4-Exp model.
    pub fn as_qwen4_exp_mut(&mut self) -> Option<&mut Qwen4ExpForCausalLM> {
        match self {
            Self::Qwen4Exp(m) => Some(m),
            _ => None,
        }
    }

    /// Override active MoE experts per token and/or enable Eq. 4 per-token α
    /// norm rescaling ("Watch Your Norms") on supported MoE models.
    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        if !override_cfg.is_active() {
            return Ok(());
        }
        match self {
            Self::Qwen4Exp(m) => m.set_moe_routing_override(override_cfg),
            Self::Qwen3Next(m) => m.set_moe_routing_override(override_cfg),
            Self::Qwen3MoE(m) => m.set_moe_routing_override(override_cfg),
            Self::Mixtral(m) => m.set_moe_routing_override(override_cfg),
            Self::Olmoe(m) => m.set_moe_routing_override(override_cfg),
            Self::Glm4Moe(m) => m.set_moe_routing_override(override_cfg),
            Self::Lfm2Moe(m) => m.set_moe_routing_override(override_cfg),
            Self::Flint(m) => m.set_moe_routing_override(override_cfg),
            Self::MiniMaxM3(m) => m.set_moe_routing_override(override_cfg),
            Self::Step5(m) => m.set_moe_routing_override(override_cfg),
            other => Err(Exception::custom(format!(
                "MoE routing override (--moe-top-k / --moe-norm-rescale) is not supported for architecture {:?}",
                other.architecture()
            ))),
        }
    }

    /// Configure recurrent / looped-depth execution over a middle block of layers
    /// (currently supported on Qwen4-Exp / Qwen4-MoE).
    pub fn set_looped_depth(
        &mut self,
        config: crate::looped_depth::LoopedDepthConfig,
    ) -> Result<(), Exception> {
        match self {
            Self::Qwen4Exp(m) => m.set_looped_depth(config),
            other => Err(Exception::custom(format!(
                "Looped-depth execution (--loop-layers) is not supported for architecture {:?}",
                other.architecture()
            ))),
        }
    }

    /// Access the underlying Gemma4ForCausalLM if this is a Gemma 4 model.
    pub fn as_gemma4_mut(&mut self) -> Option<&mut Gemma4ForCausalLM> {
        match self {
            Self::Gemma4(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Inkling2ForCausalLM if this is an Inkling 2 model.
    pub fn as_inkling2_mut(&mut self) -> Option<&mut Inkling2ForCausalLM> {
        match self {
            Self::Inkling2(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying [`DiffusionGemmaForBlockDiffusion`] for
    /// block-autoregressive discrete-diffusion generation (`generate(...)`),
    /// which is not expressible through the standard causal `forward` path.
    pub fn as_diffusion_gemma_mut(&mut self) -> Option<&mut DiffusionGemmaForBlockDiffusion> {
        match self {
            Self::DiffusionGemma(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying [`MllamaForConditionalGeneration`] for
    /// image-conditioned decoding, which needs `pixel_values` /
    /// `aspect_ratio_ids` / `aspect_ratio_mask` that the uniform `forward`
    /// signature cannot carry.
    pub fn as_mllama_mut(&mut self) -> Option<&mut MllamaForConditionalGeneration> {
        match self {
            Self::Mllama(m) => Some(m),
            _ => None,
        }
    }

    pub fn vocab_size(&self) -> i32 {
        dispatch_groups!(self;
            [Qwen2, Qwen3, Gemma, Mistral, Phi, Phi4, NemotronH, Qwen3Next, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5]
                => |m| m.config().vocab_size(),
            [Llama4, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, DeepSeek, Cohere, Granite, Gemma4, Qwen4Exp]
                => |m| m.config.vocab_size;
            Self::Llama(m) => m.model.config.vocab_size,
            Self::GptOss(m) => m.config().vocab_size,
            Self::Bert(m) => m.vocab_size() as i32,
            Self::DiffusionGemma(m) => m.vocab_size,
            Self::Mllama(m) => m.config.text_config.llama.vocab_size,
        )
    }

    pub fn hidden_size(&self) -> i32 {
        dispatch_groups!(self;
            [Qwen2, Qwen3, Gemma, Mistral, Phi, Phi4, NemotronH, Qwen3Next, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5]
                => |m| m.config().hidden_size(),
            [Llama4, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, DeepSeek, Cohere, Granite, Gemma4, Qwen4Exp]
                => |m| m.config.hidden_size;
            Self::Llama(m) => m.model.config.hidden_size,
            Self::GptOss(m) => m.config().hidden_size,
            Self::Bert(m) => m.hidden_size() as i32,
            Self::DiffusionGemma(m) => m.encoder.config.hidden_size,
            Self::Mllama(m) => m.config.text_config.llama.hidden_size,
        )
    }

    /// Enable SSD-offloaded MoE inference: each sparse layer reads the experts
    /// its tokens route to from `experts_dir`.
    ///
    /// Set [`DynamicModelLoadOptions::prefer_expert_offload`] at load time to
    /// avoid materializing routed weights. Pass the original local checkpoint
    /// for a supported safetensors layout, a streamable GGUF source, or the
    /// output directory from `pmetal pack-experts`. Support depends on both
    /// the architecture and the on-disk projection format.
    pub fn enable_expert_offloading(&mut self, experts_dir: &Path) -> Result<(), Exception> {
        self.as_moe_offloadable_mut()
            .ok_or_else(crate::common::moe_offload::unsupported_moe_offload_error)?
            .enable_expert_offloading(experts_dir)
    }

    /// Enable SSD-offloaded MoE inference with an explicit slab budget in bytes.
    pub fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        self.as_moe_offloadable_mut()
            .ok_or_else(crate::common::moe_offload::unsupported_moe_offload_error)?
            .enable_expert_offloading_with_slab_bytes(experts_dir, slab_bytes)
    }

    /// Enable SSD-offloaded MoE inference with explicit slab and cache options.
    pub fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &Path,
        options: crate::expert_offload::ExpertOffloadOptions,
    ) -> Result<(), Exception> {
        self.as_moe_offloadable_mut()
            .ok_or_else(crate::common::moe_offload::unsupported_moe_offload_error)?
            .enable_expert_offloading_with_options(experts_dir, options)
    }

    fn offloaded_experts(&self) -> Option<&Arc<crate::expert_offload::OffloadedExperts>> {
        self.as_moe_offloadable()
            .and_then(crate::common::MoeOffloadable::offloaded_experts)
    }

    /// What the offloaded experts' files have been asked for since the last
    /// [`reset_expert_read_stats`](Self::reset_expert_read_stats), if expert
    /// offloading is enabled.
    pub fn expert_read_stats(&self) -> Option<crate::expert_offload::ExpertReadStats> {
        self.offloaded_experts().map(|e| e.stats())
    }

    /// Zero the expert read counters (if expert offloading is enabled).
    pub fn reset_expert_read_stats(&self) {
        if let Some(experts) = self.offloaded_experts() {
            experts.reset_stats();
        }
    }

    pub fn requires_expert_offloading(&self) -> bool {
        self.as_moe_offloadable()
            .is_some_and(crate::common::MoeOffloadable::requires_expert_offloading)
    }
}

/// Remove the router parameters from a parameter tree, in place.
fn drop_routers(tree: &mut pmetal_runtime::compat::module::ModuleParamRef<'_>, prefix: &str) {
    use pmetal_runtime::compat::{NestedValue, child_path};
    tree.retain(|name, value| {
        let path = child_path(prefix, name);
        if crate::moe_routing::is_router_path(&path) {
            return false;
        }
        if let NestedValue::Map(inner) = value {
            drop_routers(inner, &path);
        }
        true
    });
}

impl Module<Array> for DynamicModel {
    type Error = Exception;
    type Output = Array;

    fn forward(&mut self, input: Array) -> Result<Self::Output, Self::Error> {
        self.forward(&input, None)
    }

    fn training_mode(&mut self, mode: bool) {
        self.visit_linears_mut("", &mut |_, linear| linear.set_adapter_training(mode));
        self.visit_experts_mut("", 1, &mut |_, _, expert| {
            if let Some(adapter) = expert.adapter.as_mut() {
                adapter.training = mode;
            }
        });
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) fn check_local_verify_cache(mut model: DynamicModel) {
    use crate::dflash_decoder::DFlashTarget;
    model.eval().unwrap();
    assert!(!model.supports_tree_verify());
    let mut full = model.create_cache(128);
    let mut local = model.make_kv_cache_with_mode(128, CacheMode::Standard);
    assert!(full.config().is_full_dense());
    assert_eq!(local.config().sliding_window_for(0), Some(2));
    assert_eq!(local.config().sliding_window_for(1), None);
    assert_eq!(
        local.config().admission_bytes_per_token(),
        2 * local.config().num_kv_heads
            * (local.config().head_dim + local.config().value_head_dim)
            * local.config().dtype.size_in_bytes()
    );
    // A verifier writes the entire block at once. Exercise repeated
    // compactions, rejection of more than one window, and complete rewind.
    for (ids, reject) in [
        (&[1, 2, 3, 4, 5][..], 0),
        (&[6, 7, 8, 9, 10], 4),
        (&[11, 12, 13, 14], 4),
        (&[15, 16, 17], 1),
        (&[18], 0),
    ] {
        let input = Array::from_i32_slice(ids).reshape(&[1, ids.len() as i32]);
        let mut run = |cache: &mut KVCache| {
            let mut logits = model.forward_with_cache(&input, None, Some(cache)).unwrap();
            let values = logits.to_f32_vec(logits.size()).unwrap();
            assert_eq!(cache.rollback(reject), reject);
            values
        };
        let expected = run(&mut full);
        let actual = run(&mut local);
        assert_eq!(expected.len(), actual.len());
        for (a, b) in expected.iter().zip(actual) {
            assert!((a - b).abs() < 1e-4, "{ids:?}: {a} vs {b}");
        }
        assert_eq!(full.total_tokens(), local.total_tokens());
        assert_eq!(local.rope_offset_for(0), full.rope_offset_for(0));
        assert_eq!(local.get(1).unwrap().0.dim(2), full.total_tokens() as i32);
        assert!(local.get(0).unwrap().0.dim(2) <= 2);
    }
}

#[cfg(test)]
mod registry_dispatch_tests {
    use super::*;
    use pmetal_core::model_type::ARCHITECTURE_REGISTRY;

    #[test]
    fn model_architecture_spec_methods_match_registry_table() {
        assert_eq!(ModelArchitecture::ALL.len(), ARCHITECTURE_REGISTRY.len());
        for (arch, spec) in ModelArchitecture::ALL.iter().zip(ARCHITECTURE_REGISTRY) {
            assert_eq!(arch.spec(), spec);
            assert_eq!(arch.identifier(), spec.id);
            assert_eq!(arch.to_string(), spec.display_name);
            assert_eq!(arch.keeps_quantized_packed(), spec.keeps_quantized_packed);
            assert_eq!(arch.supports_moe_offload(), spec.supports_moe_offload);
            assert_eq!(arch.supports_vision(), spec.supports_vision);
            assert_eq!(arch.supports_lora(), spec.supports_lora);
            assert_eq!(arch.capabilities(), spec.capabilities);
            assert_eq!(ModelArchitecture::from_spec_id(spec.id), Some(*arch));
        }
        assert_eq!(ModelArchitecture::from_spec_id("NotAnArch"), None);
    }

    #[test]
    #[serial_test::serial]
    fn moe_offload_dispatch_matches_registry_across_all_13_moe_architectures() {
        // Construct all 13 MoE-offloadable architectures + representative non-MoE
        // architectures through DynamicModel and confirm trait dispatch agrees
        // with `ModelArchitecture::supports_moe_offload()`.
        let mut moe_models: Vec<DynamicModel> = vec![
            DynamicModel::Llama4(
                Llama4ForCausalLM::new(Llama4TextConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 16,
                    intermediate_size_mlp: 32,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: 2,
                    head_dim: 8,
                    max_position_embeddings: 128,
                    rms_norm_eps: 1e-5,
                    rope_theta: 10_000.0,
                    tie_word_embeddings: true,
                    num_local_experts: 2,
                    num_experts_per_tok: 1,
                    interleave_moe_layer_step: 1,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Qwen3MoE(
                Qwen3MoE::new(Qwen3MoEConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: Some(16),
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: 8,
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    decoder_sparse_step: 1,
                    tie_word_embeddings: true,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Mixtral(
                MixtralForCausalLM::new(MixtralConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    num_local_experts: 2,
                    num_experts_per_tok: 1,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Olmoe(
                OlmoeForCausalLM::new(OlmoeConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 16,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(2),
                    head_dim: Some(8),
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Glm4Moe(
                Glm4MoeForCausalLM::new(Glm4MoeConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: Some(16),
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    n_routed_experts: Some(2),
                    num_experts_per_tok: 1,
                    first_k_dense_replace: 0,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::DeepSeek(
                DeepSeek::new(DeepSeekConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: 16,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(2),
                    n_shared_experts: Some(1),
                    n_routed_experts: Some(2),
                    num_experts_per_tok: 1,
                    moe_layer_freq: 1,
                    first_k_dense_replace: 0,
                    kv_lora_rank: 8,
                    q_lora_rank: Some(16),
                    qk_nope_head_dim: 8,
                    qk_rope_head_dim: 8,
                    v_head_dim: 8,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Granite(
                GraniteForCausalLM::new(GraniteConfig {
                    model_type: "granitemoe".into(),
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 16,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: 2,
                    head_dim: Some(8),
                    num_local_experts: Some(2),
                    num_experts_per_tok: Some(1),
                    tie_word_embeddings: true,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::NemotronH(
                NemotronHForCausalLM::new(
                    serde_json::from_value(serde_json::json!({
                        "model_type": "nemotron_h",
                        "vocab_size": 32,
                        "hidden_size": 16,
                        "intermediate_size": 32,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 2,
                        "head_dim": 8,
                        "tie_word_embeddings": true,
                        "hybrid_override_pattern": "*E",
                        "moe_intermediate_size": 16,
                        "moe_shared_expert_intermediate_size": 16,
                        "n_routed_experts": 2,
                        "n_shared_experts": 1,
                        "num_experts_per_tok": 1,
                        "norm_topk_prob": true,
                        "routed_scaling_factor": 1.5,
                        "rope_theta": 10000.0
                    }))
                    .unwrap(),
                )
                .unwrap(),
            ),
            DynamicModel::Qwen3Next(
                Qwen3NextForCausalLM::new(Qwen3NextConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    partial_rotary_factor: 0.5,
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    decoder_sparse_step: 1,
                    moe_intermediate_size: 16,
                    shared_expert_intermediate_size: 16,
                    layer_types: Some(vec!["full_attention".to_string()]),
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Gemma4(
                Gemma4ForCausalLM::new(Gemma4Config {
                    model_type: "gemma4_text".to_string(),
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    num_hidden_layers: 2,
                    num_attention_heads: 2,
                    num_key_value_heads: 2,
                    head_dim: 8,
                    global_head_dim: Some(8),
                    num_global_key_value_heads: Some(2),
                    max_position_embeddings: 128,
                    rms_norm_eps: 1e-6,
                    attention_k_eq_v: true,
                    tie_word_embeddings: true,
                    sliding_window: 8,
                    final_logit_softcapping: Some(30.0),
                    layer_types: vec![
                        "sliding_attention".to_string(),
                        "full_attention".to_string(),
                    ],
                    rope_parameters: None,
                    _raw_rope_parameters: None,
                    hidden_size_per_layer_input: None,
                    vocab_size_per_layer_input: None,
                    hidden_activation: Some("gelu_pytorch_tanh".to_string()),
                    num_kv_shared_layers: None,
                    use_double_wide_mlp: Some(false),
                    enable_moe_block: Some(true),
                    num_experts: Some(2),
                    top_k_experts: Some(1),
                    moe_intermediate_size: Some(16),
                    use_bidirectional_attention: None,
                })
                .unwrap(),
            ),
            DynamicModel::Qwen4Exp(
                Qwen4ExpForCausalLM::new(Qwen4ExpConfig {
                    vocab_size: 32,
                    hidden_size: 32,
                    num_hidden_layers: 2,
                    full_attention_interval: 2,
                    layer_types: Some(vec![
                        "linear_attention".to_string(),
                        "indexed_attention".to_string(),
                    ]),
                    num_attention_heads: 2,
                    num_key_value_heads: 1,
                    head_dim: 64,
                    linear_conv_kernel_dim: 2,
                    linear_key_head_dim: 16,
                    linear_value_head_dim: 16,
                    linear_num_key_heads: 2,
                    linear_num_value_heads: 2,
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    moe_intermediate_size: 32,
                    shared_expert_intermediate_size: 32,
                    hc_count: 4,
                    hc_lowrank: 16,
                    ple_layer_ids: Vec::new(),
                    indexer_n_heads: Some(2),
                    indexer_kv_heads: Some(1),
                    indexer_head_dim: Some(32),
                    indexer_compress_ratio: Some(2),
                    indexer_budget: Some(4),
                    partial_rotary_factor: Some(0.25),
                    tie_word_embeddings: true,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Inkling2(
                Inkling2ForCausalLM::new(
                    crate::architectures::inkling2::config::Inkling2TextConfig {
                        model_type: "inkling2_text".to_string(),
                        vocab_size: 32,
                        unpadded_vocab_size: 32,
                        hidden_size: 16,
                        intermediate_size: 16,
                        num_hidden_layers: 1,
                        num_attention_heads: 2,
                        num_key_value_heads: 1,
                        head_dim: 8,
                        n_routed_experts: 2,
                        num_experts_per_tok: 1,
                        ..Default::default()
                    },
                )
                .unwrap(),
            ),
            DynamicModel::MiniCpm5MoE(
                MiniCpm5MoeForCausalLM::new(
                    json5::from_str(
                        r#"{
                            "model_type": "minicpm5_moe",
                            "vocab_size": 32,
                            "hidden_size": 16,
                            "intermediate_size": 32,
                            "moe_intermediate_size": 16,
                            "num_hidden_layers": 1,
                            "num_attention_heads": 2,
                            "num_key_value_heads": 1,
                            "head_dim": 8,
                            "n_routed_experts": 2,
                            "num_experts_per_tok": 1,
                            "first_k_dense_replace": 0
                        }"#,
                    )
                    .unwrap(),
                )
                .unwrap(),
            ),
            DynamicModel::Lfm2Moe(
                Lfm2MoeForCausalLM::new(Lfm2MoeConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: 16,
                    num_hidden_layers: 2,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    layer_types: Some(vec!["conv".into(), "full_attention".into()]),
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    num_dense_layers: 0,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Flint(
                FlintForCausalLM::new(FlintConfig {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: Some(16),
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    first_k_dense_replace: 0,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::MiniMaxM3(
                MiniMaxM3ForCausalLM::new(MiniMaxM3Config {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: Some(16),
                    num_hidden_layers: 2,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    layer_types: Some(vec!["lightning_attention".into(), "full_attention".into()]),
                    num_local_experts: 2,
                    num_experts_per_tok: 1,
                    first_k_dense_replace: 0,
                    ..Default::default()
                })
                .unwrap(),
            ),
            DynamicModel::Step5(
                Step5ForCausalLM::new(Step5Config {
                    vocab_size: 32,
                    hidden_size: 16,
                    intermediate_size: 32,
                    moe_intermediate_size: Some(16),
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: Some(1),
                    head_dim: Some(8),
                    num_experts: 2,
                    num_experts_per_tok: 1,
                    first_k_dense_replace: 0,
                    ..Default::default()
                })
                .unwrap(),
            ),
        ];

        let mut seen_moe = std::collections::HashSet::new();
        for model in &mut moe_models {
            let arch = model.architecture();
            assert!(
                arch.supports_moe_offload(),
                "{arch:?} expected supports_moe_offload=true"
            );
            assert!(
                model.as_moe_offloadable().is_some(),
                "{arch:?} must downcast to &dyn MoeOffloadable"
            );
            assert!(
                model.as_moe_offloadable_mut().is_some(),
                "{arch:?} must downcast to &mut dyn MoeOffloadable"
            );
            assert!(!model.requires_expert_offloading());
            assert!(model.num_parameters() > 0);
            seen_moe.insert(arch.identifier());
        }
        assert_eq!(seen_moe.len(), 17, "must test all 17 MoE architectures");

        let registry_moe: std::collections::HashSet<&str> = ModelArchitecture::ALL
            .iter()
            .filter(|a| a.supports_moe_offload())
            .map(|a| a.identifier())
            .collect();
        assert_eq!(seen_moe, registry_moe);

        // Non-MoE architecture must return None and error citing the registry types.
        let mut llama = DynamicModel::Llama(
            LlamaForCausalLM::new(LlamaConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                ..Default::default()
            })
            .unwrap(),
        );
        assert!(!llama.architecture().supports_moe_offload());
        assert!(llama.as_moe_offloadable().is_none());
        assert!(!llama.requires_expert_offloading());
        let err = llama
            .enable_expert_offloading(Path::new("/nonexistent/experts"))
            .expect_err("Llama must reject expert offloading");
        let msg = err.to_string();
        for primary in pmetal_core::model_type::moe_offload_primary_types() {
            assert!(
                msg.contains(primary),
                "error message missing registered MoE primary type {primary}: {msg}"
            );
        }
    }

    #[test]
    fn grad_checkpoint_support_and_setter_agree_for_mixtral_olmoe_glm4_moe() {
        for cfg in [
            r#"{"model_type":"mixtral","vocab_size":32,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"num_local_experts":2,"num_experts_per_tok":1}"#,
            r#"{"model_type":"olmoe","vocab_size":32,"hidden_size":16,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"num_experts":2,"num_experts_per_tok":1}"#,
            r#"{"model_type":"glm4_moe","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"n_routed_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":0}"#,
        ] {
            let mut model = DynamicModel::from_config(cfg).unwrap();
            assert!(
                model.supports_gradient_checkpointing(),
                "{:?} should support gradient checkpointing",
                model.architecture()
            );
            assert!(!model.is_gradient_checkpointing());
            assert!(model.set_gradient_checkpointing(true));
            assert!(model.is_gradient_checkpointing());
            assert!(model.set_gradient_checkpointing(false));
            assert!(!model.is_gradient_checkpointing());
        }
    }

    #[test]
    #[serial_test::serial]
    fn frontier_four_families_resolve_build_and_forward_via_dynamic_model() {
        let cases = [
            (
                ModelArchitecture::Lfm2Moe,
                r#"{"architectures":["Lfm2MoeForCausalLM"],"model_type":"lfm2_moe","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"layer_types":["conv","full_attention"],"num_experts":2,"num_experts_per_tok":1,"num_dense_layers":1}"#,
            ),
            (
                ModelArchitecture::Flint,
                r#"{"architectures":["FlintForCausalLM"],"model_type":"flint","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"num_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":1}"#,
            ),
            (
                ModelArchitecture::MiniMaxM3,
                r#"{"architectures":["MiniMaxM3ForCausalLM"],"model_type":"minimax_m3","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"layer_types":["lightning_attention","full_attention"],"num_local_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":0}"#,
            ),
            (
                ModelArchitecture::Step5,
                r#"{"architectures":["Step5ForCausalLM"],"model_type":"step5","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"sliding_window":4,"num_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":1}"#,
            ),
        ];

        let ids = Array::from_slice(&[1_i32, 3, 5, 7], &[1, 4]);
        for (expected_arch, cfg_json) in cases {
            let parsed = expected_arch.parse_config_json(cfg_json).unwrap();
            assert!(parsed.is_object());
            let mut model = DynamicModel::from_config(cfg_json).unwrap();
            assert_eq!(model.architecture(), expected_arch);
            assert_eq!(model.vocab_size(), 32);
            assert_eq!(model.hidden_size(), 16);
            assert!(model.supports_gradient_checkpointing());
            assert!(model.set_gradient_checkpointing(true));
            assert!(model.is_gradient_checkpointing());
            assert!(model.set_gradient_checkpointing(false));

            let logits = model.forward(&ids, None).unwrap();
            logits.eval();
            assert_eq!(logits.shape(), &[1, 4, 32]);
        }
    }
}
