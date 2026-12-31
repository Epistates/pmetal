//! Load options, shared safetensors helpers, `load`, and `from_config`.

use std::path::Path;

use crate::architectures::*;
use crate::loader::{Exemption, LoadPolicy, ParamSnapshot, load_generic_weights_with};
use pmetal_runtime::compat::{Array, Exception, ModuleParametersExt, VisitLinears};

use super::config::{
    parse_gemma_config, parse_mistral_config, qwen_vl_text_key, resolve_architecture,
    unwrap_text_config,
};
use super::{DynamicModel, ModelArchitecture};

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
    /// Optional explicit working-set budget in bytes for `IsqMode::Auto`.
    pub isq_working_set_bytes: Option<u64>,
    /// Optional GGUF/llama.cpp importance matrix file guiding AWQ norm-folding
    /// and importance-weighted ISQ quantization. When set, dense weights are
    /// loaded before running `apply_isq_with_awq` instead of streaming ISQ.
    pub isq_imatrix: Option<std::path::PathBuf>,
}

impl DynamicModelLoadOptions {
    /// Attach an importance matrix path for AWQ norm-folding and ISQ.
    #[must_use]
    pub fn with_isq_imatrix(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.isq_imatrix = Some(path.into());
        self
    }
}

pub(super) fn eval_module_parameters_batched(
    module: &impl ModuleParametersExt,
) -> Result<(), Exception> {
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
pub(super) fn load_checked<M: ModuleParametersExt, T>(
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
pub(super) fn load_qwen_dense_or_vl<M>(
    arch: ModelArchitecture,
    model: &mut M,
    model_dir: &Path,
    options: &DynamicModelLoadOptions,
    has_vision: bool,
    output_projection_path: Option<String>,
) -> Result<Option<crate::isq::IsqReport>, Exception>
where
    M: ModuleParametersExt + pmetal_runtime::compat::VisitLinears,
{
    let mut policy = arch.load_policy().keeping_quantized(options.keep_quantized);
    if !has_vision {
        if options.isq.is_active() && options.isq_imatrix.is_none() {
            return crate::loader::load_generic_weights_streaming_isq(
                model,
                model_dir,
                &policy,
                options.isq,
                options.isq_working_set_bytes,
                output_projection_path,
            )
            .map_err(|e| Exception::custom(e.to_string()));
        }
        load_generic_weights_with(model, model_dir, &policy)
            .map_err(|e| Exception::custom(e.to_string()))?;
        return Ok(None);
    }
    for pat in [
        "visual.*",
        "model.visual.*",
        "vision_tower.*",
        "model.vision_tower.*",
        "thinker.visual.*",
        "thinker.audio_tower.*",
        "audio_tower.*",
        "model.audio_tower.*",
        "talker.*",
        "code2wav.*",
        "token2wav.*",
    ] {
        policy.unused_tensors.push(Exemption::new(
            pat,
            "vision/audio/talker tower tensors are loaded separately from the text decoder",
        ));
    }
    crate::loader::load_prepared(model, model_dir, &policy, |weights, packed| {
        packed.rename(|module| qwen_vl_text_key(module).unwrap_or_else(|| module.to_string()))?;
        Ok(weights
            .into_iter()
            .filter_map(|(k, v)| qwen_vl_text_key(&k).map(|nk| (nk, v)))
            .collect())
    })
    .map_err(|e| Exception::custom(e.to_string()))?;
    Ok(None)
}

pub(super) fn load_with_stacked_experts_filtered<M: ModuleParametersExt + VisitLinears>(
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

pub(super) fn load_with_stacked_experts_filtered_vl<M: ModuleParametersExt + VisitLinears>(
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

impl DynamicModel {
    pub(super) fn init_post_load_fast_paths(&mut self) -> Result<(), Exception> {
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
            ModelArchitecture::Mistral => Ok(Self::Mistral(MistralForCausalLM::new(
                parse_mistral_config(config_content)?,
            )?)),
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
            ModelArchitecture::DeepSeekV4 => Ok(Self::DeepSeekV4(DeepSeekV4ForCausalLM::new(
                DeepSeekV4Config::from_config_json(config_content)?,
            )?)),
            ModelArchitecture::KimiLinear => Ok(Self::KimiLinear(KimiLinearForCausalLM::new(
                KimiLinearConfig::from_config_json(config_content)?,
            )?)),
            ModelArchitecture::Mistral4 => Ok(Self::Mistral4(Mistral4ForCausalLM::new(
                Mistral4Config::from_config_json(config_content)?,
            )?)),
        }
    }

    /// Load Phi-3 (`is_phi4 = false`) or Phi-4 (`true`), splitting a fused
    /// `self_attn.qkv_proj` first if the checkpoint ships one.
    ///
    /// Both variants are the same `PhiForCausalLM`; they differ only in which
    /// `DynamicModel` arm they land in. Microsoft’s Phi-3 and Phi-4 Mini fuse
    /// q/k/v. Converted checkpoints may already store separate projections.
    pub(super) fn load_phi_variant(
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
}
