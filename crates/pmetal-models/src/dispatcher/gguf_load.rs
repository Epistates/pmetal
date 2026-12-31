//! GGUF checkpoint loading (`DynamicModel::load_gguf`).

use std::collections::HashMap;
use std::path::Path;

use crate::architectures::*;
use crate::loader::{LoadPolicy, assign_weights};
use crate::weight_format::{GgufModelConfig, GgufPackedTensor, WeightLoader};
use pmetal_runtime::compat::{Array, Exception, ModuleParameters, VisitLinears};

use super::load_helpers::{eval_module_parameters_batched, load_checked};
use super::{DynamicModel, DynamicModelLoadOptions, ModelArchitecture};

fn quantized_gguf_dtype(
    proj_path: &str,
    quantized_tensors: &HashMap<String, pmetal_gguf::GgmlType>,
) -> Option<pmetal_gguf::GgmlType> {
    if let Some(&dt) = quantized_tensors.get(&format!("{proj_path}.weight")) {
        return Some(dt);
    }
    if let Some(prefix) = proj_path
        .strip_suffix(".q_proj")
        .or_else(|| proj_path.strip_suffix(".k_proj"))
        .or_else(|| proj_path.strip_suffix(".v_proj"))
        && let Some(&dt) = quantized_tensors.get(&format!("{prefix}.qkv_proj.weight"))
    {
        return Some(dt);
    }
    if let Some(prefix) = proj_path
        .strip_suffix(".gate_proj")
        .or_else(|| proj_path.strip_suffix(".up_proj"))
        && let Some(&dt) = quantized_tensors.get(&format!("{prefix}.gate_up_proj.weight"))
    {
        return Some(dt);
    }
    None
}

/// Normalize llama.cpp `general.architecture` strings into canonical PMetal
/// `model_type` identifiers before calling [`ModelArchitecture::resolve`].
pub fn resolve_gguf_architecture(
    raw_arch: &str,
) -> Result<ModelArchitecture, crate::UnsupportedModel> {
    let lowered = raw_arch.trim().to_ascii_lowercase();
    let normalized = match lowered.as_str() {
        "qwen35" | "qwen3_5" | "qwen35moe" | "qwen3_5_moe" => "qwen3_next",
        "lfm2moe" | "lfm2_moe" => "lfm2_moe",
        "lfm2" => "lfm2",
        "lfm3" => "lfm3",
        "nemotron_h" | "nemotron_h_moe" | "nemotronh" => "nemotron_h",
        "granite" | "granitemoe" | "granitehybrid" | "granitemoehybrid" => "granite",
        "command-r" | "command_r" | "cohere" | "cohere2" => "cohere",
        "llama4" => "llama4",
        "kimi-linear" | "kimi_linear" | "kimi_k3" => "kimi_linear",
        "minimax-m3" | "minimax_m3" => "minimax_m3",
        "gemma2" => "gemma2",
        "gemma3" => "gemma3",
        other => other,
    };
    ModelArchitecture::resolve(normalized, &[])
}

impl DynamicModel {
    /// Load a model from a GGUF checkpoint (file path or directory).
    ///
    /// Routes dense, hybrid, and MoE families including `llama`, `qwen2`,
    /// `qwen3`, `qwen3_5` / `qwen3_next`, `qwen3_moe`, `qwen4_exp`, `mistral`,
    /// `phi` / `phi4`, `gemma` / `gemma2` / `gemma3` / `gemma4`, `mixtral`,
    /// `olmoe`, `glm4_moe`, `deepseek`, `lfm3`, `lfm2` / `lfm2_moe`,
    /// `nemotron_h`, `granite`, `cohere`, `llama4`, `kimi_linear`, and
    /// `minimax_m3`.
    pub fn load_gguf(
        path: impl AsRef<Path>,
        options: DynamicModelLoadOptions,
    ) -> Result<Self, Exception> {
        let (model, packed) = Self::load_gguf_with_packed(path, options)?;
        if !packed.is_empty() {
            tracing::warn!(
                count = packed.len(),
                "GGUF checkpoint contained raw packed tensors (Mxfp4/Nvfp4/Tq*/Q1_0) preserved \
                 without BF16 downcast; call `DynamicModel::load_gguf_with_packed` to retain them \
                 for native gguf_quant Metal kernels"
            );
        }
        Ok(model)
    }

    /// Load a GGUF checkpoint while returning any verbatim [`GgufPackedTensor`]
    /// buffers (`Mxfp4`, `Nvfp4`, `Tq1_0`, `Tq2_0`, `Q1_0`, tile-repacked)
    /// without silently downcasting them to BF16.
    pub fn load_gguf_with_packed(
        path: impl AsRef<Path>,
        options: DynamicModelLoadOptions,
    ) -> Result<(Self, HashMap<String, GgufPackedTensor>), Exception> {
        let path = path.as_ref();
        if let Ok(pmetal_gguf::GgufPathResolution::Found(gguf_path)) =
            pmetal_gguf::resolve_gguf_path(path)
            && let Ok(content) = pmetal_gguf::GgufContent::from_file(&gguf_path)
            && let Some(arch_name) = content.architecture()
            && matches!(
                resolve_gguf_architecture(arch_name),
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
                let report = if let Some(ref im_path) = options.isq_imatrix {
                    let im = pmetal_gguf::imatrix::IMatrix::load(im_path).map_err(|e| {
                        Exception::custom(format!("imatrix {}: {e}", im_path.display()))
                    })?;
                    let (report, fold_report) = crate::isq::apply_isq_with_awq(
                        &mut model,
                        options.isq,
                        options.isq_working_set_bytes,
                        Some(&im),
                        None,
                        None,
                    )?;
                    tracing::info!(?fold_report, "Applied AWQ norm-folding before GGUF ISQ");
                    report
                } else {
                    crate::isq::apply_isq(&mut model, options.isq, options.isq_working_set_bytes)?
                };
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
            return Ok((model, HashMap::new()));
        }

        let gguf_config = GgufModelConfig::from_path(path)
            .map_err(|e| Exception::custom(format!("GGUF config: {e}")))?;
        let mut arch = resolve_gguf_architecture(&gguf_config.architecture)
            .map_err(|e| Exception::custom(format!("GGUF architecture: {e}")))?;
        // llama.cpp exports Mixtral under `general.architecture = "llama"` with `llama.expert_count > 0`.
        if arch == ModelArchitecture::Llama && gguf_config.num_experts.unwrap_or(0) > 0 {
            arch = ModelArchitecture::Mixtral;
        }

        let loaded = WeightLoader::load_gguf_with_packed_tensors(path)
            .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
        let (mut weights, packed_tensors, quantized_tensors) =
            (loaded.weights, loaded.packed, loaded.quantized_dtypes);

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
                let policy = ModelArchitecture::Gemma4.load_policy();
                load_checked(&mut model, path, &policy, |model| {
                    crate::architectures::gemma4::load_gemma4_weights(model, &weights)
                        .map_err(|e| Exception::custom(e.to_string()))
                })?;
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
            ModelArchitecture::Lfm3 => {
                let mut config = gguf_config.to_lfm3_config();
                config.tie_word_embeddings = tied;
                config.use_sandwich_norm = weights
                    .keys()
                    .any(|k| k.ends_with(".post_operator_norm.weight"));
                let weights =
                    crate::architectures::lfm3::prepare_lfm3_weights(weights, config.conv_l_cache);
                let mut model = Lfm3ForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Lfm3(model)
            }
            ModelArchitecture::Lfm2 | ModelArchitecture::Lfm2Moe => {
                let mut config = gguf_config.to_lfm2_moe_config();
                config.tie_word_embeddings = tied;
                let mut model = Lfm2MoeForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                if arch == ModelArchitecture::Lfm2 {
                    Self::Lfm2(model)
                } else {
                    Self::Lfm2Moe(model)
                }
            }
            ModelArchitecture::NemotronH => {
                let mut config = gguf_config.to_nemotron_h_config();
                config.tie_word_embeddings = tied;
                let mut model = NemotronHForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::NemotronH(model)
            }
            ModelArchitecture::Granite => {
                let mut config = gguf_config.to_granite_config();
                config.tie_word_embeddings = tied;
                let mut model = GraniteForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Granite(model)
            }
            ModelArchitecture::Cohere => {
                let mut config = gguf_config.to_cohere_config();
                config.tie_word_embeddings = tied;
                let mut model = CohereForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Cohere(model)
            }
            ModelArchitecture::Llama4 => {
                let mut config = gguf_config.to_llama4_config();
                config.tie_word_embeddings = tied;
                let mut model = Llama4ForCausalLM::new(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::Llama4(model)
            }
            ModelArchitecture::KimiLinear => {
                let mut config = gguf_config
                    .to_kimi_linear_config()
                    .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
                config.tie_word_embeddings = tied;
                let mut model = KimiLinearForCausalLM::new_for_loading(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::KimiLinear(model)
            }
            ModelArchitecture::MiniMaxM3 => {
                let mut config = gguf_config
                    .to_minimax_m3_config()
                    .map_err(|e| Exception::custom(format!("GGUF: {e}")))?;
                config.tie_word_embeddings = tied;
                let mut model = MiniMaxM3ForCausalLM::new_for_loading(config)?;
                assign_weights(&mut model, weights, &policy)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Self::MiniMaxM3(model)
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
                {
                    return;
                }
                let weight_key = format!("{proj_path}.weight");
                // Leave raw packed tensors (Mxfp4/Nvfp4/Tq*/Q1_0) untouched so
                // they are never silently downcast or re-quantized to BF16/affine.
                if packed_tensors.contains_key(&weight_key) {
                    return;
                }
                let Some(gguf_dtype) = quantized_gguf_dtype(proj_path, &quantized_tensors) else {
                    return;
                };
                let Some(params) =
                    WeightLoader::gguf_to_mlx_quant_params(gguf_dtype, linear.shape().1)
                else {
                    return;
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

        // Stream ISQ per-tensor/expert immediately when requested so dense
        // GGUF intermediates are quantized and released before final eval.
        let mut gguf_isq_applied = false;
        if options.isq.is_active() && options.isq_imatrix.is_none() {
            let output_path = model.output_projection_path();
            let est_bytes = crate::isq::estimate_model_weight_bytes(&mut model);
            let mut max_layer: Option<usize> = None;
            model.visit_linears_mut("", &mut |proj_path, _| {
                let mut segs = proj_path.split('.');
                while let Some(seg) = segs.next() {
                    if matches!(seg, "layers" | "blocks" | "h")
                        && let Some(next) = segs.next()
                        && let Ok(idx) = next.parse::<usize>()
                    {
                        max_layer = Some(max_layer.map_or(idx, |cur| cur.max(idx)));
                    }
                }
            });
            let num_layers = max_layer.map_or(0, |idx| idx.saturating_add(1));
            let mut quantizer = crate::isq::StreamingIsqQuantizer::new(
                options.isq,
                num_layers,
                est_bytes,
                options.isq_working_set_bytes,
                output_path,
            );
            if quantizer.resolved_mode().is_active() {
                let mut quant_err: Option<Exception> = None;
                model.visit_linears_mut("", &mut |proj_path, linear| {
                    if quant_err.is_some() {
                        return;
                    }
                    if let Err(e) = quantizer.quantize_linear_in_place(proj_path, linear) {
                        quant_err = Some(e);
                    }
                });
                if quant_err.is_none() {
                    model.visit_experts_mut("", 1, &mut |expert_path, _, expert| {
                        if quant_err.is_some() {
                            return;
                        }
                        if let Err(e) = quantizer.quantize_expert_in_place(expert_path, expert) {
                            quant_err = Some(e);
                        }
                    });
                }
                if let Some(err) = quant_err {
                    return Err(err);
                }
                pmetal_runtime::inline_array::clear_cache();
            }
            let report = quantizer.into_report();
            tracing::info!(
                requested = %report.requested_mode,
                resolved = %report.resolved_mode,
                quantized_layers = report.quantized_layers,
                protected_layers = report.protected_layers,
                skipped_layers = report.skipped_layers,
                bytes_before = report.bytes_before,
                bytes_after = report.bytes_after,
                "Applied streaming GGUF in-situ quantization"
            );
            gguf_isq_applied = true;
        }

        // Materialize parameters in bounded batches for every architecture
        // (including arms that did not call `eval_module_parameters_batched`
        // inside the match above) to avoid leaving huge lazy load graphs live.
        eval_module_parameters_batched(&model)?;

        if options.isq.is_active()
            && !gguf_isq_applied
            && let Some(ref im_path) = options.isq_imatrix
        {
            let im = pmetal_gguf::imatrix::IMatrix::load(im_path)
                .map_err(|e| Exception::custom(format!("imatrix {}: {e}", im_path.display())))?;
            let (report, fold_report) = crate::isq::apply_isq_with_awq(
                &mut model,
                options.isq,
                options.isq_working_set_bytes,
                Some(&im),
                None,
                None,
            )?;
            tracing::info!(
                requested = %report.requested_mode,
                resolved = %report.resolved_mode,
                quantized_layers = report.quantized_layers,
                protected_layers = report.protected_layers,
                skipped_layers = report.skipped_layers,
                bytes_before = report.bytes_before,
                bytes_after = report.bytes_after,
                ?fold_report,
                "Applied AWQ-folded GGUF in-situ quantization"
            );
            eval_module_parameters_batched(&model)?;
        }

        if options.moe_routing.is_active() {
            model.set_moe_routing_override(options.moe_routing)?;
        }
        if let Some(loop_cfg) = options.looped_depth {
            model.set_looped_depth(loop_cfg)?;
        }
        let _ = gguf_isq_applied;

        Ok((model, packed_tensors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_gguf_architecture_routes_all_expanded_families() {
        let cases = [
            ("qwen3_5", ModelArchitecture::Qwen3Next),
            ("qwen35", ModelArchitecture::Qwen3Next),
            ("qwen35moe", ModelArchitecture::Qwen3Next),
            ("lfm3", ModelArchitecture::Lfm3),
            ("lfm2", ModelArchitecture::Lfm2),
            ("lfm2_moe", ModelArchitecture::Lfm2Moe),
            ("lfm2moe", ModelArchitecture::Lfm2Moe),
            ("gemma2", ModelArchitecture::Gemma),
            ("gemma3", ModelArchitecture::Gemma),
            ("nemotron_h", ModelArchitecture::NemotronH),
            ("nemotron_h_moe", ModelArchitecture::NemotronH),
            ("granite", ModelArchitecture::Granite),
            ("granitehybrid", ModelArchitecture::Granite),
            ("cohere", ModelArchitecture::Cohere),
            ("command-r", ModelArchitecture::Cohere),
            ("llama4", ModelArchitecture::Llama4),
            ("kimi_linear", ModelArchitecture::KimiLinear),
            ("minimax_m3", ModelArchitecture::MiniMaxM3),
        ];
        for (raw, expected) in cases {
            assert_eq!(
                resolve_gguf_architecture(raw).unwrap(),
                expected,
                "raw={raw}"
            );
        }
    }
}
