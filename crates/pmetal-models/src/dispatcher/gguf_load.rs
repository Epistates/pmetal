//! GGUF checkpoint loading (`DynamicModel::load_gguf`).

use std::collections::HashMap;
use std::path::Path;

use crate::architectures::*;
use crate::loader::{LoadPolicy, assign_weights};
use crate::weight_format::{GgufModelConfig, WeightLoader};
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

impl DynamicModel {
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
                let report =
                    crate::isq::apply_isq(&mut model, options.isq, options.isq_working_set_bytes)?;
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

        let (mut weights, quantized_tensors) = WeightLoader::load_gguf_with_quant_dtypes(path)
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
        if options.isq.is_active() {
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

        if options.moe_routing.is_active() {
            model.set_moe_routing_override(options.moe_routing)?;
        }
        if let Some(loop_cfg) = options.looped_depth {
            model.set_looped_depth(loop_cfg)?;
        }
        let _ = gguf_isq_applied;

        Ok(model)
    }
}
