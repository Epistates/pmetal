//! Full safetensors model loader (`DynamicModel::load_with_options`).

use std::path::Path;
use std::sync::Arc;

use crate::architectures::*;
use crate::loader::{
    Exemption, LoadPolicy, ParamSnapshot, Qwen3NextLoadOptions, load_encoder_weights,
    load_generic_weights_with, load_qwen3_next_weights_with_options, load_weights,
};
use crate::weight_format::WeightFormat;
use pmetal_runtime::compat::{Array, Exception};

use super::config::{
    config_value, gemma_text_key, has_omni_config, has_vision_config, parse_gemma_config,
    parse_mistral_config, resolve_architecture, unwrap_text_config,
};
use super::load_helpers::{
    eval_module_parameters_batched, load_checked, load_qwen_dense_or_vl,
    load_with_stacked_experts_filtered, load_with_stacked_experts_filtered_vl,
};
use super::{DynamicModel, DynamicModelLoadOptions, ModelArchitecture};

impl DynamicModel {
    /// Load a model from a directory with caller-controlled load behavior.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        options: DynamicModelLoadOptions,
    ) -> Result<Self, Exception> {
        Self::load_with_options_and_report(model_dir, options).map(|(model, _)| model)
    }

    /// Load a model from a directory, also returning the [`IsqReport`](crate::isq::IsqReport)
    /// when in-situ quantization (streaming or post-load) ran.
    pub fn load_with_options_and_report(
        model_dir: impl AsRef<Path>,
        options: DynamicModelLoadOptions,
    ) -> Result<(Self, Option<crate::isq::IsqReport>), Exception> {
        let model_dir = model_dir.as_ref();

        // GGUF checkpoints carry their config in metadata, not a config.json.
        // A `.gguf` file path, or a directory whose only weights are GGUF,
        // routes to the GGUF loader. `WeightFormat::detect` prefers safetensors
        // when both are present, so canonical HF dirs fall through unchanged.
        if matches!(WeightFormat::detect(model_dir), Some(WeightFormat::Gguf)) {
            let model = Self::load_gguf(model_dir, options)?;
            return Ok((model, None));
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
        let isq_working_set_bytes = options.isq_working_set_bytes;
        let isq_imatrix = options.isq_imatrix.clone();
        let mut streamed_isq_report: Option<crate::isq::IsqReport> = None;
        let mut model: Self = match arch {
            ModelArchitecture::Llama => simple_load!(
                LlamaConfig,
                LlamaForCausalLM::new_for_loading,
                &config_content,
                model_dir,
                Llama,
                options,
                streamed_isq_report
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
                // Optionally attach and load Llama 4 vision tower + multimodal projector.
                if let Ok(root) = config_value(&config_content)
                    && let Some(vc) = root.get("vision_config").filter(|v| v.is_object())
                {
                    let vcfg: crate::architectures::llama4_vision::Llama4VisionConfig =
                        serde_json::from_value(vc.clone())
                            .map_err(|e| Exception::custom(e.to_string()))?;
                    if let Ok((all_weights, _)) =
                        crate::loader::load_weights_keeping_packed(model_dir, None)
                        && all_weights
                            .keys()
                            .any(|k| k.contains("vision_model.patch_embedding.linear.weight"))
                    {
                        model.attach_vision(vcfg)?;
                        if let Some(ref mut vm) = model.vision_model {
                            vm.load_weights(&all_weights)?;
                        }
                        if let Some(ref mut proj) = model.multi_modal_projector {
                            proj.load_weights(&all_weights)?;
                        }
                    }
                }
                Ok(Self::Llama4(model))
            }
            ModelArchitecture::Qwen2 => {
                let filter_vl_or_omni =
                    has_vision_config(&config_content) || has_omni_config(&config_content);
                let effective = unwrap_text_config(&config_content)?;
                let config: Qwen2Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = Qwen2ForCausalLM::new_for_loading(config)?;
                let out_path = model.lm_head.as_ref().map(|_| "lm_head".to_string());
                streamed_isq_report = load_qwen_dense_or_vl(
                    arch,
                    &mut model,
                    model_dir,
                    &options,
                    filter_vl_or_omni,
                    out_path,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen2(model))
            }
            ModelArchitecture::Qwen3 => {
                let filter_vl_or_omni =
                    has_vision_config(&config_content) || has_omni_config(&config_content);
                let effective = unwrap_text_config(&config_content)?;
                let config: Qwen3Config =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let mut model = Qwen3ForCausalLM::new_for_loading(config)?;
                let out_path = model.lm_head.as_ref().map(|_| "lm_head".to_string());
                streamed_isq_report = load_qwen_dense_or_vl(
                    arch,
                    &mut model,
                    model_dir,
                    &options,
                    filter_vl_or_omni,
                    out_path,
                )?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Qwen3(model))
            }
            // The parameter tree is the checkpoint's layout with each layer's
            // experts stacked: a released checkpoint's expert-per-key tensors
            // and transformers 5's fused `gate_up_proj` are stacked at load,
            // an MLX conversion's `mlp.switch_mlp` is held as it is.
            ModelArchitecture::Qwen3MoE => {
                let has_vision = has_vision_config(&config_content);
                let filter_vl_or_omni = has_vision || has_omni_config(&config_content);
                let effective = unwrap_text_config(&config_content)?;
                let config: Qwen3MoEConfig =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let skip_routed_experts = options.prefer_expert_offload && config.num_experts > 0;
                let mut model = Qwen3MoE::new(config)?;
                let mut policy = ModelArchitecture::Qwen3MoE
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if filter_vl_or_omni {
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
                            "vision/audio/talker tower tensors are loaded separately",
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
                    filter_vl_or_omni,
                )?;
                // Optionally attach Qwen3.5 / Omni vision tower lazily post-strict load.
                if has_vision
                    && crate::architectures::qwen3_5_vision::has_vision_tower(model_dir)
                    && let Ok(tower) =
                        crate::architectures::qwen3_5_vision::Qwen3_5VisionModel::load(model_dir)
                {
                    model.attach_vision(tower);
                }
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
                let vision_cfg = config.vision_config.clone();
                let mut model = GemmaForCausalLM::new_for_loading(config)?;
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
                if let Some(vcfg) = vision_cfg {
                    let (vision_weights, _) =
                        crate::loader::load_weights_keeping_packed(model_dir, None)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                    let has_full_siglip = vision_weights.keys().any(|k| {
                        k.contains("vision_tower.vision_model.encoder.layers.0.")
                            || k.contains("vision_tower.encoder.layers.0.")
                    });
                    if has_full_siglip {
                        model.attach_vision(vcfg)?;
                        if let Some(ref mut tower) = model.vision_tower {
                            tower.load_weights(&vision_weights)?;
                        }
                        if let Some(ref mut proj) = model.multi_modal_projector {
                            proj.load_weights(&vision_weights)?;
                        }
                    }
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::Gemma(model))
            }
            ModelArchitecture::Mistral => {
                let config = parse_mistral_config(&config_content)?;
                let has_vision = config.vision_config.is_some();
                if !has_vision {
                    let mut model = MistralForCausalLM::new_for_loading(config)?;
                    let policy = ModelArchitecture::Mistral
                        .load_policy()
                        .keeping_quantized(options.keep_quantized);
                    if options.isq.is_active() && options.isq_imatrix.is_none() {
                        let out_path = model.lm_head.as_ref().map(|_| "lm_head".to_string());
                        streamed_isq_report = crate::loader::load_generic_weights_streaming_isq(
                            &mut model,
                            model_dir,
                            &policy,
                            options.isq,
                            options.isq_working_set_bytes,
                            out_path,
                        )
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    } else {
                        load_generic_weights_with(&mut model, model_dir, &policy)
                            .map_err(|e| Exception::custom(e.to_string()))?;
                    }
                    eval_module_parameters_batched(&model)?;
                    Ok(Self::Mistral(model))
                } else {
                    let vcfg = config.vision_config.clone();
                    let mut model = MistralForCausalLM::new_for_loading(config)?;
                    let mut policy = ModelArchitecture::Mistral
                        .load_policy()
                        .keeping_quantized(options.keep_quantized);
                    for pat in [
                        "vision_tower.*",
                        "model.vision_tower.*",
                        "multi_modal_projector.*",
                        "model.multi_modal_projector.*",
                    ] {
                        policy.unused_tensors.push(Exemption::new(
                            pat,
                            "Pixtral vision tower tensors are loaded separately",
                        ));
                    }
                    crate::loader::load_prepared(
                        &mut model,
                        model_dir,
                        &policy,
                        |weights, packed| {
                            packed.rename(|module| {
                                crate::architectures::pixtral_vision::sanitize_mistral3_key(
                                    &format!("{module}.weight"),
                                )
                                .and_then(|k| k.strip_suffix(".weight").map(str::to_owned))
                                .unwrap_or_else(|| module.to_string())
                            })?;
                            Ok(weights
                                .into_iter()
                                .filter_map(|(k, v)| {
                                    crate::architectures::pixtral_vision::sanitize_mistral3_key(&k)
                                        .map(|nk| (nk, v))
                                })
                                .collect())
                        },
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                    if let Some(vcfg) = vcfg
                        && let Ok((all_weights, _)) =
                            crate::loader::load_weights_keeping_packed(model_dir, None)
                        && all_weights
                            .keys()
                            .any(|k| k.contains("vision_tower.patch_conv.weight"))
                    {
                        model.attach_vision(vcfg)?;
                        if let Some(ref mut tower) = model.vision_tower {
                            tower.load_weights(&all_weights)?;
                        }
                        if let Some(ref mut proj) = model.multi_modal_projector {
                            proj.load_weights(&all_weights)?;
                        }
                    }
                    eval_module_parameters_batched(&model)?;
                    Ok(Self::Mistral(model))
                }
            }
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
                let has_vision = has_vision_config(&config_content);
                let mut policy = LoadPolicy::strict().keeping_quantized(options.keep_quantized);
                if has_vision {
                    for pat in [
                        "vision_tower.*",
                        "model.vision_tower.*",
                        "mm_projector.*",
                        "model.mm_projector.*",
                        "multi_modal_projector.*",
                        "model.multi_modal_projector.*",
                    ] {
                        policy.unused_tensors.push(Exemption::new(
                            pat,
                            "MoonViT vision tower and projector tensors are attached lazily post-load",
                        ));
                    }
                }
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
                if config.routing().method
                    != pmetal_native_models::deepseek_native::TopkMethod::NoauxTc
                {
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
                if has_vision {
                    crate::loader::load_prepared_filtered(
                        &mut model,
                        model_dir,
                        &policy,
                        &[],
                        |key| {
                            !(skip_routed_experts
                                && (key.contains(".mlp.experts.")
                                    || key.contains(".mlp.switch_mlp.")))
                        },
                        |weights, packed| {
                            packed.rename(|module| {
                                sanitize_deepseek_key(&format!("{module}.weight"))
                                    .and_then(|k| k.strip_suffix(".weight").map(str::to_owned))
                                    .unwrap_or_else(|| module.to_string())
                            })?;
                            let sanitized: std::collections::HashMap<String, Array> = weights
                                .into_iter()
                                .filter_map(|(k, v)| sanitize_deepseek_key(&k).map(|nk| (nk, v)))
                                .collect();
                            crate::loader::experts::stack_experts("deepseek", sanitized)
                                .map_err(|e| crate::loader::LoadError::SafeTensors(e.to_string()))
                        },
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                    if let Ok(root) = config_value(&config_content)
                        && let Some(vc) = root.get("vision_config").filter(|v| v.is_object())
                        && let Ok(mut vcfg) = serde_json::from_value::<
                            crate::architectures::moonvit_vision::MoonViTConfig,
                        >(vc.clone())
                    {
                        vcfg.text_hidden_size = model.config.hidden_size;
                        if let Ok((all_weights, _)) =
                            crate::loader::load_weights_keeping_packed(model_dir, None)
                            && all_weights
                                .keys()
                                .any(|k| k.contains("vision_tower.patch_embed.proj.weight"))
                        {
                            model.attach_vision(vcfg)?;
                            model.load_vision_weights(&all_weights)?;
                        }
                    }
                } else {
                    load_with_stacked_experts_filtered(
                        "deepseek",
                        &mut model,
                        model_dir,
                        &policy,
                        skip_routed_experts,
                    )?;
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::DeepSeek(model))
            }
            ModelArchitecture::Cohere => simple_load!(
                CohereConfig,
                CohereForCausalLM::new_for_loading,
                &config_content,
                model_dir,
                Cohere,
                options,
                streamed_isq_report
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
                options,
                streamed_isq_report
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
                // Lazily attach MiniMax-M3-VL vision tower, patch merger, and projector
                // when vision_config and matching checkpoint tensors are present.
                if let Some(vcfg) = model.model.config.vision_config.clone()
                    && let Ok((all_weights, _)) =
                        crate::loader::load_weights_keeping_packed(model_dir, None)
                    && all_weights
                        .keys()
                        .any(|k| k.contains("vision_tower.patch_embed.proj.weight"))
                {
                    let vision_weights =
                        crate::architectures::sanitize_minimax_m3_vision_weights(all_weights)?;
                    model.attach_vision(vcfg)?;
                    if let Some(ref mut tower) = model.vision_tower {
                        tower.load_weights(&vision_weights)?;
                    }
                    if let Some(ref mut merger) = model.patch_merger {
                        merger.load_weights(&vision_weights)?;
                    }
                    if let Some(ref mut proj) = model.mm_projector {
                        proj.load_weights(&vision_weights)?;
                    }
                }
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
            ModelArchitecture::DeepSeekV4 => {
                let config = DeepSeekV4Config::from_config_json(&config_content)?;
                let skip_routed_experts =
                    options.prefer_expert_offload && config.n_routed_experts.unwrap_or(0) > 0;
                let mut model = DeepSeekV4ForCausalLM::new_for_loading(config.clone())?;
                let mut policy = ModelArchitecture::DeepSeekV4
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if !config.use_mtp {
                    policy.unused_tensors.push(Exemption::new(
                        "mtp.*",
                        "multi-token-prediction head not enabled in config",
                    ));
                    for i in 0..config.num_nextn_predict_layers.max(0) {
                        policy.unused_tensors.push(Exemption::owned(
                            format!("model.layers.{}.*", config.num_hidden_layers + i),
                            "multi-token-prediction layer not enabled in config",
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
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |key| {
                        !(skip_routed_experts
                            && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
                    },
                    |weights, packed| {
                        packed.rename(|module| {
                            crate::architectures::deepseek_v4::canonicalize_deepseek_v4_key(module)
                        })?;
                        crate::architectures::deepseek_v4::sanitize_weights(weights)
                            .map_err(|e| crate::loader::LoadError::SafeTensors(e.to_string()))
                    },
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::DeepSeekV4(model))
            }
            ModelArchitecture::KimiLinear => {
                let config = KimiLinearConfig::from_config_json(&config_content)?;
                let has_vision = config.vision_config.is_some();
                let skip_routed_experts =
                    options.prefer_expert_offload && config.n_routed_experts.unwrap_or(0) > 0;
                let vision_cfg = config.vision_config.clone();
                let mut model = KimiLinearForCausalLM::new_for_loading(config)?;
                let mut policy = ModelArchitecture::KimiLinear
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if has_vision {
                    for pat in [
                        "vision_tower.*",
                        "model.vision_tower.*",
                        "mm_projector.*",
                        "model.mm_projector.*",
                        "multi_modal_projector.*",
                        "model.multi_modal_projector.*",
                    ] {
                        policy.unused_tensors.push(Exemption::new(
                            pat,
                            "MoonViT vision tower and projector tensors are attached lazily post-load",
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
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |key| {
                        !(skip_routed_experts
                            && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
                    },
                    |weights, packed| {
                        packed.rename(|module| {
                            sanitize_kimi_linear_key(&format!("{module}.weight"))
                                .and_then(|k| k.strip_suffix(".weight").map(str::to_owned))
                                .unwrap_or_else(|| module.to_string())
                        })?;
                        let sanitized: std::collections::HashMap<String, Array> = weights
                            .into_iter()
                            .filter_map(|(k, v)| sanitize_kimi_linear_key(&k).map(|nk| (nk, v)))
                            .collect();
                        crate::loader::experts::stack_experts("kimi_linear", sanitized)
                            .map_err(|e| crate::loader::LoadError::SafeTensors(e.to_string()))
                    },
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                if let Some(vcfg) = vision_cfg
                    && let Ok((all_weights, _)) =
                        crate::loader::load_weights_keeping_packed(model_dir, None)
                    && all_weights
                        .keys()
                        .any(|k| k.contains("vision_tower.patch_embed.proj.weight"))
                {
                    model.attach_vision(vcfg)?;
                    model.load_vision_weights(&all_weights)?;
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::KimiLinear(model))
            }
            ModelArchitecture::Mistral4 => {
                let config = Mistral4Config::from_config_json(&config_content)?;
                let has_vision = config.vision_config.is_some();
                let skip_routed_experts =
                    options.prefer_expert_offload && config.n_routed_experts.unwrap_or(0) > 0;
                let vision_cfg = config.vision_config.clone();
                let mut model = Mistral4ForCausalLM::new_for_loading(config)?;
                let mut policy = ModelArchitecture::Mistral4
                    .load_policy()
                    .keeping_quantized(options.keep_quantized);
                if has_vision {
                    for pat in [
                        "vision_tower.*",
                        "model.vision_tower.*",
                        "multi_modal_projector.*",
                        "model.multi_modal_projector.*",
                    ] {
                        policy.unused_tensors.push(Exemption::new(
                            pat,
                            "Pixtral vision tower tensors are attached lazily post-load",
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
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |key| {
                        !(skip_routed_experts
                            && (key.contains(".mlp.experts.") || key.contains(".mlp.switch_mlp.")))
                    },
                    |weights, packed| {
                        packed.rename(|module| {
                            sanitize_mistral4_key(&format!("{module}.weight"))
                                .and_then(|k| k.strip_suffix(".weight").map(str::to_owned))
                                .unwrap_or_else(|| module.to_string())
                        })?;
                        let sanitized: std::collections::HashMap<String, Array> = weights
                            .into_iter()
                            .filter_map(|(k, v)| sanitize_mistral4_key(&k).map(|nk| (nk, v)))
                            .collect();
                        crate::loader::experts::stack_experts("mistral4", sanitized)
                            .map_err(|e| crate::loader::LoadError::SafeTensors(e.to_string()))
                    },
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                if let Some(vcfg) = vision_cfg
                    && let Ok((all_weights, _)) =
                        crate::loader::load_weights_keeping_packed(model_dir, None)
                    && all_weights
                        .keys()
                        .any(|k| k.contains("vision_tower.patch_conv.weight"))
                {
                    model.attach_vision(vcfg)?;
                    model.load_vision_weights(&all_weights)?;
                }
                eval_module_parameters_batched(&model)?;
                Ok(Self::Mistral4(model))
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
                        pmetal_native_models::gemma4_native::normalize_checkpoint_key,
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
        let final_report = if let Some(report) = streamed_isq_report {
            if report.requested_mode.is_active() {
                tracing::info!(
                    requested = %report.requested_mode,
                    resolved = %report.resolved_mode,
                    quantized_layers = report.quantized_layers,
                    protected_layers = report.protected_layers,
                    skipped_layers = report.skipped_layers,
                    bytes_before = report.bytes_before,
                    bytes_after = report.bytes_after,
                    "Applied streaming in-situ quantization"
                );
            }
            Some(report)
        } else if isq.is_active() {
            let report = if let Some(ref im_path) = isq_imatrix {
                let im = pmetal_gguf::imatrix::IMatrix::load(im_path).map_err(|e| {
                    Exception::custom(format!("imatrix {}: {e}", im_path.display()))
                })?;
                let (report, fold_report) = crate::isq::apply_isq_with_awq(
                    &mut model,
                    isq,
                    isq_working_set_bytes,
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
                    "Applied AWQ-folded in-situ quantization"
                );
                report
            } else {
                let report = crate::isq::apply_isq(&mut model, isq, isq_working_set_bytes)?;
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
                report
            };
            Some(report)
        } else {
            None
        };
        Ok((model, final_report))
    }

    /// Load only a contiguous `layer_range` of decoder layers (plus optional
    /// embeddings and final norm/head) for pipeline-parallel stages.
    ///
    /// When `load_head` is true and the checkpoint ties word embeddings
    /// (`tie_word_embeddings = true`), embeddings are loaded automatically
    /// (`effective_load_embed = load_embed || (load_head && tied_embeddings)`)
    /// so [`apply_final_norm_and_head`](Self::apply_final_norm_and_head) works.
    pub fn load_layer_range(
        model_dir: impl AsRef<Path>,
        layer_range: std::ops::Range<usize>,
        load_embed: bool,
        load_head: bool,
        options: DynamicModelLoadOptions,
    ) -> Result<Self, Exception> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        if !config_path.exists() {
            return Err(Exception::custom(format!(
                "Config file not found: {:?}",
                config_path
            )));
        }
        let config_content =
            std::fs::read_to_string(&config_path).map_err(|e| Exception::custom(e.to_string()))?;
        let arch = resolve_architecture(&config_content)?;
        let effective = unwrap_text_config(&config_content)?;

        let keep_key =
            |key: &str, total_layers: usize, effective_load_embed: bool, load_head: bool| -> bool {
                let mut segs = key.split('.');
                while let Some(seg) = segs.next() {
                    if seg == "layers"
                        && let Some(next) = segs.next()
                        && let Ok(idx) = next.parse::<usize>()
                    {
                        return idx < total_layers && layer_range.contains(&idx);
                    }
                }
                if key.contains("embed_tokens.") {
                    return effective_load_embed;
                }
                if key.starts_with("lm_head.") {
                    return load_head;
                }
                if key == "model.norm.weight"
                    || key == "model.norm.bias"
                    || key == "norm.weight"
                    || key == "norm.bias"
                {
                    return load_head;
                }
                false
            };

        let build_policy = |base: LoadPolicy,
                            total_layers: usize,
                            effective_load_embed: bool,
                            load_head: bool|
         -> Result<LoadPolicy, Exception> {
            if layer_range.start > layer_range.end || layer_range.end > total_layers {
                return Err(Exception::custom(format!(
                    "load_layer_range: {:?} out of bounds for {}-layer {}",
                    layer_range, total_layers, arch
                )));
            }
            let mut policy = base.keeping_quantized(options.keep_quantized);
            for i in 0..total_layers {
                if !layer_range.contains(&i) {
                    policy.unloaded_params.push(Exemption::owned(
                        format!("model.layers.{i}.*"),
                        "decoder layer belongs to another pipeline stage",
                    ));
                }
            }
            if !effective_load_embed {
                policy.unloaded_params.push(Exemption::new(
                    "model.embed_tokens.*",
                    "token embeddings belong to another pipeline stage",
                ));
            }
            if !load_head {
                policy.unloaded_params.push(Exemption::new(
                    "model.norm.*",
                    "final norm belongs to the last pipeline stage",
                ));
                policy.unloaded_params.push(Exemption::new(
                    "lm_head.*",
                    "LM head belongs to the last pipeline stage",
                ));
            }
            Ok(policy)
        };

        macro_rules! load_stage {
            ($config_ty:ty, $new:expr, $variant:ident, $num_layers:expr, $tied:expr) => {{
                let config: $config_ty =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let total_layers = ($num_layers)(&config) as usize;
                let tied = ($tied)(&config);
                let effective_load_embed = load_embed || (load_head && tied);
                let policy = build_policy(
                    ModelArchitecture::$variant.load_policy(),
                    total_layers,
                    effective_load_embed,
                    load_head,
                )?;
                let mut model = ($new)(config)?;
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |k| keep_key(k, total_layers, effective_load_embed, load_head),
                    |w, _| Ok(w),
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::$variant(model))
            }};
        }

        match arch {
            ModelArchitecture::Llama => load_stage!(
                LlamaConfig,
                LlamaForCausalLM::new_for_loading,
                Llama,
                |c: &LlamaConfig| c.num_hidden_layers,
                |c: &LlamaConfig| c.tie_word_embeddings
            ),
            ModelArchitecture::Mistral => load_stage!(
                MistralConfig,
                MistralForCausalLM::new_for_loading,
                Mistral,
                |c: &MistralConfig| c.num_hidden_layers,
                |c: &MistralConfig| c.tie_word_embeddings
            ),
            ModelArchitecture::Qwen2 => load_stage!(
                Qwen2Config,
                Qwen2ForCausalLM::new_for_loading,
                Qwen2,
                |c: &Qwen2Config| c.num_hidden_layers,
                |c: &Qwen2Config| c.tie_word_embeddings
            ),
            ModelArchitecture::Qwen3 => load_stage!(
                Qwen3Config,
                Qwen3ForCausalLM::new_for_loading,
                Qwen3,
                |c: &Qwen3Config| c.num_hidden_layers,
                |c: &Qwen3Config| c.tie_word_embeddings
            ),
            ModelArchitecture::Cohere => load_stage!(
                CohereConfig,
                CohereForCausalLM::new_for_loading,
                Cohere,
                |c: &CohereConfig| c.num_hidden_layers,
                |c: &CohereConfig| c.tie_word_embeddings
            ),
            ModelArchitecture::Granite => {
                let config = GraniteConfig::from_config_json(&effective)?;
                if config.has_mamba_layers() {
                    return Err(Exception::custom(
                        "load_layer_range does not support Mamba-hybrid Granite configs",
                    ));
                }
                let total_layers = config.num_hidden_layers as usize;
                let effective_load_embed = load_embed || (load_head && config.tie_word_embeddings);
                let policy = build_policy(
                    ModelArchitecture::Granite.load_policy(),
                    total_layers,
                    effective_load_embed,
                    load_head,
                )?;
                let mut model = GraniteForCausalLM::new_for_loading(config)?;
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |k| keep_key(k, total_layers, effective_load_embed, load_head),
                    |w, _| Ok(w),
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Granite(model))
            }
            ModelArchitecture::Gemma => {
                let config = parse_gemma_config(&config_content)?;
                let total_layers = config.num_hidden_layers as usize;
                // Gemma always ties its LM head to embed_tokens.
                let effective_load_embed = load_embed || load_head;
                let mut model = GemmaForCausalLM::new_for_loading(config)?;
                let layer_kind = if model.model.layers.gemma1.is_some() {
                    "gemma1"
                } else {
                    "gemma2"
                };
                let mut policy = build_policy(
                    LoadPolicy::strict(),
                    total_layers,
                    effective_load_embed,
                    load_head,
                )?;
                for i in 0..total_layers {
                    if !layer_range.contains(&i) {
                        policy.unloaded_params.push(Exemption::owned(
                            format!("model.layers.{layer_kind}.{i}.*"),
                            "decoder layer belongs to another pipeline stage",
                        ));
                    }
                }
                let (weights, packed) =
                    crate::loader::load_weights_keeping_packed_filtered(model_dir, None, |k| {
                        keep_key(k, total_layers, effective_load_embed, load_head)
                    })
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let weights_effective: std::collections::HashMap<String, Array> = weights
                    .into_iter()
                    .chain(packed.words())
                    .filter_map(|(k, v)| Some((gemma_text_key(&k)?, v)))
                    .collect();
                load_checked(&mut model, model_dir, &policy, |model| {
                    crate::loader::load_gemma_weights(model, &weights_effective)
                        .map_err(|e| Exception::custom(e.to_string()))
                })?;
                eval_module_parameters_batched(&model)?;
                Ok(Self::Gemma(model))
            }
            ModelArchitecture::Phi | ModelArchitecture::Phi4 => {
                let config: PhiConfig =
                    json5::from_str(&effective).map_err(|e| Exception::custom(e.to_string()))?;
                let total_layers = config.num_hidden_layers as usize;
                let effective_load_embed = load_embed || (load_head && config.tie_word_embeddings);
                let policy = build_policy(
                    LoadPolicy::strict(),
                    total_layers,
                    effective_load_embed,
                    load_head,
                )?;
                let mut model = PhiForCausalLM::new_for_loading(config.clone())?;
                crate::loader::load_prepared_filtered(
                    &mut model,
                    model_dir,
                    &policy,
                    &[],
                    |k| keep_key(k, total_layers, effective_load_embed, load_head),
                    |mut weights, _| {
                        crate::loader::split_phi_fused_qkv(&mut weights, &config);
                        Ok(weights)
                    },
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                eval_module_parameters_batched(&model)?;
                Ok(if arch == ModelArchitecture::Phi4 {
                    Self::Phi4(model)
                } else {
                    Self::Phi(model)
                })
            }
            other => Err(Exception::custom(format!(
                "load_layer_range is not implemented for {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random, transforms};
    use safetensors::tensor::{TensorView, serialize_to_file};

    #[test]
    fn load_with_options_and_report_applies_awq_imatrix_fold_and_isq() {
        let dir = tempfile::tempdir().unwrap();
        let config = LlamaConfig {
            model_type: "llama".to_string(),
            vocab_size: 64,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            head_dim: Some(16),
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: false,
        };
        let config_json = serde_json::to_string_pretty(&config).unwrap();
        std::fs::write(dir.path().join("config.json"), config_json).unwrap();

        let mut model = LlamaForCausalLM::new(config).unwrap();
        random::seed(23);
        for (name, param) in model.flatten_params_mut() {
            if name.ends_with("norm.weight") {
                *param = pmetal_runtime::compat::ops::ones(param.shape(), Dtype::Float32);
            } else {
                *param = random::uniform_range(-0.2, 0.2, param.shape(), Dtype::Float32);
            }
        }
        let params = model.flatten_params();
        transforms::eval(params.values()).unwrap();

        let mut raw_bytes: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for (name, arr) in &params {
            let f32_arr = arr.as_dtype(Dtype::Float32.as_i32());
            transforms::eval([&f32_arr]).unwrap();
            let shape: Vec<usize> = f32_arr.shape().iter().map(|&d| d as usize).collect();
            let bytes: Vec<u8> = f32_arr
                .as_slice::<f32>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            raw_bytes.insert(name.to_string(), (shape, bytes));
        }
        let views: BTreeMap<&str, TensorView<'_>> = raw_bytes
            .iter()
            .map(|(k, (shape, bytes))| {
                (
                    k.as_str(),
                    TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        serialize_to_file(views, None, &dir.path().join("model.safetensors")).unwrap();

        let mut im = pmetal_gguf::imatrix::IMatrix::new();
        let vals: Vec<f32> = (0..64)
            .map(|j| if j % 8 == 0 { 256.0 } else { 0.25 })
            .collect();
        for key in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
        ] {
            im.data.insert(key.to_string(), vals.clone());
            im.ncalls.insert(key.to_string(), 1);
        }
        let im_path = dir.path().join("imatrix.dat");
        im.save(&im_path).unwrap();

        let opts = DynamicModelLoadOptions {
            keep_quantized: false,
            isq: crate::isq::IsqMode::Q4,
            ..Default::default()
        }
        .with_isq_imatrix(&im_path);

        let (loaded, report) =
            DynamicModel::load_with_options_and_report(dir.path(), opts).unwrap();
        let report = report.expect("ISQ report");
        assert_eq!(report.quantized_layers, 14);
        assert_eq!(report.resolved_mode, crate::isq::IsqMode::Q4);

        let loaded_params = loaded.flatten_params();
        let input_norm = loaded_params
            .get("model.layers.0.input_layernorm.weight")
            .expect("input_layernorm.weight");
        let post_norm = loaded_params
            .get("model.layers.0.post_attention_layernorm.weight")
            .expect("post_attention_layernorm.weight");
        transforms::eval([input_norm, post_norm]).unwrap();
        let input_changed = input_norm
            .as_dtype(Dtype::Float32.as_i32())
            .as_slice::<f32>()
            .iter()
            .any(|&w| (w - 1.0).abs() > 1e-3);
        let post_changed = post_norm
            .as_dtype(Dtype::Float32.as_i32())
            .as_slice::<f32>()
            .iter()
            .any(|&w| (w - 1.0).abs() > 1e-3);
        assert!(
            input_changed || post_changed,
            "expected AWQ norm-folding to scale layer 0 RMSNorm weights away from 1.0"
        );
    }
}
