use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::config::Gemma4Config;
use super::forward::experts_from_fused;
use super::weights::{
    AttentionKv, LayerWeights, MoeWeights, NativeWeights, PerLayerGateWeights, PerLayerInputWeights,
};
use crate::{InlineArray, RuntimeError, RuntimeResult};
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::disk_embedding::{
    DEFAULT_PLE_OFFLOAD_LIMIT_BYTES, DiskEmbeddingTable, PleOffloadMode,
};
use pmetal_runtime::inline_array as bridge;
use pmetal_runtime::native_weight::{
    EmbeddingWeight, LayerWeight, QuantParams, detect_model_dtype,
};

/// Options controlling Gemma 4 native model loading.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gemma4NativeLoadOptions {
    /// Optional donor checkpoint directory supplying higher-precision or BF16
    /// Per-Layer Embedding (PLE) weights (`embed_tokens_per_layer` and PLE
    /// projections/norms when present).
    pub ple_model_dir: Option<PathBuf>,
    /// Policy for streaming `embed_tokens_per_layer` rows from SSD/NVMe.
    pub ple_offload: PleOffloadMode,
}

impl Gemma4NativeLoadOptions {
    /// Create default load options (`ple_model_dir = None`, `ple_offload = Auto`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Override Per-Layer Embedding (PLE) weights from `dir`.
    pub fn with_ple_model_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.ple_model_dir = Some(dir.into());
        self
    }

    /// Set the PLE SSD/NVMe offload policy (`Auto`, `On`, or `Off`).
    pub fn with_ple_offload(mut self, mode: PleOffloadMode) -> Self {
        self.ple_offload = mode;
        self
    }
}

fn params_for_tensors_in(
    q: &Option<pmetal_runtime::native_weight::MlxQuantization>,
    module: &str,
    scales: &Option<InlineArray>,
    biases: &Option<InlineArray>,
) -> RuntimeResult<QuantParams> {
    let params = q
        .as_ref()
        .and_then(|q| q.params_for(module).or_else(|| q.default_params()))
        .unwrap_or_else(|| QuantParams::defaults_for(pmetal_runtime::QuantizedMode::Affine));
    if scales.is_some() {
        params
            .for_tensors(module, biases.is_some())
            .map_err(|e| RuntimeError::Config(format!("Gemma 4 native: {e}")))
    } else {
        Ok(params)
    }
}

fn take_proj_with(
    map: &mut std::collections::HashMap<String, InlineArray>,
    modelopt: &mut std::collections::HashMap<String, LayerWeight>,
    quantization: &Option<pmetal_runtime::native_weight::MlxQuantization>,
    module: &str,
) -> RuntimeResult<LayerWeight> {
    if let Some(weight) = modelopt.remove(module) {
        return Ok(weight);
    }
    let weight = map.remove(&format!("{module}.weight")).ok_or_else(|| {
        RuntimeError::Config(format!("Gemma 4 native: missing weight {module}.weight"))
    })?;
    let scales = map.remove(&format!("{module}.scales"));
    let biases = map.remove(&format!("{module}.biases"));
    let params = params_for_tensors_in(quantization, module, &scales, &biases)?;
    Ok(LayerWeight::new(weight, scales, biases, params))
}

#[allow(clippy::too_many_arguments)]
fn take_ple_proj_with(
    map: &mut std::collections::HashMap<String, InlineArray>,
    ple_map: &mut std::collections::HashMap<String, InlineArray>,
    modelopt: &mut std::collections::HashMap<String, LayerWeight>,
    ple_modelopt: &mut std::collections::HashMap<String, LayerWeight>,
    quantization: &Option<pmetal_runtime::native_weight::MlxQuantization>,
    ple_quantization: &Option<pmetal_runtime::native_weight::MlxQuantization>,
    module: &str,
) -> RuntimeResult<LayerWeight> {
    if let Some(weight) = ple_modelopt.remove(module) {
        let _ = modelopt.remove(module);
        map.remove(&format!("{module}.weight"));
        map.remove(&format!("{module}.scales"));
        map.remove(&format!("{module}.biases"));
        return Ok(weight);
    }
    if let Some(weight) = ple_map.remove(&format!("{module}.weight")) {
        let scales = ple_map.remove(&format!("{module}.scales"));
        let biases = ple_map.remove(&format!("{module}.biases"));
        let params = params_for_tensors_in(ple_quantization, module, &scales, &biases)?;
        let _ = modelopt.remove(module);
        map.remove(&format!("{module}.weight"));
        map.remove(&format!("{module}.scales"));
        map.remove(&format!("{module}.biases"));
        return Ok(LayerWeight::new(weight, scales, biases, params));
    }
    take_proj_with(map, modelopt, quantization, module)
}

fn take_ple_norm_with(
    map: &mut std::collections::HashMap<String, InlineArray>,
    ple_map: &mut std::collections::HashMap<String, InlineArray>,
    key: &str,
) -> RuntimeResult<InlineArray> {
    if let Some(donor) = ple_map.remove(key) {
        map.remove(key);
        return Ok(donor);
    }
    map.remove(key)
        .ok_or_else(|| RuntimeError::Config(format!("Gemma 4 native: missing weight {key}")))
}

fn is_gemma4_ple_key(key: &str) -> bool {
    key.starts_with("model.embed_tokens_per_layer.")
        || key.starts_with("model.per_layer_model_projection.")
        || key.starts_with("model.per_layer_projection_norm.")
        || key.contains(".per_layer_input_gate.")
        || key.contains(".per_layer_projection.")
        || key.contains(".post_per_layer_input_norm.")
}

/// Normalise a Gemma 4 checkpoint key onto the bare `model.*` text-tower
/// layout, returning `None` for vision / audio entries the text tower never
/// reads.
///
/// Three layouts ship in the wild:
///
/// * `model.*` — text-only export (`gemma4_text`).
/// * `model.language_model.*` — transformers multimodal export, e.g.
///   `google/gemma-4-31B-it`, with the towers under `model.vision_tower.*`.
/// * `language_model.model.*` — unified export (`gemma4_unified`), e.g.
///   `mlx-community/gemma-4-12B-it-bf16`, where the towers sit *beside* the
///   text backbone as `vision_embedder.*`, `embed_vision.*`, `embed_audio.*`
///   rather than under a shared `model.` root.
///
/// Shared with `pmetal_models::architectures::gemma4::load_gemma4_weights` so
/// the two loaders cannot drift on which checkpoints they accept.
pub fn normalize_checkpoint_key(key: &str) -> Option<String> {
    const NON_TEXT_TOWER: [&str; 6] = [
        "embed_vision",
        "embed_audio",
        "vision_tower",
        "vision_embedder",
        "audio_tower",
        "multi_modal_projector",
    ];

    let stripped = key
        .strip_prefix("model.language_model.")
        .map(|rest| format!("model.{rest}"))
        .or_else(|| key.strip_prefix("language_model.").map(str::to_string))
        .unwrap_or_else(|| key.to_string());

    if NON_TEXT_TOWER.iter().any(|tower| stripped.contains(tower)) {
        return None;
    }
    Some(stripped)
}

/// Load a Gemma 4 checkpoint into [`NativeWeights`]. Dense linears are
/// pre-transposed at load time so the per-step matmuls are contiguous.
pub fn load_model(
    model_dir: &std::path::Path,
    config: &Gemma4Config,
) -> RuntimeResult<NativeWeights> {
    load_model_with_options(model_dir, config, &Gemma4NativeLoadOptions::default())
}

/// Load a Gemma 4 checkpoint into [`NativeWeights`] with explicit PLE donor
/// override and SSD/NVMe offload options.
pub fn load_model_with_options(
    model_dir: &Path,
    config: &Gemma4Config,
    options: &Gemma4NativeLoadOptions,
) -> RuntimeResult<NativeWeights> {
    let ple_dir = options.ple_model_dir.as_deref().unwrap_or(model_dir);
    let ple_embed_candidates = [
        "model.embed_tokens_per_layer".to_string(),
        "model.language_model.embed_tokens_per_layer".to_string(),
        "language_model.model.embed_tokens_per_layer".to_string(),
    ];
    let stream_ple_from_disk = if config.uses_per_layer_inputs() {
        match options.ple_offload {
            PleOffloadMode::On => true,
            PleOffloadMode::Off | PleOffloadMode::Disable => false,
            PleOffloadMode::Auto => {
                DiskEmbeddingTable::estimate_safetensors_single_bytes(
                    ple_dir,
                    &ple_embed_candidates,
                )?
                .unwrap_or(0)
                    > DEFAULT_PLE_OFFLOAD_LIMIT_BYTES
            }
            _ => false,
        }
    } else {
        false
    };
    let drop_base_ple_embed = stream_ple_from_disk || options.ple_model_dir.is_some();

    // Shards come from the index rather than a directory glob. A glob picks up
    // whatever else ends in `.safetensors`, and on a non-APFS volume that
    // includes the `._model-0000N-of-…` AppleDouble sidecars macOS writes
    // beside every file, which fail with "Invalid json header length".
    let mut shard_files = pmetal_runtime::native_loader::discover_safetensors_shards(model_dir)?;
    shard_files.sort();

    // Collect every `(key, array)` pair across shards, normalised onto the
    // bare `model.*` text-tower layout so text-only, multimodal and unified
    // checkpoints all load through the same key set.
    let mut raw: std::collections::HashMap<String, InlineArray> = std::collections::HashMap::new();
    for shard in &shard_files {
        let shard_str = shard.to_str().ok_or_else(|| {
            RuntimeError::Config(format!("shard path is not valid UTF-8: {shard:?}"))
        })?;
        let Some(pairs) = bridge::load_safetensors_shard(shard_str) else {
            return Err(RuntimeError::Config(format!(
                "failed to load safetensors shard {shard_str}"
            )));
        };
        for (key, arr) in pairs {
            let Some(stripped) = normalize_checkpoint_key(&key) else {
                continue;
            };
            if drop_base_ple_embed && stripped.starts_with("model.embed_tokens_per_layer.") {
                continue;
            }
            // Two layouts normalising onto one key would resolve silently in
            // whatever order the shards happened to be read.
            if raw.insert(stripped.clone(), arr).is_some() {
                return Err(RuntimeError::Config(format!(
                    "Gemma 4 native: two checkpoint keys both normalise to {stripped}"
                )));
            }
        }
    }

    // Load donor PLE tensors when `--ple-model` is specified.
    let mut ple_raw: std::collections::HashMap<String, InlineArray> =
        std::collections::HashMap::new();
    let ple_quantization = if let Some(donor_dir) = options.ple_model_dir.as_deref() {
        let mut donor_shards =
            pmetal_runtime::native_loader::discover_safetensors_shards(donor_dir)?;
        donor_shards.sort();
        for shard in &donor_shards {
            let shard_str = shard.to_str().ok_or_else(|| {
                RuntimeError::Config(format!("shard path is not valid UTF-8: {shard:?}"))
            })?;
            let Some(pairs) = bridge::load_safetensors_shard(shard_str) else {
                return Err(RuntimeError::Config(format!(
                    "failed to load donor safetensors shard {shard_str}"
                )));
            };
            for (key, arr) in pairs {
                let Some(stripped) = normalize_checkpoint_key(&key) else {
                    continue;
                };
                if !is_gemma4_ple_key(&stripped) {
                    continue;
                }
                if stream_ple_from_disk && stripped.starts_with("model.embed_tokens_per_layer.") {
                    continue;
                }
                if ple_raw.insert(stripped.clone(), arr).is_some() {
                    return Err(RuntimeError::Config(format!(
                        "Gemma 4 native: two donor PLE keys both normalise to {stripped}"
                    )));
                }
            }
        }
        pmetal_runtime::native_loader::load_mlx_quantization(donor_dir, normalize_checkpoint_key)?
    } else {
        None
    };

    // The `quantization` block, if any, read the way MLX-format loaders read it. Its
    // module paths get the same normalisation as the weight keys, or every
    // per-module override would miss and the 8-bit tensors in a QAT
    // checkpoint would be decoded as 4-bit.
    let quantization = pmetal_runtime::native_loader::load_mlx_quantization(model_dir, |path| {
        normalize_checkpoint_key(path)
    })?;
    let take = |map: &mut std::collections::HashMap<String, InlineArray>,
                key: &str|
     -> RuntimeResult<InlineArray> {
        map.remove(key)
            .ok_or_else(|| RuntimeError::Config(format!("Gemma 4 native: missing weight {key}")))
    };

    // ⚠️ Not from `embed_tokens.weight`: on a quantized checkpoint that is the
    // packed `uint32` payload, and deriving the trunk dtype from it makes
    // every scalar and the whole KV cache integer. The model then loads, runs
    // at the right speed, and decodes noise.
    let model_dtype = detect_model_dtype(|key| raw.get(key).map(|arr| arr.dtype_raw()));

    // NVIDIA ModelOpt projections, built up front from their own sidecars.
    // Their mode comes from the tensors: the config's `targets` names layer
    // classes rather than module paths, so `params_for` cannot say.
    let mut modelopt: std::collections::HashMap<String, LayerWeight> =
        std::collections::HashMap::new();
    for (module, weight) in pmetal_runtime::native_loader::take_modelopt_weights(&mut raw)? {
        let native = weight
            .into_native(model_dtype)
            .map_err(|e| RuntimeError::Config(format!("Gemma 4 native: {module}.weight: {e}")))?;
        modelopt.insert(module, native.into_layer_weight());
    }
    let mut ple_modelopt: std::collections::HashMap<String, LayerWeight> =
        std::collections::HashMap::new();
    for (module, weight) in pmetal_runtime::native_loader::take_modelopt_weights(&mut ple_raw)? {
        let native = weight.into_native(model_dtype).map_err(|e| {
            RuntimeError::Config(format!("Gemma 4 native: donor {module}.weight: {e}"))
        })?;
        ple_modelopt.insert(module, native.into_layer_weight());
    }

    let embed_w = {
        let (scales, biases) = (
            raw.remove("model.embed_tokens.scales"),
            raw.remove("model.embed_tokens.biases"),
        );
        let params = params_for_tensors_in(&quantization, "model.embed_tokens", &scales, &biases)?;
        EmbeddingWeight::new(
            take(&mut raw, "model.embed_tokens.weight")?,
            scales,
            biases,
            params,
        )
    };
    let final_norm_w = take(&mut raw, "model.norm.weight")?;
    let lm_head_w = if config.tie_word_embeddings {
        None
    } else {
        Some(take_proj_with(
            &mut raw,
            &mut modelopt,
            &quantization,
            "lm_head",
        )?)
    };
    let per_layer_inputs = if config.uses_per_layer_inputs() {
        let total_ple_dim = config.num_hidden_layers * config.per_layer_input_dim();
        let embed_w = if stream_ple_from_disk {
            let table = DiskEmbeddingTable::open_safetensors_single(
                ple_dir,
                &ple_embed_candidates,
                Dtype::from_raw(model_dtype),
                normalize_checkpoint_key,
            )?
            .ok_or_else(|| {
                RuntimeError::Config(format!(
                    "Gemma 4 native: missing model.embed_tokens_per_layer.weight in {}",
                    ple_dir.display()
                ))
            })?;
            tracing::info!(
                rows = table.rows(),
                dim = table.dim,
                encoding = ?table.encoding,
                source = %ple_dir.display(),
                "Gemma 4 native: streaming embed_tokens_per_layer from NVMe/SSD"
            );
            EmbeddingWeight::Disk(Arc::new(table))
        } else {
            let module = "model.embed_tokens_per_layer";
            let (map_ref, q_ref) = if ple_raw.contains_key(&format!("{module}.weight")) {
                (&mut ple_raw, &ple_quantization)
            } else {
                (&mut raw, &quantization)
            };
            let (scales, biases) = (
                map_ref.remove(&format!("{module}.scales")),
                map_ref.remove(&format!("{module}.biases")),
            );
            let params = params_for_tensors_in(q_ref, module, &scales, &biases)?;
            let weight = map_ref.remove(&format!("{module}.weight")).ok_or_else(|| {
                RuntimeError::Config(format!("Gemma 4 native: missing weight {module}.weight"))
            })?;
            EmbeddingWeight::new(weight, scales, biases, params)
        };
        Some(PerLayerInputWeights {
            embed_w,
            projection_w: take_ple_proj_with(
                &mut raw,
                &mut ple_raw,
                &mut modelopt,
                &mut ple_modelopt,
                &quantization,
                &ple_quantization,
                "model.per_layer_model_projection",
            )?,
            projection_norm_w: take_ple_norm_with(
                &mut raw,
                &mut ple_raw,
                "model.per_layer_projection_norm.weight",
            )?,
            embed_scale_scalar: InlineArray::scalar_with_dtype(
                (config.per_layer_input_dim() as f32).sqrt(),
                model_dtype,
            ),
            projection_scale_scalar: InlineArray::scalar_with_dtype(
                (config.hidden_size as f32).powf(-0.5),
                model_dtype,
            ),
            input_scale_scalar: InlineArray::scalar_with_dtype(2.0f32.powf(-0.5), model_dtype),
            vocab_size: config.per_layer_input_vocab_size(),
            hidden_size: total_ple_dim,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
    let first_kv_shared_layer_idx = config.first_kv_shared_layer_idx();
    for idx in 0..config.num_hidden_layers as usize {
        let p = format!("model.layers.{idx}");
        let is_full = config.is_full_attention(idx);
        let head_dim = config.layer_head_dim(idx);
        let n_kv_heads = config.layer_num_kv_heads(idx);
        let use_k_eq_v = config.layer_uses_k_eq_v(idx);
        let rope = config.layer_rope(idx)?;
        let (rope_base, rope_dims) = (rope.base, rope.rotated_dims);
        let sliding_window = if is_full {
            None
        } else {
            Some(config.sliding_window)
        };
        let rope_freqs = rope
            .periods
            .map(|p| InlineArray::from_f32_slice(&p, &[p.len() as i32]));
        let shared_source = if idx >= first_kv_shared_layer_idx && first_kv_shared_layer_idx > 0 {
            Some(config.kv_shared_source_layer(idx).ok_or_else(|| {
                RuntimeError::Config(format!(
                    "Gemma 4 native: no KV-sharing source layer found for layer {idx} ({})",
                    if is_full {
                        "full_attention"
                    } else {
                        "sliding_attention"
                    }
                ))
            })?)
        } else {
            None
        };

        let input_norm_w = take(&mut raw, &format!("{p}.input_layernorm.weight"))?;
        let post_attn_norm_w = take(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?;
        let pre_ffn_norm_w = take(&mut raw, &format!("{p}.pre_feedforward_layernorm.weight"))?;
        let post_ffn_norm_w = take(&mut raw, &format!("{p}.post_feedforward_layernorm.weight"))?;
        let q_norm_w = take(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?;

        let q_w = take_proj_with(
            &mut raw,
            &mut modelopt,
            &quantization,
            &format!("{p}.self_attn.q_proj"),
        )?;
        // A KV-shared layer reads an earlier layer's cache, so the checkpoint
        // ships no k_proj, v_proj or k_norm for it at all. Asking for them is
        // what kept every E2B/E4B checkpoint from loading (#31).
        let kv = match shared_source {
            Some(source_layer) => AttentionKv::Shared { source_layer },
            None => AttentionKv::Projected {
                k_w: take_proj_with(
                    &mut raw,
                    &mut modelopt,
                    &quantization,
                    &format!("{p}.self_attn.k_proj"),
                )?,
                k_norm_w: take(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?,
                v_w: if use_k_eq_v {
                    None
                } else {
                    Some(take_proj_with(
                        &mut raw,
                        &mut modelopt,
                        &quantization,
                        &format!("{p}.self_attn.v_proj"),
                    )?)
                },
            },
        };
        let o_w = take_proj_with(
            &mut raw,
            &mut modelopt,
            &quantization,
            &format!("{p}.self_attn.o_proj"),
        )?;

        let gate_w = take_proj_with(
            &mut raw,
            &mut modelopt,
            &quantization,
            &format!("{p}.mlp.gate_proj"),
        )?;
        let up_w = take_proj_with(
            &mut raw,
            &mut modelopt,
            &quantization,
            &format!("{p}.mlp.up_proj"),
        )?;
        let down_w = take_proj_with(
            &mut raw,
            &mut modelopt,
            &quantization,
            &format!("{p}.mlp.down_proj"),
        )?;

        let moe = if config.uses_moe() {
            let experts = format!("{p}.experts");
            let (gate, up, down) =
                if let Some(gate_up) = raw.remove(&format!("{experts}.gate_up_proj")) {
                    let down = take(&mut raw, &format!("{experts}.down_proj"))?;
                    experts_from_fused(
                        &gate_up,
                        down,
                        config.moe_intermediate_size.unwrap_or_default(),
                    )
                } else if raw.contains_key(&format!("{experts}.switch_glu.gate_proj.weight")) {
                    // MLX-format checkpoints stack experts as `switch_glu.*`, `[E, out, in]`.
                    let mut stacked = |name: &str| -> RuntimeResult<LayerWeight> {
                        let module = format!("{experts}.switch_glu.{name}");
                        if raw.contains_key(&format!("{module}.scales")) {
                            return take_proj_with(&mut raw, &mut modelopt, &quantization, &module);
                        }
                        // ⚠️ Not `take_proj`: its dense arm is `.t()`, which
                        // reverses every axis and would make this `[in, out, E]`.
                        let w = take(&mut raw, &format!("{module}.weight"))?;
                        Ok(LayerWeight::Dense(w.transpose_axes(&[0, 2, 1])))
                    };
                    (
                        stacked("gate_proj")?,
                        stacked("up_proj")?,
                        stacked("down_proj")?,
                    )
                } else {
                    // One module per expert, as NVIDIA ModelOpt ships them.
                    let num_experts = config.num_experts.unwrap_or_default();
                    let mut per_expert = |name: &str| -> RuntimeResult<LayerWeight> {
                        let mut parts = Vec::with_capacity(num_experts as usize);
                        for e in 0..num_experts {
                            parts.push(take_proj_with(
                                &mut raw,
                                &mut modelopt,
                                &quantization,
                                &format!("{experts}.{e}.{name}"),
                            )?);
                        }
                        LayerWeight::stack(parts)
                            .map_err(|e| RuntimeError::Config(format!("{experts}.*.{name}: {e}")))
                    };
                    (
                        per_expert("gate_proj")?,
                        per_expert("up_proj")?,
                        per_expert("down_proj")?,
                    )
                };

            // `norm(x) * scale * hidden^-0.5`: the two constants fold into one.
            let root = (config.hidden_size as f32).powf(-0.5);
            let router_scale = take(&mut raw, &format!("{p}.router.scale"))?
                .as_dtype(Dtype::Float32.as_i32())
                .multiply(&InlineArray::scalar_with_dtype(
                    root,
                    Dtype::Float32.as_i32(),
                ))
                .as_dtype(model_dtype);
            Some(MoeWeights {
                router_proj_w: take_proj_with(
                    &mut raw,
                    &mut modelopt,
                    &quantization,
                    &format!("{p}.router.proj"),
                )?,
                router_scale,
                // Routing weights are fp32 until the experts use them.
                per_expert_scale: take(&mut raw, &format!("{p}.router.per_expert_scale"))?
                    .as_dtype(Dtype::Float32.as_i32()),
                gate_w: gate,
                up_w: up,
                down_w: down,
                pre_ffn_norm_2_w: take(
                    &mut raw,
                    &format!("{p}.pre_feedforward_layernorm_2.weight"),
                )?,
                post_ffn_norm_1_w: take(
                    &mut raw,
                    &format!("{p}.post_feedforward_layernorm_1.weight"),
                )?,
                post_ffn_norm_2_w: take(
                    &mut raw,
                    &format!("{p}.post_feedforward_layernorm_2.weight"),
                )?,
                top_k: config.top_k_experts.unwrap_or_default(),
            })
        } else {
            None
        };

        let per_layer_gate = if config.uses_per_layer_inputs() {
            Some(PerLayerGateWeights {
                gate_w: take_ple_proj_with(
                    &mut raw,
                    &mut ple_raw,
                    &mut modelopt,
                    &mut ple_modelopt,
                    &quantization,
                    &ple_quantization,
                    &format!("{p}.per_layer_input_gate"),
                )?,
                projection_w: take_ple_proj_with(
                    &mut raw,
                    &mut ple_raw,
                    &mut modelopt,
                    &mut ple_modelopt,
                    &quantization,
                    &ple_quantization,
                    &format!("{p}.per_layer_projection"),
                )?,
                post_norm_w: take_ple_norm_with(
                    &mut raw,
                    &mut ple_raw,
                    &format!("{p}.post_per_layer_input_norm.weight"),
                )?,
            })
        } else {
            None
        };

        // Gemma 4 stores `layer_scalar` as an f32 scalar (the reference uses
        // `mx.ones((1,))` which defaults to f32). The hidden state is
        // bf16, so multiplying by an f32 scalar would promote the whole
        // residual to f32 and force every downstream layer's matmul to
        // cast its weights. Pre-cast to `model_dtype` once at load time.
        let layer_scalar = raw
            .remove(&format!("{p}.layer_scalar"))
            .unwrap_or_else(|| InlineArray::from_f32_slice(&[1.0], &[1]))
            .as_dtype(model_dtype);

        layers.push(LayerWeights {
            input_norm_w,
            q_w,
            kv,
            o_w,
            q_norm_w,
            post_attn_norm_w,
            pre_ffn_norm_w,
            gate_w,
            up_w,
            down_w,
            post_ffn_norm_w,
            layer_scalar,
            per_layer_gate,
            moe,
            rope_freqs,
            is_full_attention: is_full,
            n_heads: config.num_attention_heads,
            n_kv_heads,
            head_dim,
            rope_base,
            rope_dims,
            sliding_window,
        });
    }

    // A quantized module nothing asked for is a key this loader maps wrongly,
    // and its layer would otherwise have loaded without it.
    if !modelopt.is_empty() || !ple_modelopt.is_empty() {
        let mut unused: Vec<String> = modelopt
            .keys()
            .chain(ple_modelopt.keys())
            .cloned()
            .collect();
        unused.sort();
        return Err(RuntimeError::Config(format!(
            "Gemma 4 native: quantized modules with no place in the model: {unused:?}"
        )));
    }

    // Pre-cast scalars once so the forward step never constructs an
    // f32 broadcast and quietly promotes the bf16 residual stream.
    let embed_scale_scalar = InlineArray::scalar_with_dtype(config.embed_scale(), model_dtype);

    let weights = NativeWeights {
        embed_w,
        per_layer_inputs,
        final_norm_w,
        lm_head_w,
        layers,
        model_dtype,
        config: config.clone(),
        embed_scale_scalar,
    };

    // Eagerly evaluate so load-time cost is paid here instead of on first
    // decode step. Matches qwen3_native's pattern.
    for l in weights.layers.iter() {
        l.q_w.async_eval_ref();
        if let AttentionKv::Projected { k_w, v_w, .. } = &l.kv {
            k_w.async_eval_ref();
            if let Some(v) = v_w {
                v.async_eval_ref();
            }
        }
        l.o_w.async_eval_ref();
        l.gate_w.async_eval_ref();
        l.up_w.async_eval_ref();
        l.down_w.async_eval_ref();
        if let Some(ref ple) = l.per_layer_gate {
            ple.gate_w.async_eval_ref();
            ple.projection_w.async_eval_ref();
        }
        // The stacked experts are still lazy `stack` graphs until evaluated.
        if let Some(ref moe) = l.moe {
            moe.router_proj_w.async_eval_ref();
            moe.router_scale.async_eval_ref();
            moe.per_expert_scale.async_eval_ref();
            moe.gate_w.async_eval_ref();
            moe.up_w.async_eval_ref();
            moe.down_w.async_eval_ref();
        }
    }
    if let Some(ref ple) = weights.per_layer_inputs {
        ple.embed_w.async_eval_ref();
        ple.projection_w.async_eval_ref();
    }
    weights.embed_w.async_eval_ref();
    weights.final_norm_w.async_eval_ref();

    Ok(weights)
}
