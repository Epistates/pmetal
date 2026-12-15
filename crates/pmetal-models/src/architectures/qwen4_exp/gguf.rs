//! Streaming GGUF loader for Qwen4-Exp (`general.architecture = "qwen4exp"`).
//!
//! Converts GGUF tensor names, fused projections (`attn_qkv_gate`, `ssm_beta_alpha`,
//! `hc_*_down_inject`, `indexer.{q,k}_proj`), GDN `[ratio, nk]` V-head ordering,
//! `+1.0` RMSNorm offsets, and linear `ssm_a` decay into [`Qwen4ExpForCausalLM`],
//! streaming the `per_layer_token_embd.weight` n-gram table directly from the GGUF
//! shard on disk via [`DiskNgramRows::with_external_decoder`] and optionally
//! packing quantized linears/experts into MLX affine format on the fly.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use pmetal_gguf::{GgmlType, GgufModel, GgufPathResolution, MetadataValue};
use pmetal_runtime::compat::{Array, Dtype, Param, ops, transforms};
use pmetal_runtime::disk_embedding::PleOffloadMode;

use super::{
    DiskNgramRows, NgramHash, NgramRowRange, Qwen4ExpConfig, Qwen4ExpForCausalLM,
    Qwen4ExpLoadOptions, TokenIds, assign_qwen4_exp_tensors_inner,
};
use crate::architectures::qwen3_next::Qwen3NextRoutedExpertMode;
use crate::loader::{LoadError, PackedLinear, PackedLinears};

fn gguf_err(msg: impl Into<String>) -> LoadError {
    LoadError::SafeTensors(format!("qwen4exp GGUF: {}", msg.into()))
}

fn req_i32(model: &GgufModel, key: &str) -> Result<i32, LoadError> {
    model
        .get_metadata(key)
        .and_then(MetadataValue::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| gguf_err(format!("missing or invalid integer metadata `{key}`")))
}

fn opt_i32(model: &GgufModel, key: &str) -> Option<i32> {
    model
        .get_metadata(key)
        .and_then(MetadataValue::as_i64)
        .and_then(|v| i32::try_from(v).ok())
}

fn req_f32(model: &GgufModel, key: &str) -> Result<f32, LoadError> {
    model
        .get_metadata(key)
        .and_then(MetadataValue::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| gguf_err(format!("missing or invalid float metadata `{key}`")))
}

fn array_meta<'a>(model: &'a GgufModel, key: &str) -> Option<&'a [MetadataValue]> {
    match model.get_metadata(key) {
        Some(MetadataValue::Array(items)) => Some(items.as_slice()),
        _ => None,
    }
}

fn i64_array(model: &GgufModel, key: &str) -> Result<Vec<i64>, LoadError> {
    let items = array_meta(model, key)
        .ok_or_else(|| gguf_err(format!("missing array metadata `{key}`")))?;
    items
        .iter()
        .map(|v| {
            v.as_i64()
                .ok_or_else(|| gguf_err(format!("non-integer element in metadata `{key}`")))
        })
        .collect()
}

/// Extract a validated [`Qwen4ExpConfig`] and optional GGUF-provided [`NgramHash`]
/// from an opened `qwen4exp` GGUF model.
pub fn qwen4_exp_config_from_gguf(
    model: &GgufModel,
) -> Result<(Qwen4ExpConfig, Option<NgramHash>), LoadError> {
    let arch = model
        .architecture()
        .ok_or_else(|| gguf_err("missing `general.architecture`"))?;

    let block_count = req_i32(model, &format!("{arch}.block_count"))?;
    let nextn_layers = opt_i32(model, &format!("{arch}.nextn_predict_layers")).unwrap_or(0);
    if nextn_layers < 0 || nextn_layers >= block_count {
        return Err(gguf_err(format!(
            "invalid nextn_predict_layers {nextn_layers} for block_count {block_count}"
        )));
    }
    let num_hidden_layers = block_count - nextn_layers;

    let hidden_size = req_i32(model, &format!("{arch}.embedding_length"))?;
    let max_position_embeddings = req_i32(model, &format!("{arch}.context_length"))?;
    let num_attention_heads = req_i32(model, &format!("{arch}.attention.head_count"))?;
    let num_key_value_heads = req_i32(model, &format!("{arch}.attention.head_count_kv"))?;
    let head_dim = req_i32(model, &format!("{arch}.attention.key_length"))?;
    let rms_norm_eps = req_f32(model, &format!("{arch}.attention.layer_norm_rms_epsilon"))?;
    let rope_theta = req_f32(model, &format!("{arch}.rope.freq_base"))?;
    let rope_dim_count =
        opt_i32(model, &format!("{arch}.rope.dimension_count")).unwrap_or(head_dim);
    let partial_rotary_factor = if head_dim > 0 {
        rope_dim_count as f32 / head_dim as f32
    } else {
        1.0
    };

    let vocab_size = array_meta(model, "tokenizer.ggml.tokens")
        .and_then(|t| i32::try_from(t.len()).ok())
        .or_else(|| {
            model
                .tensor_info("token_embd.weight")
                .and_then(|info| info.dimensions.first().copied())
                .and_then(|d| i32::try_from(d).ok())
        })
        .ok_or_else(|| {
            gguf_err("unable to determine vocab_size from GGUF metadata or embeddings")
        })?;
    let tie_word_embeddings = model.tensor_info("output.weight").is_none();

    let full_attention_interval =
        opt_i32(model, &format!("{arch}.full_attention_interval")).unwrap_or(4);
    let layer_types = array_meta(model, &format!("{arch}.attention.recurrent_layers"))
        .map(|items| -> Result<Vec<String>, LoadError> {
            if items.len() < num_hidden_layers as usize {
                return Err(gguf_err(format!(
                    "{arch}.attention.recurrent_layers has {} entries, expected at least {num_hidden_layers}",
                    items.len()
                )));
            }
            items[..num_hidden_layers as usize]
                .iter()
                .map(|v| {
                    v.as_bool()
                        .map(|is_rec| {
                            if is_rec {
                                "linear_attention".to_string()
                            } else {
                                "indexed_attention".to_string()
                            }
                        })
                        .ok_or_else(|| gguf_err(format!("non-boolean entry in {arch}.attention.recurrent_layers")))
                })
                .collect()
        })
        .transpose()?;

    let linear_conv_kernel_dim = req_i32(model, &format!("{arch}.ssm.conv_kernel"))?;
    let linear_key_head_dim = req_i32(model, &format!("{arch}.ssm.state_size"))?;
    let linear_num_key_heads = req_i32(model, &format!("{arch}.ssm.group_count"))?;
    let linear_num_value_heads = req_i32(model, &format!("{arch}.ssm.time_step_rank"))?;
    let ssm_inner_size = req_i32(model, &format!("{arch}.ssm.inner_size"))?;
    if linear_num_value_heads <= 0 || ssm_inner_size % linear_num_value_heads != 0 {
        return Err(gguf_err(format!(
            "ssm.inner_size ({ssm_inner_size}) must be divisible by ssm.time_step_rank ({linear_num_value_heads})"
        )));
    }
    let linear_value_head_dim = ssm_inner_size / linear_num_value_heads;

    let num_experts = req_i32(model, &format!("{arch}.expert_count"))?;
    let num_experts_per_tok = req_i32(model, &format!("{arch}.expert_used_count"))?;
    let moe_intermediate_size = req_i32(model, &format!("{arch}.expert_feed_forward_length"))?;
    let shared_expert_intermediate_size =
        opt_i32(model, &format!("{arch}.expert_shared_feed_forward_length"))
            .unwrap_or(moe_intermediate_size);

    let hc_count = req_i32(model, &format!("{arch}.hyper_connection.count"))?;
    let hc_lowrank = req_i32(model, &format!("{arch}.hyper_connection.low_rank"))?;

    let indexer_n_heads = Some(req_i32(
        model,
        &format!("{arch}.attention.indexer.head_count"),
    )?);
    let indexer_head_dim = Some(req_i32(
        model,
        &format!("{arch}.attention.indexer.key_length"),
    )?);
    let indexer_budget = Some(req_i32(model, &format!("{arch}.attention.indexer.top_k"))?);
    let indexer_compress_ratio = array_meta(model, &format!("{arch}.attention.compress_ratios"))
        .and_then(|arr| {
            arr.iter()
                .take(num_hidden_layers as usize)
                .filter_map(MetadataValue::as_i64)
                .find(|&v| v > 0)
                .and_then(|v| i32::try_from(v).ok())
        })
        .ok_or_else(|| {
            gguf_err(format!(
                "missing positive value in {arch}.attention.compress_ratios"
            ))
        })?;

    // GGUF stores 0-indexed `ple.layers`, while `Qwen4ExpConfig::ple_layer_ids`
    // uses 1-indexed layer numbers.
    let ple_layer_ids: Vec<i32> = array_meta(model, &format!("{arch}.ple.layers"))
        .map(|items| -> Result<Vec<i32>, LoadError> {
            items
                .iter()
                .map(|v| {
                    v.as_i64()
                        .and_then(|id| i32::try_from(id + 1).ok())
                        .ok_or_else(|| {
                            gguf_err(format!("invalid layer index in {arch}.ple.layers"))
                        })
                })
                .collect()
        })
        .transpose()?
        .unwrap_or_default();

    let mut ngram_size = 3;
    let mut heads_per_ngram = 8;
    let mut ple_conv_kernel_size = 4;
    let mut ple_embed_dim = None;
    let mut ple_eos_id = None;

    if !ple_layer_ids.is_empty() {
        ngram_size = req_i32(model, &format!("{arch}.ple.ngram_size"))?;
        heads_per_ngram = req_i32(model, &format!("{arch}.ple.heads_per_ngram"))?;
        ple_conv_kernel_size = req_i32(model, &format!("{arch}.ple.conv_kernel"))?;
        let per_layer_input_dim =
            req_i32(model, &format!("{arch}.embedding_length_per_layer_input"))?;
        let heads = (ngram_size - 1) * heads_per_ngram;
        ple_embed_dim = Some(per_layer_input_dim * heads);
        ple_eos_id = model
            .get_metadata(&format!("{arch}.ple.eos_token_id"))
            .and_then(MetadataValue::as_i64)
            .or_else(|| {
                model
                    .get_metadata("tokenizer.ggml.padding_token_id")
                    .and_then(MetadataValue::as_i64)
            })
            .or_else(|| {
                model
                    .get_metadata("tokenizer.ggml.eos_token_id")
                    .and_then(MetadataValue::as_i64)
            });
    }

    let mut config = Qwen4ExpConfig {
        model_type: "qwen4_exp_text".to_string(),
        vocab_size,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        hidden_act: "silu".to_string(),
        max_position_embeddings,
        rms_norm_eps,
        attention_bias: false,
        tie_word_embeddings,
        rope_parameters: None,
        rope_scaling: None,
        rope_theta: Some(f64::from(rope_theta)),
        partial_rotary_factor: Some(partial_rotary_factor),
        layer_types,
        full_attention_interval,
        linear_conv_kernel_dim,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_num_key_heads,
        linear_num_value_heads,
        output_gate_type: Some("sigmoid".to_string()),
        moe_intermediate_size,
        shared_expert_intermediate_size,
        num_experts,
        num_experts_per_tok,
        norm_topk_prob: true,
        hc_count,
        hc_lowrank,
        ple_layer_ids: ple_layer_ids.clone(),
        ple_embed_dim,
        ple_conv_kernel_size,
        ngram_size,
        heads_per_ngram,
        eos_token_id: ple_eos_id.map(TokenIds::One),
        mtp_num_hidden_layers: (nextn_layers > 0).then_some(nextn_layers),
        indexer_n_heads,
        indexer_kv_heads: Some(1),
        indexer_head_dim,
        indexer_budget,
        indexer_compress_ratio: Some(indexer_compress_ratio),
        ..Qwen4ExpConfig::default()
    };

    let gguf_hash = if !ple_layer_ids.is_empty() {
        if ple_layer_ids.len() > 1 {
            return Err(gguf_err(format!(
                "GGUF with multiple PLE layers ({ple_layer_ids:?}) is not supported yet"
            )));
        }
        let table_info = model
            .tensor_info("per_layer_token_embd.weight")
            .ok_or_else(|| LoadError::MissingWeight("per_layer_token_embd.weight".into()))?;
        let rows = i64::try_from(
            *table_info
                .dimensions
                .first()
                .ok_or_else(|| gguf_err("per_layer_token_embd.weight has no dimensions"))?,
        )
        .map_err(|_| gguf_err("per_layer_token_embd.weight row count overflows i64"))?;
        let multipliers = i64_array(model, &format!("{arch}.ple.layer_multipliers"))?;
        let head_offsets = i64_array(model, &format!("{arch}.ple.head_offsets"))?;
        let head_vocab_sizes = i64_array(model, &format!("{arch}.ple.head_vocab_sizes"))?;
        if let Some(&first_vocab) = head_vocab_sizes.first() {
            config.ngram_vocab_size_base = first_vocab;
        }
        Some(NgramHash {
            multipliers,
            head_vocab_sizes,
            head_offsets,
            rows,
            ngram_size: ngram_size as usize,
            heads_per_ngram: heads_per_ngram as usize,
            eos: ple_eos_id.unwrap_or_default(),
        })
    } else {
        None
    };

    config.normalize();
    config.validate().map_err(LoadError::from)?;
    Ok((config, gguf_hash))
}

fn bits_for_gguf_type(dtype: GgmlType) -> i32 {
    match dtype {
        GgmlType::Q8_0
        | GgmlType::Q8_1
        | GgmlType::Q8K
        | GgmlType::Q6K
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::Q5K => 8,
        _ => 4,
    }
}

fn is_quantized_gguf_type(dtype: GgmlType) -> bool {
    !matches!(
        dtype,
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::F64
    )
}

fn gguf_shape_i32(dimensions: &[u64], name: &str) -> Result<Vec<i32>, LoadError> {
    dimensions
        .iter()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| gguf_err(format!("tensor {name} dimension {d} exceeds i32 limits")))
        })
        .collect()
}

fn dequant_gguf_array(
    model: &GgufModel,
    name: &str,
) -> Result<(Array, GgmlType, Vec<i32>), LoadError> {
    let info = model
        .tensor_info(name)
        .ok_or_else(|| LoadError::MissingWeight(name.to_string()))?;
    if !pmetal_gguf::dequant::is_supported(info.dtype) {
        return Err(gguf_err(format!(
            "tensor {name} has unsupported GGUF dtype {:?}",
            info.dtype
        )));
    }
    let shape = gguf_shape_i32(&info.dimensions, name)?;
    let data = model
        .tensor_data(name)
        .map_err(|e| gguf_err(format!("read `{name}`: {e}")))?;
    let floats = pmetal_gguf::dequant::dequantize(data, info.dtype, &shape)
        .map_err(|e| gguf_err(format!("dequantize `{name}`: {e}")))?;
    let arr = match info.dtype {
        GgmlType::F32 => Array::from_slice(&floats, &shape),
        GgmlType::F16 => Array::from_slice(&floats, &shape).as_dtype(Dtype::Float16.as_i32()),
        _ => Array::from_slice(&floats, &shape).as_dtype(Dtype::Bfloat16.as_i32()),
    };
    Ok((arr, info.dtype, shape))
}

pub(crate) fn unpermute_v_1d(arr: &Array, nk: i32, ratio: i32) -> Array {
    arr.reshape(&[ratio, nk])
        .transpose_axes(&[1, 0])
        .reshape(&[nk * ratio])
}

pub(crate) fn unpermute_v_rows(arr: &Array, nk: i32, ratio: i32, dim: i32) -> Array {
    let cols = arr.dim(1);
    arr.reshape(&[ratio, nk, dim, cols])
        .transpose_axes(&[1, 0, 2, 3])
        .reshape(&[nk * ratio * dim, cols])
}

pub(crate) fn unpermute_v_cols(arr: &Array, nk: i32, ratio: i32, dim: i32) -> Array {
    let rows = arr.dim(0);
    arr.reshape(&[rows, ratio, nk, dim])
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[rows, nk * ratio * dim])
}

fn insert_linear_or_pack(
    hf_key: String,
    arr: Array,
    dtype: GgmlType,
    packable: bool,
    keep_quantized: bool,
    packed_linears: &mut PackedLinears,
    weights: &mut HashMap<String, Array>,
) {
    let is_quant = is_quantized_gguf_type(dtype);
    if keep_quantized && packable && is_quant {
        let last_dim = *arr.shape().last().unwrap_or(&0);
        if last_dim > 0 && last_dim % 64 == 0 {
            let bits = bits_for_gguf_type(dtype);
            let module = hf_key
                .strip_suffix(".weight")
                .unwrap_or(&hf_key)
                .to_string();
            let bf16 = if arr.dtype() == Dtype::Bfloat16 {
                arr
            } else {
                arr.as_dtype(Dtype::Bfloat16.as_i32())
            };
            let (w, s, b) = bf16.quantize_weights(64, bits);
            let _ = transforms::eval([&w, &s, &b]);
            packed_linears.insert(module, PackedLinear::affine(w, s, b, bits, 64));
            return;
        }
    }
    let val = if is_quant || arr.dtype() != Dtype::Bfloat16 {
        let bf16 = arr.as_dtype(Dtype::Bfloat16.as_i32());
        bf16.eval();
        bf16
    } else {
        arr
    };
    weights.insert(hf_key, val);
}

pub(crate) fn parse_blk_key(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    let idx = idx_str.parse::<usize>().ok()?;
    Some((idx, suffix))
}

/// Load a [`Qwen4ExpForCausalLM`] directly from a GGUF checkpoint (single file,
/// split shard, or directory).
pub fn load_qwen4_exp_gguf(
    path: &Path,
    mut options: Qwen4ExpLoadOptions,
) -> Result<Qwen4ExpForCausalLM, LoadError> {
    let gguf_path = match pmetal_gguf::resolve_gguf_path(path)? {
        GgufPathResolution::Found(p) => p,
        GgufPathResolution::None => {
            return Err(gguf_err(format!(
                "no .gguf file found in {}",
                path.display()
            )));
        }
        GgufPathResolution::Multiple(_) => {
            return Err(gguf_err(format!(
                "multiple .gguf models found in {}; pass the shard path explicitly",
                path.display()
            )));
        }
    };
    let model_gguf = GgufModel::open(&gguf_path).map_err(|e| gguf_err(e.to_string()))?;
    let (mut config, mut gguf_hash) = qwen4_exp_config_from_gguf(&model_gguf)?;

    let disable_ple = options.ple_offload == Some(PleOffloadMode::Disable);
    if disable_ple {
        config.ple_layer_ids.clear();
        gguf_hash = None;
    }

    let ple_table_bf16_bytes = gguf_hash.as_ref().map_or(0u64, |h| {
        let dim = (config.ple_embed_dim() / config.ngram_heads().max(1)) as u64;
        h.rows.max(0) as u64 * dim * 2
    });
    let ngram_rows_on_disk = match options.ple_offload {
        Some(PleOffloadMode::On) => true,
        Some(PleOffloadMode::Off | PleOffloadMode::Disable) => false,
        Some(PleOffloadMode::Auto | _) | None => {
            options.ngram_rows_on_disk
                || ple_table_bf16_bytes > Qwen4ExpLoadOptions::RESIDENT_NGRAM_LIMIT_BYTES
        }
    };

    let skip_routed = options.skip_routed_experts;
    let expert_mode = if skip_routed {
        Qwen3NextRoutedExpertMode::Placeholder
    } else {
        Qwen3NextRoutedExpertMode::Resident
    };
    let mut model = Qwen4ExpForCausalLM::new_for_loading(config.clone(), expert_mode)?;

    let num_layers = config.num_hidden_layers as usize;
    let nk = config.linear_num_key_heads;
    let nv = config.linear_num_value_heads;
    if nk <= 0 || nv % nk != 0 {
        return Err(gguf_err(format!(
            "linear_num_value_heads ({nv}) must be a positive multiple of linear_num_key_heads ({nk})"
        )));
    }
    let ratio = nv / nk;
    let kd = config.linear_key_head_dim;
    let vd = config.linear_value_head_dim;
    let hc_count = config.hc_count;
    let hc_lowrank = config.hc_lowrank;
    let keep_quantized = options.keep_quantized;

    let mut weights: HashMap<String, Array> = HashMap::new();
    let mut packed_linears = PackedLinears::default();
    if keep_quantized {
        packed_linears.set_dtype(Dtype::Bfloat16);
    }

    // Indexer Q and K projections arrive as separate GGUF tensors on attention layers
    // and concatenate along axis 0 into `self_attn.indexer.index_qk_proj.weight`.
    let mut pending_indexer_q: HashMap<usize, (Array, GgmlType)> = HashMap::new();
    let mut pending_indexer_k: HashMap<usize, (Array, GgmlType)> = HashMap::new();

    let tensor_names: Vec<String> = model_gguf
        .tensors_in_disk_order()
        .into_iter()
        .map(|t| t.name.clone())
        .collect();

    for name in tensor_names {
        if name == "per_layer_token_embd.weight" {
            continue;
        }
        if let Some((layer_idx, suffix)) = parse_blk_key(&name) {
            if layer_idx >= num_layers || suffix.starts_with("nextn.") {
                continue;
            }
            if disable_ple && suffix.starts_with("ple_") {
                continue;
            }
            if skip_routed
                && matches!(
                    suffix,
                    "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
                )
            {
                continue;
            }
            let p = format!("model.layers.{layer_idx}");
            match suffix {
                // Hyper-connections (norms store `1 + w` in GGUF; model adds `+1`).
                "hc_attn_norm.weight" => {
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let shifted = arr.add_scalar(-1.0).as_dtype(Dtype::Bfloat16.as_i32());
                    shifted.eval();
                    weights.insert(format!("{p}.attn_hyper_connection.hc_norm.weight"), shifted);
                }
                "hc_ffn_norm.weight" => {
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let shifted = arr.add_scalar(-1.0).as_dtype(Dtype::Bfloat16.as_i32());
                    shifted.eval();
                    weights.insert(format!("{p}.mlp_hyper_connection.hc_norm.weight"), shifted);
                }
                "hc_attn_up.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.attn_hyper_connection.input_mix_weight_up.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "hc_ffn_up.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.mlp_hyper_connection.input_mix_weight_up.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
                    let hc_sub = if suffix.starts_with("hc_attn") {
                        "attn_hyper_connection"
                    } else {
                        "mlp_hyper_connection"
                    };
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let cols = arr.dim(1);
                    let down = arr.slice(&[0, 0], &[hc_lowrank, cols]);
                    let inject = arr.slice(&[hc_lowrank, 0], &[hc_lowrank + hc_count, cols]);
                    insert_linear_or_pack(
                        format!("{p}.{hc_sub}.input_mix_weight_down.weight"),
                        down,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                    insert_linear_or_pack(
                        format!("{p}.{hc_sub}.block_inject_weight.weight"),
                        inject,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }

                // Gated DeltaNet linear attention.
                "attn_qkv_gate.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let cols = arr.dim(1);
                    let qk_dim = 2 * nk * kd;
                    let v_dim = nv * vd;
                    let qk = arr.slice(&[0, 0], &[qk_dim, cols]);
                    let v_gguf = arr.slice(&[qk_dim, 0], &[qk_dim + v_dim, cols]);
                    let v = unpermute_v_rows(&v_gguf, nk, ratio, vd);
                    let in_proj_qkv = ops::concatenate_axis(&[&qk, &v], 0);
                    let z_gguf = arr.slice(&[qk_dim + v_dim, 0], &[qk_dim + 2 * v_dim, cols]);
                    let in_proj_z = unpermute_v_rows(&z_gguf, nk, ratio, vd);
                    insert_linear_or_pack(
                        format!("{p}.linear_attn.in_proj_qkv.weight"),
                        in_proj_qkv,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                    insert_linear_or_pack(
                        format!("{p}.linear_attn.in_proj_z.weight"),
                        in_proj_z,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ssm_beta_alpha.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let cols = arr.dim(1);
                    let b_gguf = arr.slice(&[0, 0], &[nv, cols]);
                    let a_gguf = arr.slice(&[nv, 0], &[2 * nv, cols]);
                    let in_proj_b = unpermute_v_rows(&b_gguf, nk, ratio, 1);
                    let in_proj_a = unpermute_v_rows(&a_gguf, nk, ratio, 1);
                    insert_linear_or_pack(
                        format!("{p}.linear_attn.in_proj_b.weight"),
                        in_proj_b,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                    insert_linear_or_pack(
                        format!("{p}.linear_attn.in_proj_a.weight"),
                        in_proj_a,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ssm_out.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let out_proj = unpermute_v_cols(&arr, nk, ratio, vd);
                    insert_linear_or_pack(
                        format!("{p}.linear_attn.out_proj.weight"),
                        out_proj,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ssm_conv1d.weight" => {
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let qk_dim = 2 * nk * kd;
                    let v_dim = nv * vd;
                    let k_len = arr.dim(1);
                    let qk = arr.slice(&[0, 0], &[qk_dim, k_len]);
                    let v_gguf = arr.slice(&[qk_dim, 0], &[qk_dim + v_dim, k_len]);
                    let v = unpermute_v_rows(&v_gguf, nk, ratio, vd);
                    let conv = ops::concatenate_axis(&[&qk, &v], 0)
                        .reshape(&[qk_dim + v_dim, k_len, 1])
                        .as_dtype(Dtype::Bfloat16.as_i32());
                    conv.eval();
                    weights.insert(format!("{p}.linear_attn.conv1d.weight"), conv);
                }
                "ssm_a" => {
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let unperm = unpermute_v_1d(&arr, nk, ratio).as_dtype(Dtype::Float32.as_i32());
                    // GGUF stores `-exp(A_log)`; recover `A_log` in F32.
                    let a_log = ops::log(&unperm.mul_scalar(-1.0));
                    a_log.eval();
                    weights.insert(format!("{p}.linear_attn.a_log"), a_log);
                }
                "ssm_dt.bias" => {
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let dt = unpermute_v_1d(&arr, nk, ratio).as_dtype(Dtype::Float32.as_i32());
                    dt.eval();
                    weights.insert(format!("{p}.linear_attn.dt_bias"), dt);
                }
                "ssm_norm.weight" => {
                    // `Qwen3NextRMSNormGated` stores raw weights (no `+1` offset).
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let w = arr.as_dtype(Dtype::Bfloat16.as_i32());
                    w.eval();
                    weights.insert(format!("{p}.linear_attn.norm.weight"), w);
                }

                // Indexed full attention.
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => {
                    let hf_sub = match suffix {
                        "attn_q.weight" => "q_proj",
                        "attn_k.weight" => "k_proj",
                        "attn_v.weight" => "v_proj",
                        _ => "o_proj",
                    };
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.self_attn.{hf_sub}.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "attn_q_norm.weight" | "attn_k_norm.weight" => {
                    // `q_norm` / `k_norm` use plain `nn::RmsNorm` and GGUF already stores `1 + w`.
                    // Because `conv1d` is emitted in `[C, K, 1]` shape and MTP is stripped,
                    // `sanitize_weights` sets `should_shift_norms = false`.
                    let hf_sub = if suffix == "attn_q_norm.weight" {
                        "q_norm"
                    } else {
                        "k_norm"
                    };
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let w = arr.as_dtype(Dtype::Bfloat16.as_i32());
                    w.eval();
                    weights.insert(format!("{p}.self_attn.{hf_sub}.weight"), w);
                }
                "indexer.q_proj.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    pending_indexer_q.insert(layer_idx, (arr, dtype));
                }
                "indexer.k_proj.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    pending_indexer_k.insert(layer_idx, (arr, dtype));
                }
                "indexer.q_norm.weight" | "indexer.k_norm.weight" => {
                    let hf_sub = if suffix == "indexer.q_norm.weight" {
                        "q_layernorm"
                    } else {
                        "k_layernorm"
                    };
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let shifted = arr.add_scalar(-1.0).as_dtype(Dtype::Bfloat16.as_i32());
                    shifted.eval();
                    weights.insert(format!("{p}.self_attn.indexer.{hf_sub}.weight"), shifted);
                }

                // MoE + shared expert.
                "ffn_gate_inp.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.mlp.gate.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ffn_gate_inp_shexp.weight" => {
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let reshaped = arr.reshape(&[1, config.hidden_size]);
                    insert_linear_or_pack(
                        format!("{p}.mlp.shared_expert_gate.weight"),
                        reshaped,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" => {
                    let hf_sub = match suffix {
                        "ffn_gate_shexp.weight" => "gate_proj",
                        "ffn_up_shexp.weight" => "up_proj",
                        _ => "down_proj",
                    };
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.mlp.shared_expert.{hf_sub}.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
                    let hf_sub = match suffix {
                        "ffn_gate_exps.weight" => "gate_proj",
                        "ffn_up_exps.weight" => "up_proj",
                        _ => "down_proj",
                    };
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.mlp.switch_mlp.{hf_sub}.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }

                // PLE projections.
                "ple_key.weight" | "ple_value.weight" => {
                    let hf_sub = if suffix == "ple_key.weight" {
                        "key_proj"
                    } else {
                        "value_proj"
                    };
                    let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                    insert_linear_or_pack(
                        format!("{p}.ple.{hf_sub}.weight"),
                        arr,
                        dtype,
                        true,
                        keep_quantized,
                        &mut packed_linears,
                        &mut weights,
                    );
                }
                "ple_conv1d.weight" => {
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let c = arr.dim(0);
                    let k = arr.dim(1);
                    let conv = arr.reshape(&[c, k, 1]).as_dtype(Dtype::Bfloat16.as_i32());
                    conv.eval();
                    weights.insert(format!("{p}.ple.conv1d.weight"), conv);
                }
                "ple_norm_key.weight" | "ple_norm_query.weight" | "ple_norm_conv.weight" => {
                    let hf_sub = suffix
                        .strip_prefix("ple_")
                        .and_then(|s| s.strip_suffix(".weight"))
                        .unwrap_or(suffix);
                    let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                    let shifted = arr.add_scalar(-1.0).as_dtype(Dtype::Bfloat16.as_i32());
                    shifted.eval();
                    weights.insert(format!("{p}.ple.{hf_sub}.weight"), shifted);
                }

                other => {
                    return Err(gguf_err(format!(
                        "unrecognized layer tensor `{name}` ({other})"
                    )));
                }
            }
            if let (Some((q_arr, q_dtype)), Some((k_arr, k_dtype))) = (
                pending_indexer_q.get(&layer_idx),
                pending_indexer_k.get(&layer_idx),
            ) {
                let qk = ops::concatenate_axis(&[q_arr, k_arr], 0);
                let combined_dtype = if is_quantized_gguf_type(*q_dtype) {
                    *q_dtype
                } else {
                    *k_dtype
                };
                pending_indexer_q.remove(&layer_idx);
                pending_indexer_k.remove(&layer_idx);
                insert_linear_or_pack(
                    format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                    qk,
                    combined_dtype,
                    true,
                    keep_quantized,
                    &mut packed_linears,
                    &mut weights,
                );
            }
            continue;
        }

        match name.as_str() {
            "token_embd.weight" => {
                let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                insert_linear_or_pack(
                    "model.embed_tokens.weight".to_string(),
                    arr,
                    dtype,
                    false,
                    keep_quantized,
                    &mut packed_linears,
                    &mut weights,
                );
            }
            "output.weight" => {
                let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                insert_linear_or_pack(
                    "lm_head.weight".to_string(),
                    arr,
                    dtype,
                    false,
                    keep_quantized,
                    &mut packed_linears,
                    &mut weights,
                );
            }
            "output_hc_norm.weight" => {
                let (arr, _, _) = dequant_gguf_array(&model_gguf, &name)?;
                let shifted = arr.add_scalar(-1.0).as_dtype(Dtype::Bfloat16.as_i32());
                shifted.eval();
                weights.insert(
                    "model.hyper_connection_mixer.hc_norm.weight".to_string(),
                    shifted,
                );
            }
            "output_hc_down.weight" => {
                let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                insert_linear_or_pack(
                    "model.hyper_connection_mixer.input_mix_weight_down.weight".to_string(),
                    arr,
                    dtype,
                    true,
                    keep_quantized,
                    &mut packed_linears,
                    &mut weights,
                );
            }
            "output_hc_up.weight" => {
                let (arr, dtype, _) = dequant_gguf_array(&model_gguf, &name)?;
                insert_linear_or_pack(
                    "model.hyper_connection_mixer.input_mix_weight_up.weight".to_string(),
                    arr,
                    dtype,
                    true,
                    keep_quantized,
                    &mut packed_linears,
                    &mut weights,
                );
            }
            other => {
                return Err(gguf_err(format!("unrecognized top-level tensor `{other}`")));
            }
        }
    }

    if !pending_indexer_q.is_empty() || !pending_indexer_k.is_empty() {
        return Err(gguf_err(
            "unpaired indexer.q_proj / indexer.k_proj tensor in checkpoint",
        ));
    }

    let packed_modules: Vec<String> = packed_linears.modules().map(str::to_owned).collect();
    options.skip_routed_experts = skip_routed;
    assign_qwen4_exp_tensors_inner(&mut model, weights, options, &packed_modules)?;
    if !packed_linears.is_empty() {
        let count = packed_linears.install(&mut model)?;
        tracing::info!("Qwen4-Exp GGUF: {count} projections and experts stay packed");
    }

    if let Some(hash) = gguf_hash {
        let table_info = model_gguf
            .tensor_info("per_layer_token_embd.weight")
            .ok_or_else(|| LoadError::MissingWeight("per_layer_token_embd.weight".into()))?;
        let dtype = table_info.dtype;
        let shape = &table_info.dimensions;
        if shape.len() != 2 {
            return Err(gguf_err(format!(
                "per_layer_token_embd.weight expected rank 2, got {shape:?}"
            )));
        }
        let rows = shape[0];
        let dim = shape[1] as usize;
        if rows as i64 != hash.rows {
            return Err(gguf_err(format!(
                "per_layer_token_embd.weight has {rows} rows, hash expects {}",
                hash.rows
            )));
        }
        let block_size = dtype.block_size();
        if block_size == 0 || dim % block_size != 0 {
            return Err(gguf_err(format!(
                "per_layer_token_embd.weight dim {dim} is not divisible by GGUF block size {block_size}"
            )));
        }
        let row_bytes = (dim / block_size) * dtype.type_size();
        let (shard_path, byte_range) = model_gguf
            .tensor_file_range("per_layer_token_embd.weight")
            .map_err(|e| gguf_err(e.to_string()))?;
        let file = Arc::new(std::fs::File::open(shard_path)?);
        let range = NgramRowRange {
            file,
            start: byte_range.start,
            rows,
            scales: None,
            biases: None,
        };
        let out_dtype = model
            .model
            .layers
            .iter()
            .map(|l| l.attn_hyper_connection.hc_norm.weight.as_ref().dtype())
            .next()
            .unwrap_or(Dtype::Bfloat16);
        let decoder: pmetal_runtime::disk_embedding::ExternalRowDecoder =
            Arc::new(move |bytes, row_count| {
                let floats =
                    pmetal_gguf::dequant::dequantize(bytes, dtype, &[row_count as i32, dim as i32])
                        .map_err(|e| {
                            pmetal_runtime::RuntimeError::Weights(format!("GGUF PLE dequant: {e}"))
                        })?;
                Ok(pmetal_runtime::InlineArray::from_f32_slice(
                    &floats,
                    &[row_count as i32, dim as i32],
                ))
            });
        let disk = Arc::new(DiskNgramRows::with_external_decoder(
            vec![range],
            dim,
            row_bytes,
            out_dtype,
            decoder,
        ));

        let ple_layer_idx = (config.ple_layer_ids[0] - 1) as usize;
        let ple = model
            .model
            .layers
            .get_mut(ple_layer_idx)
            .and_then(|l| l.ple.as_mut())
            .ok_or_else(|| gguf_err(format!("missing PLE module at layer {ple_layer_idx}")))?;
        ple.ple_embedding.hash = hash;
        ple.ple_embedding.ngram_embedding.dim = dim as i32;
        if ngram_rows_on_disk {
            ple.ple_embedding.ngram_embedding.weight = Param::new(None);
            ple.ple_embedding.ngram_embedding.disk = Some(disk);
        } else {
            let all: Vec<i32> = (0..rows as i32).collect();
            let resident = disk.gather(&all).map_err(LoadError::from)?;
            resident.eval();
            ple.ple_embedding.ngram_embedding.weight = Param::new(Some(resident));
            ple.ple_embedding.ngram_embedding.disk = None;
        }
    }

    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_gguf::GgufBuilder;
    use pmetal_runtime::compat::ModuleParametersExt;

    #[test]
    fn loads_tiny_qwen4_exp_gguf_and_matches_dense_logits() {
        let mut config = Qwen4ExpConfig {
            model_type: "qwen4_exp_text".to_string(),
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2, // 0: linear + PLE, 1: indexed attention
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            hidden_act: "silu".to_string(),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            rope_theta: Some(10_000.0),
            partial_rotary_factor: Some(0.5),
            layer_types: Some(vec![
                "linear_attention".to_string(),
                "indexed_attention".to_string(),
            ]),
            full_attention_interval: 2,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            output_gate_type: Some("sigmoid".to_string()),
            moe_intermediate_size: 8,
            shared_expert_intermediate_size: 8,
            num_experts: 4,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            hc_count: 2,
            hc_lowrank: 8,
            ple_layer_ids: vec![1],
            ple_embed_dim: Some(16),
            ple_conv_kernel_size: 2,
            ngram_size: 3,
            heads_per_ngram: 2, // 4 heads * dim 4 = 16
            ngram_vocab_size_base: 11,
            make_ngram_vocab_size_divisible_by: 4,
            seed: 42,
            eos_token_id: Some(TokenIds::One(0)),
            mtp_num_hidden_layers: Some(1),
            indexer_n_heads: Some(2),
            indexer_kv_heads: Some(1),
            indexer_head_dim: Some(8),
            indexer_budget: Some(8),
            indexer_compress_ratio: Some(4),
            ..Qwen4ExpConfig::default()
        };
        config.normalize();
        config.validate().unwrap();

        let mut reference =
            Qwen4ExpForCausalLM::new(config.clone()).expect("construct reference model");
        // Put reference parameters in BF16 and populate an explicit deterministic
        // PLE table + weights.
        let hash = reference.model.layers[0]
            .ple
            .as_ref()
            .unwrap()
            .ple_embedding
            .hash
            .clone();
        let ple_rows = hash.rows as usize;
        let ple_dim = (config.ple_embed_dim() / config.ngram_heads()) as usize;
        let ple_data: Vec<f32> = (0..ple_rows * ple_dim)
            .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.02)
            .collect();
        let ple_arr = Array::from_slice(&ple_data, &[ple_rows as i32, ple_dim as i32])
            .as_dtype(Dtype::Bfloat16.as_i32());
        ple_arr.eval();
        reference.model.layers[0]
            .ple
            .as_mut()
            .unwrap()
            .ple_embedding
            .ngram_embedding
            .weight = Param::new(Some(ple_arr.clone()));

        let params = reference.flatten_params();
        let get_p = |k: &str| &params[k];
        let mut builder = GgufBuilder::with_model("qwen4exp", "tiny-qwen4");
        builder.add_metadata("qwen4exp.block_count", MetadataValue::Uint32(3));
        builder.add_metadata("qwen4exp.nextn_predict_layers", MetadataValue::Uint32(1));
        builder.add_metadata(
            "qwen4exp.embedding_length",
            MetadataValue::Uint32(config.hidden_size as u32),
        );
        builder.add_metadata(
            "qwen4exp.context_length",
            MetadataValue::Uint32(config.max_position_embeddings as u32),
        );
        builder.add_metadata(
            "qwen4exp.attention.head_count",
            MetadataValue::Uint32(config.num_attention_heads as u32),
        );
        builder.add_metadata(
            "qwen4exp.attention.head_count_kv",
            MetadataValue::Uint32(config.num_key_value_heads as u32),
        );
        builder.add_metadata(
            "qwen4exp.attention.key_length",
            MetadataValue::Uint32(config.head_dim as u32),
        );
        builder.add_metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(config.rms_norm_eps),
        );
        builder.add_metadata("qwen4exp.rope.freq_base", MetadataValue::Float32(10_000.0));
        builder.add_metadata("qwen4exp.rope.dimension_count", MetadataValue::Uint32(4));
        builder.add_metadata("qwen4exp.full_attention_interval", MetadataValue::Uint32(2));
        builder.add_metadata(
            "qwen4exp.attention.recurrent_layers",
            MetadataValue::Array(vec![
                MetadataValue::Bool(true),
                MetadataValue::Bool(false),
                MetadataValue::Bool(false),
            ]),
        );
        builder.add_metadata(
            "qwen4exp.attention.compress_ratios",
            MetadataValue::Array(vec![
                MetadataValue::Int32(0),
                MetadataValue::Int32(4),
                MetadataValue::Int32(4),
            ]),
        );
        builder.add_metadata("qwen4exp.ssm.conv_kernel", MetadataValue::Uint32(4));
        builder.add_metadata("qwen4exp.ssm.state_size", MetadataValue::Uint32(4));
        builder.add_metadata("qwen4exp.ssm.group_count", MetadataValue::Uint32(2));
        builder.add_metadata("qwen4exp.ssm.time_step_rank", MetadataValue::Uint32(4));
        builder.add_metadata("qwen4exp.ssm.inner_size", MetadataValue::Uint32(16));
        builder.add_metadata(
            "qwen4exp.expert_count",
            MetadataValue::Uint32(config.num_experts as u32),
        );
        builder.add_metadata(
            "qwen4exp.expert_used_count",
            MetadataValue::Uint32(config.num_experts_per_tok as u32),
        );
        builder.add_metadata(
            "qwen4exp.expert_feed_forward_length",
            MetadataValue::Uint32(config.moe_intermediate_size as u32),
        );
        builder.add_metadata(
            "qwen4exp.expert_shared_feed_forward_length",
            MetadataValue::Uint32(config.shared_expert_intermediate_size as u32),
        );
        builder.add_metadata("qwen4exp.hyper_connection.count", MetadataValue::Uint32(2));
        builder.add_metadata(
            "qwen4exp.hyper_connection.low_rank",
            MetadataValue::Uint32(8),
        );
        builder.add_metadata(
            "qwen4exp.attention.indexer.head_count",
            MetadataValue::Uint32(2),
        );
        builder.add_metadata(
            "qwen4exp.attention.indexer.key_length",
            MetadataValue::Uint32(8),
        );
        builder.add_metadata("qwen4exp.attention.indexer.top_k", MetadataValue::Uint32(8));
        builder.add_metadata(
            "qwen4exp.ple.layers",
            MetadataValue::Array(vec![MetadataValue::Int32(0)]),
        );
        builder.add_metadata("qwen4exp.ple.ngram_size", MetadataValue::Uint32(3));
        builder.add_metadata("qwen4exp.ple.heads_per_ngram", MetadataValue::Uint32(2));
        builder.add_metadata("qwen4exp.ple.conv_kernel", MetadataValue::Uint32(2));
        builder.add_metadata("qwen4exp.ple.eos_token_id", MetadataValue::Int64(0));
        builder.add_metadata(
            "qwen4exp.embedding_length_per_layer_input",
            MetadataValue::Uint32(ple_dim as u32),
        );
        builder.add_metadata(
            "qwen4exp.ple.layer_multipliers",
            MetadataValue::Array(
                hash.multipliers
                    .iter()
                    .map(|&v| MetadataValue::Int64(v))
                    .collect(),
            ),
        );
        builder.add_metadata(
            "qwen4exp.ple.head_offsets",
            MetadataValue::Array(
                hash.head_offsets
                    .iter()
                    .map(|&v| MetadataValue::Int64(v))
                    .collect(),
            ),
        );
        builder.add_metadata(
            "qwen4exp.ple.head_vocab_sizes",
            MetadataValue::Array(
                hash.head_vocab_sizes
                    .iter()
                    .map(|&v| MetadataValue::Int64(v))
                    .collect(),
            ),
        );

        let tokens: Vec<MetadataValue> = (0..config.vocab_size)
            .map(|i| MetadataValue::String(format!("tok{i}")))
            .collect();
        builder.add_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens));

        // Helper to read f32 vec in row-major order + reverse shape for GgufBuilder.
        let as_vec = |a: &Array| -> Vec<f32> {
            let f = a.as_dtype(Dtype::Float32.as_i32());
            f.eval();
            f.as_slice::<f32>().to_vec()
        };
        let add_f32 = |b: &mut GgufBuilder, name: &str, arr: &Array| {
            let dims: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
            b.add_f32_tensor(name, dims, as_vec(arr));
        };
        let permute_v_1d = |a: &Array| a.reshape(&[2, 2]).transpose_axes(&[1, 0]).reshape(&[4]);
        let permute_v_rows = |a: &Array, dim: i32| {
            let cols = a.dim(1);
            a.reshape(&[2, 2, dim, cols])
                .transpose_axes(&[1, 0, 2, 3])
                .reshape(&[4 * dim, cols])
        };
        let permute_v_cols = |a: &Array, dim: i32| {
            let rows = a.dim(0);
            a.reshape(&[rows, 2, 2, dim])
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[rows, 4 * dim])
        };

        add_f32(
            &mut builder,
            "token_embd.weight",
            get_p("model.embed_tokens.weight"),
        );
        add_f32(&mut builder, "output.weight", get_p("lm_head.weight"));
        add_f32(
            &mut builder,
            "output_hc_norm.weight",
            &get_p("model.hyper_connection_mixer.hc_norm.weight").add_scalar(1.0),
        );
        add_f32(
            &mut builder,
            "output_hc_down.weight",
            get_p("model.hyper_connection_mixer.input_mix_weight_down.weight"),
        );
        add_f32(
            &mut builder,
            "output_hc_up.weight",
            get_p("model.hyper_connection_mixer.input_mix_weight_up.weight"),
        );
        add_f32(&mut builder, "per_layer_token_embd.weight", &ple_arr);

        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            for (g_hc, h_hc) in [
                ("attn", "attn_hyper_connection"),
                ("ffn", "mlp_hyper_connection"),
            ] {
                add_f32(
                    &mut builder,
                    &format!("blk.{l}.hc_{g_hc}_norm.weight"),
                    &get_p(&format!("{p}.{h_hc}.hc_norm.weight")).add_scalar(1.0),
                );
                add_f32(
                    &mut builder,
                    &format!("blk.{l}.hc_{g_hc}_up.weight"),
                    get_p(&format!("{p}.{h_hc}.input_mix_weight_up.weight")),
                );
                let down_inj = ops::concatenate_axis(
                    &[
                        get_p(&format!("{p}.{h_hc}.input_mix_weight_down.weight")),
                        get_p(&format!("{p}.{h_hc}.block_inject_weight.weight")),
                    ],
                    0,
                );
                add_f32(
                    &mut builder,
                    &format!("blk.{l}.hc_{g_hc}_down_inject.weight"),
                    &down_inj,
                );
            }

            add_f32(
                &mut builder,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                get_p(&format!("{p}.mlp.gate.weight")),
            );
            add_f32(
                &mut builder,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                &get_p(&format!("{p}.mlp.shared_expert_gate.weight"))
                    .reshape(&[config.hidden_size]),
            );
            for (gs, hs) in [
                ("ffn_gate_shexp.weight", "shared_expert.gate_proj.weight"),
                ("ffn_up_shexp.weight", "shared_expert.up_proj.weight"),
                ("ffn_down_shexp.weight", "shared_expert.down_proj.weight"),
                ("ffn_gate_exps.weight", "switch_mlp.gate_proj.weight"),
                ("ffn_up_exps.weight", "switch_mlp.up_proj.weight"),
                ("ffn_down_exps.weight", "switch_mlp.down_proj.weight"),
            ] {
                add_f32(
                    &mut builder,
                    &format!("blk.{l}.{gs}"),
                    get_p(&format!("{p}.mlp.{hs}")),
                );
            }
        }

        // Layer 0: linear attention + PLE.
        {
            let p = "model.layers.0";
            let qkv = get_p(&format!("{p}.linear_attn.in_proj_qkv.weight"));
            let qk = qkv.slice(&[0, 0], &[16, 16]);
            let v = permute_v_rows(&qkv.slice(&[16, 0], &[32, 16]), 4);
            let z = permute_v_rows(get_p(&format!("{p}.linear_attn.in_proj_z.weight")), 4);
            let qkv_gate = ops::concatenate_axis(&[&qk, &v, &z], 0);
            add_f32(&mut builder, "blk.0.attn_qkv_gate.weight", &qkv_gate);

            let b = permute_v_rows(get_p(&format!("{p}.linear_attn.in_proj_b.weight")), 1);
            let a = permute_v_rows(get_p(&format!("{p}.linear_attn.in_proj_a.weight")), 1);
            add_f32(
                &mut builder,
                "blk.0.ssm_beta_alpha.weight",
                &ops::concatenate_axis(&[&b, &a], 0),
            );
            add_f32(
                &mut builder,
                "blk.0.ssm_out.weight",
                &permute_v_cols(get_p(&format!("{p}.linear_attn.out_proj.weight")), 4),
            );
            let conv = get_p(&format!("{p}.linear_attn.conv1d.weight")).reshape(&[32, 4]);
            let conv_qk = conv.slice(&[0, 0], &[16, 4]);
            let conv_v = permute_v_rows(&conv.slice(&[16, 0], &[32, 4]), 4);
            add_f32(
                &mut builder,
                "blk.0.ssm_conv1d.weight",
                &ops::concatenate_axis(&[&conv_qk, &conv_v], 0),
            );
            let a_log = permute_v_1d(get_p(&format!("{p}.linear_attn.a_log")));
            let ssm_a = ops::exp(&a_log).mul_scalar(-1.0);
            add_f32(&mut builder, "blk.0.ssm_a", &ssm_a);
            add_f32(
                &mut builder,
                "blk.0.ssm_dt.bias",
                &permute_v_1d(get_p(&format!("{p}.linear_attn.dt_bias"))),
            );
            add_f32(
                &mut builder,
                "blk.0.ssm_norm.weight",
                get_p(&format!("{p}.linear_attn.norm.weight")),
            );

            add_f32(
                &mut builder,
                "blk.0.ple_key.weight",
                get_p(&format!("{p}.ple.key_proj.weight")),
            );
            add_f32(
                &mut builder,
                "blk.0.ple_value.weight",
                get_p(&format!("{p}.ple.value_proj.weight")),
            );
            add_f32(
                &mut builder,
                "blk.0.ple_conv1d.weight",
                &get_p(&format!("{p}.ple.conv1d.weight")).reshape(&[32, 2]),
            );
            for ns in ["norm_key", "norm_query", "norm_conv"] {
                let gs = format!("blk.0.ple_{ns}.weight");
                add_f32(
                    &mut builder,
                    &gs,
                    &get_p(&format!("{p}.ple.{ns}.weight")).add_scalar(1.0),
                );
            }
        }

        // Layer 1: indexed attention.
        {
            let p = "model.layers.1";
            for (gs, hs) in [
                ("attn_q.weight", "q_proj.weight"),
                ("attn_k.weight", "k_proj.weight"),
                ("attn_v.weight", "v_proj.weight"),
                ("attn_output.weight", "o_proj.weight"),
                ("attn_q_norm.weight", "q_norm.weight"),
                ("attn_k_norm.weight", "k_norm.weight"),
            ] {
                add_f32(
                    &mut builder,
                    &format!("blk.1.{gs}"),
                    get_p(&format!("{p}.self_attn.{hs}")),
                );
            }
            let iq = get_p(&format!("{p}.self_attn.indexer.index_qk_proj.weight"));
            let iq_rows = config.indexer_n_heads.unwrap() * config.indexer_head_dim.unwrap();
            let ik_rows = config.indexer_head_dim.unwrap();
            add_f32(
                &mut builder,
                "blk.1.indexer.q_proj.weight",
                &iq.slice(&[0, 0], &[iq_rows, 16]),
            );
            add_f32(
                &mut builder,
                "blk.1.indexer.k_proj.weight",
                &iq.slice(&[iq_rows, 0], &[iq_rows + ik_rows, 16]),
            );
            add_f32(
                &mut builder,
                "blk.1.indexer.q_norm.weight",
                &get_p(&format!("{p}.self_attn.indexer.q_layernorm.weight")).add_scalar(1.0),
            );
            add_f32(
                &mut builder,
                "blk.1.indexer.k_norm.weight",
                &get_p(&format!("{p}.self_attn.indexer.k_layernorm.weight")).add_scalar(1.0),
            );
        }

        // Layer 2: MTP block (must be skipped by loader).
        builder.add_f32_tensor("blk.2.nextn.enorm.weight", vec![16], vec![1.0; 16]);

        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("tiny-qwen4.gguf");
        std::fs::write(&gguf_path, builder.build_to_bytes().unwrap()).unwrap();

        let mut loaded = load_qwen4_exp_gguf(
            dir.path(),
            Qwen4ExpLoadOptions {
                ngram_rows_on_disk: true,
                ple_offload: Some(PleOffloadMode::On),
                keep_quantized: false,
                ..Default::default()
            },
        )
        .expect("load tiny qwen4exp gguf");

        let input_ids = Array::from_slice(&[1i32, 5, 12, 3], &[1, 4]);
        let ref_logits = reference.forward(&input_ids, None).unwrap();
        let got_logits = loaded.forward(&input_ids, None).unwrap();
        ref_logits.eval();
        got_logits.eval();
        let diff = ref_logits
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&got_logits.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max(None);
        diff.eval();
        let max_diff = diff.item::<f32>();
        assert!(
            max_diff < 5e-2,
            "GGUF vs reference logits diverged: max_diff={max_diff}"
        );
    }
}
