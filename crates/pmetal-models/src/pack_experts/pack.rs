//! Main `pack_experts` packing entry point.

#[allow(unused_imports)]
use super::*;

#[derive(Debug, Clone, Copy)]
enum SourceQuant {
    Affine {
        bits: u32,
        group_size: usize,
    },
    U8 {
        format: PackFormat,
        scales_suffix: &'static str,
        global_suffix: Option<&'static str>,
    },
}

fn replace_weight_suffix(key: &str, suffix: &str) -> String {
    let base = key.strip_suffix(".weight").unwrap_or(key);
    format!("{base}.{suffix}")
}

fn derive_sibling_source(weight_source: &TensorSource, suffix: &str) -> TensorSource {
    TensorSource {
        key: replace_weight_suffix(&weight_source.key, suffix),
        slice: weight_source.slice.as_ref().map(|s| TensorSliceSpec {
            expert_idx: s.expert_idx,
            row_offset: 0,
            row_count: s.row_count,
            col_offset: 0,
            col_count: 0,
            transpose: s.transpose,
            interleave_phase: s.interleave_phase,
        }),
    }
}

fn config_u8_format_hint(config: &serde_json::Value, mc: &serde_json::Value) -> Option<PackFormat> {
    for q in [
        config.get("quantization"),
        mc.get("quantization"),
        config.get("quantization_config"),
        mc.get("quantization_config"),
    ]
    .into_iter()
    .flatten()
    {
        for field in ["mode", "quant_method", "moe_quant_format", "fmt"] {
            if let Some(val) = q.get(field).and_then(|v| v.as_str()) {
                let lower = val.to_ascii_lowercase();
                if lower.contains("nvfp4") {
                    return Some(PackFormat::NvFp4);
                }
                if lower.contains("mxfp4") {
                    return Some(PackFormat::MxFp4);
                }
                if lower.contains("mxfp8") || lower == "fp8" || lower == "e4m3" {
                    return Some(PackFormat::MxFp8);
                }
                if lower == "int8_row" || lower == "int8-row" {
                    return Some(PackFormat::Int8Row);
                }
                if lower == "int4_row" || lower == "int4-row" {
                    return Some(PackFormat::Int4Row);
                }
            }
        }
    }
    None
}

/// Pack expert weights from a safetensors model directory into per-layer binary
/// files suitable for fast parallel `pread()` access during SSD-offloaded
/// MoE inference.
///
/// # Arguments
///
/// * `model_dir` – HuggingFace model directory containing `config.json` and
///   one or more `.safetensors` files (or an index JSON).
/// * `output_dir` – Destination directory; created if it does not exist.
/// * `bits` – Target bit width for weight quantization (`2`, `4`, or `8`).
///   Defaults to `4` when `None`. Full-precision models (and affine quantized
///   checkpoints whose bit width differs from `bits`) are quantized on the fly.
///
/// # Errors
///
/// Returns an error if the model directory cannot be read, if required config
/// keys are missing, if any tensor size mismatches the expected layout, or if
/// the final file-size verification fails.
pub fn pack_experts(model_dir: &Path, output_dir: &Path, bits: Option<u8>) -> Result<()> {
    let bits = match bits.unwrap_or(4) {
        8 => PackedBits::Eight,
        4 => PackedBits::Four,
        2 => PackedBits::Two,
        b => bail!("unsupported bit width: {b} (must be 2, 4, or 8)"),
    };

    // ── 1. Read config.json & discover tensors ───────────────────────────────
    let config_text =
        fs::read_to_string(model_dir.join("config.json")).context("Failed to read config.json")?;
    let config: serde_json::Value =
        serde_json::from_str(&config_text).context("Failed to parse config.json")?;

    // Some VLM checkpoints wrap model config under `text_config`.
    let mc = config.get("text_config").unwrap_or(&config);

    let num_layers = field_usize(mc, "num_hidden_layers")?;
    let hidden_size = field_usize(mc, "hidden_size")?;
    // Latent MoE (e.g. Nemotron-H) projects inputs to `moe_latent_size` before the experts.
    let hidden_dim = mc
        .get("moe_latent_size")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(hidden_size);
    let num_experts = field_usize_any(
        mc,
        &["num_experts", "n_routed_experts", "num_local_experts"],
    )?;
    let intermediate = field_usize_any(mc, &["moe_intermediate_size", "intermediate_size"])?;

    let index_path = model_dir.join("model.safetensors.index.json");
    let shard_map: HashMap<String, String> = if index_path.exists() {
        pmetal_core::safetensors_index::ShardIndex::read(&index_path)
            .context("Failed to read index.json")?
            .weight_map
            .into_iter()
            .collect()
    } else {
        HashMap::new()
    };

    let tensor_names = collect_tensor_names(&shard_map, model_dir)?;
    let tensor_layout =
        ExpertTensorLayout::detect_from_names(tensor_names.iter().map(String::as_str))?;

    // Actual MoE layer indices from the checkpoint's tensor names first; fall
    // back to config schedule only if detection yields nothing.
    let mut moe_layers = tensor_layout.detect_moe_layers(tensor_names.iter().map(String::as_str));
    if moe_layers.is_empty() {
        let step = mc
            .get("decoder_sparse_step")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let first_dense = mc
            .get("first_k_dense_replace")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mlp_only: Vec<usize> = mc
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|i| i as usize))
                    .collect()
            })
            .unwrap_or_default();
        moe_layers = (first_dense..num_layers)
            .filter(|&l| (step == 1 || (l + 1) % step == 0) && !mlp_only.contains(&l))
            .collect();
    }

    if moe_layers.is_empty() {
        bail!(
            "No MoE layers found — check config.json fields \
             (num_experts / n_routed_experts / num_local_experts) and checkpoint tensors"
        );
    }

    // ── 2. Probe source quantization format (if pre-quantized) ───────────────
    let mut shard_readers: HashMap<String, ShardReader> = HashMap::new();
    let probe_source = tensor_layout.resolve_source(
        moe_layers[0],
        0,
        ProjectionKind::Up,
        ComponentField::Weight,
        hidden_dim,
        intermediate,
    );
    let weight_sn = resolve_shard(&probe_source.key, &shard_map, model_dir)
        .ok_or_else(|| anyhow::anyhow!("Missing source tensor `{}`", probe_source.key))?;
    let w_info = {
        let reader = ensure_shard_reader(&weight_sn, model_dir, &mut shard_readers)?;
        reader
            .tensors
            .get(&probe_source.key)
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!("Missing tensor `{}` in {weight_sn}", probe_source.key)
            })?
    };

    const SCALE_SUFFIXES: &[&str] = &["scales", "weight_scale_inv", "weight_scale"];
    const GLOBAL_SUFFIXES: &[&str] = &["global_scale", "weight_scale_2"];
    let found_scales_suffix = SCALE_SUFFIXES.iter().copied().find(|suffix| {
        let candidate = replace_weight_suffix(&probe_source.key, suffix);
        tensor_names.iter().any(|n| n == &candidate)
    });
    let found_global_suffix = GLOBAL_SUFFIXES.iter().copied().find(|suffix| {
        let candidate = replace_weight_suffix(&probe_source.key, suffix);
        tensor_names.iter().any(|n| n == &candidate)
    });

    let source_quant = if matches!(
        w_info.dtype,
        safetensors::Dtype::U8 | safetensors::Dtype::F8_E4M3
    ) {
        let Some(scales_suffix) = found_scales_suffix else {
            bail!(
                "Unscaled U8/FP8 expert tensor `{}` has no sibling .scales / .weight_scale_inv / .weight_scale tensor",
                probe_source.key
            );
        };
        let scales_key = replace_weight_suffix(&probe_source.key, scales_suffix);
        let scales_sn = resolve_shard(&scales_key, &shard_map, model_dir)
            .ok_or_else(|| anyhow::anyhow!("Missing scales tensor `{scales_key}`"))?;
        let s_info = {
            let reader = ensure_shard_reader(&scales_sn, model_dir, &mut shard_readers)?;
            reader.tensors.get(&scales_key).cloned().ok_or_else(|| {
                anyhow::anyhow!("Missing scales tensor `{scales_key}` in {scales_sn}")
            })?
        };
        let w_rows = if w_info.shape.len() == 3 {
            intermediate
        } else {
            w_info.shape.first().copied().unwrap_or(0)
        };
        let w_cols = w_info.shape.last().copied().unwrap_or(0);
        let (s_rows, s_cols) = match s_info.shape.as_slice() {
            [] => (1, 1),
            [n] => (1, *n),
            [r, c] => (*r, *c),
            [_, r, c] => (*r, *c),
            other => bail!("Unsupported scales shape {other:?} for `{scales_key}`"),
        };
        let format = infer_u8_pack_format(
            w_info.dtype,
            w_cols,
            s_rows,
            s_cols,
            w_rows,
            s_info.dtype,
            found_global_suffix.is_some(),
            config_u8_format_hint(&config, mc),
        )?;
        Some(SourceQuant::U8 {
            format,
            scales_suffix,
            global_suffix: found_global_suffix,
        })
    } else if w_info.dtype == safetensors::Dtype::U32 && found_scales_suffix == Some("scales") {
        let probe_scales_source = tensor_layout.resolve_source(
            moe_layers[0],
            0,
            ProjectionKind::Up,
            ComponentField::Scales,
            hidden_dim,
            intermediate,
        );
        let packed_cols = *w_info
            .shape
            .last()
            .ok_or_else(|| anyhow::anyhow!("Invalid shape for `{}`", probe_source.key))?;
        let scales_sn =
            resolve_shard(&probe_scales_source.key, &shard_map, model_dir).ok_or_else(|| {
                anyhow::anyhow!("Missing scales tensor `{}`", probe_scales_source.key)
            })?;
        let s_info = {
            let reader = ensure_shard_reader(&scales_sn, model_dir, &mut shard_readers)?;
            reader
                .tensors
                .get(&probe_scales_source.key)
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Missing scales tensor `{}` in {scales_sn}",
                        probe_scales_source.key
                    )
                })?
        };
        let scale_cols = *s_info.shape.last().ok_or_else(|| {
            anyhow::anyhow!("Invalid scales shape for `{}`", probe_scales_source.key)
        })?;
        let src_pf = hidden_dim / packed_cols.max(1);
        let src_bits = match src_pf {
            4 => 8u32,
            8 => 4u32,
            16 => 2u32,
            other => bail!(
                "Unsupported source pack factor {other} in `{}` (hidden={hidden_dim}, packed_cols={packed_cols})",
                probe_source.key
            ),
        };
        let src_group_size = hidden_dim / scale_cols.max(1);
        Some(SourceQuant::Affine {
            bits: src_bits,
            group_size: src_group_size,
        })
    } else {
        None
    };

    let config_group_size = [
        config.get("quantization"),
        mc.get("quantization"),
        config.get("quantization_config"),
        mc.get("quantization_config"),
    ]
    .into_iter()
    .flatten()
    .find_map(|q| q.get("group_size").and_then(|v| v.as_u64()))
    .map(|v| v as usize);

    let group_size = if let Some(SourceQuant::Affine {
        group_size: src_gs, ..
    }) = source_quant
    {
        src_gs
    } else if let Some(gs) = config_group_size {
        if hidden_dim % gs == 0 && intermediate % gs == 0 {
            gs
        } else if hidden_dim % 64 == 0 && intermediate % 64 == 0 {
            64
        } else {
            32
        }
    } else if hidden_dim % 64 == 0 && intermediate % 64 == 0 {
        64
    } else {
        32
    };

    if matches!(source_quant, Some(SourceQuant::Affine { .. }))
        && !matches!(
            tensor_layout,
            ExpertTensorLayout::SplitPerExpert { .. }
                | ExpertTensorLayout::SplitPlainPerExpert { .. }
                | ExpertTensorLayout::StackedSwitchMlp { .. }
                | ExpertTensorLayout::StackedPlainSwitchMlp { .. }
        )
    {
        bail!(
            "Pre-quantized `{}` expert layout is not supported for repacking; \
             pack from BF16/F16/F32 or MLX switch_mlp/split weights",
            tensor_layout.describe()
        );
    }

    let kind = tensor_layout.kind();
    let model_name = model_dir
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    let layout = ExpertPackLayout::new_with_kind(
        model_name,
        num_layers,
        num_experts,
        hidden_dim,
        intermediate,
        group_size,
        bits,
        moe_layers.clone(),
        kind,
    );

    tracing::info!(
        model = %layout.model_name,
        kind = ?kind,
        tensor_layout = tensor_layout.describe(),
        moe_layers = moe_layers.len(),
        num_layers,
        num_experts,
        hidden_dim,
        intermediate,
        group_size,
        bits = bits.bit_width(),
        expert_mb = layout.expert_size as f64 / 1e6,
        layer_gb = (layout.expert_size * num_experts) as f64 / 1e9,
        "Expert pack layout"
    );

    fs::create_dir_all(output_dir).context("Failed to create output directory")?;

    // ── 3. Pack each MoE layer ────────────────────────────────────────────────
    let record = &layout.record;
    let gated_components: &[(ProjectionKind, ComponentField, &ExpertComponent)] = &[
        (
            ProjectionKind::Gate,
            ComponentField::Weight,
            &record.gate_weight,
        ),
        (
            ProjectionKind::Gate,
            ComponentField::Scales,
            &record.gate_scales,
        ),
        (
            ProjectionKind::Gate,
            ComponentField::Biases,
            &record.gate_biases,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Weight,
            &record.up_weight,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Scales,
            &record.up_scales,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Biases,
            &record.up_biases,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Weight,
            &record.down_weight,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Scales,
            &record.down_scales,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Biases,
            &record.down_biases,
        ),
    ];
    let plain_components: &[(ProjectionKind, ComponentField, &ExpertComponent)] = &[
        (
            ProjectionKind::Up,
            ComponentField::Weight,
            &record.up_weight,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Scales,
            &record.up_scales,
        ),
        (
            ProjectionKind::Up,
            ComponentField::Biases,
            &record.up_biases,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Weight,
            &record.down_weight,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Scales,
            &record.down_scales,
        ),
        (
            ProjectionKind::Down,
            ComponentField::Biases,
            &record.down_biases,
        ),
    ];
    let components = match kind {
        ExpertPackKind::Gated => gated_components,
        ExpertPackKind::Plain => plain_components,
    };

    let total = moe_layers.len();
    for (progress, &layer_idx) in moe_layers.iter().enumerate() {
        tracing::info!(
            progress = progress + 1,
            total,
            layer_idx,
            "Packing expert layer"
        );

        let layer_path = layout.layer_file_path(output_dir, layer_idx);
        let mut layer_file = fs::File::create(&layer_path)
            .with_context(|| format!("Cannot create {}", layer_path.display()))?;
        let total_layer_bytes = layout.expert_size * num_experts;
        layer_file
            .set_len(total_layer_bytes as u64)
            .with_context(|| format!("set_len failed for {}", layer_path.display()))?;

        for expert_idx in 0..num_experts {
            let expert_base = layout.expert_offset(expert_idx);

            for (projection, field, component) in components {
                let source = tensor_layout.resolve_source(
                    layer_idx,
                    expert_idx,
                    *projection,
                    *field,
                    hidden_dim,
                    intermediate,
                );
                let file_offset = (expert_base + component.offset) as u64;

                if let Some(sq) = source_quant {
                    match sq {
                        SourceQuant::U8 {
                            format,
                            scales_suffix,
                            global_suffix,
                        } => {
                            if *field == ComponentField::Weight {
                                let scales_source = derive_sibling_source(&source, scales_suffix);
                                let w_sn = resolve_shard(&source.key, &shard_map, model_dir)
                                    .ok_or_else(|| anyhow::anyhow!("Missing `{}`", source.key))?;
                                let w_view =
                                    ensure_shard_reader(&w_sn, model_dir, &mut shard_readers)?
                                        .read_matrix_data(&source)?
                                        .ok_or_else(|| {
                                            anyhow::anyhow!("Missing `{}`", source.key)
                                        })?;
                                let s_sn = resolve_shard(&scales_source.key, &shard_map, model_dir)
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("Missing `{}`", scales_source.key)
                                    })?;
                                let s_view = {
                                    let reader =
                                        ensure_shard_reader(&s_sn, model_dir, &mut shard_readers)?;
                                    let is_scalar =
                                        reader.tensors.get(&scales_source.key).is_some_and(|t| {
                                            t.shape.is_empty()
                                                || (t.shape.len() == 1 && t.shape[0] == 1)
                                        });
                                    if is_scalar {
                                        let v = reader
                                            .read_scalar_f32(&scales_source.key)?
                                            .ok_or_else(|| {
                                                anyhow::anyhow!("Missing `{}`", scales_source.key)
                                            })?;
                                        MatrixDataView {
                                            dtype: safetensors::Dtype::F32,
                                            rows: 1,
                                            cols: 1,
                                            data: v.to_le_bytes().to_vec(),
                                        }
                                    } else {
                                        reader.read_matrix_data(&scales_source)?.ok_or_else(
                                            || anyhow::anyhow!("Missing `{}`", scales_source.key),
                                        )?
                                    }
                                };
                                let global_scale = if let Some(gs_suffix) = global_suffix {
                                    let gs_key = replace_weight_suffix(&source.key, gs_suffix);
                                    if let Some(gs_sn) =
                                        resolve_shard(&gs_key, &shard_map, model_dir)
                                    {
                                        ensure_shard_reader(&gs_sn, model_dir, &mut shard_readers)?
                                            .read_scalar_f32(&gs_key)?
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                quantize_and_write_u8_matrix(
                                    &mut layer_file,
                                    &w_view,
                                    &s_view,
                                    global_scale,
                                    &source.key,
                                    Some(format),
                                    component,
                                    file_offset,
                                    bits,
                                    group_size,
                                )?;
                            }
                            continue;
                        }
                        SourceQuant::Affine {
                            bits: src_bits,
                            group_size: src_gs,
                        } => {
                            if src_bits == bits.bit_width() && src_gs == group_size {
                                let Some(sn) = resolve_shard(&source.key, &shard_map, model_dir)
                                else {
                                    if *field == ComponentField::Biases {
                                        write_zeros(&mut layer_file, file_offset, component.size)?;
                                        continue;
                                    }
                                    bail!(
                                        "Missing source tensor `{}` for layer {layer_idx} expert {expert_idx}",
                                        source.key
                                    );
                                };
                                let reader =
                                    ensure_shard_reader(&sn, model_dir, &mut shard_readers)?;
                                copy_prequantized_component(
                                    &mut layer_file,
                                    reader,
                                    &source,
                                    *field,
                                    component,
                                    file_offset,
                                )?;
                            } else if *field == ComponentField::Weight {
                                // Cross-bit repacking (e.g. 4-bit MLX -> 8-bit or 2-bit SSD pack):
                                // dequantize affine source and quantize to target bit width.
                                let scales_source = tensor_layout.resolve_source(
                                    layer_idx,
                                    expert_idx,
                                    *projection,
                                    ComponentField::Scales,
                                    hidden_dim,
                                    intermediate,
                                );
                                let biases_source = tensor_layout.resolve_source(
                                    layer_idx,
                                    expert_idx,
                                    *projection,
                                    ComponentField::Biases,
                                    hidden_dim,
                                    intermediate,
                                );
                                let (w_view, s_view, b_view) = {
                                    let w_sn = resolve_shard(&source.key, &shard_map, model_dir)
                                        .ok_or_else(|| {
                                            anyhow::anyhow!("Missing `{}`", source.key)
                                        })?;
                                    let w_v =
                                        ensure_shard_reader(&w_sn, model_dir, &mut shard_readers)?
                                            .read_matrix_data(&source)?
                                            .ok_or_else(|| {
                                                anyhow::anyhow!("Missing `{}`", source.key)
                                            })?;
                                    let s_sn =
                                        resolve_shard(&scales_source.key, &shard_map, model_dir)
                                            .ok_or_else(|| {
                                                anyhow::anyhow!("Missing `{}`", scales_source.key)
                                            })?;
                                    let s_v =
                                        ensure_shard_reader(&s_sn, model_dir, &mut shard_readers)?
                                            .read_matrix_data(&scales_source)?
                                            .ok_or_else(|| {
                                                anyhow::anyhow!("Missing `{}`", scales_source.key)
                                            })?;
                                    let b_v = match resolve_shard(
                                        &biases_source.key,
                                        &shard_map,
                                        model_dir,
                                    ) {
                                        Some(b_sn) => ensure_shard_reader(
                                            &b_sn,
                                            model_dir,
                                            &mut shard_readers,
                                        )?
                                        .read_matrix_data(&biases_source)?,
                                        None => None,
                                    };
                                    (w_v, s_v, b_v)
                                };
                                let (out_dim, in_dim, weights_f32) = decode_affine_to_f32(
                                    &w_view,
                                    &s_view,
                                    b_view.as_ref(),
                                    &source.key,
                                    src_bits,
                                    src_gs,
                                )?;
                                quantize_and_write_f32(
                                    &mut layer_file,
                                    &weights_f32,
                                    out_dim,
                                    in_dim,
                                    &source.key,
                                    component,
                                    file_offset,
                                    bits,
                                    group_size,
                                )?;
                            }
                            continue;
                        }
                    }
                }

                if *field == ComponentField::Weight {
                    let Some(sn) = resolve_shard(&source.key, &shard_map, model_dir) else {
                        bail!(
                            "Missing source tensor `{}` for layer {layer_idx} expert {expert_idx} \
                             ({projection:?}/{field:?})",
                            source.key
                        );
                    };
                    let reader = ensure_shard_reader(&sn, model_dir, &mut shard_readers)?;
                    quantize_and_write_source(
                        &mut layer_file,
                        reader,
                        &source,
                        component,
                        file_offset,
                        bits,
                        group_size,
                    )?;
                }
            }
        }

        layer_file
            .flush()
            .with_context(|| format!("Flush failed for {}", layer_path.display()))?;
    }

    tracing::info!(total, "Packed all MoE layers");

    layout
        .save(output_dir)
        .context("Failed to save layout.json")?;
    tracing::info!(path = %output_dir.join("layout.json").display(), "Wrote expert pack layout");

    verify_output(&layout, output_dir)?;
    Ok(())
}
