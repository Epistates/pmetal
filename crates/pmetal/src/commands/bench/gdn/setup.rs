//! GDN decode benchmark setup and projection/slice/norm helpers.

#[allow(unused_imports)]
use super::super::*;

pub(in crate::commands::bench) fn build_gdn_decode_benchmark_setup(
    model_path: &Path,
    stage: GdnBenchmarkStage,
    layer: Option<usize>,
    batch_size: usize,
    seq_len: usize,
) -> anyhow::Result<GdnBenchmarkSetup> {
    let model = DynamicModel::load_with_options(
        model_path,
        DynamicModelLoadOptions {
            prefer_expert_offload: true,
            ..Default::default()
        },
    )?;
    let DynamicModel::Qwen3Next(model) = model else {
        anyhow::bail!("GDN benchmark only supports qwen3_next / qwen3_5 model families");
    };

    let layer_idx = resolve_qwen3_next_gdn_layer_index(&model, layer)?;
    let gdn = model.model.layers[layer_idx]
        .linear_attn
        .as_ref()
        .context("selected layer does not contain a GDN block")?;
    match stage {
        GdnBenchmarkStage::InputProj => {
            let input_dim = gdn.hidden_size as usize;
            let conv_dim = gdn.conv_dim as usize;
            let value_dim = gdn.value_dim as usize;
            let num_v_heads = gdn.num_v_heads as usize;
            let head_v_dim = gdn.head_v_dim as usize;
            let output_dim = conv_dim + value_dim + (num_v_heads * 2);
            let input_data: Vec<f32> = (0..batch_size * seq_len * input_dim)
                .map(deterministic_value)
                .collect();
            let input = Array::from_slice(
                &input_data,
                &[batch_size as i32, seq_len as i32, input_dim as i32],
            );

            let qkv_weight = gdn.in_proj_qkv.weight.as_ref().as_type::<f32>();
            let z_weight = gdn.in_proj_z.weight.as_ref().as_type::<f32>();
            let b_weight = gdn.in_proj_b.weight.as_ref().as_type::<f32>();
            let a_weight = gdn.in_proj_a.weight.as_ref().as_type::<f32>();
            let qkv_weight_t = qkv_weight.t();
            let z_weight_t = z_weight.t();
            let b_weight_t = b_weight.t();
            let a_weight_t = a_weight.t();
            let combined_weight =
                concat_f32_weights(&[&qkv_weight, &z_weight, &b_weight, &a_weight]);
            let qkv_z_combined_weight = concat_f32_weights(&[&qkv_weight, &z_weight]);
            let combined_weight_t = combined_weight.t();
            let qkv_z_combined_weight_t = qkv_z_combined_weight.t();
            eval_each(&[
                &qkv_weight,
                &z_weight,
                &b_weight,
                &a_weight,
                &qkv_weight_t,
                &z_weight_t,
                &b_weight_t,
                &a_weight_t,
                &combined_weight,
                &qkv_z_combined_weight,
                &combined_weight_t,
                &qkv_z_combined_weight_t,
            ])?;
            let combined_weight_data = combined_weight.as_slice::<f32>().to_vec();
            let reference_output =
                mlx_split_projection(&input, &qkv_weight, &z_weight, &b_weight, &a_weight, false)?;
            eval_each(&[&reference_output])?;

            Ok(GdnBenchmarkSetup::InputProj(
                GdnInputProjectionBenchmarkSetup {
                    model_path: model_path.to_path_buf(),
                    layer_idx,
                    batch_size,
                    seq_len,
                    input_dim,
                    output_dim,
                    conv_dim,
                    value_dim,
                    num_v_heads,
                    head_v_dim,
                    input,
                    input_data,
                    qkv_weight,
                    qkv_weight_t,
                    z_weight,
                    z_weight_t,
                    b_weight,
                    b_weight_t,
                    a_weight,
                    a_weight_t,
                    qkv_z_combined_weight,
                    qkv_z_combined_weight_t,
                    combined_weight,
                    combined_weight_t,
                    combined_weight_data,
                    reference_output_data: reference_output.as_slice::<f32>().to_vec(),
                },
            ))
        }
        GdnBenchmarkStage::OutProj => {
            let input_dim = gdn.value_dim as usize;
            let output_dim = gdn.hidden_size as usize;
            let input_data: Vec<f32> = (0..batch_size * seq_len * input_dim)
                .map(deterministic_value)
                .collect();
            let input = Array::from_slice(
                &input_data,
                &[batch_size as i32, seq_len as i32, input_dim as i32],
            );
            let weight = gdn.out_proj.weight.as_ref().as_type::<f32>();
            let weight_t = weight.t();
            eval_each(&[&weight, &weight_t])?;
            let weight_data = weight.as_slice::<f32>().to_vec();
            let reference_output = mlx_linear_projection(&input, &weight, false)?;
            eval_each(&[&reference_output])?;

            Ok(GdnBenchmarkSetup::OutProj(
                GdnLinearProjectionBenchmarkSetup {
                    model_path: model_path.to_path_buf(),
                    layer_idx,
                    batch_size,
                    seq_len,
                    input_dim,
                    output_dim,
                    input,
                    input_data,
                    weight,
                    weight_t,
                    weight_data,
                    reference_output_data: reference_output.as_slice::<f32>().to_vec(),
                },
            ))
        }
        GdnBenchmarkStage::Prefill => {
            let input_dim = gdn.key_dim as usize;
            let output_dim = gdn.value_dim as usize;
            let q_data: Vec<f32> =
                (0..batch_size * seq_len * gdn.num_k_heads as usize * gdn.head_k_dim as usize)
                    .map(deterministic_value)
                    .collect();
            let k_data: Vec<f32> =
                (0..batch_size * seq_len * gdn.num_k_heads as usize * gdn.head_k_dim as usize)
                    .map(|i| deterministic_value(i + 17))
                    .collect();
            let v_data: Vec<f32> =
                (0..batch_size * seq_len * gdn.num_v_heads as usize * gdn.head_v_dim as usize)
                    .map(|i| deterministic_value(i + 29))
                    .collect();
            let a_data: Vec<f32> = (0..batch_size * seq_len * gdn.num_v_heads as usize)
                .map(|i| deterministic_value(i + 43))
                .collect();
            let b_data: Vec<f32> = (0..batch_size * seq_len * gdn.num_v_heads as usize)
                .map(|i| deterministic_value(i + 61))
                .collect();

            let q_raw: Array = Array::from_slice(
                &q_data,
                &[
                    batch_size as i32,
                    seq_len as i32,
                    gdn.num_k_heads,
                    gdn.head_k_dim,
                ],
            );
            let k_raw: Array = Array::from_slice(
                &k_data,
                &[
                    batch_size as i32,
                    seq_len as i32,
                    gdn.num_k_heads,
                    gdn.head_k_dim,
                ],
            );
            let v: Array = Array::from_slice(
                &v_data,
                &[
                    batch_size as i32,
                    seq_len as i32,
                    gdn.num_v_heads,
                    gdn.head_v_dim,
                ],
            );
            let a: Array = Array::from_slice(
                &a_data,
                &[batch_size as i32, seq_len as i32, gdn.num_v_heads],
            );
            let b: Array = Array::from_slice(
                &b_data,
                &[batch_size as i32, seq_len as i32, gdn.num_v_heads],
            );
            let q = l2norm_last_dim(&q_raw, 1e-6)?
                .multiply(&Array::from_f32((gdn.head_k_dim as f32).sqrt().recip()));
            let k = l2norm_last_dim(&k_raw, 1e-6)?;
            let a_log = gdn.a_log.as_ref().as_type::<f32>();
            let dt_bias = gdn.dt_bias.as_ref().as_type::<f32>();
            eval_each(&[&q, &k, &v, &a, &b, &a_log, &dt_bias])?;
            let (reference_output, _): (Array, Array) =
                gated_delta_update_with_chunk_size_override(
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &a_log,
                    &dt_bias,
                    None,
                    None,
                    Some(0),
                )?;
            eval_each(&[&reference_output])?;

            Ok(GdnBenchmarkSetup::Prefill(GdnPrefillBenchmarkSetup {
                model_path: model_path.to_path_buf(),
                layer_idx,
                seq_len,
                input_dim,
                output_dim,
                q,
                k,
                v,
                a,
                b,
                a_log,
                dt_bias,
                reference_output_data: reference_output.as_slice::<f32>().to_vec(),
            }))
        }
    }
}

pub(in crate::commands::bench) fn resolve_qwen3_next_gdn_layer_index(
    model: &pmetal_models::architectures::qwen3_next::Qwen3NextForCausalLM,
    requested_layer: Option<usize>,
) -> anyhow::Result<usize> {
    if let Some(layer_idx) = requested_layer {
        let layer = model
            .model
            .layers
            .get(layer_idx)
            .with_context(|| format!("layer {layer_idx} is out of range"))?;
        anyhow::ensure!(
            layer.linear_attn.is_some(),
            "layer {layer_idx} is not a GDN linear-attention layer"
        );
        return Ok(layer_idx);
    }

    model
        .model
        .layers
        .iter()
        .position(|layer| layer.linear_attn.is_some())
        .context("model does not contain any GDN linear-attention layers")
}

pub(in crate::commands::bench) fn slice_last_dim_range(a: &Array, start: i32, end: i32) -> Array {
    let ndim = a.ndim() as usize;
    let mut starts = vec![0; ndim];
    let mut stops: Vec<i32> = a.shape().to_vec();
    starts[ndim - 1] = start;
    stops[ndim - 1] = end;
    a.slice(&starts, &stops)
}

pub(in crate::commands::bench) fn slice_last_dim_to(a: &Array, end: i32) -> Array {
    slice_last_dim_range(a, 0, end)
}

pub(in crate::commands::bench) fn slice_last_dim_from(a: &Array, start: i32) -> Array {
    let end = a.shape()[a.ndim() as usize - 1];
    slice_last_dim_range(a, start, end)
}

pub(in crate::commands::bench) fn concat_f32_weights(weights: &[&Array]) -> Array {
    ops::concatenate_axis(weights, 0)
}

pub(in crate::commands::bench) fn mlx_linear_projection(
    input: &Array,
    weight: &Array,
    rhs_transposed: bool,
) -> anyhow::Result<Array> {
    Ok(if rhs_transposed {
        ops::matmul(input, weight)
    } else {
        ops::matmul(input, &weight.t())
    })
}

pub(in crate::commands::bench) fn mlx_split_projection(
    input: &Array,
    qkv_weight: &Array,
    z_weight: &Array,
    b_weight: &Array,
    a_weight: &Array,
    rhs_transposed: bool,
) -> anyhow::Result<Array> {
    let qkv = mlx_linear_projection(input, qkv_weight, rhs_transposed)?;
    let z = mlx_linear_projection(input, z_weight, rhs_transposed)?;
    let b_val = mlx_linear_projection(input, b_weight, rhs_transposed)?;
    let a = mlx_linear_projection(input, a_weight, rhs_transposed)?;
    Ok(ops::concatenate_axis(&[&qkv, &z, &b_val, &a], -1))
}

pub(in crate::commands::bench) fn mlx_combined_split_projection(
    input: &Array,
    combined_weight: &Array,
    dims: GdnSplitDims,
    rhs_transposed: bool,
) -> anyhow::Result<(Array, Array, Array, Array)> {
    let projected = mlx_linear_projection(input, combined_weight, rhs_transposed)?;
    split_combined_projection(&projected, dims)
}

pub(in crate::commands::bench) fn mlx_qkv_z_combined_split_projection(
    input: &Array,
    qkv_z_combined_weight: &Array,
    b_weight: &Array,
    a_weight: &Array,
    dims: GdnSplitDims,
    rhs_transposed: bool,
) -> anyhow::Result<(Array, Array, Array, Array)> {
    let projected = mlx_linear_projection(input, qkv_z_combined_weight, rhs_transposed)?;
    let qkv_end = dims.conv_dim as i32;
    let z_end = qkv_end + dims.value_dim as i32;
    let qkv = slice_last_dim_to(&projected, qkv_end);
    let z = slice_last_dim_range(&projected, qkv_end, z_end).reshape(&[
        dims.batch_size as i32,
        dims.seq_len as i32,
        dims.num_v_heads as i32,
        dims.head_v_dim as i32,
    ]);
    let b_val = mlx_linear_projection(input, b_weight, rhs_transposed)?;
    let a = mlx_linear_projection(input, a_weight, rhs_transposed)?;
    Ok((qkv, z, b_val, a))
}

pub(in crate::commands::bench) fn l2norm_last_dim(x: &Array, eps: f32) -> anyhow::Result<Array> {
    let norm = x
        .square()
        .sum_axis(-1, true)
        .add(&Array::from_f32(eps))
        .sqrt();
    Ok(x.divide(&norm))
}

pub(in crate::commands::bench) fn accelerate_combined_projection(
    input: &[f32],
    combined_weight: &[f32],
    rows: usize,
    hidden_size: usize,
    total_output_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; rows * total_output_dim];
    pmetal_metal::accelerate::gemm(
        input,
        combined_weight,
        &mut output,
        rows,
        total_output_dim,
        hidden_size,
        1.0,
        0.0,
        false,
        true,
    );
    output
}

pub(in crate::commands::bench) fn accelerate_roundtrip_split_projection(
    input: &Array,
    combined_weight: &[f32],
    hidden_size: usize,
    total_output_dim: usize,
    dims: GdnSplitDims,
) -> anyhow::Result<(Array, Array, Array, Array)> {
    let projected = accelerate_roundtrip_linear_projection(
        input,
        combined_weight,
        dims.batch_size,
        dims.seq_len,
        hidden_size,
        total_output_dim,
    )?;
    split_combined_projection(&projected, dims)
}

pub(in crate::commands::bench) fn accelerate_roundtrip_linear_projection(
    input: &Array,
    weight: &[f32],
    batch_size: usize,
    seq_len: usize,
    input_dim: usize,
    output_dim: usize,
) -> anyhow::Result<Array> {
    let input_cpu = input.as_slice::<f32>().to_vec();
    let projected = accelerate_combined_projection(
        &input_cpu,
        weight,
        batch_size * seq_len,
        input_dim,
        output_dim,
    );
    Ok(Array::from_slice(
        &projected,
        &[batch_size as i32, seq_len as i32, output_dim as i32],
    ))
}

pub(in crate::commands::bench) fn split_combined_projection(
    projected: &Array,
    dims: GdnSplitDims,
) -> anyhow::Result<(Array, Array, Array, Array)> {
    let qkv_end = dims.conv_dim as i32;
    let z_end = qkv_end + dims.value_dim as i32;
    let b_end = z_end + dims.num_v_heads as i32;
    let qkv = slice_last_dim_to(projected, qkv_end);
    let z = slice_last_dim_range(projected, qkv_end, z_end).reshape(&[
        dims.batch_size as i32,
        dims.seq_len as i32,
        dims.num_v_heads as i32,
        dims.head_v_dim as i32,
    ]);
    let b_val = slice_last_dim_range(projected, z_end, b_end);
    let a = slice_last_dim_from(projected, b_end);
    Ok((qkv, z, b_val, a))
}
