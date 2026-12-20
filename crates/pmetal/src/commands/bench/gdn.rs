//! GDN decode and prefill benchmark runners and setups.

#[allow(unused_imports)]
use super::*;

#[expect(clippy::too_many_arguments, reason = "one argument per CLI flag")]
pub(crate) async fn run_gdn_decode_benchmark(
    model_id: &str,
    stage: GdnBenchmarkStage,
    layer: Option<usize>,
    batch_size: usize,
    seq_len: usize,
    warmup_iterations: usize,
    benchmark_iterations: usize,
    output: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(batch_size > 0, "batch_size must be greater than 0");
    anyhow::ensure!(seq_len > 0, "seq_len must be greater than 0");
    anyhow::ensure!(
        benchmark_iterations > 0,
        "benchmark_iterations must be greater than 0"
    );

    let watch = ConditionsWatch::start();
    let device = workload_benchmark_device()?;
    let model_path = resolve_workload_model_path(model_id).await?;
    let setup = build_gdn_decode_benchmark_setup(&model_path, stage, layer, batch_size, seq_len)?;

    let (
        stage_name,
        resolved_model_path,
        layer_idx,
        input_dim,
        output_dim,
        reference_backend,
        backends,
    ) = match setup {
        GdnBenchmarkSetup::InputProj(setup) => {
            let dims = setup.dims();
            let split_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let qkv = mlx_linear_projection(&setup.input, &setup.qkv_weight, false)?;
                    let z = mlx_linear_projection(&setup.input, &setup.z_weight, false)?;
                    let b_val = mlx_linear_projection(&setup.input, &setup.b_weight, false)?;
                    let a = mlx_linear_projection(&setup.input, &setup.a_weight, false)?;
                    eval_each(&[&qkv, &z, &b_val, &a])
                })?;

            let split_cached_t_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let projected = mlx_split_projection(
                        &setup.input,
                        &setup.qkv_weight_t,
                        &setup.z_weight_t,
                        &setup.b_weight_t,
                        &setup.a_weight_t,
                        true,
                    )?;
                    eval_each(&[&projected])
                })?;

            let combined_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let projected =
                        mlx_linear_projection(&setup.input, &setup.combined_weight, false)?;
                    eval_each(&[&projected])
                })?;

            let combined_cached_t_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let projected =
                        mlx_linear_projection(&setup.input, &setup.combined_weight_t, true)?;
                    eval_each(&[&projected])
                })?;

            let combined_split_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let (qkv, z, b_val, a) = mlx_combined_split_projection(
                        &setup.input,
                        &setup.combined_weight,
                        dims,
                        false,
                    )?;
                    eval_each(&[&qkv, &z, &b_val, &a])
                })?;

            let combined_split_cached_t_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let (qkv, z, b_val, a) = mlx_combined_split_projection(
                        &setup.input,
                        &setup.combined_weight_t,
                        dims,
                        true,
                    )?;
                    eval_each(&[&qkv, &z, &b_val, &a])
                })?;

            let qkv_z_combined_split_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let (qkv, z, b_val, a) = mlx_qkv_z_combined_split_projection(
                        &setup.input,
                        &setup.qkv_z_combined_weight,
                        &setup.b_weight,
                        &setup.a_weight,
                        dims,
                        false,
                    )?;
                    eval_each(&[&qkv, &z, &b_val, &a])
                })?;

            let qkv_z_combined_split_cached_t_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let (qkv, z, b_val, a) = mlx_qkv_z_combined_split_projection(
                        &setup.input,
                        &setup.qkv_z_combined_weight_t,
                        &setup.b_weight_t,
                        &setup.a_weight_t,
                        dims,
                        true,
                    )?;
                    eval_each(&[&qkv, &z, &b_val, &a])
                })?;

            let accelerate_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let _ = accelerate_combined_projection(
                        &setup.input_data,
                        &setup.combined_weight_data,
                        batch_size * seq_len,
                        setup.input_dim,
                        setup.output_dim,
                    );
                    Ok(())
                })?;

            let accelerate_roundtrip_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let (qkv, z, b_val, a) = accelerate_roundtrip_split_projection(
                        &setup.input,
                        &setup.combined_weight_data,
                        setup.input_dim,
                        setup.output_dim,
                        dims,
                    )?;
                    eval_each(&[&qkv, &z, &b_val, &a])
                })?;

            let combined_output =
                mlx_linear_projection(&setup.input, &setup.combined_weight, false)?;
            eval_each(&[&combined_output])?;
            let combined_diff = max_abs_diff(
                &setup.reference_output_data,
                combined_output.as_slice::<f32>(),
            );

            let (qkv_qz, z_qz, b_qz, a_qz) = mlx_qkv_z_combined_split_projection(
                &setup.input,
                &setup.qkv_z_combined_weight,
                &setup.b_weight,
                &setup.a_weight,
                dims,
                false,
            )?;
            let qkv_z_combined_output = ops::concatenate_axis(
                &[
                    &qkv_qz,
                    &z_qz.reshape(&[
                        setup.batch_size as i32,
                        setup.seq_len as i32,
                        setup.value_dim as i32,
                    ]),
                    &b_qz,
                    &a_qz,
                ],
                -1,
            );
            eval_each(&[&qkv_z_combined_output])?;
            let qkv_z_diff = max_abs_diff(
                &setup.reference_output_data,
                qkv_z_combined_output.as_slice::<f32>(),
            );

            let accelerate_output = accelerate_combined_projection(
                &setup.input_data,
                &setup.combined_weight_data,
                batch_size * seq_len,
                setup.input_dim,
                setup.output_dim,
            );
            let accelerate_diff = max_abs_diff(&setup.reference_output_data, &accelerate_output);

            (
                "input-proj",
                setup.model_path,
                setup.layer_idx,
                setup.input_dim,
                setup.output_dim,
                "mlx_split",
                vec![
                    gdn_backend("mlx_split", Some(0.0), split_outcome),
                    gdn_backend("mlx_split_cached_t", Some(0.0), split_cached_t_outcome),
                    gdn_backend("mlx_combined", Some(combined_diff), combined_outcome),
                    gdn_backend(
                        "mlx_combined_cached_t",
                        Some(combined_diff),
                        combined_cached_t_outcome,
                    ),
                    gdn_backend(
                        "mlx_combined_split",
                        Some(combined_diff),
                        combined_split_outcome,
                    ),
                    gdn_backend(
                        "mlx_combined_split_cached_t",
                        Some(combined_diff),
                        combined_split_cached_t_outcome,
                    ),
                    gdn_backend(
                        "mlx_qkv_z_combined_split",
                        Some(qkv_z_diff),
                        qkv_z_combined_split_outcome,
                    ),
                    gdn_backend(
                        "mlx_qkv_z_combined_split_cached_t",
                        Some(qkv_z_diff),
                        qkv_z_combined_split_cached_t_outcome,
                    ),
                    gdn_backend(
                        "accelerate_combined",
                        Some(accelerate_diff),
                        accelerate_outcome,
                    ),
                    gdn_backend(
                        "accelerate_roundtrip_split",
                        Some(accelerate_diff),
                        accelerate_roundtrip_outcome,
                    ),
                ],
            )
        }
        GdnBenchmarkSetup::OutProj(setup) => {
            let mlx_outcome = benchmark_operation(warmup_iterations, benchmark_iterations, || {
                let projected = mlx_linear_projection(&setup.input, &setup.weight, false)?;
                eval_each(&[&projected])
            })?;

            let mlx_cached_t_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let projected = mlx_linear_projection(&setup.input, &setup.weight_t, true)?;
                    eval_each(&[&projected])
                })?;

            let accelerate_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let _ = accelerate_combined_projection(
                        &setup.input_data,
                        &setup.weight_data,
                        batch_size * seq_len,
                        setup.input_dim,
                        setup.output_dim,
                    );
                    Ok(())
                })?;

            let accelerate_roundtrip_outcome =
                benchmark_operation(warmup_iterations, benchmark_iterations, || {
                    let projected = accelerate_roundtrip_linear_projection(
                        &setup.input,
                        &setup.weight_data,
                        setup.batch_size,
                        setup.seq_len,
                        setup.input_dim,
                        setup.output_dim,
                    )?;
                    eval_each(&[&projected])
                })?;

            let accelerate_output = accelerate_combined_projection(
                &setup.input_data,
                &setup.weight_data,
                batch_size * seq_len,
                setup.input_dim,
                setup.output_dim,
            );
            let accelerate_diff = max_abs_diff(&setup.reference_output_data, &accelerate_output);

            (
                "out-proj",
                setup.model_path,
                setup.layer_idx,
                setup.input_dim,
                setup.output_dim,
                "mlx_linear",
                vec![
                    gdn_backend("mlx_linear", Some(0.0), mlx_outcome),
                    gdn_backend("mlx_linear_cached_t", Some(0.0), mlx_cached_t_outcome),
                    gdn_backend(
                        "accelerate_combined",
                        Some(accelerate_diff),
                        accelerate_outcome,
                    ),
                    gdn_backend(
                        "accelerate_roundtrip_linear",
                        Some(accelerate_diff),
                        accelerate_roundtrip_outcome,
                    ),
                ],
            )
        }
        GdnBenchmarkSetup::Prefill(setup) => {
            let mut backends = Vec::with_capacity(5);
            for (name, chunk_size) in [
                ("mlx_sequential", 0),
                ("mlx_chunk_32", 32),
                ("mlx_chunk_64", 64),
                ("mlx_chunk_128", 128),
                ("mlx_chunk_256", 256),
            ] {
                backends.push(run_gdn_prefill_backend(
                    &setup,
                    name,
                    Some(chunk_size),
                    warmup_iterations,
                    benchmark_iterations,
                )?);
            }
            (
                "prefill",
                setup.model_path,
                setup.layer_idx,
                setup.input_dim,
                setup.output_dim,
                "mlx_sequential",
                backends,
            )
        }
    };

    let report = GdnDecodeBenchmarkReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        generated_at_unix_ms: now_unix_ms(),
        device,
        conditions: watch.finish(),
        stage: stage_name.to_string(),
        model_id: model_id.to_string(),
        resolved_model_path: resolved_model_path.display().to_string(),
        layer_idx,
        batch_size,
        seq_len,
        input_dim,
        output_dim,
        warmup_iterations,
        benchmark_iterations,
        reference_backend: reference_backend.to_string(),
        backends,
    };

    emit_benchmark_report(
        &report,
        output,
        json,
        "GDN benchmark",
        print_gdn_decode_benchmark_report,
    )
}

pub(super) fn run_gdn_prefill_backend(
    setup: &GdnPrefillBenchmarkSetup,
    name: &str,
    chunk_size_override: Option<i32>,
    warmup_iterations: usize,
    benchmark_iterations: usize,
) -> anyhow::Result<GdnDecodeBackendResult> {
    if let Some(chunk_size) = chunk_size_override
        && chunk_size > 0
        && setup.seq_len <= chunk_size as usize
    {
        return Ok(GdnDecodeBackendResult {
            name: name.to_string(),
            max_abs_diff_vs_reference: None,
            outcome: KernelBenchmarkOutcome::Skipped {
                reason: format!(
                    "seq_len={} does not exceed forced chunk size {}; chunk path would not engage",
                    setup.seq_len, chunk_size
                ),
            },
        });
    }

    let outcome = benchmark_operation(warmup_iterations, benchmark_iterations, || {
        let (y, state): (Array, Array) = gated_delta_update_with_chunk_size_override(
            &setup.q,
            &setup.k,
            &setup.v,
            &setup.a,
            &setup.b,
            &setup.a_log,
            &setup.dt_bias,
            None,
            None,
            chunk_size_override,
        )?;
        pmetal_runtime::compat::transforms::eval([&y])?;
        pmetal_runtime::compat::transforms::eval([&state])?;
        Ok(())
    })?;

    let (output, _): (Array, Array) = gated_delta_update_with_chunk_size_override(
        &setup.q,
        &setup.k,
        &setup.v,
        &setup.a,
        &setup.b,
        &setup.a_log,
        &setup.dt_bias,
        None,
        None,
        chunk_size_override,
    )?;
    pmetal_runtime::compat::transforms::eval([&output])?;

    Ok(GdnDecodeBackendResult {
        name: name.to_string(),
        max_abs_diff_vs_reference: Some(max_abs_diff(
            &setup.reference_output_data,
            output.as_slice::<f32>(),
        )),
        outcome,
    })
}

pub(super) fn build_gdn_decode_benchmark_setup(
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

pub(super) fn resolve_qwen3_next_gdn_layer_index(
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

pub(super) fn slice_last_dim_range(a: &Array, start: i32, end: i32) -> Array {
    let ndim = a.ndim() as usize;
    let mut starts = vec![0; ndim];
    let mut stops: Vec<i32> = a.shape().to_vec();
    starts[ndim - 1] = start;
    stops[ndim - 1] = end;
    a.slice(&starts, &stops)
}

pub(super) fn slice_last_dim_to(a: &Array, end: i32) -> Array {
    slice_last_dim_range(a, 0, end)
}

pub(super) fn slice_last_dim_from(a: &Array, start: i32) -> Array {
    let end = a.shape()[a.ndim() as usize - 1];
    slice_last_dim_range(a, start, end)
}

pub(super) fn concat_f32_weights(weights: &[&Array]) -> Array {
    ops::concatenate_axis(weights, 0)
}

pub(super) fn mlx_linear_projection(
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

pub(super) fn mlx_split_projection(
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

pub(super) fn mlx_combined_split_projection(
    input: &Array,
    combined_weight: &Array,
    dims: GdnSplitDims,
    rhs_transposed: bool,
) -> anyhow::Result<(Array, Array, Array, Array)> {
    let projected = mlx_linear_projection(input, combined_weight, rhs_transposed)?;
    split_combined_projection(&projected, dims)
}

pub(super) fn mlx_qkv_z_combined_split_projection(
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

pub(super) fn l2norm_last_dim(x: &Array, eps: f32) -> anyhow::Result<Array> {
    let norm = x
        .square()
        .sum_axis(-1, true)
        .add(&Array::from_f32(eps))
        .sqrt();
    Ok(x.divide(&norm))
}

pub(super) fn accelerate_combined_projection(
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

pub(super) fn accelerate_roundtrip_split_projection(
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

pub(super) fn accelerate_roundtrip_linear_projection(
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

pub(super) fn split_combined_projection(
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
