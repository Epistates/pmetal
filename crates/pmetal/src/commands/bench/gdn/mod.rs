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

mod setup;

pub(super) use setup::{
    accelerate_combined_projection, accelerate_roundtrip_linear_projection,
    accelerate_roundtrip_split_projection, build_gdn_decode_benchmark_setup,
    mlx_combined_split_projection, mlx_linear_projection, mlx_qkv_z_combined_split_projection,
    mlx_split_projection,
};
