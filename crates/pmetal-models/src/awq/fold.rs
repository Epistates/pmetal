use super::*;

/// Apply forward AWQ scales to a copy of row-major `[out, in_features]` weights.
pub fn awq_apply(weights: &[f32], in_features: usize, scales: &[f32]) -> Vec<f32> {
    let mut out = weights.to_vec();
    scale_columns_in_place(&mut out, in_features, scales);
    out
}

/// `W[i, j] *= s[j]` for a row-major `[out, in_features]` matrix.
pub fn scale_columns_in_place(weights: &mut [f32], in_features: usize, scales: &[f32]) {
    assert_eq!(scales.len(), in_features);
    assert!(weights.len().is_multiple_of(in_features));
    for row in weights.chunks_mut(in_features) {
        for (v, &sj) in row.iter_mut().zip(scales) {
            *v *= sj;
        }
    }
}

/// `W[i, j] *= r[i]` for a row-major `[out, in_features]` matrix.
pub fn scale_rows_in_place(weights: &mut [f32], in_features: usize, row_scales: &[f32]) {
    assert!(weights.len().is_multiple_of(in_features));
    assert_eq!(row_scales.len(), weights.len() / in_features);
    for (row, &ri) in weights.chunks_mut(in_features).zip(row_scales) {
        for v in row.iter_mut() {
            *v *= ri;
        }
    }
}

/// `gamma[j] *= inv[j]` (RMSNorm gain or linear bias folding).
pub fn scale_vec_in_place(vec: &mut [f32], inv: &[f32]) {
    assert_eq!(vec.len(), inv.len());
    for (g, &i) in vec.iter_mut().zip(inv) {
        *g *= i;
    }
}

/// Collapse a consumer-length `inverse_scales` vector onto an upstream channel
/// vector according to `tile` (for `FoldTile::Gqa`, verifies/averages each KV
/// group; for `FoldTile::Identity`, returns `inverse_scales` directly).
pub fn collapse_inverse_for_tile(inverse_scales: &[f32], tile: FoldTile) -> Vec<f32> {
    match tile {
        FoldTile::Identity => inverse_scales.to_vec(),
        FoldTile::Gqa { repeat } => {
            let r = repeat.max(1);
            assert!(
                inverse_scales.len().is_multiple_of(r),
                "GQA inverse_scales len {} not divisible by repeat {r}",
                inverse_scales.len()
            );
            let kv_dim = inverse_scales.len() / r;
            let mut out = vec![0.0_f32; kv_dim];
            // Geometric mean across head-group replicas keeps products balanced.
            for k in 0..kv_dim {
                let mut log_sum = 0.0_f64;
                for h in 0..r {
                    log_sum += (inverse_scales[h * kv_dim + k].max(1e-12) as f64).ln();
                }
                out[k] = (log_sum / r as f64).exp() as f32;
            }
            out
        }
        FoldTile::Period { period } => {
            let p = period.max(1);
            assert!(
                inverse_scales.len().is_multiple_of(p),
                "Period inverse_scales len {} not divisible by period {p}",
                inverse_scales.len()
            );
            let reps = inverse_scales.len() / p;
            let mut out = vec![0.0_f32; p];
            for j in 0..p {
                let mut log_sum = 0.0_f64;
                for r in 0..reps {
                    log_sum += (inverse_scales[r * p + j].max(1e-12) as f64).ln();
                }
                out[j] = (log_sum / reps as f64).exp() as f32;
            }
            out
        }
    }
}

/// Expand an upstream-folded `inv` vector back to consumer length matching `tile`.
pub fn expand_inverse_for_tile(upstream_inv: &[f32], tile: FoldTile) -> Vec<f32> {
    match tile {
        FoldTile::Identity => upstream_inv.to_vec(),
        FoldTile::Gqa { repeat } | FoldTile::Period { period: repeat } => {
            let r = repeat.max(1);
            let mut out = Vec::with_capacity(upstream_inv.len() * r);
            for _ in 0..r {
                out.extend_from_slice(upstream_inv);
            }
            out
        }
    }
}

/// Apply an [`AwqPlan`] to a [`FoldGroup`] in plain `f32` buffers (scaling
/// consumers by `s` and folding `1/s` into the upstream gamma or rows/bias).
pub fn fold_group_apply_f32(
    group: &FoldGroup,
    plan: &AwqPlan,
    consumers: &mut [&mut [f32]],
    upstream: &mut [f32],
    upstream_bias: Option<&mut [f32]>,
    in_features: usize,
    upstream_in_features: usize,
) {
    let eff_inv = collapse_inverse_for_tile(&plan.inverse_scales, group.tile);
    let expanded_inv = expand_inverse_for_tile(&eff_inv, group.tile);
    let eff_scales: Vec<f32> = expanded_inv.iter().map(|&inv| 1.0 / inv).collect();

    for c in consumers.iter_mut() {
        scale_columns_in_place(c, in_features, &eff_scales);
    }
    match group.kind {
        FoldKind::Gamma => scale_vec_in_place(upstream, &eff_inv),
        FoldKind::Rows => {
            let total_rows = upstream.len() / upstream_in_features.max(1);
            let row_start = match group.upstream_rows {
                UpstreamRows::All => 0,
                UpstreamRows::SecondHalf => total_rows / 2,
            };
            let slice_start = row_start * upstream_in_features;
            let slice_end = slice_start + eff_inv.len() * upstream_in_features;
            scale_rows_in_place(
                &mut upstream[slice_start..slice_end],
                upstream_in_features,
                &eff_inv,
            );
            if let Some(bias) = upstream_bias {
                scale_vec_in_place(&mut bias[row_start..row_start + eff_inv.len()], &eff_inv);
            }
        }
    }
}

/// Merge per-channel absmax vectors across tensors consuming the same activation.
/// Returns `(elementwise_max, all_within_rel_tol)`.
pub fn merge_absmax(vectors: &[&[f32]], rel_tol: f32) -> (Vec<f32>, bool) {
    assert!(!vectors.is_empty());
    let n = vectors[0].len();
    let mut out = vec![0.0_f32; n];
    for v in vectors {
        assert_eq!(v.len(), n, "fold-group absmax vectors must share length");
        for (dst, &x) in out.iter_mut().zip(v.iter()) {
            if x > *dst {
                *dst = x;
            }
        }
    }
    let mut agree = true;
    for v in vectors {
        for (&o, &x) in out.iter().zip(v.iter()) {
            if (o - x).abs() > rel_tol * o.abs().max(1e-6) {
                agree = false;
            }
        }
    }
    (out, agree)
}

/// Error weights `absmax_j^2` normalized to mean `1.0`.
pub fn activation_weights(absmax: &[f32]) -> Vec<f32> {
    let eps = 1e-5_f32;
    let raw: Vec<f32> = absmax
        .iter()
        .map(|&a| {
            let v = a.max(eps);
            v * v
        })
        .collect();
    normalize_mean_one(raw)
}

/// Best available error weights: `E[x_j^2]` when present, else `absmax_j^2`.
pub fn activation_weights_from(meansq: Option<&[f32]>, absmax: &[f32]) -> Vec<f32> {
    match meansq {
        Some(m) if m.len() == absmax.len() => {
            let eps = 1e-10_f32;
            normalize_mean_one(m.iter().map(|&v| v.max(eps)).collect())
        }
        _ => activation_weights(absmax),
    }
}

/// Whole-matrix reference reconstruction MSE for tests and validation.
#[allow(clippy::too_many_arguments)]
pub fn rtn_reconstruction_mse(
    original: &[f32],
    rotated: &[f32],
    in_features: usize,
    out_features: usize,
    inverse_scales: &[f32],
    col_weight: &[f32],
    bits: u32,
    group_size: u32,
    symmetric: bool,
    scale_dtype: AwqScaleDtype,
) -> f32 {
    let mut dequant = vec![0.0_f32; in_features];
    let mut sse = 0.0_f64;
    let mut n = 0usize;
    for i in 0..out_features {
        let start = i * in_features;
        let rot_row = &rotated[start..start + in_features];
        let orig_row = &original[start..start + in_features];
        rtn_quant_dequant_row(
            rot_row,
            &mut dequant,
            bits,
            group_size,
            symmetric,
            scale_dtype,
        );
        for j in 0..in_features {
            let err = (dequant[j] * inverse_scales[j] - orig_row[j]) as f64;
            sse += err * err * col_weight[j] as f64;
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sse / n as f64) as f32 }
}

/// Summary of AWQ folding applied to a [`crate::dispatcher::DynamicModel`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AwqFoldReport {
    /// Fold groups evaluated and folded with `alpha > 0`.
    pub folded_groups: usize,
    /// Fold groups skipped due to missing calibration stats or non-dense weights.
    pub skipped_groups: usize,
    /// Total consumer projection tensors scaled in place.
    pub scaled_consumers: usize,
}

/// Run streaming AWQ alpha search + exact `FoldGroup` weight folding in place
/// on a [`crate::dispatcher::DynamicModel`] prior to quantization.
pub fn apply_awq_fold_groups_to_model(
    model: &mut crate::dispatcher::DynamicModel,
    profile: &AwqProfile,
    config: &AwqConfig,
    bits: u32,
    group_size: u32,
    groups: &[FoldGroup],
) -> Result<AwqFoldReport, pmetal_runtime::compat::Exception> {
    use pmetal_runtime::compat::{Array, ModuleParametersExt};

    let mut report = AwqFoldReport::default();
    let mut params = model.flatten_params_mut();

    for group in groups {
        let Some(upstream_arr) = params.get(&group.upstream_path).map(|a| (**a).clone()) else {
            report.skipped_groups += 1;
            continue;
        };
        let mut consumer_weight_keys = Vec::with_capacity(group.consumer_paths.len());
        let mut consumer_vecs = Vec::with_capacity(group.consumer_paths.len());
        let mut consumer_shapes = Vec::with_capacity(group.consumer_paths.len());
        let mut consumer_dtypes = Vec::with_capacity(group.consumer_paths.len());
        let mut abs_vecs: Vec<Vec<f32>> = Vec::new();
        let mut ms_vecs: Vec<Vec<f32>> = Vec::new();
        let mut valid = true;
        let mut shared_in = 0usize;

        for cp in &group.consumer_paths {
            let key = format!("{cp}.weight");
            let Some(arr) = params.get(&key) else {
                valid = false;
                break;
            };
            if arr.ndim() != 2 {
                valid = false;
                break;
            }
            let in_dim = arr.dim(1) as usize;
            if shared_in == 0 {
                shared_in = in_dim;
            } else if shared_in != in_dim {
                valid = false;
                break;
            }
            if let Some((abs, ms)) = profile.stats_for(&key)
                && abs.len() == in_dim
            {
                abs_vecs.push(abs.to_vec());
                if let Some(m) = ms
                    && m.len() == in_dim
                {
                    ms_vecs.push(m.to_vec());
                }
            }
            let mut f32_arr = arr.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
            f32_arr.eval();
            let Some(vec) = f32_arr.to_f32_vec(f32_arr.size()) else {
                valid = false;
                break;
            };
            consumer_dtypes.push(arr.dtype());
            consumer_shapes.push(arr.shape().to_vec());
            consumer_vecs.push(vec);
            consumer_weight_keys.push(key);
        }
        if !valid || consumer_vecs.is_empty() || abs_vecs.is_empty() {
            report.skipped_groups += 1;
            continue;
        }
        let abs_refs: Vec<&[f32]> = abs_vecs.iter().map(Vec::as_slice).collect();
        let (absmax, _) = merge_absmax(&abs_refs, 0.25);
        let meansq_opt = if ms_vecs.len() == abs_vecs.len() {
            let ms_refs: Vec<&[f32]> = ms_vecs.iter().map(Vec::as_slice).collect();
            Some(merge_absmax(&ms_refs, 0.25).0)
        } else {
            None
        };
        let col_weight = activation_weights_from(meansq_opt.as_deref(), &absmax);
        let members: Vec<GroupMember<'_>> = consumer_vecs
            .iter()
            .map(|w| GroupMember {
                weights: MemberData::F32(w),
                in_features: shared_in,
                bits,
                group_size,
                symmetric: false,
                scale_dtype: AwqScaleDtype::Bf16,
            })
            .collect();
        let plan = config.search_group_weighted(&members, &absmax, &col_weight);
        if plan.alpha == 0.0 {
            continue;
        }

        let up_dtype = upstream_arr.dtype();
        let up_shape = upstream_arr.shape().to_vec();
        let mut up_f32_arr = upstream_arr.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
        up_f32_arr.eval();
        let Some(mut up_vec) = up_f32_arr.to_f32_vec(up_f32_arr.size()) else {
            report.skipped_groups += 1;
            continue;
        };
        let up_in = if up_shape.len() == 2 {
            up_shape[1] as usize
        } else {
            1
        };
        let expected_up_len = match group.kind {
            FoldKind::Gamma => up_vec.len(),
            FoldKind::Rows => up_vec.len() / up_in.max(1),
        };
        let collapsed_len = match group.tile {
            FoldTile::Identity => plan.inverse_scales.len(),
            FoldTile::Gqa { repeat } => plan.inverse_scales.len() / repeat.max(1),
            FoldTile::Period { period } => period.max(1),
        };
        if (group.kind == FoldKind::Gamma && expected_up_len != collapsed_len)
            || (group.kind == FoldKind::Rows
                && match group.upstream_rows {
                    UpstreamRows::All => expected_up_len != collapsed_len,
                    UpstreamRows::SecondHalf => expected_up_len < collapsed_len * 2,
                })
        {
            report.skipped_groups += 1;
            continue;
        }

        let mut bias_bundle = group.upstream_bias_path.as_ref().and_then(|bp| {
            let arr = params.get(bp)?;
            let dt = arr.dtype();
            let sh = arr.shape().to_vec();
            let mut f32_arr = arr.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
            f32_arr.eval();
            let vec = f32_arr.to_f32_vec(f32_arr.size())?;
            Some((bp.clone(), dt, sh, vec))
        });

        let mut c_refs: Vec<&mut [f32]> = consumer_vecs.iter_mut().map(Vec::as_mut_slice).collect();
        fold_group_apply_f32(
            group,
            &plan,
            &mut c_refs,
            &mut up_vec,
            bias_bundle.as_mut().map(|(_, _, _, v)| v.as_mut_slice()),
            shared_in,
            up_in,
        );

        let mut eval_list: Vec<Array> = Vec::new();
        for ((key, vec), (shape, dt)) in consumer_weight_keys
            .into_iter()
            .zip(consumer_vecs)
            .zip(consumer_shapes.into_iter().zip(consumer_dtypes))
        {
            let arr = Array::from_f32_slice(&vec, &shape).as_dtype(dt.as_i32());
            eval_list.push(arr.clone());
            if let Some(slot) = params.get_mut(&key) {
                **slot = arr;
                report.scaled_consumers += 1;
            }
        }
        let up_new = Array::from_f32_slice(&up_vec, &up_shape).as_dtype(up_dtype.as_i32());
        eval_list.push(up_new.clone());
        if let Some(slot) = params.get_mut(&group.upstream_path) {
            **slot = up_new;
        }
        if let Some((bp, b_dt, b_sh, b_vec)) = bias_bundle {
            let b_new = Array::from_f32_slice(&b_vec, &b_sh).as_dtype(b_dt.as_i32());
            eval_list.push(b_new.clone());
            if let Some(slot) = params.get_mut(&bp) {
                **slot = b_new;
            }
        }
        pmetal_runtime::compat::transforms::eval(eval_list.iter())?;
        report.folded_groups += 1;
    }

    Ok(report)
}

// ---------------------------------------------------------------------------
// Internal scaling & IEEE float16/bfloat16 helpers (zero extra dependencies)
// ---------------------------------------------------------------------------
