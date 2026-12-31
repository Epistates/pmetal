use super::*;

impl AwqConfig {
    /// Single-matrix AWQ alpha search using `absmax^2` error weights.
    pub fn search(
        &self,
        weights: &[f32],
        in_features: usize,
        absmax_per_input_channel: &[f32],
        bits: u32,
        group_size: u32,
        symmetric: bool,
    ) -> AwqPlan {
        let col_weight = activation_weights(absmax_per_input_channel);
        self.search_weighted(
            weights,
            in_features,
            absmax_per_input_channel,
            &col_weight,
            bits,
            group_size,
            symmetric,
        )
    }

    /// Single-matrix AWQ alpha search with caller-supplied per-channel weights.
    #[allow(clippy::too_many_arguments)]
    pub fn search_weighted(
        &self,
        weights: &[f32],
        in_features: usize,
        absmax_per_input_channel: &[f32],
        col_weight: &[f32],
        bits: u32,
        group_size: u32,
        symmetric: bool,
    ) -> AwqPlan {
        assert!(in_features > 0 && weights.len().is_multiple_of(in_features));
        let member = [GroupMember {
            weights: MemberData::F32(weights),
            in_features,
            bits,
            group_size,
            symmetric,
            scale_dtype: AwqScaleDtype::Bf16,
        }];
        self.search_group_weighted_curve(&member, absmax_per_input_channel, col_weight)
            .0
    }

    /// Build a fast `alpha = 0.5` plan without sweeping weights.
    pub fn lite(absmax: &[f32]) -> AwqPlan {
        Self::plan_for_alpha(absmax, 0.5)
    }

    /// Build an explicit-alpha plan using the exact `absmax^alpha / geomean` formula.
    pub fn plan_for_alpha(absmax: &[f32], alpha: f32) -> AwqPlan {
        assert!((0.0..=1.0).contains(&alpha), "alpha {alpha} out of 0..=1");
        let scales = absmax_to_scales(absmax, alpha);
        let inverse_scales: Vec<f32> = scales.iter().map(|&s| 1.0 / s).collect();
        AwqPlan {
            alpha,
            scales,
            inverse_scales,
            mse: f32::NAN,
        }
    }

    /// Streaming multi-alpha search over a [`FoldGroup`] using `absmax^2` weights.
    pub fn search_group(&self, members: &[GroupMember<'_>], absmax: &[f32]) -> AwqPlan {
        let col_weight = activation_weights(absmax);
        self.search_group_weighted(members, absmax, &col_weight)
    }

    /// Streaming multi-alpha search over a [`FoldGroup`] with explicit error weights.
    pub fn search_group_weighted(
        &self,
        members: &[GroupMember<'_>],
        absmax: &[f32],
        col_weight: &[f32],
    ) -> AwqPlan {
        self.search_group_weighted_curve(members, absmax, col_weight)
            .0
    }

    /// Streaming row-parallel multi-alpha search returning `(best_plan, curve)`.
    ///
    /// Allocates only `O(in_features + alpha_grid.len())` per worker thread —
    /// never allocates whole-matrix rotated copies.
    pub fn search_group_weighted_curve(
        &self,
        members: &[GroupMember<'_>],
        absmax: &[f32],
        col_weight: &[f32],
    ) -> (AwqPlan, Vec<(f32, f32)>) {
        assert!(
            !members.is_empty(),
            "search_group needs at least one member"
        );
        let in_features = members[0].in_features;
        assert!(in_features > 0);
        assert_eq!(absmax.len(), in_features);
        assert_eq!(col_weight.len(), in_features);
        for m in members {
            assert_eq!(
                m.in_features, in_features,
                "fold group members must share in_features"
            );
            assert!(m.weights.len().is_multiple_of(in_features));
        }
        let total_n: f64 = members.iter().map(|m| m.weights.len() as f64).sum();
        if total_n == 0.0 || self.alpha_grid.is_empty() {
            return (
                AwqPlan {
                    alpha: 0.0,
                    scales: vec![1.0; in_features],
                    inverse_scales: vec![1.0; in_features],
                    mse: 0.0,
                },
                Vec::new(),
            );
        }

        let grid: Vec<(f32, Vec<f32>, Vec<f32>)> = self
            .alpha_grid
            .iter()
            .map(|&alpha| {
                let scales = absmax_to_scales(absmax, alpha);
                let inverse: Vec<f32> = scales.iter().map(|&s| 1.0 / s).collect();
                (alpha, scales, inverse)
            })
            .collect();
        let n_alpha = grid.len();
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8);

        let mut sse_per_alpha = vec![0.0_f64; n_alpha];
        for m in members {
            let out_features = m.weights.len() / in_features;
            if out_features == 0 {
                continue;
            }
            let step = if self.search_rows > 0 && out_features > self.search_rows {
                (out_features / self.search_rows).max(1)
            } else {
                1
            };
            let rows: Vec<usize> = (0..out_features).step_by(step).collect();
            let worker_count = threads.min(rows.len()).max(1);

            let acc = if worker_count == 1 || rows.len() < 16 {
                score_rows(m, &rows, &grid, col_weight)
            } else {
                let chunk_size = rows.len().div_ceil(worker_count);
                let partials = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(worker_count);
                    for chunk in rows.chunks(chunk_size) {
                        let grid_ref = &grid;
                        handles
                            .push(scope.spawn(move || score_rows(m, chunk, grid_ref, col_weight)));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|_| vec![0.0_f64; n_alpha]))
                        .collect::<Vec<_>>()
                });
                let mut sum = vec![0.0_f64; n_alpha];
                for part in partials {
                    for (dst, val) in sum.iter_mut().zip(part) {
                        *dst += val;
                    }
                }
                sum
            };

            let seen = (rows.len() * in_features) as f64;
            let size = m.weights.len() as f64;
            for (total, part) in sse_per_alpha.iter_mut().zip(acc) {
                *total += (part / seen) * size;
            }
        }

        let evaluated: Vec<(f32, f32)> = grid
            .iter()
            .zip(&sse_per_alpha)
            .map(|((alpha, _, _), &sse)| (*alpha, (sse / total_n) as f32))
            .collect();

        let mut best = AwqPlan {
            alpha: 0.0,
            scales: vec![1.0; in_features],
            inverse_scales: vec![1.0; in_features],
            mse: f32::INFINITY,
        };
        for (k, &(alpha, mse)) in evaluated.iter().enumerate() {
            // Strict `<` retains the smallest alpha on ties (identity `0.0` first).
            if mse < best.mse {
                best = AwqPlan {
                    alpha,
                    scales: grid[k].1.clone(),
                    inverse_scales: grid[k].2.clone(),
                    mse,
                };
            }
        }
        (best, evaluated)
    }
}

pub(super) fn score_rows(
    member: &GroupMember<'_>,
    rows: &[usize],
    grid: &[(f32, Vec<f32>, Vec<f32>)],
    col_weight: &[f32],
) -> Vec<f64> {
    let in_features = member.in_features;
    let mut row = vec![0.0_f32; in_features];
    let mut rot = vec![0.0_f32; in_features];
    let mut dequant = vec![0.0_f32; in_features];
    let mut acc = vec![0.0_f64; grid.len()];
    for &r in rows {
        member.weights.row_into(r, in_features, &mut row);
        for (k, (_, scales, inverse)) in grid.iter().enumerate() {
            for j in 0..in_features {
                rot[j] = row[j] * scales[j];
            }
            rtn_quant_dequant_row(
                &rot,
                &mut dequant,
                member.bits,
                member.group_size,
                member.symmetric,
                member.scale_dtype,
            );
            let mut err_sum = 0.0_f64;
            for j in 0..in_features {
                let err = (dequant[j] * inverse[j] - row[j]) as f64;
                err_sum += err * err * col_weight[j] as f64;
            }
            acc[k] += err_sum;
        }
    }
    acc
}

/// Group-wise RTN quantize + dequantize one row in place, honoring `bits`,
/// `group_size`, `symmetric`, and `scale_dtype` (`Bf16`/`F16`).
pub(super) fn rtn_quant_dequant_row(
    src: &[f32],
    dst: &mut [f32],
    bits: u32,
    group_size: u32,
    symmetric: bool,
    scale_dtype: AwqScaleDtype,
) {
    let bits = bits.clamp(1, 8);
    let gs = (group_size as usize).max(1);
    let levels = (1u32 << bits) as f32;
    let max_q = levels - 1.0;
    let half_q = (1u32 << (bits - 1)) as f32;

    for (s_grp, d_grp) in src.chunks(gs).zip(dst.chunks_mut(gs)) {
        if symmetric {
            let max_abs = s_grp.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let raw_scale = (max_abs / half_q.max(1.0)).max(1e-12);
            let scale = scale_dtype.round_scale(raw_scale);
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            let q_min = -half_q;
            let q_max = half_q - 1.0;
            for (&w, out) in s_grp.iter().zip(d_grp.iter_mut()) {
                let q = (w * inv_scale).round().clamp(q_min, q_max);
                *out = q * scale;
            }
        } else {
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for &w in s_grp {
                if w < w_min {
                    w_min = w;
                }
                if w > w_max {
                    w_max = w;
                }
            }
            if !w_min.is_finite() || !w_max.is_finite() {
                d_grp.fill(0.0);
                continue;
            }
            if w_min == w_max {
                d_grp.fill(w_min);
                continue;
            }
            let scale = scale_dtype.round_scale((w_max - w_min) / max_q);
            let bias = scale_dtype.round_scale(w_min);
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for (&w, out) in s_grp.iter().zip(d_grp.iter_mut()) {
                let q = ((w - bias) * inv_scale).round().clamp(0.0, max_q);
                *out = q * scale + bias;
            }
        }
    }
}

pub(super) fn absmax_to_scales(absmax: &[f32], alpha: f32) -> Vec<f32> {
    let eps = 1e-5_f32;
    let raw: Vec<f32> = absmax.iter().map(|&x| x.max(eps).powf(alpha)).collect();
    let log_mean: f64 = raw.iter().map(|&x| (x as f64).ln()).sum::<f64>() / raw.len().max(1) as f64;
    let geo_mean = log_mean.exp() as f32;
    let denom = geo_mean.max(eps);
    raw.into_iter().map(|s| s / denom).collect()
}

pub(super) fn normalize_mean_one(raw: Vec<f32>) -> Vec<f32> {
    let eps = 1e-10_f32;
    let mean = raw.iter().sum::<f32>() / raw.len().max(1) as f32;
    let denom = mean.max(eps);
    raw.into_iter().map(|w| w / denom).collect()
}

#[inline]
pub(super) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub(super) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -1i32;
        let mut f = frac as u32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let f_exp = ((127 - 15 + 1 + e) as u32) << 23;
        f32::from_bits(sign | f_exp | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | ((frac as u32) << 13))
    } else {
        let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | ((frac as u32) << 13))
    }
}

#[inline]
pub(super) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7c00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let shift = (1 - h_exp) as u32;
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        return sign | (mant as u16);
    }
    sign | ((h_exp as u16) << 10) | ((frac >> 13) as u16)
}
