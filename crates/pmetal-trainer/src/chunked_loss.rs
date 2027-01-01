//! Vocabulary-chunked running-LSE logprobs/loss and deterministic keyed BF16
//! stochastic rounding + AdamW step.
//!
//! 1. [`chunked_logprobs_and_loss`] computes exact per-token log-probabilities
//!    and mean cross-entropy via running log-sum-exp over vocabulary chunks of
//!    `lm_head_weight`, never materializing the `[B, T, V]` logit tensor.
//! 2. [`bf16_stochastic_round_keyed`] and [`Bf16StochasticAdamWStep`] implement
//!    a 36-bit LCG keyed stochastic rounding rule and split `hi`/`lo` BF16
//!    AdamW update with 36-bit keyed stochastic rounding.

use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
use serde::{Deserialize, Serialize};

/// Ignore index excluded from cross-entropy loss (returns `0.0` log-prob).
pub const IGNORE_INDEX: i32 = -100;

/// Compute per-token log-probabilities `[B, T]` and mean cross-entropy loss
/// scalar `[]` in `f32` via running log-sum-exp over vocabulary chunks of
/// `lm_head_weight` (`[V, H]`) without materializing `[B, T, V]` logits.
///
/// Supports optional Gemma-style final logit soft-capping:
/// `cap * tanh(z / cap)`.
pub fn chunked_logprobs_and_loss(
    hidden: &Array,
    lm_head_weight: &Array,
    targets: &Array,
    vocab_chunk_size: usize,
    logit_softcap: Option<f32>,
) -> Result<(Array, Array), Exception> {
    if vocab_chunk_size == 0 {
        return Err(Exception::custom("vocab_chunk_size must be > 0"));
    }
    if let Some(cap) = logit_softcap {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(Exception::custom(format!(
                "logit_softcap must be finite and positive, got {cap}"
            )));
        }
    }
    if hidden.shape().len() != 3 {
        return Err(Exception::custom(format!(
            "hidden must be rank-3 [B, T, H], got {:?}",
            hidden.shape()
        )));
    }
    if lm_head_weight.shape().len() != 2 {
        return Err(Exception::custom(format!(
            "lm_head_weight must be rank-2 [V, H], got {:?}",
            lm_head_weight.shape()
        )));
    }
    let b = hidden.dim(0);
    let t = hidden.dim(1);
    let h = hidden.dim(2);
    let v = lm_head_weight.dim(0);
    let w_h = lm_head_weight.dim(1);
    if h != w_h {
        return Err(Exception::custom(format!(
            "hidden width {h} does not match lm_head_weight width {w_h}"
        )));
    }
    if targets.shape() != [b, t] {
        return Err(Exception::custom(format!(
            "targets shape {:?} does not match [B={b}, T={t}]",
            targets.shape()
        )));
    }
    if v <= 0 {
        return Err(Exception::custom("vocabulary size must be positive"));
    }

    let n = b * t;
    let h_f32 = hidden.as_dtype(Dtype::Float32.as_i32()).reshape(&[n, h]);
    let target_flat = targets.as_dtype(Dtype::Int32.as_i32()).reshape(&[n]);
    let ignored = target_flat.eq(&Array::from_i32(IGNORE_INDEX));

    // Reject targets outside [0, V) except IGNORE_INDEX (-100).
    let neg_invalid = target_flat
        .lt(&Array::from_i32(0))
        .logical_and(&ignored.logical_not());
    let over_invalid = ops::greater_equal(&target_flat, &Array::from_i32(v));
    let any_invalid = neg_invalid
        .logical_or(&over_invalid)
        .as_dtype(Dtype::Int32.as_i32())
        .sum_all();
    any_invalid.eval().into_result()?;
    if any_invalid.item_f32() != 0.0 {
        return Err(Exception::custom(format!(
            "target token outside [0, {v}) and not ignore index {IGNORE_INDEX}"
        )));
    }

    let safe_targets = ops::where_fn(&ignored, &Array::from_i32(0), &target_flat);
    let cap_arr = logit_softcap.map(Array::from_f32);
    let chunk_i32 = (vocab_chunk_size.min(v as usize)) as i32;

    let mut running_max: Option<Array> = None;
    let mut running_sum_exp: Option<Array> = None;
    let mut tgt_logit = ops::zeros(&[n], Dtype::Float32);

    let mut start = 0i32;
    while start < v {
        let end = (start + chunk_i32).min(v);
        let width = end - start;
        let w_chunk =
            ops::slice_axis(lm_head_weight, 0, start, end).as_dtype(Dtype::Float32.as_i32());
        let mut s = h_f32.matmul(&w_chunk.t()); // [N, width]
        if let Some(ref cap) = cap_arr {
            s = ops::tanh(&s.divide(cap)).multiply(cap);
        }

        let start_arr = Array::from_i32(start);
        let end_arr = Array::from_i32(end);
        let hit =
            ops::greater_equal(&safe_targets, &start_arr).logical_and(&safe_targets.lt(&end_arr));
        let lo = Array::from_i32(0);
        let hi = Array::from_i32(width - 1);
        let local_idx =
            ops::clip(&safe_targets.subtract(&start_arr), Some(&lo), Some(&hi)).reshape(&[n, 1]);
        let gathered = ops::take_along_axis(&s, &local_idx, 1).squeeze(1);
        tgt_logit = ops::where_fn(&hit, &gathered, &tgt_logit);

        let chunk_max = ops::max_axis(&s, 1, false);
        match (running_max, running_sum_exp) {
            (None, None) => {
                let se = ops::exp(&s.subtract(&chunk_max.reshape(&[n, 1]))).sum_axis(1, false);
                running_max = Some(chunk_max);
                running_sum_exp = Some(se);
            }
            (Some(prev_max), Some(prev_se)) => {
                let top = ops::maximum(&prev_max, &chunk_max);
                let scaled_prev = prev_se.multiply(&ops::exp(&prev_max.subtract(&top)));
                let chunk_se = ops::exp(&s.subtract(&top.reshape(&[n, 1]))).sum_axis(1, false);
                running_max = Some(top);
                running_sum_exp = Some(scaled_prev.add(&chunk_se));
            }
            _ => unreachable!(),
        }

        start = end;
    }

    let lse = match (running_max, running_sum_exp) {
        (Some(m), Some(se)) => m.add(&ops::log(&se)),
        _ => return Err(Exception::custom("no vocabulary chunks processed")),
    };
    let raw_lp = tgt_logit.subtract(&lse);
    let zeros = ops::zeros(&[n], Dtype::Float32);
    let logprobs_flat = ops::where_fn(&ignored, &zeros, &raw_lp);
    let valid_f = ops::where_fn(&ignored, &zeros, &Array::ones(&[n], Dtype::Float32));
    let denom = ops::maximum(&valid_f.sum_all(), &Array::from_f32(1.0));
    let loss = logprobs_flat
        .multiply(&valid_f)
        .sum_all()
        .negative()
        .divide(&denom);

    Ok((logprobs_flat.reshape(&[b, t]), loss))
}

// ---------------------------------------------------------------------------
// Keyed 36-bit LCG BF16 stochastic rounding & split-BF16 AdamW step
// ---------------------------------------------------------------------------

const MASK_36: u64 = 0x000F_FFFF_FFFF;
const BLOCK_MASK_21: u64 = 0x001F_FFFF;

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Draw a deterministic 16-bit integer from the 36-bit LCG keyed by
/// `(step_key, elem_idx, draw)`.
///
/// Computes `((a * x + b) & (2^36 - 1)) >> 20` with `a, b < 2^36` and `x < 2^21`.
pub fn keyed_draw_16(step_key: u64, elem_idx: u64, draw: u32) -> u16 {
    let block = elem_idx >> 21;
    let x = elem_idx & BLOCK_MASK_21;
    let seed_base = step_key
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(block.wrapping_mul(0xD1B5_4A32_D192_ED03))
        .wrapping_add((draw as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    let a = (splitmix64(seed_base) & MASK_36) | 1;
    let b = splitmix64(seed_base ^ 0xA24B_AED4_963E_E407) & MASK_36;
    let ab = a.wrapping_mul(x).wrapping_add(b);
    ((ab & MASK_36) >> 20) as u16
}

/// Deterministically stochastically round `val_f32` to BF16 (`u16` bit pattern)
/// using a 36-bit keyed LCG draw.
///
/// Exact handling:
/// - `NaN` -> canonical quiet NaN `0x7FC0`
/// - `+Inf` / `-Inf` -> `0x7F80` / `0xFF80`
/// - `+0.0` / `-0.0` -> `0x0000` / `0x8000`
/// - subnormals (`0 < |x| < 2^-126`) -> unbiased linear stochastic rounding in
///   BF16's subnormal range (`0x0001..=0x007F`).
pub fn bf16_stochastic_round_keyed(val_f32: f32, step_key: u64, elem_idx: u64) -> u16 {
    let bits = keyed_draw_16(step_key, elem_idx, 0);
    round_bf16_with_bits(val_f32, bits)
}

fn round_bf16_with_bits(val_f32: f32, rand16: u16) -> u16 {
    if val_f32.is_nan() {
        return 0x7FC0;
    }
    let ix = val_f32.to_bits();
    let sign = ix & 0x8000_0000;
    let mag = (ix & 0x7FFF_FFFF).min(0x7F80_0000);
    let rounded = ((mag + rand16 as u32) >> 16) as u16;
    if sign != 0 { rounded | 0x8000 } else { rounded }
}

/// Round-to-nearest-even conversion from `f32` to BF16 bits (`u16`), canonicalizing NaN.
pub fn rtne_bf16(val_f32: f32) -> u16 {
    if val_f32.is_nan() {
        return 0x7FC0;
    }
    let ix = val_f32.to_bits();
    let sign = ix & 0x8000_0000;
    let mag = (ix & 0x7FFF_FFFF).min(0x7F80_0000);
    let rounded = ((mag + 0x7FFF + ((mag >> 16) & 1)) >> 16) as u16;
    if sign != 0 { rounded | 0x8000 } else { rounded }
}

/// Exact widening from BF16 bits (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Flush magnitudes `<= 2^-126` to `+0.0` (matching `F()` in `expert_adamw_shader.py`).
#[inline]
fn flush_subnormal_f(x: f32) -> f32 {
    if x.abs() <= f32::MIN_POSITIVE { 0.0 } else { x }
}

/// Hyperparameters for [`Bf16StochasticAdamWStep`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bf16StochasticAdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for Bf16StochasticAdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

/// Split-BF16 (`hi` + `lo`) AdamW update with deterministic keyed stochastic
/// rounding of `(lo, m, v)` and RTNE rounding of `hi`.
#[derive(Debug, Clone, Copy)]
pub struct Bf16StochasticAdamWStep {
    pub config: Bf16StochasticAdamWConfig,
}

/// Split-BF16 master weight and AdamW moment buffers updated in place.
pub struct Bf16AdamWState<'a> {
    pub hi: &'a mut [u16],
    pub lo: &'a mut [u16],
    pub m: &'a mut [u16],
    pub v: &'a mut [u16],
}

impl Bf16StochasticAdamWStep {
    pub fn new(config: Bf16StochasticAdamWConfig) -> Self {
        Self { config }
    }

    /// Update split-BF16 master weights and moments in place for Adam step
    /// `step` (1-based) using deterministic PRNG key `step_key`.
    pub fn step_in_place(
        &self,
        state: &mut Bf16AdamWState<'_>,
        grads: &[u16],
        step: u64,
        step_key: u64,
    ) -> Result<(), Exception> {
        let n = state.hi.len();
        if state.lo.len() != n || grads.len() != n || state.m.len() != n || state.v.len() != n {
            return Err(Exception::custom(
                "Bf16StochasticAdamWStep requires all slices to have equal length",
            ));
        }
        if step == 0 {
            return Err(Exception::custom("AdamW step must be 1-based (>= 1)"));
        }

        let c = self.config;
        let bc1 = 1.0 - c.beta1.powf(step as f32);
        let bc2_sqrt = (1.0 - c.beta2.powf(step as f32)).sqrt();
        let one_minus_b1 = 1.0 - c.beta1;
        let one_minus_b2 = 1.0 - c.beta2;
        let decay = 1.0 - c.lr * c.weight_decay;
        let neg_lr_bc1 = -c.lr / bc1;

        for i in 0..n {
            let idx = i as u64;
            let g32 = flush_subnormal_f(bf16_to_f32(grads[i]));
            let m32 = flush_subnormal_f(bf16_to_f32(state.m[i]));
            let v32 = flush_subnormal_f(bf16_to_f32(state.v[i]));
            let h32 = flush_subnormal_f(bf16_to_f32(state.hi[i]));
            let l32 = flush_subnormal_f(bf16_to_f32(state.lo[i]));

            let m1 = flush_subnormal_f(
                m32 + flush_subnormal_f(one_minus_b1 * flush_subnormal_f(g32 - m32)),
            );
            let v1 = flush_subnormal_f(
                flush_subnormal_f(v32 * c.beta2)
                    + flush_subnormal_f(flush_subnormal_f(one_minus_b2 * g32) * g32),
            );
            let mut w = flush_subnormal_f(flush_subnormal_f(h32 + l32) * decay);
            let denom = flush_subnormal_f(
                flush_subnormal_f(flush_subnormal_f(v1.sqrt()) / bc2_sqrt) + c.eps,
            );
            w = flush_subnormal_f(
                w + flush_subnormal_f(flush_subnormal_f(neg_lr_bc1 * m1) / denom),
            );

            let hb = rtne_bf16(w);
            state.hi[i] = hb;
            let hf = bf16_to_f32(hb);
            state.lo[i] = if hf.is_finite() {
                round_bf16_with_bits(flush_subnormal_f(w - hf), keyed_draw_16(step_key, idx, 2))
            } else {
                0
            };
            state.m[i] = round_bf16_with_bits(m1, keyed_draw_16(step_key, idx, 1));
            state.v[i] = round_bf16_with_bits(v1, keyed_draw_16(step_key, idx, 0));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::inline_array::value_and_grad;

    fn full_logprobs_and_loss(
        hidden: &Array,
        lm_head: &Array,
        targets: &Array,
        softcap: Option<f32>,
    ) -> (Vec<f32>, f32) {
        let b = hidden.dim(0);
        let t = hidden.dim(1);
        let v = lm_head.dim(0);
        let mut logits = hidden
            .as_dtype(Dtype::Float32.as_i32())
            .matmul(&lm_head.as_dtype(Dtype::Float32.as_i32()).t());
        if let Some(cap) = softcap {
            let cap_arr = Array::from_f32(cap);
            logits = ops::tanh(&logits.divide(&cap_arr)).multiply(&cap_arr);
        }
        let log_sm = pmetal_runtime::compat::nn::log_softmax(&logits, -1).reshape(&[b * t, v]);
        log_sm.eval().into_result().unwrap();
        let lsm_vals = log_sm.as_slice::<f32>();
        let tgt_vals = targets.as_slice::<i32>();
        let mut lps = Vec::with_capacity((b * t) as usize);
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for row in 0..(b * t) as usize {
            let y = tgt_vals[row];
            if y == IGNORE_INDEX {
                lps.push(0.0);
            } else {
                let lp = lsm_vals[row * v as usize + y as usize];
                lps.push(lp);
                sum += lp;
                count += 1;
            }
        }
        let loss = if count == 0 { 0.0 } else { -sum / count as f32 };
        (lps, loss)
    }

    #[test]
    fn chunked_loss_matches_full_reference_with_softcap_and_ignore() {
        let (b, t, h, v) = (2usize, 3usize, 8usize, 13usize);
        let h_vals: Vec<f32> = (0..b * t * h)
            .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
            .collect();
        let w_vals: Vec<f32> = (0..v * h)
            .map(|i| ((i as f32 * 0.53).cos()) * 0.8)
            .collect();
        let tgt_vals = [0i32, 5, IGNORE_INDEX, 12, 7, 3];

        let hidden = Array::from_f32_slice(&h_vals, &[b as i32, t as i32, h as i32]);
        let lm_head = Array::from_f32_slice(&w_vals, &[v as i32, h as i32]);
        let targets = Array::from_i32_slice_shaped(&tgt_vals, &[b as i32, t as i32]);

        for softcap in [None, Some(30.0), Some(1.5)] {
            let (want_lps, want_loss) =
                full_logprobs_and_loss(&hidden, &lm_head, &targets, softcap);
            for chunk in [1usize, 3, 7, v, v + 4] {
                let (got_lp, got_loss) =
                    chunked_logprobs_and_loss(&hidden, &lm_head, &targets, chunk, softcap).unwrap();
                got_lp.eval().into_result().unwrap();
                got_loss.eval().into_result().unwrap();
                let glp = got_lp.as_slice::<f32>();
                for (idx, (&g, &w)) in glp.iter().zip(want_lps.iter()).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-5,
                        "softcap={softcap:?} chunk={chunk} idx={idx}: {g} vs {w}"
                    );
                }
                assert!(
                    (got_loss.item_f32() - want_loss).abs() < 1e-5,
                    "softcap={softcap:?} chunk={chunk}: {} vs {want_loss}",
                    got_loss.item_f32()
                );
            }
        }

        // All-ignored returns finite 0.0 loss.
        let all_ign = Array::from_i32_slice_shaped(&[IGNORE_INDEX; 6], &[b as i32, t as i32]);
        let (lp, loss) = chunked_logprobs_and_loss(&hidden, &lm_head, &all_ign, 4, None).unwrap();
        lp.eval().into_result().unwrap();
        loss.eval().into_result().unwrap();
        assert_eq!(loss.item_f32(), 0.0);
        assert!(lp.as_slice::<f32>().iter().all(|&x| x == 0.0));

        // Out-of-range target rejected.
        let bad_tgt =
            Array::from_i32_slice_shaped(&[0, 1, 2, 3, 4, v as i32], &[b as i32, t as i32]);
        assert!(chunked_logprobs_and_loss(&hidden, &lm_head, &bad_tgt, 4, None).is_err());

        // Autodiff matches full-logits gradient.
        let (_, g_chunked) = value_and_grad(
            |args: &[Array]| {
                chunked_logprobs_and_loss(&args[0], &lm_head, &targets, 4, Some(5.0))
                    .unwrap()
                    .1
            },
            std::slice::from_ref(&hidden),
            &[],
        );
        let (_, g_full) = value_and_grad(
            |args: &[Array]| {
                let cap = Array::from_f32(5.0);
                let logits = ops::tanh(&args[0].matmul(&lm_head.t()).divide(&cap)).multiply(&cap);
                let (nll, valid) = pmetal_runtime::training::CrossEntropy::new()
                    .with_ignore_index(IGNORE_INDEX)
                    .per_token(&logits, &targets);
                nll.sum_all().divide(&valid.sum_all())
            },
            std::slice::from_ref(&hidden),
            &[],
        );
        g_chunked[0].eval().into_result().unwrap();
        g_full[0].eval().into_result().unwrap();
        let max_grad_diff = g_chunked[0]
            .subtract(&g_full[0])
            .abs_val()
            .max(None)
            .item_f32();
        assert!(max_grad_diff < 1e-5, "grad diff={max_grad_diff}");
    }

    #[test]
    fn keyed_bf16_stochastic_rounding_special_values_determinism_and_zero_bias() {
        // Exact NaN, Inf, zero, and determinism.
        assert_eq!(bf16_stochastic_round_keyed(f32::NAN, 7, 3), 0x7FC0);
        assert_eq!(bf16_stochastic_round_keyed(f32::INFINITY, 7, 3), 0x7F80);
        assert_eq!(bf16_stochastic_round_keyed(f32::NEG_INFINITY, 7, 3), 0xFF80);
        assert_eq!(bf16_stochastic_round_keyed(0.0, 7, 3), 0x0000);
        assert_eq!(bf16_stochastic_round_keyed(-0.0, 7, 3), 0x8000);

        let a = bf16_stochastic_round_keyed(1.2345678, 99, 12345);
        let b = bf16_stochastic_round_keyed(1.2345678, 99, 12345);
        assert_eq!(a, b);

        // Unbiasedness over 100,000 keyed samples for positive, negative, and subnormal values.
        let samples = 100_000u64;
        for &val in &[1.2345678f32, -0.371234f32, f32::from_bits(0x0040_8000)] {
            let mut sum = 0.0f64;
            for i in 0..samples {
                let bits = bf16_stochastic_round_keyed(val, 13, i);
                sum += bf16_to_f32(bits) as f64;
            }
            let mean = sum / samples as f64;
            let lo = bf16_to_f32((val.to_bits() >> 16) as u16) as f64;
            let ulp = (bf16_to_f32(((val.to_bits() >> 16) as u16) + 1) as f64 - lo).abs();
            let tol = (ulp / (samples as f64).sqrt()) * 5.0;
            assert!(
                (mean - val as f64).abs() <= tol.max(1e-44),
                "val={val:e}: mean={mean:e}, tol={tol:e}"
            );
        }
    }

    #[test]
    fn bf16_stochastic_adamw_step_is_deterministic_and_decreases_objective() {
        let opt = Bf16StochasticAdamWStep::new(Bf16StochasticAdamWConfig {
            lr: 0.05,
            ..Bf16StochasticAdamWConfig::default()
        });
        let init_hi = [
            rtne_bf16(1.0),
            rtne_bf16(-1.5),
            rtne_bf16(0.5),
            rtne_bf16(2.0),
        ];
        let run = |key: u64| {
            let mut hi = init_hi;
            let mut lo = [0u16; 4];
            let mut m = [0u16; 4];
            let mut v = [0u16; 4];
            for step in 1..=20u64 {
                let grads: Vec<u16> = hi
                    .iter()
                    .zip(lo.iter())
                    .map(|(&h, &l)| rtne_bf16(bf16_to_f32(h) + bf16_to_f32(l)))
                    .collect();
                let mut state = Bf16AdamWState {
                    hi: &mut hi,
                    lo: &mut lo,
                    m: &mut m,
                    v: &mut v,
                };
                opt.step_in_place(&mut state, &grads, step, key + step)
                    .unwrap();
            }
            (hi, lo, m, v)
        };
        let r1 = run(42);
        let r2 = run(42);
        assert_eq!(r1, r2);
        for i in 0..4 {
            let w0 = bf16_to_f32(init_hi[i]).abs();
            let w1 = (bf16_to_f32(r1.0[i]) + bf16_to_f32(r1.1[i])).abs();
            assert!(w1 < w0, "elem {i}: {w1} should be < {w0}");
        }
    }
}
