//! Shared routing helpers for Mixture-of-Experts architectures.
//!
//! Most pmetal MoE blocks (Qwen3-Next, Gemma 4, Granite, …) compute expert weights the
//! same way after the activation step:
//!
//! ```text
//!   part_indices = argpartition_axis(scores, -k, -1)   // O(E) top-k
//!   top_indices  = slice_last_from(part_indices, -k).as_i32()
//!   top_weights  = scores.take_along_axis(top_indices, -1)
//!   weights      = if norm { top_weights / max(sum(top_weights, -1), eps) }
//!                  else    { top_weights }
//! ```
//!
//! They differ only in the activation used to turn raw gate logits into
//! scores (softmax vs. sigmoid). [`topk_normalize`] takes already-activated
//! scores so each architecture keeps its activation choice local while
//! sharing the selection + normalisation path.
//!
//! Note: Qwen3-Next, Gemma 4 and Granite route through this
//! helper. The earlier sign-flipped `argpartition(-scores, -k)[..., -k:]`
//! variant was anti-top-k (selects the k *smallest*) and has been removed —
//! see the `sign_flipped_argpartition_is_anti_topk` test below. DeepSeek's
//! router (bias-corrected, group-limited) is
//! [`DeepseekRouting`](pmetal_native_models::deepseek_native::DeepseekRouting), one
//! implementation for the shared path and the native engine; GPT-OSS's (softmax
//! over the chosen logits) is `pmetal_native_models::gpt_oss_native::route_logits`.

use pmetal_runtime::compat::{Array, Exception};
use pmetal_runtime::native_moe;
pub use pmetal_runtime::native_moe::MoeRoutingOverride;

/// Whether a parameter (or layer) path belongs to a MoE router: any segment
/// is `router`, `gate` or `shared_expert_gate`. Qwen's and DeepSeek's router is
/// `mlp.gate`, GPT-OSS's `mlp.router`, Granite 4's `router.layer`, Gemma 4's
/// `router.proj`, and the gated shared expert's scalar gate is
/// `shared_expert_gate`. (A SwiGLU's `gate_proj` is a different segment.)
///
/// A router is frozen under fine-tuning, and out of reach of an adapter: it
/// picks experts by argmax, so a small change to it reroutes tokens.
pub fn is_router_path(path: &str) -> bool {
    path.split('.')
        .any(|segment| matches!(segment, "router" | "gate" | "shared_expert_gate"))
}

/// Top-k selection + optional renormalisation, shared across MoE variants.
///
/// * `scores` — per-expert scores, already activation-applied (softmax or
///   sigmoid). Shape `[N, num_experts]`.
/// * `top_k` — number of experts to select per token (must be > 0 and
///   ≤ `num_experts`).
/// * `norm_topk_prob` — if true, divides each token's k weights by their
///   sum so they add to 1.
///
/// Returns `(top_indices, top_weights)` — both shape `[N, top_k]`, indices
/// as `i32`.
///
/// Fails with an `Exception` if `top_k <= 0` (a degenerate configuration
/// would otherwise produce an invalid slice range and crash in MLX).
pub fn topk_normalize(
    scores: &Array,
    top_k: i32,
    norm_topk_prob: bool,
) -> Result<(Array, Array), Exception> {
    let experts = scores.dim(-1);
    if top_k <= 0 || top_k > experts || scores.ndim() != 2 {
        return Err(Exception::custom(format!(
            "topk_normalize: top_k must be within 1..={experts} for scores of shape [N, experts], \
             got top_k {top_k} for {:?}",
            scores.shape()
        )));
    }
    // The selection every plain top-k router shares, with the indices cut
    // from the gradient (MLX >= 0.32 refuses a gather's VJP with respect to
    // indices) and as the `i32` this module's callers expect.
    let (top_indices, weights) = native_moe::top_k_scores(scores, top_k, norm_topk_prob);
    Ok((top_indices.as_type::<i32>(), weights))
}

/// [`topk_normalize`] with runtime `top_k` override and optional Eq. 4
/// "Watch Your Norms" per-token α rescaling (`α = sum(top-r) / sum(top-k_train)`).
pub fn topk_normalize_wyn(
    scores: &Array,
    top_k: i32,
    train_top_k: i32,
    norm_topk_prob: bool,
    norm_rescale: bool,
) -> Result<(Array, Array), Exception> {
    if !norm_rescale || top_k == train_top_k {
        return topk_normalize(scores, top_k, norm_topk_prob);
    }
    let experts = scores.dim(-1);
    if top_k <= 0
        || top_k > experts
        || train_top_k <= 0
        || train_top_k > experts
        || scores.ndim() != 2
    {
        return Err(Exception::custom(format!(
            "topk_normalize_wyn: top_k ({top_k}) and train_top_k ({train_top_k}) must be within \
             1..={experts} for scores of shape [N, experts], got {:?}",
            scores.shape()
        )));
    }
    let (top_indices, weights) =
        native_moe::top_k_scores_wyn(scores, top_k, train_top_k, norm_topk_prob, norm_rescale);
    Ok((top_indices.as_type::<i32>(), weights))
}

/// [`topk_normalize_wyn`] with optional residency-bias routing toward experts
/// already cached in host RAM (`resident_mask`, `[experts]` float32 0/1).
///
/// Indices are selected from `logits + residency_bias * resident_mask` (or
/// `scores + residency_bias * resident_mask` when `logits` is `None`), while
/// routing weights are always gathered from the **unbiased** `scores`.
#[allow(clippy::too_many_arguments)]
pub fn topk_normalize_residency(
    scores: &Array,
    logits: Option<&Array>,
    resident_mask: Option<&Array>,
    top_k: i32,
    train_top_k: i32,
    norm_topk_prob: bool,
    norm_rescale: bool,
    residency_bias: f32,
) -> Result<(Array, Array), Exception> {
    if residency_bias <= 0.0 || resident_mask.is_none() {
        return topk_normalize_wyn(scores, top_k, train_top_k, norm_topk_prob, norm_rescale);
    }
    let experts = scores.dim(-1);
    if top_k <= 0
        || top_k > experts
        || train_top_k <= 0
        || train_top_k > experts
        || scores.ndim() != 2
    {
        return Err(Exception::custom(format!(
            "topk_normalize_residency: top_k ({top_k}) and train_top_k ({train_top_k}) must be \
             within 1..={experts} for scores of shape [N, experts], got {:?}",
            scores.shape()
        )));
    }
    let mask = resident_mask
        .expect("checked is_some above")
        .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
    let bonus = mask.mul_scalar(residency_bias);
    let base = logits.unwrap_or(scores);
    let selection = base
        .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32())
        .add(&bonus);
    let (top_indices, weights) = native_moe::top_k_scores_residency(
        scores,
        &selection,
        top_k,
        train_top_k,
        norm_topk_prob,
        norm_rescale,
    );
    Ok((top_indices.as_type::<i32>(), weights))
}

/// [`topk_normalize`] integrated with opt-in cache-aware routing
/// ([`crate::cache_route::CacheRouteConfig`]).
///
/// When `!cfg.enabled`, delegates directly to [`topk_normalize`] so output is
/// bit-identical to plain top-`K`.
pub fn topk_normalize_cache_route<F>(
    scores: &Array,
    top_k: i32,
    norm_topk_prob: bool,
    residency_tier_fn: F,
    cfg: &crate::cache_route::CacheRouteConfig,
) -> Result<(Array, Array, Vec<crate::cache_route::CacheRouteDecision>), Exception>
where
    F: Fn(usize) -> u8,
{
    if !cfg.enabled {
        let (idx, w) = topk_normalize(scores, top_k, norm_topk_prob)?;
        return Ok((idx, w, Vec::new()));
    }
    let experts = scores.dim(-1);
    if top_k <= 0 || top_k > experts || scores.ndim() != 2 {
        return Err(Exception::custom(format!(
            "topk_normalize_cache_route: top_k must be within 1..={experts} for shape [N, experts], \
             got top_k {top_k} for {:?}",
            scores.shape()
        )));
    }
    let rows = scores.dim(0) as usize;
    let cols = experts as usize;
    let k = top_k as usize;
    let mut flat_scores = scores.as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32());
    let host_scores = flat_scores.to_f32_vec(rows * cols).ok_or_else(|| {
        Exception::custom("topk_normalize_cache_route: failed to materialize scores")
    })?;
    let mut all_indices = Vec::with_capacity(rows * k);
    let mut all_weights = Vec::with_capacity(rows * k);
    let mut decisions = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &host_scores[r * cols..(r + 1) * cols];
        let decision =
            crate::cache_route::select_cache_aware_experts(row, k, &residency_tier_fn, cfg);
        for &e in &decision.selected_experts {
            all_indices.push(e as i32);
        }
        if norm_topk_prob {
            all_weights.extend_from_slice(&decision.selected_weights);
        } else {
            let alpha = if cfg.route_alpha.is_finite() && cfg.route_alpha >= 0.0 {
                cfg.route_alpha
            } else {
                1.0
            };
            let mut order: Vec<usize> = (0..cols).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
            let topk_ref = &order[..k];
            for &e in &decision.selected_experts {
                if topk_ref.contains(&e) {
                    all_weights.push(row[e]);
                } else {
                    all_weights.push(row[e] * alpha);
                }
            }
        }
        decisions.push(decision);
    }
    let idx_arr = Array::from_slice(&all_indices, &[rows as i32, k as i32]);
    let w_arr = Array::from_slice(&all_weights, &[rows as i32, k as i32]);
    Ok((idx_arr, w_arr, decisions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::Array;

    #[test]
    fn topk_picks_largest_and_preserves_shape() {
        // scores row 0 has expert 3 biggest, then 1, then 0, 2.
        // scores row 1 has expert 0 biggest, then 2, then 1, 3.
        let scores = Array::from_slice(&[0.2, 0.3, 0.1, 0.4, 0.5, 0.15, 0.3, 0.05], &[2, 4]);
        let (indices, weights) = topk_normalize(&scores, 2, false).unwrap();
        assert_eq!(indices.shape(), &[2, 4 - 2]);
        assert_eq!(weights.shape(), &[2, 4 - 2]);
        // Shapes correct; exact indices depend on argpartition's internal
        // ordering (unsorted among the top-k), so we don't assert specific
        // positions — just that the sum of selected weights matches the
        // known top-2 sum per row.
        let mut w = weights.clone();
        let selected = w.to_f32_vec(4).unwrap();
        let row0_sum: f32 = selected[0] + selected[1];
        let row1_sum: f32 = selected[2] + selected[3];
        // Row 0: top 2 values are 0.4 + 0.3 = 0.7.
        assert!(
            (row0_sum - 0.7).abs() < 1e-5,
            "row 0 top-2 sum = {row0_sum}"
        );
        // Row 1: top 2 values are 0.5 + 0.3 = 0.8.
        assert!(
            (row1_sum - 0.8).abs() < 1e-5,
            "row 1 top-2 sum = {row1_sum}"
        );
    }

    #[test]
    fn topk_normalize_when_requested() {
        let scores = Array::from_slice(&[0.2, 0.3, 0.1, 0.4], &[1, 4]);
        let (_, weights) = topk_normalize(&scores, 2, true).unwrap();
        let mut w = weights.clone();
        let sel = w.to_f32_vec(2).unwrap();
        let sum: f32 = sel.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "normalized top-k should sum to 1, got {sum}"
        );
    }

    #[test]
    fn topk_no_normalize_preserves_magnitudes() {
        let scores = Array::from_slice(&[0.2, 0.3, 0.1, 0.4], &[1, 4]);
        let (_, weights) = topk_normalize(&scores, 2, false).unwrap();
        let mut w = weights.clone();
        let sel = w.to_f32_vec(2).unwrap();
        let sum: f32 = sel.iter().sum();
        // Unnormalised — sum should be 0.4 + 0.3 = 0.7, NOT 1.0.
        assert!(
            (sum - 0.7).abs() < 1e-5,
            "unnormalised top-k sum should be 0.7, got {sum}"
        );
    }

    #[test]
    fn sign_flipped_argpartition_is_anti_topk() {
        // Documents why Qwen3-Next's pre-migration pattern
        // `argpartition(-scores, -k, -1)[..., -k:]` was a latent bug:
        // it selects the k LARGEST of `-scores` = k SMALLEST of scores.
        //
        // The correct sign-flip pattern (as in the reference Hunyuan/Llama 4 routing) uses
        // a positive kth and slices from the front:
        //   argpartition(-scores, k-1, -1)[..., :k]
        //
        // This test exists to guard against accidentally reintroducing the
        // buggy combination — if argpartition semantics ever changed such
        // that the bug became a correct form, this test would flag it.
        use pmetal_runtime::compat::ops;

        let scores = Array::from_slice(&[0.2f32, 0.3, 0.1, 0.4], &[1, 4]);
        let neg_k = -2_i32;

        // Buggy pattern (what Qwen3-Next used to have):
        let part = ops::argpartition_axis(&scores.negative(), neg_k, -1);
        let top = ops::slice_last_from(&part, neg_k).as_type::<i32>();
        let w = scores.take_along_axis(&top, -1);
        let mut w_copy = w.clone();
        let vals = w_copy.to_f32_vec(2).unwrap();
        let sum: f32 = vals.iter().sum();
        // Buggy form picks the 2 SMALLEST: 0.1 + 0.2 = 0.3.
        assert!(
            (sum - 0.3).abs() < 1e-5,
            "sign-flipped form is anti-top-k: selected sum = {sum} (expected 0.3 = 0.1+0.2)"
        );

        // Correct forms via topk_normalize: 0.4 + 0.3 = 0.7.
        let (_, weights) = topk_normalize(&scores, 2, false).unwrap();
        let mut wc = weights.clone();
        let correct: f32 = wc.to_f32_vec(2).unwrap().iter().sum();
        assert!(
            (correct - 0.7).abs() < 1e-5,
            "correct top-k sum = {correct} (expected 0.7 = 0.4+0.3)"
        );
    }

    /// Every row's chosen experts and weights against a host sort, for
    /// distinct random scores, with and without renormalisation.
    #[test]
    fn topk_matches_a_host_sort() {
        let (rows, experts, k) = (6usize, 10usize, 3usize);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let scores: Vec<f32> = (0..rows * experts)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect();
        let array = Array::from_slice(&scores, &[rows as i32, experts as i32]);
        for norm in [false, true] {
            let (inds, mut weights) = topk_normalize(&array, k as i32, norm).unwrap();
            let (inds, weights) = (
                inds.as_type::<f32>().to_f32_vec(rows * k).unwrap(),
                weights.to_f32_vec(rows * k).unwrap(),
            );
            for r in 0..rows {
                let row = &scores[r * experts..(r + 1) * experts];
                let mut order: Vec<usize> = (0..experts).collect();
                order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
                let kept: f32 = order[..k].iter().map(|&e| row[e]).sum();
                for slot in 0..k {
                    let e = inds[r * k + slot] as usize;
                    assert!(
                        order[..k].contains(&e),
                        "row {r}: expert {e} is not top-{k}"
                    );
                    let want = if norm { row[e] / kept } else { row[e] };
                    assert!(
                        (weights[r * k + slot] - want).abs() < 1e-6,
                        "row {r} expert {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn normalising_scores_that_all_underflow_gives_zeros_not_nan() {
        let scores = Array::from_slice(&[0.0f32, 0.0, 0.0, 0.0], &[1, 4]);
        let (_, mut weights) = topk_normalize(&scores, 2, true).unwrap();
        for w in weights.to_f32_vec(2).unwrap() {
            assert_eq!(w, 0.0);
        }
    }

    #[test]
    fn rejects_a_top_k_beyond_the_experts() {
        let scores = Array::from_slice(&[0.1, 0.2], &[1, 2]);
        assert!(topk_normalize(&scores, 3, false).is_err());
    }

    #[test]
    fn rejects_nonpositive_top_k() {
        let scores = Array::from_slice(&[0.1, 0.2], &[1, 2]);
        assert!(topk_normalize(&scores, 0, false).is_err());
        assert!(topk_normalize(&scores, -1, true).is_err());
    }

    #[test]
    fn topk_normalize_wyn_matches_host_reference() {
        let scores = Array::from_slice(&[0.45, 0.25, 0.15, 0.10, 0.05], &[1, 5]);
        let (inds, mut weights) = topk_normalize_wyn(&scores, 4, 2, true, true).unwrap();
        assert_eq!(inds.shape(), &[1, 4]);
        let vals = weights.to_f32_vec(4).unwrap();
        // sum_4 = 0.95, sum_2 = 0.70 => total weight sum = 0.95 / 0.70
        let total: f32 = vals.iter().sum();
        assert!((total - 0.95 / 0.70).abs() < 1e-5, "total={total}");
    }

    #[test]
    fn topk_normalize_residency_nudges_selection_with_unbiased_weights() {
        // Logits favor experts 0 and 1, with expert 2 close behind.
        let logits = Array::from_slice(&[2.0f32, 1.5, 1.3, -1.0], &[1, 4]);
        let scores = pmetal_runtime::compat::ops::softmax_axis(&logits, -1);
        let mask = Array::from_slice(&[0.0f32, 0.0, 1.0, 0.0], &[4]);

        // Bias +0.5 pushes expert 2 (1.3 + 0.5 = 1.8) ahead of expert 1 (1.5).
        let (inds, mut weights) =
            topk_normalize_residency(&scores, Some(&logits), Some(&mask), 2, 2, true, false, 0.5)
                .unwrap();
        let chosen: Vec<i32> = inds
            .as_type::<f32>()
            .to_f32_vec(2)
            .unwrap()
            .into_iter()
            .map(|v| v as i32)
            .collect();
        assert!(chosen.contains(&0), "chosen={chosen:?}");
        assert!(chosen.contains(&2), "chosen={chosen:?}");

        // Weights must come from unbiased scores and normalize to 1.0.
        let w = weights.to_f32_vec(2).unwrap();
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    }

    #[test]
    fn topk_normalize_cache_route_matches_plain_when_disabled_and_swaps_when_enabled() {
        let scores = Array::from_slice(&[0.35f32, 0.25, 0.15, 0.12, 0.08, 0.05], &[1, 6]);
        let (plain_i, plain_w) = topk_normalize(&scores, 3, true).unwrap();
        let (off_i, off_w, decs) =
            topk_normalize_cache_route(&scores, 3, true, |_| 2, &Default::default()).unwrap();
        assert!(decs.is_empty());
        assert_eq!(
            plain_i.as_type::<f32>().to_f32_vec(3).unwrap(),
            off_i.as_type::<f32>().to_f32_vec(3).unwrap()
        );
        assert_eq!(
            plain_w.clone().to_f32_vec(3).unwrap(),
            off_w.clone().to_f32_vec(3).unwrap()
        );

        let cfg = crate::cache_route::CacheRouteConfig {
            enabled: true,
            route_j: 1,
            route_m: 5,
            route_p: 0.0,
            route_alpha: 0.5,
        };
        let (on_i, mut on_w, decs) =
            topk_normalize_cache_route(&scores, 3, true, |e| if e == 4 { 2 } else { 0 }, &cfg)
                .unwrap();
        assert_eq!(decs.len(), 1);
        assert_eq!(decs[0].route_swaps, 1);
        assert_eq!(decs[0].vram_swaps, 1);
        let picked: Vec<i32> = on_i
            .as_type::<f32>()
            .to_f32_vec(3)
            .unwrap()
            .into_iter()
            .map(|v| v as i32)
            .collect();
        assert_eq!(picked, vec![0, 4, 1]);
        let sum: f32 = on_w.to_f32_vec(3).unwrap().iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    }
}
