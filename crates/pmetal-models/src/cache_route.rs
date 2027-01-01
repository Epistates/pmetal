//! Opt-in cache-aware MoE routing and fast-experts dropping.
//!
//! - **Default OFF**: with `enabled: false`, selection is bit-identical to
//!   plain top-`K`.
//! - **Two-tier residency preference**: keeps the true top-`J` experts
//!   regardless of residency, then fills slots `J..K-1` from the top-`M` window
//!   (or cumulative mass `P` when `route_p > 0`) preferring the highest tier
//!   (`2 = GPU/VRAM`, `1 = RAM`, `0 = disk`), breaking ties by router score.
//! - Scales substituted experts' weights by `route_alpha` before renormalizing,
//!   and records `route_swaps`, `route_slots`, `route_agree`, and `route_kl`.
//! - **Fast experts**: keeps top-`J` unconditionally and `J..K-1` only when
//!   already resident, normalizing by the **full** top-`K` mass (never
//!   renormalizing dropped experts' mass upward).

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

/// Process-wide opt-in toggle for cache-aware MoE routing (`--cache-route`).
static CACHE_ROUTE_ENABLED: AtomicBool = AtomicBool::new(false);

/// Set the process-wide opt-in toggle for cache-aware MoE routing (default `false`).
pub fn set_global_cache_route_enabled(enabled: bool) {
    CACHE_ROUTE_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Return whether cache-aware MoE routing is enabled via CLI or `PMETAL_CACHE_ROUTE=1`.
pub fn global_cache_route_enabled() -> bool {
    if CACHE_ROUTE_ENABLED.load(Ordering::Relaxed) {
        return true;
    }
    std::env::var("PMETAL_CACHE_ROUTE").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Configuration for opt-in cache-aware MoE expert routing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CacheRouteConfig {
    /// Whether cache-aware substitution is enabled (default `false`).
    pub enabled: bool,
    /// Number of top-ranked experts always preserved regardless of residency.
    pub route_j: usize,
    /// Fixed candidate rank window for resident preference when `route_p <= 0`.
    pub route_m: usize,
    /// Optional cumulative probability mass window (`<= 0` uses fixed `route_m`).
    pub route_p: f32,
    /// Weight multiplier applied to substituted (non-top-`K`) experts before renorm.
    pub route_alpha: f32,
}

impl Default for CacheRouteConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            route_j: 2,
            route_m: 12,
            route_p: 0.0,
            route_alpha: 1.0,
        }
    }
}

/// Output and telemetry from [`select_cache_aware_experts`].
#[derive(Debug, Clone, PartialEq)]
pub struct CacheRouteDecision {
    /// Selected expert IDs (length `min(k, probs.len())`).
    pub selected_experts: Vec<usize>,
    /// Selected routing weights (normalized over the chosen set).
    pub selected_weights: Vec<f32>,
    /// Number of chosen slots not present in the true top-`K`.
    pub route_swaps: usize,
    /// Total routing slots considered (`min(k, probs.len())`).
    pub route_slots: usize,
    /// Substitutions that landed on a GPU/VRAM-resident (tier 2) expert.
    pub vram_swaps: usize,
    /// Overlap ratio `|chosen ∩ true_top_k| / route_slots`.
    pub route_agree: f32,
    /// Forward KL divergence `KL(p_true_topk || p_chosen)` over normalized masses.
    pub route_kl: f32,
}

impl CacheRouteDecision {
    /// Fraction of routing slots swapped away from true top-`K`.
    pub fn swap_pct(&self) -> f32 {
        if self.route_slots == 0 {
            0.0
        } else {
            self.route_swaps as f32 / self.route_slots as f32
        }
    }
}

/// Configuration for opt-in fast-experts resident-only tail dropping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastExpertsConfig {
    /// Whether non-resident experts past `keep_j` are dropped (default `false`).
    pub enabled: bool,
    /// Number of top-ranked experts always executed even if non-resident.
    pub keep_j: usize,
}

impl Default for FastExpertsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            keep_j: 2,
        }
    }
}

/// Output from [`select_fast_experts`].
#[derive(Debug, Clone, PartialEq)]
pub struct FastExpertsDecision {
    /// Executed expert IDs (subset of true top-`K`).
    pub selected_experts: Vec<usize>,
    /// Weights normalized by the **full** top-`K` mass (never scaled upward).
    pub selected_weights: Vec<f32>,
    /// Number of top-`K` slots dropped because they were not resident.
    pub dropped_slots: usize,
    /// Sum of the original full top-`K` weights used as the denominator.
    pub full_topk_mass: f32,
}

fn rank_experts(probs: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    order
}

fn normalize_weights(raw: &[f32]) -> Vec<f32> {
    let sum: f32 = raw.iter().copied().sum();
    if sum > 0.0 && sum.is_finite() {
        raw.iter().map(|&w| w / sum).collect()
    } else {
        vec![0.0; raw.len()]
    }
}

fn compute_kl_true_vs_chosen(
    true_topk: &[usize],
    probs: &[f32],
    chosen: &[usize],
    chosen_weights: &[f32],
) -> f32 {
    const EPS: f64 = 1e-12;
    let true_sum: f64 = true_topk
        .iter()
        .map(|&e| f64::from(probs[e].max(0.0)))
        .sum();
    if true_sum <= 0.0 || !true_sum.is_finite() {
        return 0.0;
    }
    let mut kl = 0.0f64;
    for &e in true_topk {
        let p = f64::from(probs[e].max(0.0)) / true_sum;
        if p <= 0.0 {
            continue;
        }
        let q = chosen
            .iter()
            .position(|&c| c == e)
            .map_or(0.0, |idx| f64::from(chosen_weights[idx].max(0.0)))
            .max(EPS);
        kl += p * (p / q).ln();
    }
    kl.max(0.0) as f32
}

/// Select `k` experts from softmax/activated `probs` with optional cache-aware
/// substitution inside top-`M` (or cumulative probability mass `route_p`).
///
/// `residency_tier_fn(expert_id)` returns `2` (GPU/VRAM), `1` (host RAM), or
/// `0` (disk/non-resident); values `> 2` clamp to `2`.
///
/// When `!cfg.enabled` (or `cfg.route_j >= k`), output is bit-identical to
/// plain normalized top-`K`.
pub fn select_cache_aware_experts<F>(
    probs: &[f32],
    k: usize,
    residency_tier_fn: F,
    cfg: &CacheRouteConfig,
) -> CacheRouteDecision
where
    F: Fn(usize) -> u8,
{
    let slots = k.min(probs.len());
    if slots == 0 {
        return CacheRouteDecision {
            selected_experts: Vec::new(),
            selected_weights: Vec::new(),
            route_swaps: 0,
            route_slots: 0,
            vram_swaps: 0,
            route_agree: 1.0,
            route_kl: 0.0,
        };
    }

    let ranked = rank_experts(probs);
    let true_topk = &ranked[..slots];

    // Disabled (or nothing substitutable): exact plain top-K.
    if !cfg.enabled || cfg.route_j >= slots {
        let raw: Vec<f32> = true_topk.iter().map(|&e| probs[e]).collect();
        return CacheRouteDecision {
            selected_experts: true_topk.to_vec(),
            selected_weights: normalize_weights(&raw),
            route_swaps: 0,
            route_slots: slots,
            vram_swaps: 0,
            route_agree: 1.0,
            route_kl: 0.0,
        };
    }

    let window = if cfg.route_p > 0.0 && cfg.route_p.is_finite() {
        let mut cum = 0.0f32;
        let mut count = 0usize;
        for &e in &ranked {
            cum += probs[e].max(0.0);
            count += 1;
            if count >= slots && cum >= cfg.route_p {
                break;
            }
        }
        count.max(slots).min(ranked.len())
    } else {
        cfg.route_m.max(slots).min(ranked.len())
    };
    let candidates = &ranked[..window];

    let keep_j = cfg.route_j.min(slots);
    let mut selected = Vec::with_capacity(slots);
    selected.extend_from_slice(&ranked[..keep_j]);

    // Fill slots J..K-1 preferring highest residency tier (2 > 1 > 0), breaking
    // ties by descending router score (earliest index in `candidates`).
    while selected.len() < slots {
        let mut best: Option<(usize, u8)> = None;
        for &e in candidates {
            if selected.contains(&e) {
                continue;
            }
            let tier = residency_tier_fn(e).min(2);
            if best.is_none_or(|(_, best_tier)| tier > best_tier) {
                best = Some((e, tier));
                if tier == 2 {
                    break;
                }
            }
        }
        match best {
            Some((expert, _)) => selected.push(expert),
            None => break,
        }
    }

    let alpha = if cfg.route_alpha.is_finite() && cfg.route_alpha >= 0.0 {
        cfg.route_alpha
    } else {
        1.0
    };
    let mut swaps = 0usize;
    let mut vram_swaps = 0usize;
    let mut raw_weights = Vec::with_capacity(selected.len());
    for &e in &selected {
        let in_true_topk = true_topk.contains(&e);
        if !in_true_topk {
            swaps += 1;
            if residency_tier_fn(e).min(2) == 2 {
                vram_swaps += 1;
            }
            raw_weights.push(probs[e] * alpha);
        } else {
            raw_weights.push(probs[e]);
        }
    }
    let selected_weights = normalize_weights(&raw_weights);
    let agree = (slots.saturating_sub(swaps)) as f32 / slots as f32;
    let kl = if swaps == 0 && (alpha - 1.0).abs() == 0.0 {
        0.0
    } else {
        compute_kl_true_vs_chosen(true_topk, probs, &selected, &selected_weights)
    };

    CacheRouteDecision {
        selected_experts: selected,
        selected_weights,
        route_swaps: swaps,
        route_slots: slots,
        vram_swaps,
        route_agree: agree,
        route_kl: kl,
    }
}

/// Fast-experts selection: always keeps true top-`keep_j`, keeps slots
/// `keep_j..k-1` only when already resident, and normalizes all retained
/// weights by the **full** top-`K` mass (never renormalizing upward).
pub fn select_fast_experts<F>(
    probs: &[f32],
    k: usize,
    is_resident_fn: F,
    cfg: &FastExpertsConfig,
) -> FastExpertsDecision
where
    F: Fn(usize) -> bool,
{
    let slots = k.min(probs.len());
    if slots == 0 {
        return FastExpertsDecision {
            selected_experts: Vec::new(),
            selected_weights: Vec::new(),
            dropped_slots: 0,
            full_topk_mass: 0.0,
        };
    }

    let ranked = rank_experts(probs);
    let true_topk = &ranked[..slots];
    let full_topk_mass: f32 = true_topk.iter().map(|&e| probs[e]).sum();
    let denom = if full_topk_mass > 0.0 && full_topk_mass.is_finite() {
        Some(full_topk_mass)
    } else {
        None
    };

    let keep_j = if cfg.enabled {
        cfg.keep_j.min(slots)
    } else {
        slots
    };
    let mut selected_experts = Vec::with_capacity(slots);
    let mut selected_weights = Vec::with_capacity(slots);
    let mut dropped_slots = 0usize;
    for (rank, &e) in true_topk.iter().enumerate() {
        if rank < keep_j || is_resident_fn(e) {
            selected_experts.push(e);
            selected_weights.push(denom.map_or(0.0, |d| probs[e] / d));
        } else {
            dropped_slots += 1;
        }
    }

    FastExpertsDecision {
        selected_experts,
        selected_weights,
        dropped_slots,
        full_topk_mass,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_cache_route_is_bit_identical_to_plain_topk() {
        let probs = [0.05f32, 0.40, 0.10, 0.30, 0.15];
        let cfg = CacheRouteConfig::default();
        assert!(!cfg.enabled);
        let d = select_cache_aware_experts(&probs, 3, |_| 2, &cfg);
        assert_eq!(d.selected_experts, vec![1, 3, 4]);
        let sum = 0.40f32 + 0.30 + 0.15;
        let expected = [0.40f32 / sum, 0.30 / sum, 0.15 / sum];
        for (a, b) in d.selected_weights.iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(d.route_swaps, 0);
        assert_eq!(d.route_slots, 3);
        assert_eq!(d.route_agree, 1.0);
        assert_eq!(d.route_kl, 0.0);
    }

    #[test]
    fn cache_route_prefers_gpu_over_ram_over_disk_and_scales_alpha() {
        // Ranking: 0 (0.35), 1 (0.25), 2 (0.15), 3 (0.12), 4 (0.08), 5 (0.05)
        let probs = [0.35f32, 0.25, 0.15, 0.12, 0.08, 0.05];
        let cfg = CacheRouteConfig {
            enabled: true,
            route_j: 1,
            route_m: 5,
            route_p: 0.0,
            route_alpha: 0.5,
        };
        // Expert 4 is GPU-resident (2), expert 3 is RAM-resident (1), others disk (0).
        let tier = |e: usize| match e {
            4 => 2,
            3 => 1,
            _ => 0,
        };
        let d = select_cache_aware_experts(&probs, 3, tier, &cfg);
        assert_eq!(d.selected_experts, vec![0, 4, 3]);
        assert_eq!(d.route_swaps, 2);
        assert_eq!(d.vram_swaps, 1);
        assert_eq!(d.route_slots, 3);
        assert!((d.route_agree - 1.0 / 3.0).abs() < 1e-6);
        assert!(d.route_kl > 0.0);
        let raw_sum = 0.35 + 0.08 * 0.5 + 0.12 * 0.5;
        assert!((d.selected_weights[0] - 0.35 / raw_sum).abs() < 1e-6);
        assert!((d.selected_weights[1] - 0.04 / raw_sum).abs() < 1e-6);
        assert!((d.selected_weights[2] - 0.06 / raw_sum).abs() < 1e-6);
        assert!((d.selected_weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cache_route_cumulative_mass_window_p_limits_candidates() {
        let probs = [0.50f32, 0.25, 0.15, 0.06, 0.04];
        // Window P=0.85 covers ranks 0,1,2 (sum 0.90 >= 0.85) — excludes 3 and 4.
        let cfg = CacheRouteConfig {
            enabled: true,
            route_j: 1,
            route_m: 12,
            route_p: 0.85,
            route_alpha: 1.0,
        };
        let d = select_cache_aware_experts(&probs, 2, |e| if e == 4 { 2 } else { 0 }, &cfg);
        assert_eq!(d.selected_experts, vec![0, 1]);
        assert_eq!(d.route_swaps, 0);
        assert_eq!(d.route_kl, 0.0);
    }

    #[test]
    fn fast_experts_drops_cold_tail_without_renormalizing_upward() {
        let probs = [0.40f32, 0.30, 0.20, 0.10];
        let cfg_off = FastExpertsConfig::default();
        assert!(!cfg_off.enabled);
        let d_off = select_fast_experts(&probs, 3, |_| false, &cfg_off);
        assert_eq!(d_off.selected_experts, vec![0, 1, 2]);
        assert_eq!(d_off.dropped_slots, 0);
        assert!((d_off.selected_weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        let cfg_on = FastExpertsConfig {
            enabled: true,
            keep_j: 1,
        };
        // Keep rank 0 (expert 0) unconditionally; drop rank 1 (expert 1, cold); keep rank 2 (expert 2, hot).
        let d_on = select_fast_experts(&probs, 3, |e| e == 2, &cfg_on);
        assert_eq!(d_on.selected_experts, vec![0, 2]);
        assert_eq!(d_on.dropped_slots, 1);
        assert!((d_on.full_topk_mass - 0.90).abs() < 1e-6);
        assert!((d_on.selected_weights[0] - 0.40 / 0.90).abs() < 1e-6);
        assert!((d_on.selected_weights[1] - 0.20 / 0.90).abs() < 1e-6);
        // Must NOT renormalize dropped mass (0.30 / 0.90) upward.
        assert!((d_on.selected_weights.iter().sum::<f32>() - 0.60 / 0.90).abs() < 1e-6);
    }
}
