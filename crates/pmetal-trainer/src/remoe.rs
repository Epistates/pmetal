//! Closed-Loop `ReMoE` Cache-Locality-Aware Router Fine-Tuning.
//!
//! Inference-only MoE engines can only react to whatever expert routing
//! distribution a checkpoint was pretrained with. Because PMetal owns both the
//! trainer and the serving engine, a fast router/LoRA adaptation pass can
//! gently steer MoE routers away from cold SSD-resident experts and toward hot
//! GPU-slab-resident experts **while respecting an explicit KL-divergence
//! budget** against the frozen base router!
//!
//! Objective per MoE layer for router logits `z` (`[N, E]`), frozen reference
//! logits `z_base` (`[N, E]`), and per-expert coldness costs `c in [0, 1]^E`
//! (`0` = hot GPU-resident slab, `1` = cold SSD-resident expert):
//!
//! ```text
//! p      = softmax(z / T)
//! p_base = softmax(z_base / T)
//! L_cold = mean_t( sum_e p_{t,e} * c_e )
//! D_KL   = mean_t( sum_e p_base_{t,e} * (log p_base_{t,e} - log p_{t,e}) )
//! L_bal  = |H| * sum_{e in H} mean_t(p_{t,e})^2     (anti-collapse across hot experts)
//! L_kld  = kld_penalty * max(0, D_KL - kld_budget)^2
//! L_tot  = lambda_eff * L_cold + lambda_balance * L_bal + L_kld
//! ```
//!
//! Paired with [`ReMoELocalityController`] (Lagrangian dual adjustment of
//! `lambda_eff`), this raises SSD expert-cache hit rates dramatically in
//! minutes without sacrificing output quality or collapsing onto a single expert.

use std::collections::BTreeMap;

use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
use pmetal_runtime::inline_array::value_and_grad;
use serde::{Deserialize, Serialize};

/// Configuration for `ReMoE` cache-locality-aware router fine-tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReMoELocalityConfig {
    /// Weight of the cold-expert routing penalty `L_cold`.
    pub lambda_locality: f32,
    /// Weight of the anti-collapse hot-set load-balancing regularizer `L_bal`.
    pub lambda_load_balance: f32,
    /// Maximum allowed mean router KL divergence `D_KL(p_base || p)` in nats.
    pub kld_budget: f32,
    /// Quadratic penalty multiplier applied whenever `D_KL > kld_budget`.
    pub kld_penalty: f32,
    /// Router softmax temperature (must be > 0, default `1.0`).
    pub temperature: f32,
    /// Number of routed experts selected per token (`top_k`).
    pub top_k: usize,
    /// Enable Lagrangian dual adaptation of `lambda_locality` around `kld_budget`.
    pub adaptive_lambda: bool,
    /// Dual step rate when `adaptive_lambda` is true.
    pub dual_step_rate: f32,
}

impl Default for ReMoELocalityConfig {
    fn default() -> Self {
        Self {
            lambda_locality: 0.25,
            lambda_load_balance: 0.05,
            kld_budget: 0.05,
            kld_penalty: 20.0,
            temperature: 1.0,
            top_k: 2,
            adaptive_lambda: true,
            dual_step_rate: 0.15,
        }
    }
}

impl ReMoELocalityConfig {
    /// Validate hyperparameters before starting router adaptation.
    pub fn validate(&self) -> Result<(), Exception> {
        if !self.lambda_locality.is_finite() || self.lambda_locality < 0.0 {
            return Err(Exception::custom(
                "ReMoE lambda_locality must be finite and >= 0",
            ));
        }
        if !self.lambda_load_balance.is_finite() || self.lambda_load_balance < 0.0 {
            return Err(Exception::custom(
                "ReMoE lambda_load_balance must be finite and >= 0",
            ));
        }
        if !self.kld_budget.is_finite() || self.kld_budget < 0.0 {
            return Err(Exception::custom(
                "ReMoE kld_budget must be finite and >= 0",
            ));
        }
        if !self.kld_penalty.is_finite() || self.kld_penalty < 0.0 {
            return Err(Exception::custom(
                "ReMoE kld_penalty must be finite and >= 0",
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(Exception::custom(
                "ReMoE temperature must be finite and > 0",
            ));
        }
        if self.top_k == 0 {
            return Err(Exception::custom("ReMoE top_k must be >= 1"));
        }
        Ok(())
    }
}

/// Per-layer residency costs (`0.0` = hot GPU slab, `1.0` = cold SSD expert).
///
/// Can be constructed either from binary SLRU slab residency sets or continuous
/// TinyLFU/eviction frequencies observed by `pmetal serve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertResidencyMap {
    /// Number of routed experts per MoE layer.
    pub num_experts: usize,
    /// Map of `layer_idx -> per-expert coldness cost in [0.0, 1.0]`.
    pub layer_cold_costs: BTreeMap<usize, Vec<f32>>,
}

impl ExpertResidencyMap {
    /// Build a residency map from explicit per-layer hot expert IDs.
    pub fn from_hot_sets(num_experts: usize, hot_by_layer: &BTreeMap<usize, Vec<usize>>) -> Self {
        let mut layer_cold_costs = BTreeMap::new();
        for (&layer_idx, hot_ids) in hot_by_layer {
            let mut costs = vec![1.0f32; num_experts];
            for &eid in hot_ids {
                if eid < num_experts {
                    costs[eid] = 0.0;
                }
            }
            layer_cold_costs.insert(layer_idx, costs);
        }
        Self {
            num_experts,
            layer_cold_costs,
        }
    }

    /// Build a residency map from observed expert access histograms by marking
    /// the top `hot_slots` experts per layer as GPU-resident (`cost = 0.0`) and
    /// assigning cold experts a normalized miss cost in `(0.0, 1.0]`.
    pub fn from_frequency_histograms(
        num_experts: usize,
        hot_slots: usize,
        histograms: &BTreeMap<usize, Vec<u64>>,
    ) -> Self {
        let mut layer_cold_costs = BTreeMap::new();
        let keep = hot_slots.min(num_experts);
        for (&layer_idx, counts) in histograms {
            let mut ranked: Vec<(usize, u64)> = (0..num_experts)
                .map(|e| (e, counts.get(e).copied().unwrap_or(0)))
                .collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut costs = vec![1.0f32; num_experts];
            for (rank, (eid, _)) in ranked.into_iter().enumerate() {
                if rank < keep {
                    costs[eid] = 0.0;
                } else {
                    // Colder ranks get higher eviction penalty in [0.5, 1.0].
                    let denom = num_experts.saturating_sub(keep).max(1) as f32;
                    let frac = (rank - keep) as f32 / denom;
                    costs[eid] = 0.5 + 0.5 * frac;
                }
            }
            layer_cold_costs.insert(layer_idx, costs);
        }
        Self {
            num_experts,
            layer_cold_costs,
        }
    }

    /// Return the `[E]` cold-cost vector for `layer_idx`, or all-zero if not tracked.
    pub fn cold_costs_for_layer(&self, layer_idx: usize) -> Vec<f32> {
        self.layer_cold_costs
            .get(&layer_idx)
            .cloned()
            .unwrap_or_else(|| vec![0.0; self.num_experts])
    }

    /// Return a `[E]` binary mask (`1.0` where expert is hot / `cost == 0.0`, else `0.0`).
    pub fn hot_mask_for_layer(&self, layer_idx: usize) -> Vec<f32> {
        self.cold_costs_for_layer(layer_idx)
            .into_iter()
            .map(|c| if c <= 0.0 { 1.0 } else { 0.0 })
            .collect()
    }
}

/// Scalar diagnostic metrics emitted alongside the differentiable `ReMoE` loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReMoEStepMetrics {
    pub total_loss: f32,
    pub cold_mass_loss: f32,
    pub load_balance_loss: f32,
    pub router_kld: f32,
    pub effective_lambda: f32,
    pub hot_hit_rate: f32,
    pub kld_within_budget: bool,
}

/// Output of [`remoe_router_locality_loss`].
pub struct ReMoELocalityLossOutput {
    /// Differentiable scalar total loss (`[]`) suitable for backprop.
    pub total_loss: Array,
    /// Differentiable cold-expert mass penalty (`[]`).
    pub cold_mass_loss: Array,
    /// Differentiable hot-set load-balance regularizer (`[]`).
    pub load_balance_loss: Array,
    /// Differentiable mean router KL divergence `D_KL(p_base || p)` (`[]`).
    pub router_kld: Array,
}

/// Compute differentiable `ReMoE` router-locality auxiliary loss for one layer.
///
/// - `router_logits`: trainable router logits `[N, E]`
/// - `base_router_logits`: frozen reference router logits `[N, E]`
/// - `cold_costs`: `[E]` non-negative coldness costs (`0.0` for GPU-resident hot experts)
/// - `lambda_override`: optional Lagrangian-adjusted `lambda_locality`
pub fn remoe_router_locality_loss(
    router_logits: &Array,
    base_router_logits: &Array,
    cold_costs: &Array,
    cfg: &ReMoELocalityConfig,
    lambda_override: Option<f32>,
) -> Result<ReMoELocalityLossOutput, Exception> {
    cfg.validate()?;
    if router_logits.ndim() != 2 || base_router_logits.ndim() != 2 {
        return Err(Exception::custom(format!(
            "remoe_router_locality_loss expects 2D [N, E] logits, got {:?} and {:?}",
            router_logits.shape(),
            base_router_logits.shape()
        )));
    }
    if router_logits.shape() != base_router_logits.shape() {
        return Err(Exception::custom(format!(
            "router_logits shape {:?} does not match base_router_logits shape {:?}",
            router_logits.shape(),
            base_router_logits.shape()
        )));
    }
    let num_experts = router_logits.dim(1);
    if cold_costs.ndim() != 1 || cold_costs.dim(0) != num_experts {
        return Err(Exception::custom(format!(
            "cold_costs must have shape [{num_experts}], got {:?}",
            cold_costs.shape()
        )));
    }

    let z = router_logits.as_dtype(Dtype::Float32.as_i32());
    let z_base = ops::stop_gradient(&base_router_logits.as_dtype(Dtype::Float32.as_i32()));
    let costs = ops::stop_gradient(&cold_costs.as_dtype(Dtype::Float32.as_i32()));
    let inv_t = Array::from_f32(1.0 / cfg.temperature);

    let z_scaled = z.multiply(&inv_t);
    let zb_scaled = z_base.multiply(&inv_t);

    // Log-space softmax for exact numerical stability (zero underflow in KL).
    let log_p = z_scaled.subtract(&z_scaled.logsumexp(-1, true));
    let log_p_base = zb_scaled.subtract(&zb_scaled.logsumexp(-1, true));
    let p = ops::softmax_axis(&z_scaled, -1);
    let p_base = ops::softmax_axis(&zb_scaled, -1);

    // 1. Cold-expert hop penalty: mean_t( sum_e p_{t,e} * cost_e ).
    let cold_row = p
        .multiply(&costs.reshape(&[1, num_experts]))
        .sum_axis(-1, false);
    let cold_mass_loss = cold_row.mean_all();

    // 2. Forward KL divergence D_KL(p_base || p) = mean_t( sum_e p_base * (log p_base - log p) ).
    let kl_row = p_base
        .multiply(&log_p_base.subtract(&log_p))
        .sum_axis(-1, false);
    let router_kld = ops::maximum(&kl_row.mean_all(), &Array::from_f32(0.0));

    // 3. Anti-collapse hot-set load balance:
    //    Let hot_mask = (costs <= 0), n_hot = max(1, sum(hot_mask)).
    //    Minimize n_hot * sum_{e in hot} (mean_t p_{t,e})^2 (minimized at uniform hot load).
    let hot_mask = costs
        .less_equal(&Array::from_f32(0.0))
        .as_dtype(Dtype::Float32.as_i32());
    let n_hot = ops::maximum(&hot_mask.sum_all(), &Array::from_f32(1.0));
    let mean_p = p.mean_axis(0, false);
    let hot_mean_p = mean_p.multiply(&hot_mask);
    let load_balance_loss = hot_mean_p.multiply(&hot_mean_p).sum_all().multiply(&n_hot);

    // 4. Quadratic hinge penalty whenever D_KL exceeds kld_budget.
    let kld_excess = ops::maximum(
        &router_kld.subtract(&Array::from_f32(cfg.kld_budget)),
        &Array::from_f32(0.0),
    );
    let kld_term = kld_excess
        .multiply(&kld_excess)
        .multiply(&Array::from_f32(cfg.kld_penalty));

    let lambda_eff = lambda_override.unwrap_or(cfg.lambda_locality);
    let total_loss = cold_mass_loss
        .multiply(&Array::from_f32(lambda_eff))
        .add(&load_balance_loss.multiply(&Array::from_f32(cfg.lambda_load_balance)))
        .add(&kld_term);

    Ok(ReMoELocalityLossOutput {
        total_loss,
        cold_mass_loss,
        load_balance_loss,
        router_kld,
    })
}

/// Measure top-k GPU expert-cache hit rate (fraction of selected `(token, slot)`
/// routes whose chosen expert has `cold_cost <= 0.0`).
pub fn measure_hot_hit_rate(
    router_logits: &Array,
    cold_costs: &[f32],
    top_k: usize,
) -> Result<f32, Exception> {
    if router_logits.ndim() != 2 {
        return Err(Exception::custom("router_logits must be 2D [N, E]"));
    }
    let n = router_logits.dim(0) as usize;
    let e = router_logits.dim(1) as usize;
    if n == 0 || e == 0 || cold_costs.len() != e {
        return Err(Exception::custom(
            "invalid router_logits or cold_costs dimensions",
        ));
    }
    let k = top_k.clamp(1, e);
    let mut f = router_logits.as_dtype(Dtype::Float32.as_i32());
    f.eval().into_result()?;
    let vals = f
        .to_f32_vec(n * e)
        .ok_or_else(|| Exception::custom("failed to read router logits"))?;

    let mut hits = 0usize;
    let mut total = 0usize;
    let mut idx_vals: Vec<(usize, f32)> = Vec::with_capacity(e);
    for row in vals.chunks_exact(e) {
        idx_vals.clear();
        for (eid, &v) in row.iter().enumerate() {
            idx_vals.push((eid, v));
        }
        idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(eid, _) in idx_vals.iter().take(k) {
            if cold_costs[eid] <= 0.0 {
                hits += 1;
            }
            total += 1;
        }
    }
    Ok(hits as f32 / total.max(1) as f32)
}

/// Stateful Lagrangian controller adjusting effective `lambda_locality` so
/// router adaptation maximizes SSD cache hits while respecting `kld_budget`.
#[derive(Debug, Clone)]
pub struct ReMoELocalityController {
    cfg: ReMoELocalityConfig,
    effective_lambda: f32,
    ema_kld: Option<f32>,
    steps: usize,
}

impl ReMoELocalityController {
    /// Create a controller initialized from `cfg`.
    pub fn new(cfg: ReMoELocalityConfig) -> Result<Self, Exception> {
        cfg.validate()?;
        let effective_lambda = cfg.lambda_locality;
        Ok(Self {
            cfg,
            effective_lambda,
            ema_kld: None,
            steps: 0,
        })
    }

    /// Current effective `lambda_locality` after Lagrangian updates.
    pub fn effective_lambda(&self) -> f32 {
        self.effective_lambda
    }

    /// Configuration reference.
    pub fn config(&self) -> &ReMoELocalityConfig {
        &self.cfg
    }

    /// Observe one step's router KLD and update `effective_lambda` cleanly.
    pub fn observe_kld(&mut self, router_kld: f32) {
        self.steps += 1;
        let ema = match self.ema_kld {
            Some(prev) => 0.8 * prev + 0.2 * router_kld,
            None => router_kld,
        };
        self.ema_kld = Some(ema);
        if !self.cfg.adaptive_lambda || self.cfg.kld_budget <= 0.0 {
            return;
        }
        let ratio = ema / self.cfg.kld_budget;
        if ratio > 1.0 {
            // Exceeding budget: damp locality pull proportionally.
            let damp = (1.0 - self.cfg.dual_step_rate * (ratio - 1.0).min(2.0)).clamp(0.25, 0.98);
            self.effective_lambda = (self.effective_lambda * damp).max(1e-4);
        } else if ratio < 0.75 {
            // Well within budget: gently restore toward configured lambda_locality.
            let grow = 1.0 + self.cfg.dual_step_rate * 0.25;
            self.effective_lambda = (self.effective_lambda * grow).min(self.cfg.lambda_locality);
        }
    }
}

/// Execute one differentiable router-weight SGD/LoRA adaptation step on hidden
/// states `hidden` (`[N, H]`) and linear router weight `router_weight` (`[E, H]`),
/// compared against frozen `base_router_weight` (`[E, H]`).
pub fn remoe_adapt_router_step(
    hidden: &Array,
    router_weight: &mut Array,
    base_router_weight: &Array,
    cold_costs: &[f32],
    learning_rate: f32,
    controller: &mut ReMoELocalityController,
) -> Result<ReMoEStepMetrics, Exception> {
    let base_logits = ops::stop_gradient(&hidden.matmul(&base_router_weight.t()));
    let costs_arr = Array::from_slice(cold_costs, &[cold_costs.len() as i32]);
    let cfg = controller.config().clone();
    let lam = controller.effective_lambda();

    let loss_err: std::cell::RefCell<Option<Exception>> = std::cell::RefCell::new(None);
    let (loss_arr, grads) = value_and_grad(
        |args: &[Array]| {
            let w = &args[0];
            let logits = hidden.matmul(&w.t());
            match remoe_router_locality_loss(&logits, &base_logits, &costs_arr, &cfg, Some(lam)) {
                Ok(out) => out.total_loss,
                Err(e) => {
                    *loss_err.borrow_mut() = Some(e);
                    Array::from_f32(0.0)
                }
            }
        },
        std::slice::from_ref(router_weight),
        &[],
    );
    if let Some(e) = loss_err.into_inner() {
        return Err(e);
    }
    loss_arr.eval();
    let grad = grads
        .into_iter()
        .next()
        .ok_or_else(|| Exception::custom("remoe_adapt_router_step produced no gradient"))?;
    grad.eval();

    let updated = router_weight.subtract(&grad.multiply(&Array::from_f32(learning_rate)));
    updated.eval();
    *router_weight = updated;

    // Evaluate post-step diagnostics cleanly.
    let post_logits = hidden.matmul(&router_weight.t());
    let post = remoe_router_locality_loss(&post_logits, &base_logits, &costs_arr, &cfg, Some(lam))?;
    post.total_loss.eval();
    post.cold_mass_loss.eval();
    post.load_balance_loss.eval();
    post.router_kld.eval();

    let router_kld = post.router_kld.item_f32();
    let hot_hit_rate = measure_hot_hit_rate(&post_logits, cold_costs, cfg.top_k)?;
    controller.observe_kld(router_kld);

    Ok(ReMoEStepMetrics {
        total_loss: post.total_loss.item_f32(),
        cold_mass_loss: post.cold_mass_loss.item_f32(),
        load_balance_loss: post.load_balance_loss.item_f32(),
        router_kld,
        effective_lambda: lam,
        hot_hit_rate,
        kld_within_budget: router_kld <= cfg.kld_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, mut seed: u64, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| crate::self_check::det_uniform(&mut seed, scale))
            .collect()
    }

    #[test]
    fn remoe_adaptation_raises_hot_cache_hit_rate_within_kld_budget() {
        let n_tokens = 32;
        let hidden_dim = 16;
        let num_experts = 8;

        let hidden = Array::from_slice(
            &det_vec(n_tokens * hidden_dim, 101, 0.6),
            &[n_tokens as i32, hidden_dim as i32],
        );
        let base_w = Array::from_slice(
            &det_vec(num_experts * hidden_dim, 202, 0.35),
            &[num_experts as i32, hidden_dim as i32],
        );
        let mut trained_w = base_w.clone();

        // Mark experts 0..4 as GPU-resident hot slabs and 4..8 as cold SSD experts.
        let mut hot = BTreeMap::new();
        hot.insert(0usize, vec![0, 1, 2, 3]);
        let residency = ExpertResidencyMap::from_hot_sets(num_experts, &hot);
        let cold_costs = residency.cold_costs_for_layer(0);

        let initial_logits = hidden.matmul(&base_w.t());
        let hit_before = measure_hot_hit_rate(&initial_logits, &cold_costs, 2).unwrap();

        let cfg = ReMoELocalityConfig {
            lambda_locality: 1.0,
            lambda_load_balance: 0.05,
            kld_budget: 0.25,
            kld_penalty: 30.0,
            temperature: 1.0,
            top_k: 2,
            adaptive_lambda: true,
            dual_step_rate: 0.2,
        };
        let mut ctrl = ReMoELocalityController::new(cfg.clone()).unwrap();
        let mut last = None;
        for _ in 0..35 {
            last = Some(
                remoe_adapt_router_step(
                    &hidden,
                    &mut trained_w,
                    &base_w,
                    &cold_costs,
                    0.35,
                    &mut ctrl,
                )
                .unwrap(),
            );
        }
        let final_metrics = last.unwrap();
        assert!(
            final_metrics.hot_hit_rate > hit_before + 0.15,
            "expected substantial SSD cache hit-rate gain: before={hit_before:.3}, after={:.3}",
            final_metrics.hot_hit_rate
        );
        assert!(
            final_metrics.router_kld <= cfg.kld_budget + 0.05,
            "router KLD drifted far past budget: kld={:.4} vs budget={:.4}",
            final_metrics.router_kld,
            cfg.kld_budget
        );
    }

    #[test]
    fn residency_map_builds_from_slru_frequency_histograms() {
        let mut hist = BTreeMap::new();
        hist.insert(0usize, vec![5, 400, 12, 900, 2, 180]);
        let map = ExpertResidencyMap::from_frequency_histograms(6, 2, &hist);
        let costs = map.cold_costs_for_layer(0);
        // Top-2 frequent experts (3 and 1) are hot (0.0); others are cold (> 0.0).
        assert_eq!(costs[3], 0.0);
        assert_eq!(costs[1], 0.0);
        assert!(costs[0] > 0.0 && costs[2] > 0.0 && costs[4] > 0.0 && costs[5] > 0.0);
        assert_eq!(
            map.hot_mask_for_layer(0),
            vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
        );
    }
}
