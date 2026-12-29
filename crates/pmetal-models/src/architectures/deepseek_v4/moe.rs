//! DeepSeek-V4 & DeepSeek-V4.1 Flash router and Mixture-of-Experts block.
//!
//! - Supports `sqrtsoftplus` (`sqrt(softplus(x))`, numerically stable in `Float32`),
//!   `sigmoid`, and `softmax` scoring (`sigmoid`/`softmax` delegate to
//!   [`pmetal_native_models::deepseek_native::DeepseekRouting`]).
//! - Supports `noaux_tc` (`e_score_correction_bias`), group-limited top-k,
//!   `norm_topk_prob`, and `routed_scaling_factor`.
//! - Supports deterministic `hash_moe` bootstrap routing via `tid2eid`.
//! - Backed by [`crate::common::switch_mlp::SwitchMlp`] for native grouped
//!   gather matmuls and SSD/NVMe expert offloading.

use pmetal_native_models::deepseek_native::{DeepseekRouting, TopkMethod};
use pmetal_runtime::compat::{Array, Buffer, Dtype, Exception, ops, random};
use pmetal_runtime::impl_module_params;

use crate::common::mlp::SwiGluMlp;
use crate::common::switch_mlp::SwitchMlp;

use super::config::{DeepSeekV4Config, DeepSeekV4ScoringFunc};

/// Numerically stable `sqrt(softplus(x))` computed in `Float32`.
///
/// Uses `softplus(x) = max(x, 0) + log1p(exp(-|x|))` so arbitrarily large
/// positive or negative logits stay finite without overflow or NaN.
pub fn sqrt_softplus(logits: &Array) -> Array {
    let f32_dt = Dtype::Float32.as_i32();
    let x = logits.as_dtype(f32_dt);
    let zero = Array::from_f32(0.0);
    let sp = ops::maximum(&x, &zero).add(&x.abs().negative().exp().log1p());
    ops::maximum(&sp, &zero).sqrt()
}

/// DeepSeek-V4 / V4.1 router (`mlp.gate.*`) with optional deterministic
/// `tid2eid` table for `hash_moe` bootstrap layers.
#[derive(Debug, Clone)]
pub struct DeepSeekV4Router {
    /// Gate projection `[n_routed_experts, hidden_size]`.
    pub weight: Array,
    /// Auxiliary-loss-free load-balancing bias `[n_routed_experts]`.
    pub e_score_correction_bias: Buffer,
    /// Optional deterministic token-id-to-expert map (`[vocab_size]` or
    /// `[vocab_size, top_k]`, `Int32`) for `hash_moe` bootstrap layers.
    pub tid2eid: Option<Array>,
    pub scoring_func: DeepSeekV4ScoringFunc,
    pub topk_method: TopkMethod,
    pub n_routed_experts: i32,
    pub n_group: i32,
    pub topk_group: i32,
    pub top_k: i32,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
}
impl_module_params!(DeepSeekV4Router; weight, e_score_correction_bias, tid2eid);

impl DeepSeekV4Router {
    pub fn new(config: &DeepSeekV4Config, layer_idx: usize) -> Result<Self, Exception> {
        let n_experts = config.n_routed_experts.unwrap_or(8).max(1);
        let top_k = config.num_experts_per_tok.clamp(1, n_experts);
        let bound = (config.hidden_size.max(1) as f32).sqrt().recip();
        let weight = random::uniform_range(
            -bound,
            bound,
            &[n_experts, config.hidden_size],
            Dtype::Float32,
        );
        let tid2eid = if config.is_hash_moe_layer(layer_idx) {
            let vocab = config.vocab_size.max(1) as usize;
            let k = top_k as usize;
            let mut map = Vec::with_capacity(vocab * k);
            for tid in 0..vocab {
                for slot in 0..k {
                    map.push(((tid * 131 + slot) % n_experts as usize) as i32);
                }
            }
            Some(Array::from_i32_slice_shaped(
                &map,
                &[config.vocab_size.max(1), top_k],
            ))
        } else {
            None
        };

        Ok(Self {
            weight,
            e_score_correction_bias: Buffer(Array::zeros_f32(&[n_experts])),
            tid2eid,
            scoring_func: config.scoring_func,
            topk_method: config.topk_method,
            n_routed_experts: n_experts,
            n_group: config.n_group.max(1),
            topk_group: config.topk_group.max(1),
            top_k,
            routed_scaling_factor: config.routed_scaling_factor,
            norm_topk_prob: config.norm_topk_prob,
        })
    }

    pub fn new_for_loading(config: &DeepSeekV4Config, layer_idx: usize) -> Self {
        let n_experts = config.n_routed_experts.unwrap_or(8).max(1);
        let top_k = config.num_experts_per_tok.clamp(1, n_experts);
        let tid2eid = config
            .is_hash_moe_layer(layer_idx)
            .then(|| Array::zeros(&[1], Dtype::Int32.as_i32()));
        Self {
            weight: Array::zeros_f32(&[1, 1]),
            e_score_correction_bias: Buffer(Array::zeros_f32(&[1])),
            tid2eid,
            scoring_func: config.scoring_func,
            topk_method: config.topk_method,
            n_routed_experts: n_experts,
            n_group: config.n_group.max(1),
            topk_group: config.topk_group.max(1),
            top_k,
            routed_scaling_factor: config.routed_scaling_factor,
            norm_topk_prob: config.norm_topk_prob,
        }
    }

    /// Route flattened hidden states `[tokens, hidden]` to `(expert_ids, weights)`,
    /// each of shape `[tokens, top_k]`.
    ///
    /// When `self.tid2eid` is present and `token_ids` is supplied, uses
    /// deterministic `hash_moe` lookup instead of learned gate logits.
    pub fn forward(
        &self,
        hidden_flat: &Array,
        token_ids: Option<&Array>,
    ) -> Result<(Array, Array), Exception> {
        let n_tokens = hidden_flat.dim(0);
        if let (Some(table), Some(ids)) = (&self.tid2eid, token_ids) {
            return self.route_hash(table, ids, n_tokens);
        }

        let f32_dt = Dtype::Float32.as_i32();
        let logits = hidden_flat
            .as_dtype(f32_dt)
            .matmul(&self.weight.as_dtype(f32_dt).t());
        let bias = self.e_score_correction_bias.as_dtype(f32_dt);

        if let Some(native_scoring) = self.scoring_func.as_native() {
            let routing = DeepseekRouting {
                scoring: native_scoring,
                method: self.topk_method,
                n_group: self.n_group,
                topk_group: self.topk_group,
                top_k: self.top_k,
                routed_scaling_factor: self.routed_scaling_factor,
                norm_topk_prob: self.norm_topk_prob,
            };
            return Ok(routing.route(&logits, Some(&bias)));
        }

        // DeepSeek-V4.1 Flash `sqrtsoftplus` scoring path.
        let scores = sqrt_softplus(&logits);
        Ok(self.select_topk_from_scores(&scores, &bias))
    }

    fn route_hash(
        &self,
        table: &Array,
        token_ids: &Array,
        n_tokens: i32,
    ) -> Result<(Array, Array), Exception> {
        let ids_flat = token_ids
            .reshape(&[n_tokens])
            .as_dtype(Dtype::Int32.as_i32());
        let raw_eids = table
            .take_axis(&ids_flat, 0)
            .as_dtype(Dtype::Int32.as_i32());
        let eids = if raw_eids.ndim() == 1 {
            raw_eids.reshape(&[n_tokens, 1])
        } else {
            raw_eids
        };
        let k = eids.dim(1).max(1);
        let w_val = if self.norm_topk_prob {
            self.routed_scaling_factor / k as f32
        } else {
            self.routed_scaling_factor
        };
        let weights = Array::full(&[n_tokens, k], w_val, Dtype::Float32);
        Ok((eids, weights))
    }

    /// Select top-k experts from precomputed non-negative `scores` `[T, E]`,
    /// mirroring `DeepseekRouting::route` for `sqrtsoftplus`.
    fn select_topk_from_scores(&self, scores: &Array, bias: &Array) -> (Array, Array) {
        let n_tokens = scores.dim(0);
        let n_experts = scores.dim(1);
        let k = self.top_k.min(n_experts).max(1);
        let f32_dt = Dtype::Float32.as_i32();

        let sel_scores = match self.topk_method {
            TopkMethod::NoauxTc => scores.add(bias),
            TopkMethod::Greedy | TopkMethod::GroupLimitedGreedy => scores.clone(),
        };

        let masked = if self.topk_method != TopkMethod::Greedy
            && self.n_group > 1
            && n_experts % self.n_group == 0
        {
            let g = self.n_group;
            let epg = n_experts / g;
            let kept = self.topk_group.clamp(1, g);
            let grouped = sel_scores.reshape(&[n_tokens, g, epg]);
            let group_scores = match self.topk_method {
                TopkMethod::NoauxTc if epg >= 2 => {
                    let order = ops::argpartition_axis(&grouped.negative(), 1, -1);
                    let top2 = ops::slice_axis(&order, -1, 0, 2);
                    ops::take_along_axis(&grouped, &top2, -1).sum_axis(-1, false)
                }
                _ => grouped.max_axis(-1, false),
            };
            let g_order = ops::argpartition_axis(&group_scores.negative(), kept - 1, -1);
            let g_keep = ops::slice_axis(&g_order, -1, 0, kept);
            let g_mask = ops::put_along_axis(
                &Array::zeros_f32(&[n_tokens, g]),
                &g_keep,
                &Array::ones_f32(&[n_tokens, kept]),
                -1,
            );
            let full_mask =
                ops::broadcast_to(&g_mask.reshape(&[n_tokens, g, 1]), &[n_tokens, g, epg])
                    .reshape(&[n_tokens, n_experts]);
            let neg_inf = Array::scalar_with_dtype(f32::NEG_INFINITY, f32_dt);
            ops::r#where(
                &full_mask.greater(&Array::from_f32(0.0)),
                &sel_scores,
                &neg_inf,
            )
        } else {
            sel_scores
        };

        let order = ops::argpartition_axis(&masked.negative(), k - 1, -1);
        let inds = ops::slice_axis(&order, -1, 0, k).as_dtype(Dtype::Int32.as_i32());
        let mut weights = ops::take_along_axis(scores, &inds, -1).as_dtype(f32_dt);
        if self.norm_topk_prob {
            let denom = weights.sum_axis(-1, true).add(&Array::from_f32(1e-20));
            weights = weights.divide(&denom);
        }
        if (self.routed_scaling_factor - 1.0).abs() > f32::EPSILON {
            weights = weights.multiply(&Array::from_f32(self.routed_scaling_factor));
        }
        (inds, weights)
    }
}

/// DeepSeek-V4 / V4.1 Mixture-of-Experts block backed by [`SwitchMlp`].
#[derive(Debug, Clone)]
pub struct DeepSeekV4MoE {
    pub gate: DeepSeekV4Router,
    pub switch_mlp: SwitchMlp,
    pub shared_experts: Option<SwiGluMlp>,
}
impl_module_params!(DeepSeekV4MoE; gate, switch_mlp, shared_experts);

impl DeepSeekV4MoE {
    pub fn new(config: &DeepSeekV4Config, layer_idx: usize) -> Result<Self, Exception> {
        let n_experts = config.n_routed_experts.unwrap_or(8).max(1);
        let top_k = config.num_experts_per_tok.clamp(1, n_experts) as usize;
        let shared_experts = config
            .n_shared_experts
            .filter(|&n| n > 0)
            .map(|n| {
                SwiGluMlp::new_dims(config.hidden_size, config.moe_intermediate_size * n, false)
            })
            .transpose()?;
        Ok(Self {
            gate: DeepSeekV4Router::new(config, layer_idx)?,
            switch_mlp: SwitchMlp::new(
                n_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                top_k,
            ),
            shared_experts,
        })
    }

    pub fn new_for_loading(config: &DeepSeekV4Config, layer_idx: usize) -> Self {
        let n_experts = config.n_routed_experts.unwrap_or(8).max(1);
        let top_k = config.num_experts_per_tok.clamp(1, n_experts) as usize;
        let shared_experts = config
            .n_shared_experts
            .filter(|&n| n > 0)
            .map(|_| SwiGluMlp::new_for_loading());
        Self {
            gate: DeepSeekV4Router::new_for_loading(config, layer_idx),
            switch_mlp: SwitchMlp::new_placeholder(top_k),
            shared_experts,
        }
    }

    pub fn forward(&mut self, x: &Array, token_ids: Option<&Array>) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let hidden = *shape.last().unwrap_or(&0);
        let n_tokens: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
        let x_flat = x.reshape(&[n_tokens, hidden]);
        let (inds, weights) = self.gate.forward(&x_flat, token_ids)?;
        let weights = weights.as_dtype(x_flat.dtype().as_i32());
        let routed = self.switch_mlp.forward(&x_flat, &inds, &weights)?;
        let combined = match &mut self.shared_experts {
            Some(shared) => routed.add(&shared.forward(&x_flat)?),
            None => routed,
        };
        Ok(combined.reshape(&shape))
    }
}

/// Layer FFN union: dense [`SwiGluMlp`] (`first_k_dense_replace` / non-MoE) or
/// routed [`DeepSeekV4MoE`].
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum DeepSeekV4Ffn {
    Dense(SwiGluMlp),
    MoE(DeepSeekV4MoE),
}
crate::architectures::moe_common::impl_dense_or_moe_params!(DeepSeekV4Ffn; Dense, MoE);

impl DeepSeekV4Ffn {
    pub fn new(config: &DeepSeekV4Config, layer_idx: usize) -> Result<Self, Exception> {
        if config.is_moe_layer(layer_idx) {
            Ok(Self::MoE(DeepSeekV4MoE::new(config, layer_idx)?))
        } else {
            Ok(Self::Dense(SwiGluMlp::new_dims(
                config.hidden_size,
                config.intermediate_size,
                false,
            )?))
        }
    }

    pub fn new_for_loading(config: &DeepSeekV4Config, layer_idx: usize) -> Self {
        if config.is_moe_layer(layer_idx) {
            Self::MoE(DeepSeekV4MoE::new_for_loading(config, layer_idx))
        } else {
            Self::Dense(SwiGluMlp::new_for_loading())
        }
    }

    pub fn forward(&mut self, x: &Array, token_ids: Option<&Array>) -> Result<Array, Exception> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::MoE(moe) => moe.forward(x, token_ids),
        }
    }
}
