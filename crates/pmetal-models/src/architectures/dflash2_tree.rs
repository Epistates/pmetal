//! DFlash 2 confidence head, multi-round tree expansion planner, and target
//! compatibility checks for block-diffusion speculative drafting.

use pmetal_runtime::compat::{Array, Exception, nn, ops};
use pmetal_runtime::impl_module_params;

use super::dflash_draft::{DFlashDraftConfig, DFlashTargetFeatureSource};

/// Optional sigmoid-calibrated confidence head scoring candidate selector residuals.
#[derive(Debug)]
pub struct ConfidenceHead {
    /// Linear projection `hidden_size -> 1` (with bias) producing confidence logits.
    pub proj: nn::Linear,
}
impl_module_params!(ConfidenceHead; proj);

impl ConfidenceHead {
    /// Construct a new [`ConfidenceHead`] for residual width `hidden_size`.
    pub fn new(hidden_size: i32) -> Result<Self, Exception> {
        if hidden_size <= 0 {
            return Err(Exception::custom(format!(
                "ConfidenceHead requires positive hidden_size, got {hidden_size}"
            )));
        }
        Ok(Self {
            proj: nn::LinearBuilder::new(hidden_size, 1).bias(true).build()?,
        })
    }

    /// Predict calibrated acceptance probabilities in `(0, 1)` for `residuals`
    /// shaped `[B, L, hidden_size]`, returning `[B, L]`.
    pub fn forward(&mut self, residuals: &Array) -> Array {
        let logits = self.proj.forward(residuals).squeeze_axes(&[-1]);
        ops::sigmoid(&logits)
    }

    /// Evaluate and flatten predicted probabilities to host `f32` values.
    pub fn forward_probs(&mut self, residuals: &Array) -> Result<Vec<f32>, Exception> {
        let probs = self.forward(residuals);
        probs.eval();
        let n = probs.size();
        let mut flat = probs.reshape(&[n as i32]);
        flat.to_f32_vec(n)
            .ok_or_else(|| Exception::custom("ConfidenceHead: failed to materialize probabilities"))
    }

    /// Pure-scalar sigmoid helper for calibrating confidence logits on the host.
    #[inline]
    pub fn sigmoid_scalar(logit: f32) -> f32 {
        if logit >= 0.0 {
            let z = (-logit).exp();
            1.0 / (1.0 + z)
        } else {
            let z = logit.exp();
            z / (1.0 + z)
        }
    }
}

/// Candidate edge proposed when expanding a node in [`TreeRoundsPlanner`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeCandidate {
    /// Drafted token ID.
    pub token: i32,
    /// Step log-probability (`<= 0.0`).
    pub log_prob: f32,
    /// Calibrated confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// One materialized node in a multi-round speculative verification tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeRoundNode {
    /// Node index inside [`TreeRoundsPlan::nodes`] (`0` is the verified anchor root).
    pub id: usize,
    /// Parent node index (`None` only for the root).
    pub parent: Option<usize>,
    /// Depth below the root (`0` for the root).
    pub depth: usize,
    /// Token ID at this node.
    pub token: i32,
    /// Step log-probability contributed by this edge.
    pub log_prob: f32,
    /// Calibrated draft confidence for this node.
    pub confidence: f32,
    /// Cumulative path score (`parent.score + log_prob`).
    pub score: f32,
}

/// Budget configuration for multi-round tree expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeRoundsConfig {
    /// Maximum expansion rounds below the root anchor.
    pub max_rounds: usize,
    /// Maximum number of active frontier nodes expanded per round.
    pub frontier_width: usize,
    /// Maximum child candidates kept from each frontier node.
    pub children_per_node: usize,
    /// Hard upper bound on total tree nodes (including the root).
    pub total_budget: usize,
    /// Minimum calibrated confidence required to admit a candidate edge.
    pub min_confidence: f32,
}

impl Default for TreeRoundsConfig {
    fn default() -> Self {
        Self {
            max_rounds: 3,
            frontier_width: 4,
            children_per_node: 2,
            total_budget: 16,
            min_confidence: 0.05,
        }
    }
}

/// Resulting speculative verification tree produced by [`TreeRoundsPlanner`].
#[derive(Debug, Clone, PartialEq)]
pub struct TreeRoundsPlan {
    /// Ordered tree nodes starting with root `0`.
    pub nodes: Vec<TreeRoundNode>,
    /// Number of rounds that actually added at least one node.
    pub rounds_executed: usize,
}

impl TreeRoundsPlan {
    /// Build the `[N, N]` causal ancestor attention mask (`mask[i][j]` is true
    /// iff node `j` lies on the path from root to node `i`, inclusive).
    pub fn ancestor_mask(&self) -> Vec<Vec<bool>> {
        let n = self.nodes.len();
        let mut mask = vec![vec![false; n]; n];
        for (i, row) in mask.iter_mut().enumerate().take(n) {
            let mut cur = Some(i);
            while let Some(idx) = cur {
                row[idx] = true;
                cur = self.nodes[idx].parent;
            }
        }
        mask
    }

    /// Parent index vector aligned with `self.nodes`.
    pub fn parent_indices(&self) -> Vec<Option<usize>> {
        self.nodes.iter().map(|node| node.parent).collect()
    }
}

/// Multi-round frontier/children budget tree planner.
#[derive(Debug, Clone, Copy)]
pub struct TreeRoundsPlanner {
    config: TreeRoundsConfig,
}

impl TreeRoundsPlanner {
    /// Validate `config` and construct a planner.
    pub fn new(config: TreeRoundsConfig) -> Result<Self, Exception> {
        if config.total_budget == 0 {
            return Err(Exception::custom(
                "TreeRoundsPlanner requires total_budget >= 1",
            ));
        }
        if config.frontier_width == 0 || config.children_per_node == 0 {
            return Err(Exception::custom(
                "TreeRoundsPlanner requires positive frontier_width and children_per_node",
            ));
        }
        if !config.min_confidence.is_finite() || !(0.0..=1.0).contains(&config.min_confidence) {
            return Err(Exception::custom(format!(
                "TreeRoundsPlanner min_confidence must be in [0, 1], got {}",
                config.min_confidence
            )));
        }
        Ok(Self { config })
    }

    /// Return the planner configuration.
    pub fn config(&self) -> &TreeRoundsConfig {
        &self.config
    }

    /// Expand a draft tree rooted at `anchor_token` using `expand_fn` to propose
    /// child candidates for each frontier node.
    pub fn plan<F>(&self, anchor_token: i32, mut expand_fn: F) -> TreeRoundsPlan
    where
        F: FnMut(&TreeRoundNode) -> Vec<TreeCandidate>,
    {
        let mut nodes = Vec::with_capacity(self.config.total_budget);
        nodes.push(TreeRoundNode {
            id: 0,
            parent: None,
            depth: 0,
            token: anchor_token,
            log_prob: 0.0,
            confidence: 1.0,
            score: 0.0,
        });
        let mut frontier = vec![0usize];
        let mut rounds_executed = 0usize;

        for _round in 0..self.config.max_rounds {
            let remaining = self.config.total_budget.saturating_sub(nodes.len());
            if frontier.is_empty() || remaining == 0 {
                break;
            }
            let mut proposals: Vec<(usize, TreeCandidate, f32)> = Vec::new();
            for &parent_id in frontier.iter().take(self.config.frontier_width) {
                let parent = nodes[parent_id];
                let mut children: Vec<TreeCandidate> = expand_fn(&parent)
                    .into_iter()
                    .filter(|c| {
                        c.log_prob.is_finite()
                            && c.confidence.is_finite()
                            && c.confidence >= self.config.min_confidence
                    })
                    .collect();
                children.sort_by(|a, b| {
                    b.log_prob
                        .total_cmp(&a.log_prob)
                        .then_with(|| b.confidence.total_cmp(&a.confidence))
                        .then_with(|| a.token.cmp(&b.token))
                });
                for child in children.into_iter().take(self.config.children_per_node) {
                    let score = parent.score + child.log_prob;
                    proposals.push((parent_id, child, score));
                }
            }
            if proposals.is_empty() {
                break;
            }
            proposals.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| b.1.confidence.total_cmp(&a.1.confidence))
                    .then_with(|| a.1.token.cmp(&b.1.token))
            });
            let take_n = proposals.len().min(remaining);
            let mut next_frontier = Vec::with_capacity(take_n.min(self.config.frontier_width));
            for (parent_id, child, score) in proposals.into_iter().take(take_n) {
                let id = nodes.len();
                let depth = nodes[parent_id].depth + 1;
                nodes.push(TreeRoundNode {
                    id,
                    parent: Some(parent_id),
                    depth,
                    token: child.token,
                    log_prob: child.log_prob,
                    confidence: child.confidence,
                    score,
                });
                next_frontier.push(id);
            }
            next_frontier.truncate(self.config.frontier_width);
            frontier = next_frontier;
            rounds_executed += 1;
        }

        TreeRoundsPlan {
            nodes,
            rounds_executed,
        }
    }
}

/// Summary of a validated DFlash 2 target configuration check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2CompatReport {
    /// Resolved target hidden-state capture source.
    pub feature_source: DFlashTargetFeatureSource,
    /// Whether the target KV cache uses quantized storage (explicitly permitted).
    pub kv_quantized: bool,
    /// Whether the target model is multimodal (`text_config` wrapper permitted).
    pub multimodal: bool,
    /// Target decoder layer count when present in config.
    pub target_depth: Option<usize>,
}

/// Validate DFlash 2 compatibility against a target model config, explicitly
/// permitting quantized KV caches and multimodal (`text_config`-wrapped) targets.
pub fn check_dflash2_target_compatibility(
    draft: &DFlashDraftConfig,
    target: &serde_json::Value,
    kv_quantized: bool,
    multimodal: bool,
) -> Result<DFlash2CompatReport, Exception> {
    draft.validate_target(target)?;
    let feature_source = draft.validate_target_feature_source(target)?;
    let target_depth = target["text_config"]["num_hidden_layers"]
        .as_u64()
        .or_else(|| target["num_hidden_layers"].as_u64())
        .map(|d| d as usize);
    Ok(DFlash2CompatReport {
        feature_source,
        kv_quantized,
        multimodal,
        target_depth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::dflash_draft::DFlashExtras;

    #[test]
    fn confidence_head_outputs_bounded_probabilities() {
        let mut head = ConfidenceHead::new(8).unwrap();
        let x = ops::zeros(&[1, 3, 8], pmetal_runtime::compat::Dtype::Float32);
        let probs = head.forward_probs(&x).unwrap();
        assert_eq!(probs.len(), 3);
        assert!(probs.iter().all(|&p| (0.0..=1.0).contains(&p)));
        assert!((ConfidenceHead::sigmoid_scalar(0.0) - 0.5).abs() < 1e-6);
        assert!(ConfidenceHead::sigmoid_scalar(100.0) > 0.9999);
        assert!(ConfidenceHead::sigmoid_scalar(-100.0) < 0.0001);
    }

    #[test]
    fn tree_rounds_planner_respects_frontier_budget_and_confidence() {
        let planner = TreeRoundsPlanner::new(TreeRoundsConfig {
            max_rounds: 3,
            frontier_width: 2,
            children_per_node: 2,
            total_budget: 6,
            min_confidence: 0.2,
        })
        .unwrap();
        let plan = planner.plan(100, |node| match node.token {
            100 => vec![
                TreeCandidate {
                    token: 1,
                    log_prob: -0.1,
                    confidence: 0.9,
                },
                TreeCandidate {
                    token: 2,
                    log_prob: -0.2,
                    confidence: 0.8,
                },
                TreeCandidate {
                    token: 3,
                    log_prob: -0.05,
                    confidence: 0.05, // pruned by min_confidence
                },
            ],
            tok => vec![
                TreeCandidate {
                    token: tok * 10 + 1,
                    log_prob: -0.15,
                    confidence: 0.7,
                },
                TreeCandidate {
                    token: tok * 10 + 2,
                    log_prob: -0.35,
                    confidence: 0.6,
                },
            ],
        });
        assert_eq!(plan.nodes.len(), 6);
        assert_eq!(plan.rounds_executed, 2);
        assert_eq!(plan.nodes[0].token, 100);
        // Node 3 (log_prob -0.05, confidence 0.05) was pruned.
        assert!(plan.nodes.iter().all(|n| n.token != 3));
        let mask = plan.ancestor_mask();
        assert!(mask[0][0]);
        for i in 1..plan.nodes.len() {
            let parent = plan.nodes[i].parent.unwrap();
            assert!(mask[i][i] && mask[i][parent] && mask[i][0]);
        }
    }

    #[test]
    fn compat_check_allows_quantized_kv_and_multimodal_qwen4_targets() {
        let draft = DFlashDraftConfig {
            architectures: vec!["DFlash2DraftModel".into()],
            model_type: "qwen4_dflash2".into(),
            hidden_size: 2048,
            num_hidden_layers: 5,
            intermediate_size: 4096,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            rms_norm_eps: 1e-6,
            vocab_size: 248_320,
            head_dim: 128,
            is_causal: Some(true),
            dflash_config: DFlashExtras {
                target_layer_ids: vec![19, 23, 27, 31, 35],
                mask_token_id: 248_077,
                block_size: Some(8),
                ..Default::default()
            },
            ..Default::default()
        };
        let target = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 2048,
                "vocab_size": 248_320,
                "num_hidden_layers": 40
            }
        });
        let report = check_dflash2_target_compatibility(&draft, &target, true, true).unwrap();
        assert_eq!(
            report.feature_source,
            DFlashTargetFeatureSource::NextLayerMix
        );
        assert!(report.kv_quantized);
        assert!(report.multimodal);
        assert_eq!(report.target_depth, Some(40));

        // Out-of-range next-layer tap fails validation for NextLayerMix.
        let mut bad = draft.clone();
        bad.dflash_config.target_layer_ids = vec![19, 39];
        assert!(check_dflash2_target_compatibility(&bad, &target, true, true).is_err());
    }
}
