//! Pure-data sharding abstractions for tensor parallelism.
//!
//! These types describe how weight tensors are partitioned across ranks without
//! depending on any tensor runtime or collective backend, so config loaders,
//! model builders, and distributed runtimes can share a single representation.

use std::collections::HashMap;

/// Describes how a single weight tensor is distributed across ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardingDirective {
    /// Column-shard (split output dimension).
    ///
    /// Weight shape becomes `[output/N, input]` on each rank.
    /// Forward: `sum_gradients` barrier -> local matmul -> sharded output.
    /// Used for: Q/K/V projections, gate/up projections.
    AllToSharded {
        /// Axis to split along (typically 0 for weight matrices).
        axis: usize,
    },

    /// Row-shard (split input dimension).
    ///
    /// Weight shape becomes `[output, input/N]` on each rank.
    /// Forward: local matmul -> `all_sum` -> replicated output.
    /// Used for: O projection, down projection.
    ShardedToAll {
        /// Axis to split along (typically 1 for weight matrices).
        axis: usize,
    },

    /// Fully replicated across all ranks (no sharding).
    ///
    /// Used for: embeddings, layer norms, bias terms.
    Replicated,

    /// Expert-level sharding for MoE layers.
    ///
    /// Splits the expert dimension: each rank holds `total_experts/N` experts.
    /// Used for: routed expert gate/up/down projections.
    ExpertSharded {
        /// Total number of experts across all ranks.
        total_experts: usize,
    },
}

/// A complete sharding plan for an entire model.
///
/// Maps weight parameter names (e.g., `"model.layers.0.self_attn.q_proj.weight"`)
/// to their sharding directives. Weights not in the plan are treated as
/// [`ShardingDirective::Replicated`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShardingPlan {
    /// Maps weight name -> sharding directive.
    pub directives: HashMap<String, ShardingDirective>,
}

impl ShardingPlan {
    /// Create an empty sharding plan (all weights replicated).
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a directive for a weight parameter.
    pub fn add(&mut self, name: impl Into<String>, directive: ShardingDirective) {
        self.directives.insert(name.into(), directive);
    }

    /// Get the directive for a weight, defaulting to [`ShardingDirective::Replicated`].
    pub fn get(&self, name: &str) -> &ShardingDirective {
        self.directives
            .get(name)
            .unwrap_or(&ShardingDirective::Replicated)
    }

    /// Total number of sharded weights in the plan.
    pub fn num_sharded(&self) -> usize {
        self.directives
            .values()
            .filter(|d| !matches!(d, ShardingDirective::Replicated))
            .count()
    }

    /// Merge another plan into this one (other's directives take precedence).
    pub fn merge(&mut self, other: &ShardingPlan) {
        for (name, directive) in &other.directives {
            self.directives.insert(name.clone(), directive.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharding_plan_default_is_replicated() {
        let plan = ShardingPlan::new();
        assert_eq!(plan.get("anything"), &ShardingDirective::Replicated);
        assert_eq!(plan.num_sharded(), 0);
    }

    #[test]
    fn sharding_plan_add_get_and_merge() {
        let mut base = ShardingPlan::new();
        base.add("q_proj.weight", ShardingDirective::AllToSharded { axis: 0 });
        base.add("norm.weight", ShardingDirective::Replicated);

        let mut overlay = ShardingPlan::new();
        overlay.add("q_proj.weight", ShardingDirective::ShardedToAll { axis: 1 });
        overlay.add(
            "experts.weight",
            ShardingDirective::ExpertSharded { total_experts: 8 },
        );

        base.merge(&overlay);

        assert_eq!(
            base.get("q_proj.weight"),
            &ShardingDirective::ShardedToAll { axis: 1 }
        );
        assert_eq!(
            base.get("experts.weight"),
            &ShardingDirective::ExpertSharded { total_experts: 8 }
        );
        assert_eq!(base.get("norm.weight"), &ShardingDirective::Replicated);
        assert_eq!(base.num_sharded(), 2);
    }
}
