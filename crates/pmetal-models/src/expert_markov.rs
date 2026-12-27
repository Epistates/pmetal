//! Pure-std bounded first-order Markov predictor for MoE expert co-activation.
//!
//! Zero external dependencies so this module compiles standalone under
//! `rustc --edition 2024`.

use std::collections::HashMap;

/// Bounded first-order Markov predictor for `layer -> layer + 1` expert co-activation.
#[derive(Debug, Clone)]
pub struct MarkovExpertPredictor {
    max_layers: usize,
    max_sources: usize,
    max_targets: usize,
    transitions: HashMap<usize, HashMap<usize, HashMap<usize, u64>>>,
    last_active: HashMap<usize, Vec<usize>>,
    last_layer: Option<usize>,
}

impl Default for MarkovExpertPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkovExpertPredictor {
    pub fn new() -> Self {
        Self::with_bounds(256, 256, 16)
    }

    pub fn with_bounds(max_layers: usize, max_sources: usize, max_targets: usize) -> Self {
        Self {
            max_layers: max_layers.max(1),
            max_sources: max_sources.max(1),
            max_targets: max_targets.max(1),
            transitions: HashMap::new(),
            last_active: HashMap::new(),
            last_layer: None,
        }
    }

    /// Record active experts at `layer_idx`, updating `layer - 1 -> layer` transitions.
    pub fn record_route(&mut self, layer_idx: usize, active_experts: &[usize]) {
        if active_experts.is_empty() {
            return;
        }
        // Deduplicate on the stack, then reuse the stored route across tokens.
        let mut route = [0; 32];
        let mut len = 0;
        for &expert in active_experts {
            if !route[..len].contains(&expert) {
                route[len] = expert;
                len += 1;
                if len == route.len() {
                    break;
                }
            }
        }
        let unique = &route[..len];
        if let Some(prev) = self.last_layer
            && prev.checked_add(1) == Some(layer_idx)
        {
            self.record_transition(prev, unique);
        }
        if self.last_active.len() < self.max_layers || self.last_active.contains_key(&layer_idx) {
            let stored = self.last_active.entry(layer_idx).or_default();
            stored.clear();
            stored.extend_from_slice(unique);
        }
        self.last_layer = Some(layer_idx);
    }

    fn record_transition(&mut self, src_layer: usize, dsts: &[usize]) {
        let Some(srcs) = self.last_active.get(&src_layer) else {
            return;
        };
        if !self.transitions.contains_key(&src_layer) && self.transitions.len() >= self.max_layers {
            return;
        }
        let table = self.transitions.entry(src_layer).or_default();
        for &src in srcs {
            if !table.contains_key(&src) && table.len() >= self.max_sources {
                if let Some(v) = table
                    .iter()
                    .min_by_key(|&(&id, t)| (t.values().copied().fold(0, u64::saturating_add), id))
                    .map(|(&id, _)| id)
                {
                    table.remove(&v);
                }
            }
            let targets = table.entry(src).or_default();
            for &dst in dsts {
                if let Some(c) = targets.get_mut(&dst) {
                    *c = c.saturating_add(1);
                } else if targets.len() < self.max_targets {
                    targets.insert(dst, 1);
                } else if let Some((&v, &vc)) = targets
                    .iter()
                    .min_by_key(|&(&id, &c)| (c, std::cmp::Reverse(id)))
                {
                    if vc <= 1 {
                        targets.remove(&v);
                        targets.insert(dst, 1);
                    } else if let Some(e) = targets.get_mut(&v) {
                        *e = e.saturating_sub(1);
                    }
                }
            }
        }
    }

    /// Predict the `top_k` most likely active experts for `layer_idx + 1`.
    pub fn predict_next_layer(&self, layer_idx: usize, top_k: usize) -> Vec<usize> {
        self.last_active.get(&layer_idx).map_or_else(Vec::new, |a| {
            self.predict_next_layer_from(layer_idx, a, top_k)
        })
    }

    /// Predict the `top_k` next-layer experts conditioned on explicit `active_experts`.
    pub fn predict_next_layer_from(
        &self,
        layer_idx: usize,
        active_experts: &[usize],
        top_k: usize,
    ) -> Vec<usize> {
        let Some(table) = (top_k > 0)
            .then(|| self.transitions.get(&layer_idx))
            .flatten()
        else {
            return Vec::new();
        };
        let mut scores: HashMap<usize, u64> = HashMap::new();
        for targets in active_experts.iter().filter_map(|s| table.get(s)) {
            add_scores(&mut scores, targets);
        }
        if scores.is_empty() {
            for targets in table.values() {
                add_scores(&mut scores, targets);
            }
        }
        let mut ranked: Vec<(usize, u64)> = scores.into_iter().collect();
        let rank = |&(e, s): &(usize, u64)| (std::cmp::Reverse(s), e);
        if top_k < ranked.len() {
            ranked.select_nth_unstable_by_key(top_k, rank);
            ranked.truncate(top_k);
        }
        ranked.sort_unstable_by_key(rank);
        ranked.into_iter().map(|(e, _)| e).collect()
    }

    pub fn tracked_sources(&self, layer_idx: usize) -> usize {
        self.transitions.get(&layer_idx).map_or(0, HashMap::len)
    }

    pub fn tracked_transitions(&self, layer_idx: usize) -> usize {
        self.transitions
            .get(&layer_idx)
            .map_or(0, |m| m.values().map(HashMap::len).sum())
    }
}

fn add_scores(scores: &mut HashMap<usize, u64>, targets: &HashMap<usize, u64>) {
    for (&dst, &c) in targets {
        let entry = scores.entry(dst).or_insert(0);
        *entry = entry.saturating_add(c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markov_predictor_converges_and_bounds_memory() {
        let mut pred = MarkovExpertPredictor::with_bounds(4, 3, 2);
        for _ in 0..8 {
            pred.record_route(0, &[1, 2]);
            pred.record_route(1, &[5, 7]);
        }
        pred.record_route(0, &[1]);
        pred.record_route(1, &[9]);
        assert_eq!(pred.predict_next_layer_from(0, &[1, 2], 2), vec![5, 7]);
        assert_eq!(pred.predict_next_layer(0, 2), vec![5, 7]);
        for layer in 0..10 {
            for e in 0..32 {
                pred.record_route(layer, &[e]);
                pred.record_route(layer + 1, &[e + 100, e + 200, e + 300]);
            }
        }
        assert!(pred.transitions.len() <= 4);
        for layer in 0..10 {
            assert!(pred.tracked_sources(layer) <= 3 && pred.tracked_transitions(layer) <= 6);
        }
    }
}
