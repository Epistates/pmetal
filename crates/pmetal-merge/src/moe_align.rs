//! MoE expert permutation alignment.
//!
//! Background — "the MoE caveat": full-model merging matches tensors by
//! name. A routed expert is named `…experts.{i}.…`, so expert *i* in
//! checkpoint A is always merged with expert *i* in checkpoint B. If the
//! two checkpoints specialised their experts in different orders during
//! training, the index correspondence is meaningless and the merged
//! expert bank is incoherent.
//!
//! This module solves that by detecting MoE structure, computing the
//! optimal pairwise expert correspondence between models, and exposing a
//! tensor-name remapping helper. The remapping rewrites
//! `…experts.{i}.…` → `…experts.{π(i)}.…` for non-base models so the
//! downstream merge sees aligned experts.
//!
//! # Algorithm
//!
//! For each layer with experts, for each non-base model:
//!
//!   1. Build the expert "fingerprint" — the flattened, L2-normalized
//!      `gate_proj.weight` (or first available expert sublayer). Same
//!      fingerprint shape across models (a flat vector of length
//!      `in_features × out_features`).
//!   2. Compute the `N × N` pairwise cosine similarity between the base
//!      model's experts and the candidate model's experts.
//!   3. Solve a maximum-weight assignment via the Hungarian algorithm.
//!      `N` is small (≤ 128 in any modern MoE), so the textbook O(N³)
//!      implementation here is sufficient.
//!
//! The result is a permutation `π: 0..N → 0..N` for each (model, layer)
//! pair. The base model uses the identity permutation. Tensor names are
//! rewritten via [`MoeAlignment::remap_tensor_name`].
//!
//! Clean-room implementation. Hungarian solver follows Kuhn (1955) /
//! Munkres (1957) — the algorithm is over a century old; nothing
//! proprietary about it.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

pub use crate::hungarian::{hungarian, hungarian_max_weight};
use crate::{Result, TensorLoader};
use pmetal_runtime::compat::{Array, Dtype, ops};
use regex::Regex;

/// Flatten and L2-normalize an expert tensor on the GPU as `[D]` f32.
fn fingerprint_row(tensor: Array) -> Array {
    let flat = tensor.as_dtype(Dtype::Float32.as_i32()).reshape(&[-1]);
    let norm = flat.multiply(&flat).sum_all().sqrt();
    let valid = norm.greater(&Array::from_f32(1e-12));
    let safe_norm = valid.where_cond(&norm, &Array::from_f32(1.0));
    valid.where_cond(&flat.divide(&safe_norm), &flat)
}

/// Stack `rows` of shape `[D]` into `[N, D]` on the GPU.
fn stack_fingerprints(rows: &[Array]) -> Array {
    ops::stack_axis(rows, 0)
}

/// Compiled regex matching `…experts.{idx}.…` segments.
fn experts_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\.experts\.(\d+)\.").expect("experts regex compiles"))
}

/// Compiled regex matching `…layers.{idx}.…` segments — used to group
/// expert tensors by layer.
fn layers_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\.layers\.(\d+)\.").expect("layers regex compiles"))
}

/// Per-tensor parse — returns `layer_idx` if the name is a MoE router tensor
/// (gate weight, bias, or score correction bias) inside a `layers.{N}` block.
///
/// Matches `<prefix>.layers.{N}.<block>.(gate|router).(weight|bias|e_score_correction_bias)`
/// while explicitly excluding per-expert weights (`.experts.`), dense MLP
/// `gate_proj`, and `shared_expert_gate`.
fn parse_router_layer(name: &str) -> Option<usize> {
    if name.contains(".experts.")
        || name.contains("gate_proj")
        || name.contains("shared_expert_gate")
    {
        return None;
    }
    let is_router_suffix = [
        ".gate.weight",
        ".gate.bias",
        ".gate.e_score_correction_bias",
        ".router.weight",
        ".router.bias",
        ".router.e_score_correction_bias",
    ]
    .iter()
    .any(|s| name.ends_with(s));
    if !is_router_suffix {
        return None;
    }
    layers_re().captures(name)?.get(1)?.as_str().parse().ok()
}

/// Per-tensor parse — returns `(layer_idx, expert_idx)` if the name is an
/// expert tensor inside a `layers.{N}` block.
fn parse_layer_expert(name: &str) -> Option<(usize, usize)> {
    let layer = layers_re().captures(name)?.get(1)?.as_str().parse().ok()?;
    let expert = experts_re().captures(name)?.get(1)?.as_str().parse().ok()?;
    Some((layer, expert))
}

/// Find the canonical "expert fingerprint" tensor name for a given
/// `(layer, expert)`. Tries `gate_proj.weight` first (DeepSeek / Qwen3MoE
/// / Llama 4 / Mistral 8x7B convention), then `w1.weight` (GPT-OSS),
/// then `up_proj.weight`. Returns `None` if no candidate matches in the
/// given loader.
fn find_fingerprint_name(layer: usize, expert: usize, available: &[String]) -> Option<String> {
    let candidates = [
        format!(".layers.{}.", layer),
        // also handle Llama4-style `.feed_forward.experts.{}.`
    ];
    let suffixes = [
        format!(".experts.{}.gate_proj.weight", expert),
        format!(".experts.{}.w1.weight", expert),
        format!(".experts.{}.up_proj.weight", expert),
        format!(".experts.{}.input_linear.weight", expert),
    ];
    for prefix in &candidates {
        for suffix in &suffixes {
            for n in available {
                if n.contains(prefix) && n.ends_with(suffix.as_str()) {
                    return Some(n.clone());
                }
            }
        }
    }
    None
}

/// One model's permutation table: `permutations[layer] = π` such that
/// expert `i` in this model corresponds to expert `π(i)` in the base.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ModelPermutation {
    /// Layer-indexed table. Missing layers are left unmapped (treated as
    /// identity). Stored as a `BTreeMap` so iteration is deterministic.
    pub per_layer: BTreeMap<usize, Vec<usize>>,
}

impl ModelPermutation {
    /// Lookup the permutation for a specific layer; identity is returned
    /// when no entry exists for that layer.
    pub fn permutation_for(&self, layer: usize) -> Option<&[usize]> {
        self.per_layer.get(&layer).map(|v| v.as_slice())
    }
}

/// Per-merge alignment table. Index 0 is the *base* model (identity
/// permutation by construction).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MoeAlignment {
    /// One [`ModelPermutation`] per input model. Index 0 corresponds to
    /// the model treated as the alignment reference (the base of the
    /// merge); its entry is always the identity.
    pub permutations: Vec<ModelPermutation>,
}

impl MoeAlignment {
    /// Rewrite an expert-bearing tensor name from model `model_idx`'s
    /// frame into the base model's frame. Returns the original name when
    /// no permutation applies (non-MoE tensor, or unknown layer).
    pub fn remap_tensor_name(&self, model_idx: usize, name: &str) -> String {
        let perm = match self.permutations.get(model_idx) {
            Some(p) => p,
            None => return name.to_string(),
        };
        let (layer, expert) = match parse_layer_expert(name) {
            Some(t) => t,
            None => return name.to_string(),
        };
        let table = match perm.permutation_for(layer) {
            Some(t) => t,
            None => return name.to_string(),
        };
        let new_expert = match table.get(expert) {
            Some(&i) => i,
            None => return name.to_string(),
        };
        if new_expert == expert {
            return name.to_string();
        }
        // Replace the *first* occurrence of `experts.{expert}.` with the
        // remapped index. The regex pattern is unambiguous so a string
        // replace is safe.
        let needle = format!(".experts.{}.", expert);
        let replacement = format!(".experts.{}.", new_expert);
        name.replacen(&needle, &replacement, 1)
    }

    /// Permute axis 0 of an MoE router tensor from `model_idx` so its rows match
    /// the aligned expert order in the base model's frame.
    ///
    /// Because `perm[base_idx] = model_idx` maps each base slot to the
    /// corresponding expert in `model_idx`, gathering rows by `perm` aligns
    /// router row `base_idx` with `experts.{base_idx}`. Non-router tensors,
    /// unknown layers, or tensors whose leading dimension does not match the
    /// layer's expert count are returned unchanged.
    pub fn permute_router_tensor(
        &self,
        model_idx: usize,
        name: &str,
        tensor: pmetal_runtime::compat::Array,
    ) -> pmetal_runtime::compat::Array {
        let Some(perm) = self.permutations.get(model_idx) else {
            return tensor;
        };
        let Some(layer) = parse_router_layer(name) else {
            return tensor;
        };
        let Some(table) = perm.permutation_for(layer) else {
            return tensor;
        };
        if tensor.ndim() == 0 || tensor.dim(0) as usize != table.len() {
            return tensor;
        }
        if table.iter().enumerate().all(|(i, &j)| i == j) {
            return tensor;
        }
        let indices: Vec<i32> = table.iter().map(|&j| j as i32).collect();
        let idx = pmetal_runtime::compat::Array::from_i32_slice(&indices);
        tensor.take_axis(&idx, 0)
    }
}

/// Compute the alignment table given access to every loader. The first
/// loader is the base model. Loaders that don't share an expert structure
/// with the base get the identity permutation for every layer.
///
/// This pass loads only the fingerprint tensors (one per expert per
/// layer per model), so memory pressure stays modest.
pub fn align_experts(loaders: &[&dyn TensorLoader]) -> Result<MoeAlignment> {
    let mut alignment = MoeAlignment {
        permutations: vec![ModelPermutation::default(); loaders.len()],
    };
    if loaders.len() < 2 {
        return Ok(alignment);
    }

    // Discover (layer, expert) pairs from the base model's tensor names.
    let base_names: Vec<String> = loaders[0].tensor_names();
    let mut by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for n in &base_names {
        if let Some((layer, expert)) = parse_layer_expert(n) {
            let entry = by_layer.entry(layer).or_default();
            if !entry.contains(&expert) {
                entry.push(expert);
            }
        }
    }
    if by_layer.is_empty() {
        return Ok(alignment);
    }
    for v in by_layer.values_mut() {
        v.sort();
    }

    // For each layer, compute base fingerprints once as a `[N, D]` GPU matrix.
    let mut base_fingerprints: HashMap<usize, Array> = HashMap::new();
    for (&layer, experts) in &by_layer {
        let mut rows = Vec::with_capacity(experts.len());
        for &e in experts {
            let fp_name = find_fingerprint_name(layer, e, &base_names).ok_or_else(|| {
                crate::MergeError::ModelLoad(format!(
                    "MoE alignment failed: missing fingerprint tensor for base layer {layer} expert {e}"
                ))
            })?;
            rows.push(fingerprint_row(loaders[0].load_tensor(&fp_name)?));
        }
        let mat = stack_fingerprints(&rows);
        mat.eval();
        pmetal_runtime::check_unobserved_error()?;
        base_fingerprints.insert(layer, mat);
    }

    // For each non-base model, compute fingerprints and solve Hungarian.
    for (m_idx, loader) in loaders.iter().enumerate().skip(1) {
        let names = loader.tensor_names();
        for (&layer, experts) in &by_layer {
            let Some(base_mat) = base_fingerprints.get(&layer) else {
                continue;
            };
            let n = experts.len();
            if n == 0 {
                continue;
            }
            let mut rows = Vec::with_capacity(n);
            for &e in experts {
                let fp_name = find_fingerprint_name(layer, e, &names).ok_or_else(|| {
                    crate::MergeError::ModelLoad(format!(
                        "MoE alignment failed: missing fingerprint tensor for model {m_idx} layer {layer} expert {e}"
                    ))
                })?;
                rows.push(fingerprint_row(loader.load_tensor(&fp_name)?));
            }
            let cand_mat = stack_fingerprints(&rows);
            if base_mat.dim(1) != cand_mat.dim(1) {
                return Err(crate::MergeError::ModelLoad(format!(
                    "MoE alignment failed: layer {layer} expert fingerprint dim mismatch ({} vs {}) for model {m_idx}",
                    base_mat.dim(1),
                    cand_mat.dim(1)
                )));
            }

            // Cost matrix: -cosine_sim via one `[N, D] @ [D, N]` GPU matmul.
            let mut sim = base_mat.matmul(&cand_mat.transpose_axes(&[1, 0]));
            let flat_sim = sim.to_f32_vec(n * n).ok_or_else(|| {
                crate::MergeError::ModelLoad(format!(
                    "layer {layer}: failed to read {n}x{n} expert similarity matrix"
                ))
            })?;
            pmetal_runtime::check_unobserved_error()?;
            let mut cost = vec![vec![0.0_f32; n]; n];
            for i in 0..n {
                for j in 0..n {
                    cost[i][j] = -flat_sim[i * n + j];
                }
            }
            let assignment = hungarian(&cost);
            // assignment[i] = j means base expert `i` corresponds to model
            // expert `j`. Store `base -> model` directly so
            // `remap_tensor_name(model_idx, "layers.L.mlp.experts.i.w")` maps
            // base slot `i` to the matching model expert `j`.
            alignment
                .permutations
                .get_mut(m_idx)
                .expect("alignment table sized to loaders.len()")
                .per_layer
                .insert(layer, assignment);
        }
    }

    Ok(alignment)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_layer_expert_indices() {
        assert_eq!(
            parse_layer_expert("model.layers.7.mlp.experts.3.gate_proj.weight"),
            Some((7, 3))
        );
        assert_eq!(
            parse_layer_expert(
                "language_model.model.layers.4.feed_forward.experts.0.up_proj.weight"
            ),
            Some((4, 0))
        );
        // Non-MoE: returns None.
        assert_eq!(
            parse_layer_expert("model.layers.0.self_attn.q_proj.weight"),
            None
        );
        assert_eq!(parse_layer_expert("lm_head.weight"), None);
    }

    /// Hungarian solver: identity assignment when the cost matrix is
    /// already aligned (zero cost on the diagonal, large cost elsewhere).
    #[test]
    fn hungarian_identity_when_aligned() {
        let n = 4;
        let mut cost = vec![vec![10.0_f32; n]; n];
        for (i, row) in cost.iter_mut().enumerate().take(n) {
            row[i] = 0.0;
        }
        let a = hungarian(&cost);
        for (i, &j) in a.iter().enumerate() {
            assert_eq!(i, j, "expected identity, got {} → {}", i, j);
        }
    }

    /// Hungarian solver: swapped pairs.
    #[test]
    fn hungarian_swap_when_misaligned() {
        // Optimal assignment is the swap (0→1, 1→0): cost on the swap is 0,
        // identity costs 5.
        let cost = vec![vec![5.0_f32, 0.0], vec![0.0, 5.0]];
        let a = hungarian(&cost);
        assert_eq!(a, vec![1, 0]);
    }

    /// Tensor-name remap leaves non-MoE names untouched.
    #[test]
    fn remap_passes_through_non_moe() {
        let alignment = MoeAlignment {
            permutations: vec![ModelPermutation::default(), {
                let mut p = ModelPermutation::default();
                p.per_layer.insert(0, vec![1, 0]); // swap experts 0 ↔ 1 in layer 0
                p
            }],
        };
        let untouched = "model.layers.0.self_attn.q_proj.weight";
        assert_eq!(alignment.remap_tensor_name(1, untouched), untouched);
    }

    /// Tensor-name remap rewrites the expert index per the permutation.
    #[test]
    fn remap_swaps_expert_indices() {
        let alignment = MoeAlignment {
            permutations: vec![ModelPermutation::default(), {
                let mut p = ModelPermutation::default();
                p.per_layer.insert(0, vec![1, 0]); // model expert 0 ↔ base expert 1
                p
            }],
        };
        // In *model 1's* frame, expert 0 should be rewritten to expert 1
        // (because perm[0]=1 means model expert 0 corresponds to base 1).
        assert_eq!(
            alignment.remap_tensor_name(1, "model.layers.0.mlp.experts.0.gate_proj.weight"),
            "model.layers.0.mlp.experts.1.gate_proj.weight"
        );
        // Identity for model 0 (the base).
        assert_eq!(
            alignment.remap_tensor_name(0, "model.layers.0.mlp.experts.0.gate_proj.weight"),
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        );
    }

    /// Non-involution 3-cycle: base [A, B, C], model [C, A, B] -> assignment [1, 2, 0].
    /// Verifies lookup maps base 0->1, 1->2, 2->0 rather than inverting.
    #[test]
    fn align_and_remap_three_cycle_not_inverted() {
        // Hungarian cost matrix for base=[A,B,C], model=[C,A,B]:
        // base 0 (A) matches model 1 (A), base 1 (B) matches model 2 (B), base 2 (C) matches model 0 (C).
        let cost = vec![
            vec![1.0_f32, -1.0, 1.0],
            vec![1.0, 1.0, -1.0],
            vec![-1.0, 1.0, 1.0],
        ];
        let assignment = hungarian(&cost);
        assert_eq!(assignment, vec![1, 2, 0]);
        let alignment = MoeAlignment {
            permutations: vec![ModelPermutation::default(), {
                let mut p = ModelPermutation::default();
                p.per_layer.insert(0, assignment);
                p
            }],
        };
        assert_eq!(
            alignment.remap_tensor_name(1, "model.layers.0.mlp.experts.0.gate_proj.weight"),
            "model.layers.0.mlp.experts.1.gate_proj.weight"
        );
        assert_eq!(
            alignment.remap_tensor_name(1, "model.layers.0.mlp.experts.1.gate_proj.weight"),
            "model.layers.0.mlp.experts.2.gate_proj.weight"
        );
        assert_eq!(
            alignment.remap_tensor_name(1, "model.layers.0.mlp.experts.2.gate_proj.weight"),
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        );

        // Router weight rows must permute in the same base->model order so row `i`
        // matches `experts.{i}` after alignment:
        // model router rows = [[10, 11], [20, 21], [30, 31]] (for model experts 0, 1, 2)
        // base->model = [1, 2, 0] => aligned router rows = [[20, 21], [30, 31], [10, 11]].
        let router = pmetal_runtime::compat::Array::from_f32_slice(
            &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0],
            &[3, 2],
        );
        let mut aligned_router =
            alignment.permute_router_tensor(1, "model.layers.0.mlp.gate.weight", router);
        let vals = aligned_router.to_f32_vec(6).expect("read aligned router");
        assert_eq!(vals, vec![20.0, 21.0, 30.0, 31.0, 10.0, 11.0]);

        // Non-router tensors (e.g. gate_proj or shared_expert_gate) must be untouched.
        let non_router = pmetal_runtime::compat::Array::from_f32_slice(&[1.0, 2.0, 3.0], &[3]);
        let mut same = alignment.permute_router_tensor(
            1,
            "model.layers.0.mlp.shared_expert_gate.weight",
            non_router,
        );
        assert_eq!(same.to_f32_vec(3).unwrap(), vec![1.0, 2.0, 3.0]);
    }

    struct MockLoader {
        tensors: HashMap<String, pmetal_runtime::compat::Array>,
    }

    impl TensorLoader for MockLoader {
        fn tensor_names(&self) -> Vec<String> {
            let mut names: Vec<String> = self.tensors.keys().cloned().collect();
            names.sort();
            names
        }

        fn has_tensor(&self, name: &str) -> bool {
            self.tensors.contains_key(name)
        }

        fn load_tensor(&self, name: &str) -> Result<pmetal_runtime::compat::Array> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| crate::MergeError::TensorNotFound(name.to_string()))
        }

        fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
            let arr = self
                .tensors
                .get(name)
                .ok_or_else(|| crate::MergeError::TensorNotFound(name.to_string()))?;
            Ok(arr.shape().iter().map(|&d| d as usize).collect())
        }

        fn tensor_dtype(&self, name: &str) -> Result<safetensors::Dtype> {
            if self.tensors.contains_key(name) {
                Ok(safetensors::Dtype::F32)
            } else {
                Err(crate::MergeError::TensorNotFound(name.to_string()))
            }
        }
    }

    #[test]
    fn align_experts_errors_on_missing_fingerprint_tensor() {
        use pmetal_runtime::compat::Array;

        let mut base = HashMap::new();
        base.insert(
            "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[1.0, 0.0], &[1, 2]),
        );
        base.insert(
            "model.layers.0.mlp.experts.1.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[0.0, 1.0], &[1, 2]),
        );

        // Missing base fingerprint tensor (non-fingerprint suffix only).
        let mut base_missing = HashMap::new();
        base_missing.insert(
            "model.layers.0.mlp.experts.0.bias".to_string(),
            Array::from_f32_slice(&[1.0, 0.0], &[2]),
        );
        let l_base_missing = MockLoader {
            tensors: base_missing,
        };
        let l_base = MockLoader { tensors: base };
        let err = align_experts(&[&l_base_missing, &l_base]).unwrap_err();
        assert!(err.to_string().contains("missing fingerprint"), "{err}");

        // Candidate model missing expert 1's fingerprint tensor must also fail closed.
        let mut cand_missing = HashMap::new();
        cand_missing.insert(
            "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[1.0, 0.0], &[1, 2]),
        );
        let l_cand_missing = MockLoader {
            tensors: cand_missing,
        };
        let err = align_experts(&[&l_base, &l_cand_missing]).unwrap_err();
        assert!(err.to_string().contains("missing fingerprint"), "{err}");
    }
}
