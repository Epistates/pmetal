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
//!      concatenation of `[gate, up, down]` projections (whichever exist in
//!      the checkpoint, supporting both per-expert tensors and stacked 3D
//!      `gate_up_proj` / `switch_mlp` tensors). Same fingerprint shape across
//!      models.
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

use std::collections::BTreeMap;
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

/// Find all available expert projection tensor names for `(layer, expert)`
/// belonging to the first matching naming convention, in `[gate, up, down]`
/// order so multi-projection fingerprinting works across architectures.
fn find_fingerprint_names(layer: usize, expert: usize, available: &[String]) -> Vec<String> {
    let layer_seg = format!(".layers.{layer}.");
    let groups: &[&[&str]] = &[
        &["gate_proj.weight", "up_proj.weight", "down_proj.weight"],
        &["w1.weight", "w3.weight", "w2.weight"],
        &["input_linear.weight", "output_linear.weight"],
    ];
    for group in groups {
        let mut found = Vec::new();
        for proj in *group {
            let suffix = format!(".experts.{expert}.{proj}");
            if let Some(name) = available
                .iter()
                .find(|n| n.contains(&layer_seg) && n.ends_with(&suffix))
            {
                found.push(name.clone());
            }
        }
        if !found.is_empty() {
            return found;
        }
    }
    Vec::new()
}

/// Parse `layer_idx` from a stacked 3D MoE expert tensor such as
/// `model.layers.0.mlp.experts.gate_up_proj` or
/// `model.layers.0.mlp.switch_mlp.gate_proj.weight`.
fn parse_stacked_layer(name: &str) -> Option<usize> {
    if name.contains(".experts.") && parse_layer_expert(name).is_some() {
        return None;
    }
    let is_stacked = [
        ".experts.gate_up_proj",
        ".experts.gate_up_proj.weight",
        ".experts.down_proj",
        ".experts.down_proj.weight",
        ".switch_mlp.gate_proj.weight",
        ".switch_mlp.up_proj.weight",
        ".switch_mlp.down_proj.weight",
        ".switch_mlp.fc1.weight",
        ".switch_mlp.fc2.weight",
    ]
    .iter()
    .any(|s| name.ends_with(s));
    if !is_stacked {
        return None;
    }
    layers_re().captures(name)?.get(1)?.as_str().parse().ok()
}

/// Find stacked 3D MoE fingerprint tensors for `layer` in canonical order.
fn find_stacked_fingerprint_names(layer: usize, available: &[String]) -> Vec<String> {
    let layer_seg = format!(".layers.{layer}.");
    let groups: &[&[&str]] = &[
        &[".experts.gate_up_proj.weight", ".experts.down_proj.weight"],
        &[".experts.gate_up_proj", ".experts.down_proj"],
        &[
            ".switch_mlp.gate_proj.weight",
            ".switch_mlp.up_proj.weight",
            ".switch_mlp.down_proj.weight",
        ],
        &[".switch_mlp.fc1.weight", ".switch_mlp.fc2.weight"],
    ];
    for group in groups {
        let mut found = Vec::new();
        for suffix in *group {
            if let Some(name) = available
                .iter()
                .find(|n| n.contains(&layer_seg) && n.ends_with(suffix))
            {
                found.push(name.clone());
            }
        }
        if !found.is_empty() {
            return found;
        }
    }
    Vec::new()
}

/// Concatenate L2-normalized flattened projections into a single normalized
/// fingerprint vector `[D]`.
fn combined_fingerprint(parts: Vec<Array>) -> Array {
    if parts.len() == 1 {
        return fingerprint_row(parts.into_iter().next().expect("checked len == 1"));
    }
    let normed: Vec<Array> = parts.into_iter().map(fingerprint_row).collect();
    let mut joined = normed[0].clone();
    for p in &normed[1..] {
        joined = joined.concatenate_2(p, 0);
    }
    fingerprint_row(joined)
}

/// One model's permutation table: `permutations[layer]` stores `π` such that
/// base expert slot `base_i` corresponds to expert `π(base_i)` in this model.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ModelPermutation {
    /// Layer-indexed dense table (`base_idx -> model_idx`). Missing layers are
    /// left unmapped (treated as identity). Stored as a `BTreeMap` so iteration
    /// is deterministic.
    pub per_layer: BTreeMap<usize, Vec<usize>>,
    /// Layer-indexed sparse map (`base_expert_id -> model_expert_id`) supporting
    /// non-contiguous expert IDs.
    pub per_layer_map: BTreeMap<usize, BTreeMap<usize, usize>>,
}

impl ModelPermutation {
    /// Lookup the dense permutation for a specific layer; `None` means identity.
    pub fn permutation_for(&self, layer: usize) -> Option<&[usize]> {
        self.per_layer.get(&layer).map(|v| v.as_slice())
    }

    /// Lookup the mapped expert ID in this model corresponding to `base_expert`
    /// in the base model, supporting both sparse maps and dense tables.
    pub fn map_expert(&self, layer: usize, base_expert: usize) -> Option<usize> {
        if let Some(m) = self.per_layer_map.get(&layer) {
            return m.get(&base_expert).copied();
        }
        self.per_layer
            .get(&layer)
            .and_then(|v| v.get(base_expert))
            .copied()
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
    /// Rewrite a base-frame expert tensor name (`…experts.{base_i}.…`) into
    /// the matching expert tensor name in `model_idx` (`…experts.{π(base_i)}.…`).
    /// Returns the original name when no permutation applies.
    pub fn remap_tensor_name(&self, model_idx: usize, name: &str) -> String {
        let Some((layer, expert)) = parse_layer_expert(name) else {
            return name.to_string();
        };
        self.remap_tensor_name_at_layer(model_idx, layer, expert, name)
    }

    /// Like [`Self::remap_tensor_name`], but looks up the alignment table
    /// using `align_layer` (used by slice-based merges when source models pull
    /// from different layer indices).
    pub fn remap_tensor_name_for_layer(
        &self,
        model_idx: usize,
        align_layer: usize,
        name: &str,
    ) -> String {
        let Some((_, expert)) = parse_layer_expert(name) else {
            return name.to_string();
        };
        self.remap_tensor_name_at_layer(model_idx, align_layer, expert, name)
    }

    fn remap_tensor_name_at_layer(
        &self,
        model_idx: usize,
        layer: usize,
        expert: usize,
        name: &str,
    ) -> String {
        let Some(perm) = self.permutations.get(model_idx) else {
            return name.to_string();
        };
        let Some(new_expert) = perm.map_expert(layer, expert) else {
            return name.to_string();
        };
        if new_expert == expert {
            return name.to_string();
        }
        let needle = format!(".experts.{expert}.");
        let replacement = format!(".experts.{new_expert}.");
        name.replacen(&needle, &replacement, 1)
    }

    /// Permute axis 0 of a stacked 3D MoE expert tensor (`[num_experts, ...]`)
    /// from `model_idx` into the base model's aligned expert order.
    pub fn permute_stacked_expert_tensor(
        &self,
        model_idx: usize,
        name: &str,
        tensor: Array,
    ) -> Array {
        let Some(layer) = parse_stacked_layer(name) else {
            return tensor;
        };
        self.permute_axis0_at_layer(model_idx, layer, tensor)
    }

    /// Permute axis 0 of an MoE router tensor from `model_idx` so its rows match
    /// the aligned expert order in the base model's frame.
    ///
    /// Because `perm[base_idx] = model_idx` maps each base slot to the
    /// corresponding expert in `model_idx`, gathering rows by `perm` aligns
    /// router row `base_idx` with `experts.{base_idx}`. Non-router tensors,
    /// unknown layers, or tensors whose leading dimension does not match the
    /// layer's expert count are returned unchanged.
    pub fn permute_router_tensor(&self, model_idx: usize, name: &str, tensor: Array) -> Array {
        let Some(layer) = parse_router_layer(name) else {
            return tensor;
        };
        self.permute_axis0_at_layer(model_idx, layer, tensor)
    }

    /// Like [`Self::permute_router_tensor`], using an explicit alignment layer.
    pub fn permute_router_or_stacked_at_layer(
        &self,
        model_idx: usize,
        align_layer: usize,
        name: &str,
        tensor: Array,
    ) -> Array {
        if parse_router_layer(name).is_some() || parse_stacked_layer(name).is_some() {
            self.permute_axis0_at_layer(model_idx, align_layer, tensor)
        } else {
            tensor
        }
    }

    fn permute_axis0_at_layer(&self, model_idx: usize, layer: usize, tensor: Array) -> Array {
        let Some(perm) = self.permutations.get(model_idx) else {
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
        let idx = Array::from_i32_slice(&indices);
        tensor.take_axis(&idx, 0)
    }
}

/// Returns `true` if `names` contains either per-expert (`…experts.{i}.…`) or
/// stacked 3D (`…experts.gate_up_proj`, `…switch_mlp.…`) MoE tensors.
pub fn contains_any_moe_tensors<'a, I>(names: I) -> bool
where
    I: IntoIterator<Item = &'a String>,
{
    names
        .into_iter()
        .any(|n| parse_layer_expert(n).is_some() || parse_stacked_layer(n).is_some())
}

/// Compute the alignment table layer-by-layer given access to every loader.
/// The first loader is the base model. Only one layer's base fingerprints are
/// resident in memory at a time, keeping memory `O(single layer)`.
pub fn align_experts(loaders: &[&dyn TensorLoader]) -> Result<MoeAlignment> {
    align_experts_inner(loaders, None)
}

/// Compute slice-aware MoE alignment where loader `k` reads from layer
/// `layer_starts[k] + delta` for `delta in 0..n_layers`. Entries are keyed by
/// the base (loader 0) layer index `layer_starts[0] + delta`.
pub fn align_experts_sliced(
    loaders: &[&dyn TensorLoader],
    layer_starts: &[usize],
    n_layers: usize,
) -> Result<MoeAlignment> {
    if layer_starts.len() != loaders.len() {
        return Err(crate::MergeError::InvalidConfig(format!(
            "align_experts_sliced: {} layer_starts for {} loaders",
            layer_starts.len(),
            loaders.len()
        )));
    }
    align_experts_inner(loaders, Some((layer_starts, n_layers)))
}

fn load_layer_fingerprint_matrix(
    loader: &dyn TensorLoader,
    names: &[String],
    layer: usize,
    experts: &[usize],
    stacked: bool,
    model_label: &str,
) -> Result<(Array, usize)> {
    if stacked {
        let fp_names = find_stacked_fingerprint_names(layer, names);
        if fp_names.is_empty() {
            return Err(crate::MergeError::ModelLoad(format!(
                "MoE alignment failed: missing stacked fingerprint tensor for {model_label} layer {layer}"
            )));
        }
        let tensors: Vec<Array> = fp_names
            .iter()
            .map(|n| loader.load_tensor(n))
            .collect::<Result<_>>()?;
        let n_experts = tensors[0].dim(0) as usize;
        if n_experts == 0 || tensors[0].ndim() != 3 {
            return Err(crate::MergeError::ModelLoad(format!(
                "MoE alignment failed: stacked tensor '{}' expected 3D [E, R, C], got {:?}",
                fp_names[0],
                tensors[0].shape()
            )));
        }
        let mut rows = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let mut parts = Vec::with_capacity(tensors.len());
            for t in &tensors {
                if t.ndim() != 3 || t.dim(0) as usize != n_experts {
                    return Err(crate::MergeError::ModelLoad(format!(
                        "MoE alignment failed: mismatched stacked expert count in {model_label} layer {layer}"
                    )));
                }
                let slice = t.slice(&[e as i32, 0, 0], &[(e + 1) as i32, t.dim(1), t.dim(2)]);
                parts.push(slice);
            }
            rows.push(combined_fingerprint(parts));
        }
        let mat = stack_fingerprints(&rows);
        mat.eval();
        pmetal_runtime::check_unobserved_error()?;
        Ok((mat, n_experts))
    } else {
        let mut rows = Vec::with_capacity(experts.len());
        for &e in experts {
            let fp_names = find_fingerprint_names(layer, e, names);
            if fp_names.is_empty() {
                return Err(crate::MergeError::ModelLoad(format!(
                    "MoE alignment failed: missing fingerprint tensor for {model_label} layer {layer} expert {e}"
                )));
            }
            let parts: Vec<Array> = fp_names
                .iter()
                .map(|n| loader.load_tensor(n))
                .collect::<Result<_>>()?;
            rows.push(combined_fingerprint(parts));
        }
        let mat = stack_fingerprints(&rows);
        mat.eval();
        pmetal_runtime::check_unobserved_error()?;
        Ok((mat, experts.len()))
    }
}

fn align_experts_inner(
    loaders: &[&dyn TensorLoader],
    slice_spec: Option<(&[usize], usize)>,
) -> Result<MoeAlignment> {
    let mut alignment = MoeAlignment {
        permutations: vec![ModelPermutation::default(); loaders.len()],
    };
    if loaders.len() < 2 {
        return Ok(alignment);
    }

    let all_names: Vec<Vec<String>> = loaders.iter().map(|l| l.tensor_names()).collect();
    let base_names = &all_names[0];

    // Discover per-expert and stacked MoE layers from the base model.
    let mut per_expert_layers: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut stacked_layers: BTreeMap<usize, ()> = BTreeMap::new();
    for n in base_names {
        if let Some((layer, expert)) = parse_layer_expert(n) {
            let entry = per_expert_layers.entry(layer).or_default();
            if !entry.contains(&expert) {
                entry.push(expert);
            }
        } else if let Some(layer) = parse_stacked_layer(n) {
            stacked_layers.insert(layer, ());
        }
    }
    for v in per_expert_layers.values_mut() {
        v.sort_unstable();
    }

    // Build ordered list of `(base_layer, is_stacked, experts, delta_opt)`.
    let mut work: Vec<(usize, bool, Vec<usize>, Option<usize>)> = Vec::new();
    if let Some((starts, n_layers)) = slice_spec {
        for delta in 0..n_layers {
            let base_layer = starts[0] + delta;
            if let Some(experts) = per_expert_layers.get(&base_layer) {
                work.push((base_layer, false, experts.clone(), Some(delta)));
            } else if stacked_layers.contains_key(&base_layer) {
                work.push((base_layer, true, Vec::new(), Some(delta)));
            }
        }
    } else {
        for (layer, experts) in per_expert_layers {
            work.push((layer, false, experts, None));
        }
        for (layer, _) in stacked_layers {
            work.push((layer, true, Vec::new(), None));
        }
        work.sort_by_key(|&(layer, _, _, _)| layer);
    }
    if work.is_empty() {
        return Ok(alignment);
    }

    // Stream strictly layer-by-layer so only ONE layer's base fingerprints live
    // in memory at a time.
    for (base_layer, is_stacked, experts, delta_opt) in work {
        let (base_mat, n_base) = load_layer_fingerprint_matrix(
            loaders[0], base_names, base_layer, &experts, is_stacked, "base",
        )?;
        if n_base == 0 {
            continue;
        }

        for m_idx in 1..loaders.len() {
            let cand_layer = match (slice_spec, delta_opt) {
                (Some((starts, _)), Some(delta)) => starts[m_idx] + delta,
                _ => base_layer,
            };
            let cand_label = format!("model {m_idx}");
            let (cand_mat, n_cand) = load_layer_fingerprint_matrix(
                loaders[m_idx],
                &all_names[m_idx],
                cand_layer,
                &experts,
                is_stacked,
                &cand_label,
            )?;
            if n_cand != n_base {
                return Err(crate::MergeError::ModelLoad(format!(
                    "MoE alignment failed: layer {base_layer} expert count mismatch ({n_base} vs {n_cand}) for model {m_idx}"
                )));
            }
            if base_mat.dim(1) != cand_mat.dim(1) {
                return Err(crate::MergeError::ModelLoad(format!(
                    "MoE alignment failed: layer {base_layer} expert fingerprint dim mismatch ({} vs {}) for model {m_idx}",
                    base_mat.dim(1),
                    cand_mat.dim(1)
                )));
            }

            let mut sim = base_mat.matmul(&cand_mat.transpose_axes(&[1, 0]));
            let flat_sim = sim.to_f32_vec(n_base * n_base).ok_or_else(|| {
                crate::MergeError::ModelLoad(format!(
                    "layer {base_layer}: failed to read {n_base}x{n_base} expert similarity matrix"
                ))
            })?;
            pmetal_runtime::check_unobserved_error()?;
            let mut cost = vec![vec![0.0_f32; n_base]; n_base];
            for i in 0..n_base {
                for j in 0..n_base {
                    cost[i][j] = -flat_sim[i * n_base + j];
                }
            }
            let assignment = hungarian(&cost);
            let perm = alignment
                .permutations
                .get_mut(m_idx)
                .expect("alignment table sized to loaders.len()");
            if !is_stacked {
                let mut id_map = BTreeMap::new();
                for (slot, &cand_slot) in assignment.iter().enumerate() {
                    id_map.insert(experts[slot], experts[cand_slot]);
                }
                perm.per_layer_map.insert(base_layer, id_map);
            }
            perm.per_layer.insert(base_layer, assignment);
        }

        // Release this layer's base fingerprints and cached buffers immediately.
        drop(base_mat);
        pmetal_runtime::inline_array::clear_cache();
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
                p.per_layer.insert(0, vec![1, 0]); // base expert 0 ↔ model expert 1
                p
            }],
        };
        // Lookup maps base expert 0 to model 1's expert 1 (perm[0]=1).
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
        tensors: std::collections::HashMap<String, pmetal_runtime::compat::Array>,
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

        let mut base = std::collections::HashMap::new();
        base.insert(
            "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[1.0, 0.0], &[1, 2]),
        );
        base.insert(
            "model.layers.0.mlp.experts.1.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[0.0, 1.0], &[1, 2]),
        );

        // Missing base fingerprint tensor (non-fingerprint suffix only).
        let mut base_missing = std::collections::HashMap::new();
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
        let mut cand_missing = std::collections::HashMap::new();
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

    #[test]
    fn align_experts_supports_non_contiguous_ids_and_stacked_3d() {
        use pmetal_runtime::compat::Array;

        // Non-contiguous expert IDs [2, 7] swapped between base and candidate.
        let mut base = std::collections::HashMap::new();
        base.insert(
            "model.layers.0.mlp.experts.2.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[1.0, 0.0], &[1, 2]),
        );
        base.insert(
            "model.layers.0.mlp.experts.7.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[0.0, 1.0], &[1, 2]),
        );
        let mut cand = std::collections::HashMap::new();
        cand.insert(
            "model.layers.0.mlp.experts.2.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[0.0, 1.0], &[1, 2]),
        );
        cand.insert(
            "model.layers.0.mlp.experts.7.gate_proj.weight".to_string(),
            Array::from_f32_slice(&[1.0, 0.0], &[1, 2]),
        );
        let l_base = MockLoader { tensors: base };
        let l_cand = MockLoader { tensors: cand };
        let aligned = align_experts(&[&l_base, &l_cand]).unwrap();
        assert_eq!(
            aligned.remap_tensor_name(1, "model.layers.0.mlp.experts.2.gate_proj.weight"),
            "model.layers.0.mlp.experts.7.gate_proj.weight"
        );
        assert_eq!(
            aligned.remap_tensor_name(1, "model.layers.0.mlp.experts.7.gate_proj.weight"),
            "model.layers.0.mlp.experts.2.gate_proj.weight"
        );

        // Stacked 3D `gate_up_proj` experts swapped between base and candidate.
        let mut sb = std::collections::HashMap::new();
        sb.insert(
            "model.layers.1.mlp.experts.gate_up_proj".to_string(),
            Array::from_f32_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 1, 2]),
        );
        let mut sc = std::collections::HashMap::new();
        sc.insert(
            "model.layers.1.mlp.experts.gate_up_proj".to_string(),
            Array::from_f32_slice(&[0.0, 1.0, 1.0, 0.0], &[2, 1, 2]),
        );
        let l_sb = MockLoader { tensors: sb };
        let l_sc = MockLoader {
            tensors: sc.clone(),
        };
        let aligned3d = align_experts(&[&l_sb, &l_sc]).unwrap();
        let mut permuted = aligned3d.permute_stacked_expert_tensor(
            1,
            "model.layers.1.mlp.experts.gate_up_proj",
            sc["model.layers.1.mlp.experts.gate_up_proj"].clone(),
        );
        assert_eq!(permuted.to_f32_vec(4).unwrap(), vec![1.0, 0.0, 0.0, 1.0]);
    }
}
