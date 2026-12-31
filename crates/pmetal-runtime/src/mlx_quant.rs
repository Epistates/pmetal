//! MLX-format weight quantization with per-tensor sensitivity analysis.
//!
//! Produces MLX-compatible safetensors (packed weights + scales + biases) with
//! per-tensor bit allocation driven by reconstruction quality rather than
//! static per-class rules.
//!
//! # Pipeline
//!
//! 1. **Evaluate quality** — for each candidate bit-width, quantize → dequantize
//!    via the MLX bridge, then measure NRMSE + (1 − cosine_similarity) on the
//!    reconstructed tensor. This is the per-tensor sensitivity score.
//! 2. **Allocate bits** — given a target bits-per-weight (BPW), use a greedy
//!    quality-aware scheduler: start all non-critical tensors at minimum bits,
//!    then upgrade the tensor with the worst reconstruction score first until
//!    the BPW budget is consumed.
//! 3. **Quantize and save** — write packed MLX safetensors shards plus a
//!    `config.json` with embedded quantization metadata.
//!
//! # Critical tensors
//!
//! Norms, embeddings, MoE router gates, and GDN-specific parameters
//! (`A_log`, `dt_bias`, `conv1d`) are always kept at 8-bit or full precision
//! because errors in these tensors have outsized downstream effects.

use crate::{RuntimeError, RuntimeResult};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::InlineArray;

/// Per-tensor sensitivity scores: `(name, num_elements, [(bits, score)])`.
/// The inner list is sorted ascending by bits as returned by
/// [`evaluate_tensor_quality`]. An empty inner list signals passthrough.
type TensorScores = Vec<(String, usize, Vec<(i32, f64)>)>;

// ── Constants ─────────────────────────────────────────────────────────────────

/// Default MLX quantization group size.
pub const DEFAULT_GROUP_SIZE: i32 = 64;

/// Candidate bit-widths for MLX quantization (2 is too lossy for production).
pub const DEFAULT_BITS_CANDIDATES: &[i32] = &[3, 4, 5, 6, 8];

/// Shard size cap in bytes (~5 GiB, matching HF/MLX convention).
const SHARD_SIZE_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Bits value that signals "keep in original precision — do not quantize".
///
/// Critical tensors and any tensor with fewer than 2 dimensions receive this
/// assignment and are saved verbatim.
pub const BITS_PASSTHROUGH: i32 = 0;

/// Precision policy override for Per-Layer Embedding (PLE) and n-gram tables
/// during MLX-format quantization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PleQuantMode {
    /// Follow standard bit-width allocation (default).
    #[default]
    Auto,
    /// Keep all PLE matrix tensors unquantized in BFloat16 (`"module": false`
    /// in `config.json`).
    Bf16,
    /// Keep all PLE matrix tensors unquantized in Float16 (`"module": false`
    /// in `config.json`).
    F16,
    /// Force all quantizable PLE matrix tensors to a specific bit-width
    /// (`2`, `3`, `4`, `5`, `6`, or `8`).
    Bits(i32),
}

// ── Public types ──────────────────────────────────────────────────────────────

/// Per-tensor quantization assignment produced by [`allocate_bits_for_bpw`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TensorQuant {
    /// Safetensors key (e.g. `"model.layers.0.self_attn.q_proj.weight"`).
    pub name: String,
    /// Bits assigned (3, 4, 5, 6, or 8).
    ///
    /// [`BITS_PASSTHROUGH`] (0) means the tensor is saved verbatim without
    /// quantization (used for critical tensors and non-matrix parameters).
    pub bits: i32,
    /// Group size that was used for quality evaluation and will be used for
    /// quantization.
    pub group_size: i32,
    /// Number of scalar elements in the weight tensor.
    pub param_count: usize,
    /// Quality score at the assigned bit-width. Lower = better reconstruction.
    ///
    /// `0.0` for passthrough tensors.
    pub quality_score: f64,
}

// ── Critical tensor classification ───────────────────────────────────────────

/// Returns `true` if `name` is a Per-Layer Embedding (PLE) or n-gram table/projection
/// tensor across supported architectures (Gemma 4 E2B/E4B, Qwen4-Exp / Qwen4-MoE).
pub fn is_ple_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("embed_tokens_per_layer")
        || lower.contains("per_layer_inputs.")
        || lower.contains("per_layer_model_projection")
        || lower.contains("per_layer_projection_norm")
        || lower.contains("per_layer_input_gate")
        || lower.contains("per_layer_input_block.")
        || lower.contains("per_layer_projection.")
        || lower.contains("post_per_layer_input_norm")
        || lower.contains(".ple.ple_embedding.")
        || lower.contains(".ple.key_proj")
        || lower.contains(".ple.value_proj")
        || lower.contains(".ple.conv1d")
        || lower.contains(".ple.norm_key")
        || lower.contains(".ple.norm_query")
        || lower.contains(".ple.norm_conv")
}

/// Returns `true` if `name` belongs to an auxiliary multimodal tower or audio
/// codec/TTS submodule that must remain unquantized when quantizing an omni
/// checkpoint (e.g. MiniCPM-o 5.5 `vpm.*`, `apm.*`, `tts.*`).
pub fn is_multimodal_aux_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "vpm.",
        "vit_merger.",
        "resampler.",
        "apm.",
        "audio_projection_layer.",
        "tts.",
        "visual.",
        "vision_tower.",
        "audio_tower.",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
}

/// Returns `true` if this tensor must be kept at high precision.
///
/// Matched patterns:
/// - `model.norm.weight` — final layer norm
/// - `model.embed_tokens.weight` — token embeddings
/// - `lm_head.weight` — LM head
/// - `*layernorm*`, `*ln_*`, `*.norm.*`, `*.norm` — any normalization layer
/// - `*.gate.weight` — MoE router gate (routing precision is critical)
/// - `*.shared_expert_gate.weight` — the Qwen3.5 shared expert's gate
/// - `*a_log*`, `*A_log*`, `*dt_bias*`, `*conv1d*` — GDN / Mamba parameters
pub fn is_critical_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let base = lower.strip_prefix("llm.").unwrap_or(&lower);

    // Exact high-value keys (with or without leading `llm.`).
    if base == "model.norm.weight"
        || base == "model.embed_tokens.weight"
        || base == "lm_head.weight"
    {
        return true;
    }

    // Any normalization layer in any variant.
    // Covers: layernorm, ln_1, .norm., q_norm.weight, post_attention_layernorm, etc.
    if lower.contains("layernorm") || lower.contains("ln_") || lower.contains(".norm.") {
        return true;
    }
    // Plain ".norm" at the end of a key or followed by ".weight"/".bias".
    if lower.ends_with(".norm") || lower.ends_with(".norm.weight") || lower.ends_with(".norm.bias")
    {
        return true;
    }
    // Any path segment that ends in "norm" followed by ".weight" or ".bias",
    // e.g. "q_norm.weight", "k_norm.weight", "post_norm.weight".
    if lower.ends_with("norm.weight") || lower.ends_with("norm.bias") {
        return true;
    }

    // MoE router gates — small tensors, but routing errors compound across
    // all layers.
    if lower.ends_with(".gate.weight") {
        return true;
    }
    // The shared expert's gate (Qwen3.5 family): one logit per token that
    // scales the whole shared expert in every layer.
    if lower.ends_with(".shared_expert_gate.weight") {
        return true;
    }

    // Per-expert tensors are stacked for native MoE inference. Keeping all
    // experts at the same high bit-width avoids mixed packed shapes within one
    // stacked projection while preserving affine-quantized execution.
    if lower.contains(".experts.") {
        return true;
    }

    // GDN / Mamba-family parameters — quantization degrades recurrent stability.
    if lower.contains("a_log") || lower.contains("dt_bias") || lower.contains("conv1d") {
        return true;
    }

    false
}

// ── Quality evaluation ────────────────────────────────────────────────────────

/// Evaluate reconstruction quality for a single weight tensor at each candidate
/// bit-width using the MLX quantize/dequantize bridge.
///
/// Returns `(bits, quality_score)` pairs sorted ascending by `bits`.  A
/// **lower** quality score means better reconstruction fidelity.
///
/// Score = NRMSE(original, reconstructed) + (1 − cosine_similarity).
///
/// Both the original and reconstructed arrays are `.eval()`-ed before any
/// arithmetic to honour MLX lazy evaluation semantics.
///
/// # Requirements
///
/// `weight` must be a ≥ 2-D matrix. Pass 1-D or scalar tensors directly to the
/// allocator with an empty `scores` list and they will be marked passthrough.
pub fn evaluate_tensor_quality(
    weight: &InlineArray,
    group_size: i32,
    bits_candidates: &[i32],
) -> Vec<(i32, f64)> {
    evaluate_tensor_quality_weighted(weight, None, group_size, bits_candidates)
}

/// Validate a 1-D calibration importance slice (`len == expected_len`,
/// all values finite and `>= 0.0`, finite positive sum) and return its mean.
fn validate_importance_slice(values: &[f32], expected_len: i32) -> Option<f64> {
    if expected_len <= 0 || values.len() != expected_len as usize {
        return None;
    }
    let mut sum = 0.0f64;
    for &v in values {
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        sum += f64::from(v);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    Some(sum / values.len() as f64)
}

/// Evaluate reconstruction quality for a weight tensor `[..., in_features]`
/// weighted by an optional 1-D calibration importance vector `[in_features]`
/// (such as activation squared norms `E[x^2]` from an imatrix pass).
///
/// When `importance` is `None` or invalid (wrong rank/length, non-finite,
/// negative, or all-zero), falls back to uniform unweighted
/// `NRMSE + (1 - cosine_similarity)` matching [`evaluate_tensor_quality`].
pub fn evaluate_tensor_quality_weighted(
    weight: &InlineArray,
    importance: Option<&InlineArray>,
    group_size: i32,
    bits_candidates: &[i32],
) -> Vec<(i32, f64)> {
    assert!(
        !bits_candidates.is_empty(),
        "bits_candidates must not be empty"
    );
    assert!(
        weight.ndim() >= 2,
        "evaluate_tensor_quality requires a matrix (ndim >= 2)"
    );

    weight.eval();
    let orig_f32 = weight.as_dtype(crate::compat::Dtype::Float32.as_i32());

    // Validate and build flattened sqrt(importance) matching `orig_f32` when provided.
    let expected_len = orig_f32.dim(-1);
    let sqrt_imp_flat = importance.and_then(|imp| {
        if imp.ndim() != 1 || imp.dim(0) != expected_len {
            tracing::warn!(
                imp_ndim = imp.ndim(),
                imp_len = if imp.ndim() >= 1 { imp.dim(0) } else { 0 },
                expected_len,
                "ignoring malformed calibration importance vector (rank/length mismatch); falling back to unweighted evaluation"
            );
            return None;
        }
        let mut imp_f32 = imp.as_dtype(crate::compat::Dtype::Float32.as_i32());
        imp_f32.eval();
        let values = imp_f32.to_f32_vec(expected_len as usize)?;
        if validate_importance_slice(&values, expected_len).is_none() {
            tracing::warn!(
                "ignoring invalid calibration importance vector (non-finite, negative, or all-zero); falling back to unweighted evaluation"
            );
            return None;
        }
        let non_neg = crate::compat::ops::maximum(&imp_f32, &InlineArray::from_f32(0.0));
        let sw = non_neg.sqrt();
        let bcast = crate::compat::ops::broadcast_to(&sw, orig_f32.shape());
        let flat = bcast.flatten(0, -1);
        flat.eval();
        Some(flat)
    });

    let flat_orig_raw = orig_f32.flatten(0, -1);
    let flat_orig = match sqrt_imp_flat.as_ref() {
        Some(sw) => flat_orig_raw.multiply(sw),
        None => flat_orig_raw,
    };
    flat_orig.eval();

    let mut results: Vec<(i32, f64)> = Vec::with_capacity(bits_candidates.len());

    for &bits in bits_candidates {
        let (packed, scales, biases) = weight.quantize_weights(group_size, bits);
        let recon = packed.dequantize(&scales, &biases, group_size, bits);
        let recon_f32 = recon.as_dtype(crate::compat::Dtype::Float32.as_i32());
        let flat_recon_raw = recon_f32.flatten(0, -1);
        let flat_recon = match sqrt_imp_flat.as_ref() {
            Some(sw) => flat_recon_raw.multiply(sw),
            None => flat_recon_raw,
        };

        flat_recon.eval();
        let score = quality_score(&flat_orig, &flat_recon);
        results.push((bits, score));
    }

    // Guarantee ascending-bits order for the allocator.
    results.sort_by_key(|(b, _)| *b);
    results
}

/// Compute NRMSE + (1 − cosine_similarity) for two 1-D f32 arrays.
///
/// Both arrays must already be evaluated.
fn quality_score(orig: &InlineArray, recon: &InlineArray) -> f64 {
    let diff = orig.subtract(recon);

    // NRMSE: sqrt(mean(diff²)) / sqrt(mean(orig²))
    let nrmse_num = diff.square().mean_all().sqrt();
    let nrmse_den = orig.square().mean_all().sqrt();

    // Cosine similarity: (a · b) / (‖a‖ × ‖b‖)
    let dot = orig.multiply(recon).sum_all();
    let norm_orig = orig.norm_l2(0, false);
    let norm_recon = recon.norm_l2(0, false);
    let norms_product = norm_orig.multiply(&norm_recon);

    // Batch-eval all scalars in a single GPU submission.
    nrmse_num.eval();
    nrmse_den.eval();
    dot.eval();
    norms_product.eval();

    let nn = nrmse_num.item_f32() as f64;
    let nd = nrmse_den.item_f32() as f64;
    let d = dot.item_f32() as f64;
    let np = norms_product.item_f32() as f64;

    let nrmse = if nd > 1e-12 { nn / nd } else { 0.0 };
    let cosine = if np > 1e-12 {
        (d / np).clamp(-1.0, 1.0)
    } else {
        1.0 // zero-norm tensor: treat as perfectly reconstructed
    };

    nrmse + (1.0 - cosine)
}

// ── Bit allocation ────────────────────────────────────────────────────────────

/// Assign per-tensor bit-widths to meet a target average bits-per-weight.
///
/// # Algorithm
///
/// 1. Critical tensors (matched by [`is_critical_tensor`] or `critical_tensors`
///    fragments) are pinned to the highest candidate bit-width (usually 8-bit).
/// 2. All other tensors start at the lowest candidate bit-width.
/// 3. Current BPW = Σ(param_count × bits) / Σ(param_count).
/// 4. While BPW < `target_bpw`: upgrade the tensor with the worst quality
///    score at its current bit-width to the next higher candidate.  Ties are
///    broken by parameter count (larger tensor upgraded first).
/// 5. Stop when the budget is met or all tensors are at maximum bits.
///
/// # Parameters
///
/// - `tensor_scores`: `(name, param_count, [(bits, score)])` tuples.  The inner
///   bits/score list must be sorted ascending by bits (as returned by
///   [`evaluate_tensor_quality`]).  An empty inner list signals passthrough
///   (no quantization, e.g. 1-D vectors).
/// - `target_bpw`: desired average bits per weight, e.g. `4.0`.
/// - `critical_tensors`: additional name fragments to force to the highest
///   available bit-width, supplementing [`is_critical_tensor`].
pub fn allocate_bits_for_bpw(
    tensor_scores: &TensorScores,
    target_bpw: f32,
    critical_tensors: &[&str],
) -> Vec<TensorQuant> {
    allocate_bits_impl(
        tensor_scores,
        target_bpw,
        critical_tensors,
        |_, _, scores, step| scores[step].1,
    )
}

/// Calibrated bit-width allocator that prioritizes upgrades by marginal
/// calibration-weighted quality improvement per added parameter bit:
///
/// `utility = (score[s] - score[s + 1]) * importance_scale[name] / ((bits[s + 1] - bits[s]) * param_count)`.
///
/// This upgrades sensitive/high-importance layers with small parameter overhead
/// (e.g. attention projections or sensitive MLP matrices) before spending bits
/// on large, insensitive tensors.
pub fn allocate_bits_for_bpw_calibrated(
    tensor_scores: &TensorScores,
    importance_scale: &std::collections::HashMap<String, f64>,
    target_bpw: f32,
    critical_tensors: &[&str],
) -> Vec<TensorQuant> {
    allocate_bits_impl(
        tensor_scores,
        target_bpw,
        critical_tensors,
        |name, param_count, scores, step| {
            let cur = scores[step];
            let nxt = scores[step + 1];
            let delta_score = (cur.1 - nxt.1).max(0.0);
            let delta_bits = (nxt.0 - cur.0).max(1) as f64;
            let raw_imp = importance_scale.get(name).copied().unwrap_or(1.0);
            let imp = if raw_imp.is_finite() && raw_imp >= 0.0 {
                raw_imp
            } else {
                1.0
            };
            let cost = delta_bits * (param_count.max(1) as f64);
            let utility = (delta_score * imp) / cost;
            if utility.is_finite() { utility } else { 0.0 }
        },
    )
}

fn allocate_bits_impl<F>(
    tensor_scores: &TensorScores,
    target_bpw: f32,
    critical_tensors: &[&str],
    priority: F,
) -> Vec<TensorQuant>
where
    F: Fn(&str, usize, &[(i32, f64)], usize) -> f64,
{
    if tensor_scores.is_empty() {
        return Vec::new();
    }

    let n = tensor_scores.len();
    // Each element is the index into the tensor's scores list for its current
    // bit-width assignment.
    let mut bits_step: Vec<usize> = vec![0; n];

    // --- Initial pass: pin critical tensors to highest available bits. ---
    for (i, (name, _, scores)) in tensor_scores.iter().enumerate() {
        if scores.is_empty() {
            // Passthrough tensor (non-matrix or explicit skip).
            continue;
        }
        let forced =
            is_critical_tensor(name) || critical_tensors.iter().any(|pat| name.contains(pat));
        if forced {
            // Find the step for bits >= 8, or clamp to the last step.
            let high_step = scores
                .iter()
                .position(|(b, _)| *b >= 8)
                .unwrap_or(scores.len() - 1);
            bits_step[i] = high_step;
        }
    }

    // --- Greedy upgrade loop ---
    loop {
        let bpw = effective_bpw(tensor_scores, &bits_step);
        if bpw >= target_bpw as f64 {
            break;
        }

        // Find the non-critical, upgradeable tensor with the highest upgrade priority.
        let candidate = tensor_scores
            .iter()
            .enumerate()
            .filter(|(i, (name, _, scores))| {
                // Skip passthrough tensors.
                if scores.is_empty() {
                    return false;
                }
                // Skip critical tensors (already pinned to high bits).
                let forced = is_critical_tensor(name)
                    || critical_tensors.iter().any(|pat| name.contains(pat));
                if forced {
                    return false;
                }
                // Skip tensors already at the highest candidate.
                bits_step[*i] + 1 < scores.len()
            })
            .map(|(i, (name, param_count, scores))| {
                let p = priority(name, *param_count, scores, bits_step[i]);
                (i, p, *param_count)
            })
            .max_by(|(_, score_a, count_a), (_, score_b, count_b)| {
                score_a
                    .total_cmp(score_b)
                    .then_with(|| count_b.cmp(count_a))
            });

        match candidate {
            Some((idx, _, _)) => bits_step[idx] += 1,
            None => break, // all tensors are at max bits
        }
    }

    // --- Build output ---
    tensor_scores
        .iter()
        .enumerate()
        .map(|(i, (name, param_count, scores))| {
            let (bits, quality_score) = if scores.is_empty() {
                (BITS_PASSTHROUGH, 0.0)
            } else {
                scores[bits_step[i]]
            };
            TensorQuant {
                name: name.clone(),
                bits,
                group_size: DEFAULT_GROUP_SIZE,
                param_count: *param_count,
                quality_score,
            }
        })
        .collect()
}

/// Compute the effective average bits-per-weight across all tensors.
///
/// Passthrough tensors (empty scores / `bits == 0`) count as 16 bits (bf16).
fn effective_bpw(tensor_scores: &TensorScores, bits_step: &[usize]) -> f64 {
    let mut total_weighted: f64 = 0.0;
    let mut total_params: f64 = 0.0;
    for (i, (_, param_count, scores)) in tensor_scores.iter().enumerate() {
        let pc = *param_count as f64;
        let bits = if scores.is_empty() {
            16.0
        } else {
            scores[bits_step[i]].0 as f64
        };
        total_weighted += pc * bits;
        total_params += pc;
    }
    if total_params > 0.0 {
        total_weighted / total_params
    } else {
        0.0
    }
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// A single entry scheduled for a safetensors shard.
struct ShardRecord<'a> {
    /// Index into the originating `assignments` slice.
    idx: usize,
    /// Borrowed reference to the source weight array.
    array: &'a InlineArray,
    /// Conservative byte-size estimate used for shard budget tracking.
    byte_estimate: u64,
}

// ── Quantize and save ─────────────────────────────────────────────────────────

/// Quantize a model and write it as MLX-compatible safetensors shards.
///
/// # Output layout
///
/// Quantized weights produce three safetensors keys:
/// - `{name}` — packed integer weights
/// - `{name}.scales` — per-group f16 scales
/// - `{name}.biases` — per-group f16 zero-points
///
/// This layout matches `mlx.core.quantize` output and is loadable by
/// `mlx.core.dequantize` and `mlx.nn.QuantizedLinear`.
///
/// Passthrough tensors (`bits == BITS_PASSTHROUGH`) are saved verbatim.
///
/// Shards are named `model-00001-of-NNNNN.safetensors` and are capped at
/// 5 GiB each.  A `model.safetensors.index.json` weight-map is written
/// alongside the shards.
///
/// # Errors
///
/// Returns `Err(String)` if any filesystem operation fails or if an assignment
/// references a weight name absent from `weights`.
pub fn quantize_and_save_mlx(
    weights: &HashMap<String, InlineArray>,
    assignments: &[TensorQuant],
    output_dir: &Path,
    group_size: i32,
) -> RuntimeResult<()> {
    quantize_and_save_mlx_with_overrides(
        weights,
        &HashMap::new(),
        assignments,
        output_dir,
        group_size,
    )
}

fn quantize_and_save_mlx_with_overrides(
    weights: &HashMap<String, InlineArray>,
    passthrough_overrides: &HashMap<String, InlineArray>,
    assignments: &[TensorQuant],
    output_dir: &Path,
    group_size: i32,
) -> RuntimeResult<()> {
    std::fs::create_dir_all(output_dir).map_err(|e| {
        RuntimeError::Weights(format!(
            "failed to create output dir '{}: {e}",
            output_dir.display()
        ))
    })?;

    // --- Estimate per-assignment byte sizes for shard partitioning ---
    let mut records: Vec<ShardRecord<'_>> = Vec::with_capacity(assignments.len());

    for (idx, assignment) in assignments.iter().enumerate() {
        let array = if assignment.bits == BITS_PASSTHROUGH {
            passthrough_overrides
                .get(&assignment.name)
                .or_else(|| weights.get(&assignment.name))
        } else {
            weights.get(&assignment.name)
        }
        .ok_or_else(|| {
            RuntimeError::Weights(format!(
                "weight '{}' in assignment not found in weights map",
                assignment.name
            ))
        })?;

        let effective_gs = if group_size > 0 {
            group_size
        } else {
            assignment.group_size
        };
        if assignment.bits != BITS_PASSTHROUGH && effective_gs <= 0 {
            return Err(RuntimeError::Config(format!(
                "invalid group_size {effective_gs} for quantized tensor '{}'",
                assignment.name
            )));
        }

        let byte_estimate = if assignment.bits == BITS_PASSTHROUGH {
            array.size() as u64 * dtype_element_bytes(array.dtype_raw())
        } else {
            let n = array.size() as u64;
            let packed_bytes = (n * assignment.bits as u64).div_ceil(8);
            let n_groups = n.div_ceil(effective_gs as u64);
            // scales + biases: f16 each, one per group.
            let sb_bytes = n_groups * 2 * 2;
            packed_bytes + sb_bytes
        };

        records.push(ShardRecord {
            idx,
            array,
            byte_estimate,
        });
    }

    // --- Partition into shards ---
    let shards = partition_into_shards(&records, SHARD_SIZE_BYTES);
    let n_shards = shards.len();

    // weight_map: tensor key → shard filename
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();

    for (shard_num, shard_record_indices) in shards.iter().enumerate() {
        let shard_filename = format!("model-{:05}-of-{:05}.safetensors", shard_num + 1, n_shards);
        let shard_path = output_dir.join(&shard_filename);
        let shard_path_str = shard_path.to_str().ok_or_else(|| {
            RuntimeError::Weights(format!("non-UTF-8 path: {}", shard_path.display()))
        })?;

        // Materialise quantized arrays for this shard.
        // We need owned storage for packed/scales/biases so the references
        // passed to save_safetensors stay valid.
        let mut owned_arrays: Vec<InlineArray> = Vec::new();
        // (key_string, index into owned_arrays)
        let mut shard_key_indices: Vec<(String, usize)> = Vec::new();

        for &ri in shard_record_indices {
            let rec = &records[ri];
            let assignment = &assignments[rec.idx];

            if assignment.bits == BITS_PASSTHROUGH {
                owned_arrays.push(rec.array.clone());
                let own_idx = owned_arrays.len() - 1;
                shard_key_indices.push((assignment.name.clone(), own_idx));
                weight_map.insert(assignment.name.clone(), shard_filename.clone());
            } else {
                let effective_gs = if group_size > 0 {
                    group_size
                } else {
                    assignment.group_size
                };
                let (packed, scales, biases) =
                    rec.array.quantize_weights(effective_gs, assignment.bits);
                // Force evaluation before passing to save.
                packed.eval();
                scales.eval();
                biases.eval();

                owned_arrays.push(packed);
                let packed_idx = owned_arrays.len() - 1;
                owned_arrays.push(scales);
                let scales_idx = owned_arrays.len() - 1;
                owned_arrays.push(biases);
                let biases_idx = owned_arrays.len() - 1;

                // MLX's layout: the packed tensor keeps its `.weight` name and
                // the scales and biases are its siblings, `{module}.scales`
                // and `{module}.biases`. Suffixing the full tensor name
                // (`{module}.weight.scales`) made checkpoints other MLX loaders can't
                // load (#30).
                let module = module_path(&assignment.name);
                let scales_key = format!("{module}.scales");
                let biases_key = format!("{module}.biases");
                shard_key_indices.push((assignment.name.clone(), packed_idx));
                shard_key_indices.push((scales_key.clone(), scales_idx));
                shard_key_indices.push((biases_key.clone(), biases_idx));

                weight_map.insert(assignment.name.clone(), shard_filename.clone());
                weight_map.insert(scales_key, shard_filename.clone());
                weight_map.insert(biases_key, shard_filename.clone());
            }
        }

        let save_entries: Vec<(&str, &InlineArray)> = shard_key_indices
            .iter()
            .map(|(k, idx)| (k.as_str(), &owned_arrays[*idx]))
            .collect();

        InlineArray::save_safetensors(shard_path_str, &save_entries)
            .map_err(|e| RuntimeError::Weights(e.to_string()))?;
    }

    // --- Write weight-map index ---
    write_weight_map_index(output_dir, &weight_map)?;

    Ok(())
}

/// Write `model.safetensors.index.json`: in tensor-name order, so the file is
/// the same on every run, and atomically (to a sibling file, then renamed), so
/// a reader never sees half of it.
///
/// This crate depends on no other pmetal crate, so it writes the index here
/// rather than through `pmetal_core::safetensors_index`; a test reads what it
/// writes with that module.
fn write_weight_map_index(
    output_dir: &Path,
    weight_map: &BTreeMap<String, String>,
) -> RuntimeResult<()> {
    use std::io::Write as _;

    let index = serde_json::json!({
        "metadata": {
            "format": "pt",
        },
        "weight_map": weight_map,
    });

    let index_path = output_dir.join("model.safetensors.index.json");
    let partial = output_dir.join("model.safetensors.index.json.partial");
    let pretty = serde_json::to_string_pretty(&index).map_err(|e| {
        RuntimeError::Weights(format!("failed to serialise safetensors index: {e}"))
    })?;

    let written = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&partial)?;
        f.write_all(pretty.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&partial, &index_path)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&partial);
        return Err(RuntimeError::Weights(format!(
            "failed to write index file: {e}"
        )));
    }

    Ok(())
}

/// Partition shard records into groups not exceeding `max_bytes` each.
///
/// Respects insertion order; never splits a single record across shards.
fn partition_into_shards<'a>(records: &'a [ShardRecord<'a>], max_bytes: u64) -> Vec<Vec<usize>> {
    let mut shards: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_bytes: u64 = 0;

    for (i, rec) in records.iter().enumerate() {
        // Start a new shard if adding this record would overflow the current
        // one (unless the shard is still empty — a single oversized record
        // must go into its own shard).
        if !current.is_empty() && current_bytes + rec.byte_estimate > max_bytes {
            shards.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(i);
        current_bytes += rec.byte_estimate;
    }

    if !current.is_empty() {
        shards.push(current);
    }
    // Always produce at least one shard so the caller's loop body runs.
    if shards.is_empty() {
        shards.push(Vec::new());
    }
    shards
}

/// Byte-width of one element for a given MLX dtype code.
fn dtype_element_bytes(dtype_raw: i32) -> u64 {
    crate::compat::Dtype::from_raw(dtype_raw).size_in_bytes() as u64
}

/// The module a tensor belongs to: its name without the trailing `.weight`.
/// MLX names a quantized module's scales, biases and config override by this.
fn module_path(tensor_name: &str) -> &str {
    tensor_name.strip_suffix(".weight").unwrap_or(tensor_name)
}

// ── Config writing ────────────────────────────────────────────────────────────

/// Copy `source_config_path` to `output_dir/config.json`, injecting a
/// `"quantization"` block with `group_size`, `bits`, and an override for
/// each module whose bits differ from the default.
///
/// The block follows MLX's convention, which MLX-format loaders (pmetal's
/// included) read: it sits at the top level, and an override is a sibling key named by
/// module path (`"model.layers.0.mlp.down_proj": {"group_size": 64,
/// "bits": 8}`). `per_tensor_overrides` is keyed by tensor name
/// (`….down_proj.weight`), as the quantizer assigns bits.
///
/// # Errors
///
/// Returns `Err(String)` if the source config cannot be read, parsed, or if
/// writing the output fails.
pub fn write_quantization_config(
    source_config_path: &Path,
    output_dir: &Path,
    default_bits: i32,
    group_size: i32,
    per_tensor_overrides: &HashMap<String, i32>,
) -> RuntimeResult<()> {
    let raw = std::fs::read_to_string(source_config_path).map_err(|e| {
        RuntimeError::Weights(format!(
            "failed to read '{}': {e}",
            source_config_path.display()
        ))
    })?;

    let mut json: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| RuntimeError::Weights(format!("failed to parse config.json: {e}")))?;

    // Build the quantization block.
    let mut quant = serde_json::json!({
        "group_size": group_size,
        "bits": default_bits,
    });

    // Only modules that differ from the default get an entry. pmetal used to
    // write these as its own `per_tensor_overrides` map, which other MLX loaders ignore
    // (#30); its loaders still read that for older checkpoints.
    // Passthrough overrides (`BITS_PASSTHROUGH`) write `false`, which both
    // `mlx-lm` and `MlxQuantization` interpret as intentionally unquantized.
    for (tensor, bits) in per_tensor_overrides {
        if *bits == BITS_PASSTHROUGH {
            quant[module_path(tensor)] = serde_json::Value::Bool(false);
        } else if *bits != default_bits {
            quant[module_path(tensor)] = serde_json::json!({
                "group_size": group_size,
                "bits": bits,
            });
        }
    }

    match &mut json {
        serde_json::Value::Object(map) => {
            map.insert("quantization".to_owned(), quant);
        }
        _ => {
            return Err(RuntimeError::Config(
                "config.json root is not a JSON object".to_owned(),
            ));
        }
    }

    std::fs::create_dir_all(output_dir)
        .map_err(|e| RuntimeError::Weights(format!("failed to create output dir: {e}")))?;

    let out_path = output_dir.join("config.json");
    let serialised = serde_json::to_string_pretty(&json)
        .map_err(|e| RuntimeError::Weights(format!("failed to serialise config: {e}")))?;
    std::fs::write(&out_path, &serialised).map_err(|e| {
        RuntimeError::Weights(format!("failed to write '{}': {e}", out_path.display()))
    })?;

    Ok(())
}

// ── Full pipeline ─────────────────────────────────────────────────────────────

/// Run the end-to-end sensitivity-analysis quantization pipeline.
///
/// Combines quality evaluation, bit allocation, safetensors sharding, and
/// config writing in a single call.
///
/// Non-matrix tensors (1-D or scalar) skip quality evaluation and are always
/// passed through verbatim, because `mlx.core.quantize` requires ≥ 2 dims.
/// Critical tensors are pinned to their highest available candidate (≥ 8-bit).
///
/// Returns the per-tensor assignments that were written to disk.
pub fn quantize_model(
    weights: &HashMap<String, InlineArray>,
    source_config_path: &Path,
    output_dir: &Path,
    target_bpw: f32,
    group_size: i32,
    bits_candidates: &[i32],
    extra_critical: &[&str],
) -> RuntimeResult<Vec<TensorQuant>> {
    quantize_model_calibrated(
        weights,
        source_config_path,
        output_dir,
        target_bpw,
        group_size,
        bits_candidates,
        extra_critical,
        None,
    )
}

/// Run the end-to-end sensitivity-analysis quantization pipeline, optionally
/// weighting reconstruction error and bit-upgrade priority by per-tensor
/// calibration importance vectors keyed by HF weight name (`[in_features]`).
#[allow(clippy::too_many_arguments)]
pub fn quantize_model_calibrated(
    weights: &HashMap<String, InlineArray>,
    source_config_path: &Path,
    output_dir: &Path,
    target_bpw: f32,
    group_size: i32,
    bits_candidates: &[i32],
    extra_critical: &[&str],
    importance_map: Option<&HashMap<String, Vec<f32>>>,
) -> RuntimeResult<Vec<TensorQuant>> {
    quantize_model_with_ple(
        weights,
        source_config_path,
        output_dir,
        target_bpw,
        group_size,
        bits_candidates,
        extra_critical,
        importance_map,
        PleQuantMode::Auto,
    )
}

/// Run the end-to-end sensitivity-analysis quantization pipeline with an
/// explicit [`PleQuantMode`] precision override for Per-Layer Embedding (PLE)
/// and n-gram tensors.
#[allow(clippy::too_many_arguments)]
pub fn quantize_model_with_ple(
    weights: &HashMap<String, InlineArray>,
    source_config_path: &Path,
    output_dir: &Path,
    target_bpw: f32,
    group_size: i32,
    bits_candidates: &[i32],
    extra_critical: &[&str],
    importance_map: Option<&HashMap<String, Vec<f32>>>,
    ple_mode: PleQuantMode,
) -> RuntimeResult<Vec<TensorQuant>> {
    if group_size <= 0 {
        return Err(RuntimeError::Config(format!(
            "group_size must be positive, got {group_size}"
        )));
    }
    if let PleQuantMode::Bits(b) = ple_mode
        && !matches!(b, 2 | 3 | 4 | 5 | 6 | 8)
    {
        return Err(RuntimeError::Config(format!(
            "unsupported PLE bit-width {b} (expected 2, 3, 4, 5, 6, or 8)"
        )));
    }

    // Sort deterministically so output is reproducible.
    let mut sorted_names: Vec<&String> = weights.keys().collect();
    sorted_names.sort();

    // Phase 1: evaluate quality for each quantizable weight.
    let mut tensor_scores: TensorScores = Vec::with_capacity(weights.len());
    let mut raw_means: Vec<(String, f64)> = Vec::new();
    let mut passthrough_overrides: HashMap<String, InlineArray> = HashMap::new();
    let mut forced_passthrough_modules: std::collections::HashSet<String> =
        std::collections::HashSet::new();

    for name in &sorted_names {
        let weight = &weights[*name];
        let param_count = weight.size();
        let is_matrix = weight.ndim() >= 2;
        let is_ple = is_ple_tensor(name);

        // MLX quantize requires last dim divisible by group_size and ndim >= 2.
        let last_dim = if is_matrix {
            weight.dim(weight.ndim() - 1)
        } else {
            0
        };
        let quantizable = is_matrix && last_dim >= group_size && last_dim % group_size == 0;

        let is_fused_3d_expert = weight.ndim() == 3
            && (name.contains("experts.gate_up_proj") || name.contains("experts.down_proj"));

        let scores: Vec<(i32, f64)> = if !quantizable || is_multimodal_aux_tensor(name) {
            // Non-matrix, incompatible shape, or auxiliary multimodal tower: passthrough.
            Vec::new()
        } else if is_fused_3d_expert {
            // Fused 3D MoE experts ([E, out, in]): quantize uniformly near target_bpw.
            let target_bits = target_bpw.round().clamp(3.0, 8.0) as i32;
            vec![(target_bits, 0.0)]
        } else if is_ple && matches!(ple_mode, PleQuantMode::Bf16 | PleQuantMode::F16) {
            let target_dtype = match ple_mode {
                PleQuantMode::Bf16 => crate::compat::Dtype::Bfloat16.as_i32(),
                PleQuantMode::F16 => crate::compat::Dtype::Float16.as_i32(),
                _ => unreachable!(),
            };
            let casted = if weight.dtype_raw() == target_dtype {
                weight.clone()
            } else {
                weight.as_dtype(target_dtype)
            };
            passthrough_overrides.insert((*name).clone(), casted);
            forced_passthrough_modules.insert((*name).clone());
            Vec::new()
        } else if is_ple && matches!(ple_mode, PleQuantMode::Bits(_)) {
            let PleQuantMode::Bits(b) = ple_mode else {
                unreachable!();
            };
            vec![(b, 0.0)]
        } else if is_critical_tensor(name) || extra_critical.iter().any(|p| name.contains(p)) {
            // Critical: fixed to highest candidate, skip slow evaluation.
            let high_bits = bits_candidates.iter().max().copied().unwrap_or(8);
            vec![(high_bits, 0.0)]
        } else if let Some(imp_vec) = importance_map.and_then(|m| m.get(name.as_str()))
            && let Some(mean) = validate_importance_slice(imp_vec, last_dim)
        {
            raw_means.push(((*name).clone(), mean));
            let imp_arr = InlineArray::from_slice(imp_vec, &[imp_vec.len() as i32]);
            evaluate_tensor_quality_weighted(weight, Some(&imp_arr), group_size, bits_candidates)
        } else {
            evaluate_tensor_quality(weight, group_size, bits_candidates)
        };

        tensor_scores.push(((*name).clone(), param_count, scores));
    }

    // Phase 2: allocate bits (calibrated by normalized mean importance when present).
    let mut importance_scale: HashMap<String, f64> = HashMap::new();
    if !raw_means.is_empty() {
        let avg_mean = raw_means.iter().map(|(_, m)| *m).sum::<f64>() / raw_means.len() as f64;
        let denom = if avg_mean > 0.0 && avg_mean.is_finite() {
            avg_mean
        } else {
            1.0
        };
        for (name, mean) in raw_means {
            importance_scale.insert(name, mean / denom);
        }
    }

    let mut assignments = if importance_scale.is_empty() {
        allocate_bits_for_bpw(&tensor_scores, target_bpw, extra_critical)
    } else {
        allocate_bits_for_bpw_calibrated(
            &tensor_scores,
            &importance_scale,
            target_bpw,
            extra_critical,
        )
    };
    for assignment in &mut assignments {
        assignment.group_size = group_size;
    }

    // Phase 3: quantize and save.
    quantize_and_save_mlx_with_overrides(
        weights,
        &passthrough_overrides,
        &assignments,
        output_dir,
        group_size,
    )?;

    // Phase 4: write config.
    //
    // Compute the modal bit-width as the default for the config (keeps the
    // override table small for homogeneous models).
    let default_bits = {
        let mut freq: HashMap<i32, usize> = HashMap::new();
        for a in &assignments {
            if a.bits != BITS_PASSTHROUGH {
                *freq.entry(a.bits).or_insert(0) += 1;
            }
        }
        freq.into_iter()
            .max_by_key(|(_, count)| *count)
            .map(|(bits, _)| bits)
            .unwrap_or(4)
    };

    let mut per_tensor_overrides: HashMap<String, i32> = assignments
        .iter()
        .filter(|a| a.bits != BITS_PASSTHROUGH && a.bits != default_bits)
        .map(|a| (a.name.clone(), a.bits))
        .collect();
    for passthrough_key in forced_passthrough_modules {
        per_tensor_overrides.insert(passthrough_key, BITS_PASSTHROUGH);
    }

    write_quantization_config(
        source_config_path,
        output_dir,
        default_bits,
        group_size,
        &per_tensor_overrides,
    )?;

    Ok(assignments)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The index this crate writes is read back by the shared index module,
    /// whole, and is the same bytes on every write.
    #[test]
    fn the_written_index_is_read_by_the_shared_module() {
        let dir = tempfile::tempdir().unwrap();
        let map: BTreeMap<String, String> = [
            ("b.weight", "model-00002-of-00002.safetensors"),
            ("a.weight", "model-00001-of-00002.safetensors"),
        ]
        .into_iter()
        .map(|(t, s)| (t.to_owned(), s.to_owned()))
        .collect();
        write_weight_map_index(dir.path(), &map).unwrap();
        let path = dir.path().join("model.safetensors.index.json");
        let first = std::fs::read(&path).unwrap();
        let read = pmetal_core::safetensors_index::ShardIndex::parse(&first).unwrap();
        assert_eq!(read.weight_map, map);
        assert_eq!(
            read.shards(),
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ]
        );
        write_weight_map_index(dir.path(), &map).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), first);
        assert!(
            !dir.path()
                .join("model.safetensors.index.json.partial")
                .exists()
        );
    }

    // ── MLX checkpoint layout (#30) ───────────────────────────────────────────

    #[test]
    fn module_path_drops_the_weight_suffix_only() {
        assert_eq!(
            module_path("model.layers.0.mlp.down_proj.weight"),
            "model.layers.0.mlp.down_proj"
        );
        assert_eq!(
            module_path("model.layers.0.mlp.gate"),
            "model.layers.0.mlp.gate"
        );
    }

    /// Overrides are written MLX's way, and read back by the same parser
    /// pmetal's own loaders use, so the two can't drift apart.
    #[test]
    fn config_overrides_are_mlx_module_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let source = dir.join("source.json");
        std::fs::write(&source, r#"{"model_type": "qwen3"}"#).unwrap();

        let overrides = HashMap::from([
            ("model.layers.0.mlp.down_proj.weight".to_string(), 8),
            ("model.layers.1.mlp.up_proj.weight".to_string(), 4),
        ]);
        write_quantization_config(&source, dir, 4, 64, &overrides).unwrap();

        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let quant = &written["quantization"];
        assert!(quant.get("per_tensor_overrides").is_none());
        assert_eq!(
            quant["model.layers.0.mlp.down_proj"],
            serde_json::json!({"group_size": 64, "bits": 8})
        );
        assert!(
            quant.get("model.layers.1.mlp.up_proj").is_none(),
            "default-width modules get no entry"
        );

        let parsed =
            crate::native_weight::MlxQuantization::from_json(quant, |p| Some(p.to_string()))
                .expect("MLX parser accepts the block");
        assert_eq!(
            parsed
                .params_for("model.layers.0.mlp.down_proj")
                .unwrap()
                .bits,
            8
        );
        assert_eq!(
            parsed
                .params_for("model.layers.1.mlp.up_proj")
                .unwrap()
                .bits,
            4
        );
    }

    // ── is_critical_tensor ────────────────────────────────────────────────────

    #[test]
    fn critical_tensor_exact_keys() {
        assert!(is_critical_tensor("model.norm.weight"));
        assert!(is_critical_tensor("model.embed_tokens.weight"));
        assert!(is_critical_tensor("lm_head.weight"));
    }

    #[test]
    fn critical_tensor_norm_variants() {
        assert!(is_critical_tensor("model.layers.0.input_layernorm.weight"));
        assert!(is_critical_tensor(
            "model.layers.0.post_attention_layernorm.weight"
        ));
        assert!(is_critical_tensor("model.layers.0.ln_1.weight"));
        assert!(is_critical_tensor("transformer.h.0.ln_2.bias"));
        // .norm. variant
        assert!(is_critical_tensor("model.layers.0.self_attn.q_norm.weight"));
    }

    #[test]
    fn critical_tensor_gate_and_gdn() {
        assert!(is_critical_tensor("model.layers.0.mlp.gate.weight"));
        assert!(is_critical_tensor(
            "model.layers.0.mlp.experts.12.gate_proj.weight"
        ));
        assert!(is_critical_tensor("model.layers.0.linear_attn.a_log"));
        assert!(is_critical_tensor("model.layers.0.linear_attn.A_log"));
        assert!(is_critical_tensor("model.layers.0.linear_attn.dt_bias"));
        assert!(is_critical_tensor(
            "model.layers.0.linear_attn.conv1d.weight"
        ));
    }

    /// The Qwen3.5 shared expert's gate is a `[1, hidden]` logit that scales
    /// the whole shared expert in every layer; MLX's converter keeps it at 8 bits
    /// beside the router, and this quantizer keeps both out of the low-bit
    /// allocation.
    #[test]
    fn critical_tensor_shared_expert_gate() {
        assert!(is_critical_tensor(
            "model.language_model.layers.3.mlp.shared_expert_gate.weight"
        ));
        assert!(!is_critical_tensor(
            "model.layers.3.mlp.shared_expert.gate_proj.weight"
        ));
    }

    #[test]
    fn non_critical_tensor_examples() {
        assert!(!is_critical_tensor(
            "model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(!is_critical_tensor("model.layers.0.mlp.down_proj.weight"));
        assert!(!is_critical_tensor("model.layers.0.mlp.up_proj.weight"));
        assert!(!is_critical_tensor("model.layers.0.mlp.gate_proj.weight"));
    }

    // ── effective_bpw ─────────────────────────────────────────────────────────

    #[test]
    fn effective_bpw_uniform_4bit() {
        let scores: TensorScores = vec![
            ("a".into(), 100, vec![(4, 0.01)]),
            ("b".into(), 200, vec![(4, 0.02)]),
        ];
        let steps = vec![0, 0];
        let bpw = effective_bpw(&scores, &steps);
        assert!((bpw - 4.0).abs() < 1e-9, "expected 4.0, got {bpw}");
    }

    #[test]
    fn effective_bpw_mixed() {
        // 100-param tensor at 4-bit, 100-param tensor at 8-bit → 6.0 BPW.
        let scores: TensorScores = vec![
            ("a".into(), 100, vec![(4, 0.05), (8, 0.0)]),
            ("b".into(), 100, vec![(4, 0.05), (8, 0.0)]),
        ];
        let steps = vec![0, 1]; // a at step 0 (4-bit), b at step 1 (8-bit)
        let bpw = effective_bpw(&scores, &steps);
        assert!((bpw - 6.0).abs() < 1e-9, "expected 6.0, got {bpw}");
    }

    #[test]
    fn effective_bpw_counts_passthrough_as_bf16() {
        let scores: TensorScores = vec![
            ("a".into(), 100, vec![]),
            ("b".into(), 100, vec![(4, 0.02)]),
        ];
        let steps = vec![0, 0];
        let bpw = effective_bpw(&scores, &steps);
        assert!((bpw - 10.0).abs() < 1e-9, "expected 10.0, got {bpw}");
    }

    // ── allocate_bits_for_bpw ─────────────────────────────────────────────────

    #[test]
    fn allocate_critical_always_high() {
        // Critical tensor must end up at 8-bit even with a very low target BPW.
        let scores: TensorScores = vec![
            ("model.norm.weight".into(), 1024, vec![(4, 0.1), (8, 0.0)]),
            (
                "model.layers.0.mlp.down_proj.weight".into(),
                4096,
                vec![(4, 0.05), (8, 0.01)],
            ),
        ];
        let result = allocate_bits_for_bpw(&scores, 2.0, &[]);
        let norm = result
            .iter()
            .find(|t| t.name == "model.norm.weight")
            .unwrap();
        assert_eq!(norm.bits, 8, "critical tensor must be pinned to 8-bit");
    }

    #[test]
    fn allocate_upgrades_worst_quality_first() {
        // Two equal-size non-critical tensors.  down_proj has much worse
        // quality at 4-bit (score 0.50 vs 0.01) and should be upgraded first.
        //
        // At BPW=6.0 with two equal-size tensors and only [4, 8] as candidates,
        // exactly one upgrade is needed: (4+8)/2 = 6.0. The greedy allocator
        // should choose down_proj (higher score → worse quality).
        let scores: TensorScores = vec![
            (
                "model.layers.0.mlp.gate_proj.weight".into(),
                1024,
                vec![(4, 0.01), (8, 0.0)],
            ),
            (
                "model.layers.0.mlp.down_proj.weight".into(),
                1024,
                vec![(4, 0.50), (8, 0.0)],
            ),
        ];
        // Target 6 BPW — one upgrade needed; down_proj should receive it.
        let result = allocate_bits_for_bpw(&scores, 6.0, &[]);
        let gate_proj = result
            .iter()
            .find(|t| t.name.contains("gate_proj"))
            .unwrap();
        let down_proj = result
            .iter()
            .find(|t| t.name.contains("down_proj"))
            .unwrap();
        assert_eq!(
            down_proj.bits, 8,
            "worst-quality tensor should be upgraded first"
        );
        assert_eq!(
            gate_proj.bits, 4,
            "better-quality tensor should remain at lower bits"
        );

        // At BPW=8 both tensors must be at 8-bit.
        let result_high = allocate_bits_for_bpw(&scores, 8.0, &[]);
        for t in &result_high {
            assert_eq!(t.bits, 8, "at BPW=8 all tensors should reach 8-bit");
        }
    }

    #[test]
    fn allocate_passthrough_for_empty_scores() {
        // A tensor with an empty scores list should become BITS_PASSTHROUGH.
        let scores: TensorScores = vec![
            ("model.embed_tokens.weight".into(), 512, vec![]),
            (
                "model.layers.0.mlp.down_proj.weight".into(),
                4096,
                vec![(4, 0.02), (8, 0.0)],
            ),
        ];
        let result = allocate_bits_for_bpw(&scores, 4.0, &[]);
        let embed = result
            .iter()
            .find(|t| t.name == "model.embed_tokens.weight")
            .unwrap();
        assert_eq!(embed.bits, BITS_PASSTHROUGH);
    }

    // ── dtype_element_bytes ───────────────────────────────────────────────────

    #[test]
    fn dtype_bytes_spot_checks() {
        assert_eq!(
            dtype_element_bytes(crate::compat::Dtype::Float32.as_i32()),
            4
        );
        assert_eq!(
            dtype_element_bytes(crate::compat::Dtype::Bfloat16.as_i32()),
            2
        );
        assert_eq!(dtype_element_bytes(crate::compat::Dtype::Uint8.as_i32()), 1);
        assert_eq!(
            dtype_element_bytes(crate::compat::Dtype::Float16.as_i32()),
            2
        );
    }

    // ── partition_into_shards ─────────────────────────────────────────────────

    #[test]
    fn partition_splits_at_cap() {
        let dummy = InlineArray::from_f32(0.0);
        // Build two records that together exceed SHARD_SIZE_BYTES.
        let records = [
            ShardRecord {
                idx: 0,
                array: &dummy,
                byte_estimate: 3 * 1024 * 1024 * 1024,
            },
            ShardRecord {
                idx: 1,
                array: &dummy,
                byte_estimate: 3 * 1024 * 1024 * 1024,
            },
        ];
        let shards = partition_into_shards(&records, SHARD_SIZE_BYTES);
        assert_eq!(shards.len(), 2, "expected two shards");
        assert_eq!(shards[0], vec![0]);
        assert_eq!(shards[1], vec![1]);
    }

    #[test]
    fn partition_fits_in_one_shard() {
        let dummy = InlineArray::from_f32(0.0);
        let records = [
            ShardRecord {
                idx: 0,
                array: &dummy,
                byte_estimate: 1024,
            },
            ShardRecord {
                idx: 1,
                array: &dummy,
                byte_estimate: 1024,
            },
        ];
        let shards = partition_into_shards(&records, SHARD_SIZE_BYTES);
        assert_eq!(shards.len(), 1);
        assert_eq!(shards[0], vec![0, 1]);
    }

    #[test]
    fn partition_empty_input_returns_one_empty_shard() {
        let empty: &[ShardRecord<'_>] = &[];
        let shards = partition_into_shards(empty, SHARD_SIZE_BYTES);
        assert_eq!(shards.len(), 1);
        assert!(shards[0].is_empty());
    }

    #[test]
    fn weighted_quality_emphasizes_high_importance_columns() {
        // Weight matrix [8, 64] where column 0 spans varied intermediate values
        // while remaining columns span a clean normal range.
        let (rows, cols) = (8usize, 64usize);
        let mut w_data = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                w_data[r * cols + c] = if c == 0 {
                    (r as f32) * 3.17 - 11.3
                } else {
                    ((r * cols + c) as f32 * 0.21).sin() * 0.5
                };
            }
        }
        let w = InlineArray::from_slice(&w_data, &[rows as i32, cols as i32]);

        let mut imp_col0 = vec![0.01f32; cols];
        imp_col0[0] = 100.0;
        let imp_col0 = InlineArray::from_slice(&imp_col0, &[cols as i32]);

        let mut imp_tail = vec![100.0f32; cols];
        imp_tail[0] = 0.0;
        let imp_tail = InlineArray::from_slice(&imp_tail, &[cols as i32]);

        let s_col0 = evaluate_tensor_quality_weighted(&w, Some(&imp_col0), 64, &[4, 8]);
        let s_tail = evaluate_tensor_quality_weighted(&w, Some(&imp_tail), 64, &[4, 8]);
        let s_plain = evaluate_tensor_quality(&w, 64, &[4, 8]);
        assert!(!s_plain.is_empty());
        assert_eq!(s_col0.len(), 2);
        // Column 0's wide range stretches the group's affine scale, so weighting
        // small tail columns penalizes their relative error much more heavily.
        assert!(
            s_tail[0].1 > s_col0[0].1 * 10.0,
            "expected tail-weighted NRMSE >> col0-weighted NRMSE: s_col0={s_col0:?}, s_tail={s_tail:?}"
        );
        assert!(s_col0[1].1 < s_col0[0].1);
        assert!(s_tail[1].1 < s_tail[0].1);
    }

    #[test]
    fn calibrated_allocator_upgrades_high_importance_tensor_first() {
        let scores: TensorScores = vec![
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                1000,
                vec![(4, 0.10), (8, 0.01)],
            ),
            (
                "model.layers.0.mlp.gate_proj.weight".into(),
                1000,
                vec![(4, 0.10), (8, 0.01)],
            ),
        ];
        let mut imp = std::collections::HashMap::new();
        imp.insert("model.layers.0.self_attn.q_proj.weight".to_string(), 10.0);
        imp.insert("model.layers.0.mlp.gate_proj.weight".to_string(), 0.5);

        let plan = allocate_bits_for_bpw_calibrated(&scores, &imp, 6.0, &[]);
        let q = plan.iter().find(|t| t.name.contains("q_proj")).unwrap();
        let g = plan.iter().find(|t| t.name.contains("gate_proj")).unwrap();
        assert_eq!(q.bits, 8);
        assert_eq!(g.bits, 4);
    }

    #[test]
    fn weighted_quality_falls_back_cleanly_on_malformed_or_degenerate_importance() {
        let w_data: Vec<f32> = (0..8 * 64)
            .map(|i| ((i as f32) * 0.13).sin() * 0.75)
            .collect();
        let w = InlineArray::from_slice(&w_data, &[8, 64]);
        let baseline = evaluate_tensor_quality(&w, 64, &[4, 8]);

        let wrong_len = InlineArray::from_slice(&[1.0f32; 32], &[32]);
        assert_eq!(
            evaluate_tensor_quality_weighted(&w, Some(&wrong_len), 64, &[4, 8]),
            baseline
        );

        let all_zero = InlineArray::from_slice(&[0.0f32; 64], &[64]);
        assert_eq!(
            evaluate_tensor_quality_weighted(&w, Some(&all_zero), 64, &[4, 8]),
            baseline
        );

        let mut with_nan = vec![1.0f32; 64];
        with_nan[5] = f32::NAN;
        let with_nan = InlineArray::from_slice(&with_nan, &[64]);
        assert_eq!(
            evaluate_tensor_quality_weighted(&w, Some(&with_nan), 64, &[4, 8]),
            baseline
        );

        let mut with_neg = vec![1.0f32; 64];
        with_neg[5] = -0.25;
        let with_neg = InlineArray::from_slice(&with_neg, &[64]);
        assert_eq!(
            evaluate_tensor_quality_weighted(&w, Some(&with_neg), 64, &[4, 8]),
            baseline
        );
    }

    #[test]
    fn calibrated_allocator_sanitizes_bad_scale_and_prefers_smaller_tie() {
        let scores: TensorScores = vec![
            (
                "model.layers.0.mlp.big.weight".into(),
                2048,
                vec![(4, 0.20), (8, 0.0)],
            ),
            (
                "model.layers.0.mlp.small.weight".into(),
                512,
                vec![(4, 0.20), (8, 0.0)],
            ),
        ];
        // Match raw score deltas proportionally to param count so exact utility ties.
        let mut imp = HashMap::new();
        imp.insert("model.layers.0.mlp.big.weight".to_string(), 4.0);
        imp.insert("model.layers.0.mlp.small.weight".to_string(), 1.0);
        let plan = allocate_bits_for_bpw_calibrated(&scores, &imp, 4.5, &[]);
        let small = plan
            .iter()
            .find(|t| t.name.ends_with("small.weight"))
            .unwrap();
        let big = plan
            .iter()
            .find(|t| t.name.ends_with("big.weight"))
            .unwrap();
        assert_eq!(small.bits, 8, "tie must upgrade smaller tensor first");
        assert_eq!(big.bits, 4);

        // Non-finite importance falls back to 1.0 instead of poisoning max_by.
        let mut bad_imp = HashMap::new();
        bad_imp.insert("model.layers.0.mlp.big.weight".to_string(), f64::NAN);
        bad_imp.insert("model.layers.0.mlp.small.weight".to_string(), 1.0);
        let bad_plan = allocate_bits_for_bpw_calibrated(&scores, &bad_imp, 4.5, &[]);
        assert_eq!(bad_plan.len(), 2);
    }

    #[test]
    fn quantize_model_calibrated_honors_group_size_and_importance_budget() {
        let dir = tempfile::tempdir().unwrap();
        let src_cfg = dir.path().join("src_config.json");
        std::fs::write(&src_cfg, r#"{"model_type":"qwen3"}"#).unwrap();

        let w_data: Vec<f32> = (0..16 * 64)
            .map(|i| ((i as f32) * 0.17).cos() * 0.5)
            .collect();
        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            InlineArray::from_slice(&w_data, &[16, 64]),
        );
        weights.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            InlineArray::from_slice(&w_data, &[16, 64]),
        );

        let mut importance_map = HashMap::new();
        importance_map.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![100.0f32; 64],
        );
        importance_map.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            vec![1.0f32; 64],
        );

        let out_dir = dir.path().join("out_mlx");
        let assignments = quantize_model_calibrated(
            &weights,
            &src_cfg,
            &out_dir,
            6.0,
            32,
            &[4, 8],
            &[],
            Some(&importance_map),
        )
        .unwrap();

        let q = assignments
            .iter()
            .find(|a| a.name.contains("q_proj"))
            .unwrap();
        let g = assignments
            .iter()
            .find(|a| a.name.contains("gate_proj"))
            .unwrap();
        assert_eq!(q.group_size, 32);
        assert_eq!(q.bits, 8);
        assert_eq!(g.bits, 4);

        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(cfg["quantization"]["group_size"], 32);
        assert!(out_dir.join("model.safetensors.index.json").exists());
    }

    #[test]
    fn is_ple_tensor_matches_gemma4_and_qwen4_exp_keys() {
        assert!(is_ple_tensor("model.embed_tokens_per_layer.weight"));
        assert!(is_ple_tensor(
            "model.language_model.embed_tokens_per_layer.weight"
        ));
        assert!(is_ple_tensor("model.per_layer_model_projection.weight"));
        assert!(is_ple_tensor("model.layers.0.per_layer_input_gate.weight"));
        assert!(is_ple_tensor("model.layers.0.per_layer_projection.weight"));
        assert!(is_ple_tensor(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
        ));
        assert!(is_ple_tensor("model.layers.1.ple.key_proj.weight"));
        assert!(is_ple_tensor("model.layers.1.ple.value_proj.weight"));
        assert!(is_ple_tensor("model.layers.1.ple.conv1d.weight"));
        assert!(!is_ple_tensor("model.embed_tokens.weight"));
        assert!(!is_ple_tensor("model.layers.0.self_attn.q_proj.weight"));
    }

    #[test]
    fn quantize_model_with_ple_switches_ple_to_bf16_or_8bit() {
        let dir = tempfile::tempdir().unwrap();
        let src_cfg = dir.path().join("src_config.json");
        std::fs::write(&src_cfg, r#"{"model_type":"gemma4_text"}"#).unwrap();

        let w_data: Vec<f32> = (0..16 * 64)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let ple_data: Vec<f32> = (0..32 * 64)
            .map(|i| ((i as f32) * 0.29).cos() * 0.4)
            .collect();

        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            InlineArray::from_slice(&w_data, &[16, 64]),
        );
        weights.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            InlineArray::from_slice(&w_data, &[16, 64]),
        );
        weights.insert(
            "model.layers.0.mlp.up_proj.weight".to_string(),
            InlineArray::from_slice(&w_data, &[16, 64]),
        );
        weights.insert(
            "model.embed_tokens_per_layer.weight".to_string(),
            InlineArray::from_slice(&ple_data, &[32, 64]),
        );
        weights.insert(
            "model.per_layer_model_projection.weight".to_string(),
            InlineArray::from_slice(&w_data, &[16, 64]),
        );

        // 1. BF16 PLE override with 4-bit body
        let bf16_dir = dir.path().join("out_bf16_ple");
        let assignments = quantize_model_with_ple(
            &weights,
            &src_cfg,
            &bf16_dir,
            4.0,
            64,
            &[4, 8],
            &[],
            None,
            PleQuantMode::Bf16,
        )
        .unwrap();
        let ple = assignments
            .iter()
            .find(|a| a.name == "model.embed_tokens_per_layer.weight")
            .unwrap();
        assert_eq!(ple.bits, BITS_PASSTHROUGH);
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(bf16_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(
            cfg["quantization"]["model.embed_tokens_per_layer"],
            serde_json::Value::Bool(false)
        );
        assert_eq!(
            cfg["quantization"]["model.per_layer_model_projection"],
            serde_json::Value::Bool(false)
        );
        let idx: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(bf16_dir.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        assert!(
            idx["weight_map"]
                .get("model.embed_tokens_per_layer.scales")
                .is_none()
        );
        let loaded = crate::inline_array::load_safetensors_shard(
            bf16_dir
                .join(
                    idx["weight_map"]["model.embed_tokens_per_layer.weight"]
                        .as_str()
                        .unwrap(),
                )
                .to_str()
                .unwrap(),
        )
        .unwrap();
        let (_, ple_arr) = loaded
            .into_iter()
            .find(|(k, _)| k == "model.embed_tokens_per_layer.weight")
            .unwrap();
        assert_eq!(ple_arr.dtype_raw(), crate::compat::Dtype::Bfloat16.as_i32());

        // 2. 8-bit PLE override with 4-bit body
        let q8_dir = dir.path().join("out_q8_ple");
        let assignments = quantize_model_with_ple(
            &weights,
            &src_cfg,
            &q8_dir,
            4.0,
            64,
            &[4, 8],
            &[],
            None,
            PleQuantMode::Bits(8),
        )
        .unwrap();
        let ple = assignments
            .iter()
            .find(|a| a.name == "model.embed_tokens_per_layer.weight")
            .unwrap();
        assert_eq!(ple.bits, 8);
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(q8_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(cfg["quantization"]["bits"], 4);
        assert_eq!(
            cfg["quantization"]["model.embed_tokens_per_layer"]["bits"],
            8
        );
        let qcfg = crate::native_weight::MlxQuantization::from_json(&cfg["quantization"], |p| {
            Some(p.to_string())
        })
        .unwrap();
        assert_eq!(
            qcfg.params_for("model.embed_tokens_per_layer")
                .unwrap()
                .bits,
            8
        );
    }

    #[test]
    fn multimodal_aux_llm_critical_and_fused_3d_expert_quantization() {
        assert!(is_multimodal_aux_tensor(
            "vpm.embeddings.patch_embedding.weight"
        ));
        assert!(is_multimodal_aux_tensor("apm.encoder.layers.0.fc1.weight"));
        assert!(is_multimodal_aux_tensor("tts.emb_code.weight"));
        assert!(is_multimodal_aux_tensor(
            "audio_projection_layer.linear1.weight"
        ));
        assert!(is_multimodal_aux_tensor("resampler.kv_proj.weight"));
        assert!(!is_multimodal_aux_tensor(
            "llm.model.layers.0.self_attn.q_proj.weight"
        ));

        assert!(is_critical_tensor("llm.model.norm.weight"));
        assert!(is_critical_tensor("llm.model.embed_tokens.weight"));
        assert!(is_critical_tensor("llm.lm_head.weight"));

        let dir = tempfile::tempdir().unwrap();
        let src_cfg = dir.path().join("src_config.json");
        std::fs::write(&src_cfg, r#"{"model_type":"minicpmo"}"#).unwrap();

        let make_tensor = |seed: usize, shape: &[i32]| -> InlineArray {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 29 + seed * 17) % 97) as f32 - 48.0) / 48.0)
                .collect();
            InlineArray::from_f32_slice(&vals, shape)
        };
        let mut weights = HashMap::new();
        weights.insert(
            "llm.model.layers.0.mlp.experts.gate_up_proj".into(),
            make_tensor(1, &[2, 128, 64]),
        );
        weights.insert(
            "llm.model.layers.0.mlp.experts.down_proj".into(),
            make_tensor(2, &[2, 64, 64]),
        );
        weights.insert(
            "vpm.encoder.layers.0.mlp.fc1.weight".into(),
            make_tensor(3, &[64, 64]),
        );
        weights.insert("llm.model.norm.weight".into(), make_tensor(4, &[64]));

        let out_dir = dir.path().join("out_q4");
        let assignments = quantize_model_with_ple(
            &weights,
            &src_cfg,
            &out_dir,
            4.0,
            64,
            &[4, 8],
            &[],
            None,
            PleQuantMode::Auto,
        )
        .unwrap();

        let gu = assignments
            .iter()
            .find(|a| a.name == "llm.model.layers.0.mlp.experts.gate_up_proj")
            .unwrap();
        let vpm = assignments
            .iter()
            .find(|a| a.name == "vpm.encoder.layers.0.mlp.fc1.weight")
            .unwrap();
        assert_eq!(gu.bits, 4);
        assert_eq!(vpm.bits, BITS_PASSTHROUGH);

        // Verify saved 3D fused tensor dequantizes closely to original.
        let shard = crate::inline_array::load_safetensors_shard(
            out_dir
                .join("model-00001-of-00001.safetensors")
                .to_str()
                .unwrap(),
        )
        .unwrap();
        let map: HashMap<String, InlineArray> = shard.into_iter().collect();
        let orig = &weights["llm.model.layers.0.mlp.experts.gate_up_proj"];
        let packed = &map["llm.model.layers.0.mlp.experts.gate_up_proj"];
        let scales = &map["llm.model.layers.0.mlp.experts.gate_up_proj.scales"];
        let biases = &map["llm.model.layers.0.mlp.experts.gate_up_proj.biases"];
        let deq = packed.dequantize(scales, biases, 64, 4);
        deq.eval();
        let o = orig.as_slice::<f32>();
        let d = deq.as_slice::<f32>();
        let mse: f64 = o
            .iter()
            .zip(d.iter())
            .map(|(a, b)| f64::from(*a - *b).powi(2))
            .sum::<f64>()
            / o.len() as f64;
        assert!(mse < 0.01, "3D fused 4-bit dequant MSE too high: {mse}");
    }
}
