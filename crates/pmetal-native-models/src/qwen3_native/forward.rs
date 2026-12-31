//! Full-model forward passes: the canonical `forward_step`, the
//! activation-capturing variant for DFlash, and the tree-verify variant for
//! EAGLE-style speculative decoding.

use crate::{InlineArray, RuntimeError, RuntimeResult};

use super::attention::{TreeVerifyInputs, attn_forward, attn_forward_with_tree_ctx};
use super::cache::NativeCache;
use super::mlp_moe::{dense_mlp_forward, gdn_forward_recording, gdn_forward_tree, moe_forward};
use super::mrope::MropeTables;
use super::speculative::{GdnReplay, GdnTreeReplay, commit_tree_gdn};
use super::weights::NativeWeights;

fn check_tree_verify_supported_kv(cache: &NativeCache, op: &str) -> RuntimeResult<()> {
    // Plain bf16 and affine-quantized KV caches (uniform, mixed-bit, and QJL)
    // support custom tree-verify masks and post-verify compaction. Only
    // TurboQuant cold-block attention lacks tree-mask dispatch today.
    if let Some(layer) = cache
        .kv_caches
        .iter()
        .position(|kv| kv.turboquant.is_some())
    {
        return Err(RuntimeError::Config(format!(
            "{op} supports plain bf16 and affine-quantized KV caches; layer {layer} uses TurboQuant KV"
        )));
    }
    Ok(())
}

fn check_rollback_supported_kv(_cache: &NativeCache, _op: &str) -> RuntimeResult<()> {
    // Plain bf16 and affine-quantized KV caches rewind via `kv.offset`.
    // TurboQuant KV caches rewind via snapshot checkpoint restore when a
    // pre-verify snapshot exists, or `QuantizedKvCache::truncate` otherwise.
    Ok(())
}

fn assert_tree_verify_supported_kv(cache: &NativeCache, op: &str) {
    if let Err(err) = check_tree_verify_supported_kv(cache, op) {
        panic!("{err}");
    }
}

pub fn forward_step(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    let (_, logits) = forward_step_hidden(weights, token_ids, cache);
    logits
}

/// Return the last prompt logits while committing only cache state between
/// chunks. The intermediate hidden output stays lazy so MLX can prune the
/// final layer's work downstream of the KV or recurrent state writes.
///
/// # Panics
/// Panics on an empty prompt or a zero chunk size.
pub fn prefill_last_logits(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    mut tokens: &[u32],
    chunk: usize,
) -> InlineArray {
    assert!(!tokens.is_empty(), "prefill needs at least one token");
    assert!(chunk > 0, "a prefill chunk holds at least one token");
    // TurboQuant must attend densely to the entire initial prompt.
    if !cache
        .kv_caches
        .iter()
        .any(|layer| layer.turboquant.is_some())
    {
        while tokens.len() > chunk {
            let (part, rest) = tokens.split_at(chunk);
            let ids = pmetal_runtime::decode::prompt_tokens_to_input(part);
            let hidden = embed_tokens(weights, &ids);
            drop(decoder_trunk(weights, hidden, cache, None, None));
            cache.materialize_states(false);
            if !crate::env_flag::env_flag!("PMETAL_REUSE_PREFILL_CACHE") {
                pmetal_runtime::inline_array::clear_cache();
            }
            tokens = rest;
        }
    }
    forward_step_last(
        weights,
        &pmetal_runtime::decode::prompt_tokens_to_input(tokens),
        cache,
    )
}

/// [`forward_step`]'s logits for the last position alone, `[B, vocab]`.
///
/// The LM head runs over one row instead of `T`: over a 150k-token vocabulary
/// the logits of a long prompt are gigabytes, and all but the last row are
/// discarded by whoever samples.
pub fn forward_step_last(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    let hidden = embed_tokens(weights, token_ids);
    let hidden = decoder_trunk(weights, hidden, cache, None, None);
    lm_head(weights, &pmetal_runtime::decode::last_token_hidden(&hidden)).squeeze(1)
}

/// Forward pass returning both the final normalized hidden states and logits.
///
/// Qwen MTP predictors consume the verifier's final hidden states while the
/// verifier still needs logits for acceptance. Returning both avoids rerunning
/// the native Qwen trunk.
pub fn forward_step_hidden(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> (InlineArray, InlineArray) {
    forward_step_hidden_recording(weights, token_ids, cache, None)
}

/// [`forward_step_hidden`] for a speculative verify. With `gdn_replays`,
/// which it clears first, each GDN layer appends its recurrence inputs, from
/// which [`super::rewind_verify`] can undo any tail of `token_ids`.
pub fn forward_step_hidden_recording(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
    mut gdn_replays: Option<&mut Vec<GdnReplay>>,
) -> (InlineArray, InlineArray) {
    if let Some(replays) = gdn_replays.as_deref_mut() {
        replays.clear();
        // Snapshot TurboQuant ring cursor + cold token count before verify so
        // `try_rollback_cache` can restore exact pre-verify state even if the
        // drafted block triggers ring eviction into the cold store.
        for kv in &mut cache.kv_caches {
            kv.turboquant_checkpoint = kv.turboquant.as_ref().map(|tq| tq.checkpoint());
        }
    }
    let hidden = embed_tokens(weights, token_ids);
    let hidden = decoder_trunk(weights, hidden, cache, None, gdn_replays);
    let logits = lm_head(weights, &hidden);
    (hidden, logits)
}

/// Forward a prompt given as input embeddings, with three positions per
/// token: the prefill of a prompt carrying images or videos, whose media
/// tokens' embeddings have been replaced by vision features.
///
/// `mrope` holds the prompt's `[3, T]` positions (see [`super::mrope`]).
/// Decoding continues at `next_rope_offset`, which is one past the largest
/// position in the prompt rather than its length, so `cache.rope_offset` is
/// set to it; every later token is ordinary RoPE from there.
///
/// Returns the final normalized hidden states and logits.
pub fn forward_embeddings_hidden(
    weights: &NativeWeights,
    embeddings: &InlineArray, // [B, T, hidden]
    mrope: &MropeTables,
    next_rope_offset: i32,
    cache: &mut NativeCache,
) -> (InlineArray, InlineArray) {
    let hidden = embeddings_trunk(weights, embeddings, mrope, next_rope_offset, cache);
    let logits = lm_head(weights, &hidden);
    (hidden, logits)
}

/// [`forward_embeddings_hidden`]'s logits for the last position alone,
/// `[B, vocab]`.
pub fn forward_embeddings_last(
    weights: &NativeWeights,
    embeddings: &InlineArray, // [B, T, hidden]
    mrope: &MropeTables,
    next_rope_offset: i32,
    cache: &mut NativeCache,
) -> InlineArray {
    let hidden = embeddings_trunk(weights, embeddings, mrope, next_rope_offset, cache);
    lm_head(weights, &pmetal_runtime::decode::last_token_hidden(&hidden)).squeeze(1)
}

fn embeddings_trunk(
    weights: &NativeWeights,
    embeddings: &InlineArray,
    mrope: &MropeTables,
    next_rope_offset: i32,
    cache: &mut NativeCache,
) -> InlineArray {
    assert_eq!(
        mrope.len(),
        embeddings.dim(1),
        "one mRoPE position per prompt token"
    );
    let embeddings = embeddings.as_dtype(weights.model_dtype);
    let hidden = decoder_trunk(weights, embeddings, cache, Some(mrope), None);
    cache.rope_offset = next_rope_offset;
    hidden
}

/// Token embeddings, `[B, T, hidden]` in the model dtype.
///
/// For quantized models only the rows `token_ids` name are unpacked, as
/// `mlx.nn.QuantizedEmbedding` does.
pub fn embed_tokens(weights: &NativeWeights, token_ids: &InlineArray) -> InlineArray {
    weights.embed_w.lookup(token_ids)
}

/// Every decoder layer and the final norm: `[B, T, hidden]` embeddings to
/// normalized hidden states. Advances `cache.rope_offset` by `T`. With
/// `gdn_replays`, each GDN layer appends its recurrence inputs.
fn decoder_trunk(
    weights: &NativeWeights,
    mut hidden: InlineArray,
    cache: &mut NativeCache,
    mrope: Option<&MropeTables>,
    mut gdn_replays: Option<&mut Vec<GdnReplay>>,
) -> InlineArray {
    let b = hidden.dim(0);
    let s = hidden.dim(1);
    let dtype = weights.model_dtype;
    let trace_qwen35 = crate::env_flag::env_flag!("PMETAL_TRACE_QWEN35");

    let mut gdn_slot = 0usize;
    let mut attn_slot = 0usize;

    for (layer_idx, lw) in weights.layers.iter().enumerate() {
        if trace_qwen35 {
            tracing::debug!(
                "[QWEN35 TRACE] layer={layer_idx} start linear={} moe={} rope_offset={} seq={s}",
                lw.is_linear,
                lw.is_moe_layer,
                cache.rope_offset
            );
        }
        // Input LayerNorm
        let normed = hidden.rms_norm(Some(&lw.input_ln_w), lw.input_ln_eps);

        let r = if lw.is_linear {
            let result = gdn_forward_recording(
                lw,
                &normed,
                &mut cache.gdn_caches[gdn_slot],
                dtype,
                gdn_replays.as_deref_mut(),
            );
            gdn_slot += 1;
            result
        } else {
            let result = attn_forward_with_tree_ctx(
                lw,
                &normed,
                b,
                s,
                &mut cache.kv_caches[attn_slot],
                cache.rope_offset,
                dtype,
                weights.qjl_matrix.as_ref(),
                None,
                mrope,
            );
            attn_slot += 1;
            result
        };
        if trace_qwen35 {
            tracing::debug!("[QWEN35 TRACE] layer={layer_idx} after_attention");
        }

        // Residual
        let h = hidden.add(&r);

        // Post-attention LayerNorm + MLP (dense or MoE)
        let mlp_in = h.rms_norm(Some(&lw.post_ln_w), lw.post_ln_eps);
        let mlp_out = if lw.is_moe_layer {
            moe_forward(lw, &mlp_in)
        } else {
            dense_mlp_forward(lw, &mlp_in)
        };
        if trace_qwen35 {
            tracing::debug!("[QWEN35 TRACE] layer={layer_idx} after_mlp");
        }

        // Residual
        hidden = h.add(&mlp_out);
    }

    // Advance position counter
    cache.rope_offset += s;

    hidden.rms_norm(Some(&weights.final_norm_w), weights.final_norm_eps)
}

/// The LM head over normalized hidden states, `[.., hidden]` to
/// `[.., vocab]`: the embedding table read as a linear layer when the head is
/// tied.
pub fn lm_head(weights: &NativeWeights, hidden: &InlineArray) -> InlineArray {
    if weights.tie_word_embeddings {
        weights.embed_w.as_linear(hidden)
    } else {
        weights
            .lm_head_w
            .as_ref()
            .expect("an untied model loads an LM head")
            .matmul_from(hidden)
    }
}

/// Variant of [`forward_step`] that tees post-layer hidden states at the
/// indices listed in `tap_layers` into `captured`, in ascending-layer order.
///
/// The extra per-layer check is just a `contains` on a tiny vec and a
/// refcount bump (`InlineArray` is a thin handle around an `mx::array`), so
/// this path is within a few percent of the non-capture `forward_step`. It
/// is intentionally a separate entry point rather than a generic hook so the
/// hot path stays unbranched for non-DFlash callers.
///
/// `captured` is populated in the SAME ORDER as `tap_layers`. Callers that
/// want the concatenated target-hidden tensor for a DFlash draft should
/// concatenate along the last axis after this returns:
///
/// ```rust,no_run
/// use pmetal_runtime::InlineArray;
/// use pmetal_runtime::compat::ops;
///
/// # fn concat_taps(captured: &[InlineArray]) -> InlineArray {
/// let refs: Vec<&InlineArray> = captured.iter().collect();
/// let target_hidden = ops::concatenate_axis(&refs, -1);
/// # target_hidden
/// # }
/// ```
///
/// With `gdn_replays`, which it clears first, each GDN layer appends its
/// recurrence inputs, from which [`super::rewind_verify`] can undo any tail
/// of `token_ids`.
///
/// The logits are `[B, S, vocab]`, or `[B, 1, vocab]` for the last position
/// alone with `last_logits_only`: a prompt's prefill needs one row, and the
/// LM head over every position of a long prompt is gigabytes of logits no
/// one reads.
pub fn forward_step_with_capture(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
    tap_layers: &[usize],
    captured: &mut Vec<InlineArray>,
    mut gdn_replays: Option<&mut Vec<GdnReplay>>,
    last_logits_only: bool,
) -> InlineArray {
    captured.clear();
    if let Some(replays) = gdn_replays.as_deref_mut() {
        replays.clear();
        // Snapshot TurboQuant ring cursor + cold token count before verify so
        // `try_rollback_cache` can restore exact pre-verify state even if the
        // drafted block triggers ring eviction into the cold store.
        for kv in &mut cache.kv_caches {
            kv.turboquant_checkpoint = kv.turboquant.as_ref().map(|tq| tq.checkpoint());
        }
    }
    let b = token_ids.dim(0);
    let s = token_ids.dim(1);
    let dtype = weights.model_dtype;

    let mut hidden = embed_tokens(weights, token_ids);

    let mut gdn_slot = 0usize;
    let mut attn_slot = 0usize;

    for (layer_idx, lw) in weights.layers.iter().enumerate() {
        let normed = hidden.rms_norm(Some(&lw.input_ln_w), lw.input_ln_eps);
        let r = if lw.is_linear {
            let result = gdn_forward_recording(
                lw,
                &normed,
                &mut cache.gdn_caches[gdn_slot],
                dtype,
                gdn_replays.as_deref_mut(),
            );
            gdn_slot += 1;
            result
        } else {
            let result = attn_forward(
                lw,
                &normed,
                b,
                s,
                &mut cache.kv_caches[attn_slot],
                cache.rope_offset,
                dtype,
                weights.qjl_matrix.as_ref(),
            );
            attn_slot += 1;
            result
        };
        let h = hidden.add(&r);
        let mlp_in = h.rms_norm(Some(&lw.post_ln_w), lw.post_ln_eps);
        let mlp_out = if lw.is_moe_layer {
            moe_forward(lw, &mlp_in)
        } else {
            dense_mlp_forward(lw, &mlp_in)
        };
        hidden = h.add(&mlp_out);

        // Tap hidden state POST-residual, matching the DFlash reference's
        // `hidden_states = layer(...)` + `if idx in target_layer_ids:
        // selected_hidden_states.append(hidden_states)` pattern.
        if tap_layers.contains(&layer_idx) {
            captured.push(hidden.clone());
        }
    }

    cache.rope_offset += s;

    if last_logits_only {
        hidden = pmetal_runtime::decode::last_token_hidden(&hidden);
    }
    let hidden = hidden.rms_norm(Some(&weights.final_norm_w), weights.final_norm_eps);
    lm_head(weights, &hidden)
}

/// Tree-verify variant of [`forward_step_with_capture`]. Each token
/// carries its own position id (from the DDTree tree compile) and the
/// target's attention is gated by a custom additive mask encoding the
/// tree visibility. All tapped layers are captured, same as the
/// linear variant, so the DFlash draft can condition its next round
/// on the accepted path's hidden states.
///
/// Supports plain bf16 and affine-quantized KV caches (uniform, mixed-bit,
/// and QJL). TurboQuant KV layers are rejected here because packed cold-block
/// attention does not yet dispatch custom tree masks.
/// Fallible variant of [`forward_step_tree_verify`] that returns a
/// [`RuntimeError::Config`] instead of panicking when the cache uses
/// TurboQuant KV layers.
#[allow(clippy::too_many_arguments)]
pub fn try_forward_step_tree_verify(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
    position_ids: &InlineArray,
    attention_mask: &InlineArray,
    parents: &[i32],
    tap_layers: &[usize],
    captured: &mut Vec<InlineArray>,
    gdn_tree_replays: Option<&mut Vec<GdnTreeReplay>>,
) -> RuntimeResult<InlineArray> {
    try_forward_step_tree_verify_pruned(
        weights,
        token_ids,
        cache,
        position_ids,
        attention_mask,
        parents,
        None,
        tap_layers,
        captured,
        gdn_tree_replays,
    )
}

/// [`try_forward_step_tree_verify`] with optional grammar-bitmask subtree
/// pruning (`alive[t] == false` skips GDN recurrence work for node `t`).
/// Callers should also mask pruned columns/rows in `attention_mask` via
/// [`super::apply_grammar_prune_to_tree_mask`].
#[allow(clippy::too_many_arguments)]
pub fn try_forward_step_tree_verify_pruned(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
    position_ids: &InlineArray,
    attention_mask: &InlineArray,
    parents: &[i32],
    alive: Option<&[bool]>,
    tap_layers: &[usize],
    captured: &mut Vec<InlineArray>,
    gdn_tree_replays: Option<&mut Vec<GdnTreeReplay>>,
) -> RuntimeResult<InlineArray> {
    check_tree_verify_supported_kv(cache, "Qwen tree verify")?;
    let s = token_ids.dim(1) as usize;
    if let Some(mask) = alive {
        if mask.len() != s {
            return Err(RuntimeError::Config(format!(
                "Qwen tree verify: alive mask len {} does not match token count {s}",
                mask.len()
            )));
        }
    }
    Ok(forward_step_tree_verify_inner(
        weights,
        token_ids,
        cache,
        position_ids,
        attention_mask,
        parents,
        alive,
        tap_layers,
        captured,
        gdn_tree_replays,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn forward_step_tree_verify(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
    position_ids: &InlineArray,
    attention_mask: &InlineArray,
    parents: &[i32],
    tap_layers: &[usize],
    captured: &mut Vec<InlineArray>,
    gdn_tree_replays: Option<&mut Vec<GdnTreeReplay>>,
) -> InlineArray {
    forward_step_tree_verify_inner(
        weights,
        token_ids,
        cache,
        position_ids,
        attention_mask,
        parents,
        None,
        tap_layers,
        captured,
        gdn_tree_replays,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_step_tree_verify_inner(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
    position_ids: &InlineArray,
    attention_mask: &InlineArray,
    parents: &[i32],
    alive: Option<&[bool]>,
    tap_layers: &[usize],
    captured: &mut Vec<InlineArray>,
    mut gdn_tree_replays: Option<&mut Vec<GdnTreeReplay>>,
) -> InlineArray {
    assert_tree_verify_supported_kv(cache, "Qwen tree verify");
    captured.clear();
    if let Some(replays) = gdn_tree_replays.as_deref_mut() {
        replays.clear();
    }
    let b = token_ids.dim(0);
    let s = token_ids.dim(1);
    let parents_arr = (!cache.gdn_caches.is_empty()).then(|| {
        assert_eq!(
            parents.len(),
            s as usize,
            "Qwen tree verify: expected {} parent entries, got {}",
            s,
            parents.len()
        );
        assert!(
            gdn_tree_replays.is_some(),
            "Qwen tree verify: hybrid GDN models require `gdn_tree_replays` to commit accepted state"
        );
        InlineArray::from_i32_slice(parents)
    });
    let alive_arr = if !cache.gdn_caches.is_empty() {
        alive.map(|mask| {
            let ints: Vec<i32> = mask.iter().map(|&a| i32::from(a)).collect();
            InlineArray::from_i32_slice(&ints)
        })
    } else {
        None
    };
    let dtype = weights.model_dtype;
    // Compile_tree builds `position_ids` as [1, S] for consistency
    // with `token_ids`. Squeeze the batch axis to 1D — MLX's rope
    // array-offset API expects offset shape `[batch]` where batch is
    // the rope kernel's batch dim. After our [1,H,T,D]→[T,H,1,D]
    // transpose trick, the rope batch dim has T elements.
    let pos_ids_1d = if position_ids.ndim() == 2 && position_ids.dim(0) == 1 {
        position_ids.reshape(&[position_ids.dim(1)])
    } else {
        position_ids.clone()
    };
    let tree_ctx = TreeVerifyInputs {
        pos_ids: &pos_ids_1d,
        attention_mask,
    };

    let mut hidden = embed_tokens(weights, token_ids);

    let mut gdn_slot = 0usize;
    let mut attn_slot = 0usize;

    for (layer_idx, lw) in weights.layers.iter().enumerate() {
        let normed = hidden.rms_norm(Some(&lw.input_ln_w), lw.input_ln_eps);
        let r = if lw.is_linear {
            let result = gdn_forward_tree(
                lw,
                &normed,
                &mut cache.gdn_caches[gdn_slot],
                dtype,
                parents_arr
                    .as_ref()
                    .expect("GDN layer present implies initialized parents_arr"),
                alive_arr.as_ref(),
                gdn_tree_replays.as_deref_mut(),
            );
            gdn_slot += 1;
            result
        } else {
            let result = attn_forward_with_tree_ctx(
                lw,
                &normed,
                b,
                s,
                &mut cache.kv_caches[attn_slot],
                cache.rope_offset,
                dtype,
                weights.qjl_matrix.as_ref(),
                Some(tree_ctx),
                None,
            );
            attn_slot += 1;
            result
        };
        let h = hidden.add(&r);
        let mlp_in = h.rms_norm(Some(&lw.post_ln_w), lw.post_ln_eps);
        let mlp_out = if lw.is_moe_layer {
            moe_forward(lw, &mlp_in)
        } else {
            dense_mlp_forward(lw, &mlp_in)
        };
        hidden = h.add(&mlp_out);

        if tap_layers.contains(&layer_idx) {
            captured.push(hidden.clone());
        }
    }

    // Advance the global rope offset by the full tree length so that
    // `rollback_cache` (which subtracts from BOTH `rope_offset` and
    // each `kv.offset`) leaves the cache in a consistent state when
    // the caller wants to discard the tree write entirely (the
    // tree-pick + linear-commit path). Compact_tree_cache, used by
    // the tree-only commit path, also still works because it
    // unconditionally OVERWRITES `cache.rope_offset` to
    // `past_length + accepted_count`.
    cache.rope_offset += s;

    let hidden = hidden.rms_norm(Some(&weights.final_norm_w), weights.final_norm_eps);
    lm_head(weights, &hidden)
}

/// Compact the target KV cache after a tree-verify round: the verify
/// forward wrote `tree_length` (full tree) keys/values into the cache
/// starting at `past_length`; this function gathers the accepted
/// indices (relative to the tree's local index space 0..tree_length)
/// and rewrites them contiguously at the start of the appended
/// window. Advances `cache.offset` by `accepted_indices.len()` on
/// each layer and sets `cache.rope_offset` accordingly.
///
/// Matches DDTree's `compact_dynamic_cache` but operates on the
/// native `KvLayerCache` buffers directly: we use `take_axis` for the
/// row gather and `slice_set` to write the compacted rows back.
/// Compact both KV and GDN target caches after a tree-verify round, keeping
/// only the accepted branch (`accepted_indices`) and discarding rejected siblings.
pub fn compact_tree_cache_with_gdn(
    cache: &mut NativeCache,
    past_length: i32,
    tree_length: i32,
    accepted_indices: &[usize],
    gdn_tree_replays: Option<&[GdnTreeReplay]>,
) -> pmetal_runtime::RuntimeResult<()> {
    if accepted_indices.is_empty() {
        return Ok(());
    }
    if let Some(replays) = gdn_tree_replays {
        commit_tree_gdn(cache, replays, accepted_indices)?;
    } else if !cache.gdn_caches.is_empty() {
        return Err(pmetal_runtime::RuntimeError::Config(
            "compact_tree_cache_with_gdn: GDN layers require `gdn_tree_replays`".to_string(),
        ));
    }
    compact_tree_cache_kv(cache, past_length, tree_length, accepted_indices);
    Ok(())
}

/// Compact the target KV cache after a tree-verify round (pure-attention models;
/// for hybrid GDN models use [`compact_tree_cache_with_gdn`]).
pub fn compact_tree_cache(
    cache: &mut NativeCache,
    past_length: i32,
    tree_length: i32,
    accepted_indices: &[usize],
) {
    if accepted_indices.is_empty() {
        return;
    }
    assert!(
        cache.gdn_caches.is_empty(),
        "compact_tree_cache called on hybrid GDN cache without `gdn_tree_replays`; use `compact_tree_cache_with_gdn`"
    );
    compact_tree_cache_kv(cache, past_length, tree_length, accepted_indices);
}

fn compact_buffer_axis2(
    buf: &InlineArray,
    idx_arr: &InlineArray,
    past_length: i32,
    keep_len: i32,
) -> InlineArray {
    let b = buf.dim(0);
    let n_kv = buf.dim(1);
    let last = buf.dim(3);
    let kept = buf.take_axis(idx_arr, 2);
    buf.slice_set(
        &kept,
        &[0, 0, past_length, 0],
        &[b, n_kv, past_length + keep_len, last],
    )
}

fn compact_quantized_tuple(
    qt: &mut super::cache::QuantizedTuple,
    idx_arr: &InlineArray,
    past_length: i32,
    keep_len: i32,
) {
    qt.packed = compact_buffer_axis2(&qt.packed, idx_arr, past_length, keep_len);
    qt.scales = compact_buffer_axis2(&qt.scales, idx_arr, past_length, keep_len);
    qt.biases = compact_buffer_axis2(&qt.biases, idx_arr, past_length, keep_len);
}

fn compact_tree_cache_kv(
    cache: &mut NativeCache,
    past_length: i32,
    tree_length: i32,
    accepted_indices: &[usize],
) {
    assert_tree_verify_supported_kv(cache, "Qwen tree cache compaction");
    let keep_len = accepted_indices.len() as i32;
    let kept_indices: Vec<i32> = accepted_indices
        .iter()
        .map(|&i| past_length + i as i32)
        .collect();
    let idx_arr = InlineArray::from_i32_slice(&kept_indices);

    for kv in cache.kv_caches.iter_mut() {
        if let (Some(k_buf), Some(v_buf)) = (kv.keys.take(), kv.values.take()) {
            kv.keys = Some(compact_buffer_axis2(
                &k_buf,
                &idx_arr,
                past_length,
                keep_len,
            ));
            kv.values = Some(compact_buffer_axis2(
                &v_buf,
                &idx_arr,
                past_length,
                keep_len,
            ));
        }
        if let Some(qt) = kv.quantized_keys.as_mut() {
            compact_quantized_tuple(qt, &idx_arr, past_length, keep_len);
        }
        if let Some(qt) = kv.quantized_values.as_mut() {
            compact_quantized_tuple(qt, &idx_arr, past_length, keep_len);
        }
        if let Some(qt) = kv.quantized_keys_hi.as_mut() {
            compact_quantized_tuple(qt, &idx_arr, past_length, keep_len);
        }
        if let Some(qt) = kv.quantized_values_hi.as_mut() {
            compact_quantized_tuple(qt, &idx_arr, past_length, keep_len);
        }
        if let Some(signs) = kv.qjl_signs.take() {
            kv.qjl_signs = Some(compact_buffer_axis2(
                &signs,
                &idx_arr,
                past_length,
                keep_len,
            ));
        }
        if let Some(norms) = kv.qjl_residual_norms.take() {
            kv.qjl_residual_norms = Some(compact_buffer_axis2(
                &norms,
                &idx_arr,
                past_length,
                keep_len,
            ));
        }
        kv.offset = past_length + keep_len;
    }
    cache.rope_offset = past_length + keep_len;
    let _ = tree_length;
}

/// Rollback the target KV state by `n` positions.
///
/// Plain bf16 and affine-quantized KV caches decrement `kv.offset` so later
/// writes overwrite the rejected slots. TurboQuant KV caches roll back via
/// the pre-verify snapshot checkpoint when recorded (preserving exact ring
/// state even across ring evictions), or `QuantizedKvCache::truncate`
/// otherwise.
///
/// Caller is responsible for ensuring the cache is in a quiescent state
/// (no pending ops referencing the rolled-back slots).
pub fn try_rollback_cache(cache: &mut NativeCache, n: i32) -> RuntimeResult<()> {
    if n <= 0 {
        return Ok(());
    }
    check_rollback_supported_kv(cache, "Qwen cache rollback")?;
    cache.rope_offset = cache.rope_offset.saturating_sub(n);
    for kv in cache.kv_caches.iter_mut() {
        if let Some(tq) = kv.turboquant.as_mut() {
            let drop_n = n as usize;
            if let Some(cp) = kv.turboquant_checkpoint.take() {
                tq.rollback_to_checkpoint(&cp, drop_n);
            } else {
                tq.truncate(drop_n);
            }
            kv.offset = tq.offset as i32;
        } else {
            kv.offset = kv.offset.saturating_sub(n);
        }
    }
    Ok(())
}

pub fn rollback_cache(cache: &mut NativeCache, n: i32) {
    if let Err(err) = try_rollback_cache(cache, n) {
        panic!("{err}");
    }
}
