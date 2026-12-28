//! Full-model forward step + prefill/prime/generate wrappers.

use crate::generate::{
    clear_after_eval_and_detach, generate_pipelined, project_lm_head, run_benchmark_trial,
    try_generate_pipelined,
};
use pmetal_runtime::InlineArray;

use super::attention::{attn_forward, build_chunk_mask};
use super::cache::NativeCache;
use super::moe::{mlp_forward, moe_forward};
use super::weights::Ffn;
use super::weights::NativeWeights;

/// Start of the local KV slice for causal attention, or full masked KV
/// when the queries span chunks or require compressed prefill.
fn local_kv_start(offset: i32, s: i32, chunk_size: i32, compressed: bool) -> Option<i32> {
    let chunk = offset / chunk_size;
    if s == 1 || (!compressed && s > 1 && (offset + s - 1) / chunk_size == chunk) {
        Some(chunk * chunk_size)
    } else {
        None
    }
}

/// The decoder layers over `token_ids` (`[B, T]` int32), advancing `cache`:
/// the final hidden states `[B, T, hidden]`, before the final norm. Works for
/// both T=1 decode and T=N prefill.
///
/// Implements iRoPE exactly as the Python reference:
/// - Local layers (use_rope=true): chunked causal attention with RoPE + QK-norm
/// - Global layers (use_rope=false): full causal attention with NoPE and
///   attention temperature tuning
fn decoder_trunk(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    let b = token_ids.dim(0);
    let s = token_ids.dim(1);

    // Embedding lookup: [B, T, hidden]
    let mut hidden = weights.embed_w.lookup(token_ids);

    // A local layer needs no explicit mask when all queries share a
    // chunk. MLX aligns the causal diagonal to the last key in the slice.
    // Compressed prefill retains its existing masked dequantization path.
    let offset = cache.rope_offset;
    let chunk_size = weights.attention_chunk_size;
    let compressed = s > 1
        && cache
            .kv_caches
            .iter()
            .any(|c| c.turboquant.is_some() || c.quant_config.is_some());
    let local_start = local_kv_start(offset, s, chunk_size, compressed);
    let chunk_mask = local_start
        .is_none()
        .then(|| build_chunk_mask(offset, s, offset + s, chunk_size));

    for (li, lw) in weights.layers.iter().enumerate() {
        // Input LayerNorm
        let normed = hidden.rms_norm(Some(&lw.input_ln_w), lw.norm_eps);

        // Attention
        let attn_out = attn_forward(
            lw,
            &normed,
            b,
            s,
            &mut cache.kv_caches[li],
            cache.rope_offset,
            chunk_mask.as_ref(),
            local_start.unwrap_or(0),
        );

        // Residual add
        let h = hidden.add(&attn_out);

        // Post-attention LayerNorm
        let mlp_in = h.rms_norm(Some(&lw.post_ln_w), lw.norm_eps);

        // Feed-forward (MoE or dense)
        let ff_out = match &lw.ffn {
            Ffn::Moe(moe) => moe_forward(moe, &mlp_in, b, s),
            Ffn::Dense(mlp) => mlp_forward(mlp, &mlp_in),
        };

        // Residual add
        hidden = h.add(&ff_out);
    }

    // Advance position counter.
    cache.rope_offset += s;
    hidden
}

/// Final norm and LM head over `hidden` (`[B, T, hidden]`).
fn lm_head(weights: &NativeWeights, hidden: &InlineArray) -> InlineArray {
    project_lm_head(
        hidden,
        &weights.final_norm_w,
        weights.final_norm_eps,
        weights.lm_head_w.as_ref(),
        &weights.embed_w,
    )
}

/// Run one forward step — works for both T=1 decode and T=N prefill.
///
/// `token_ids` must be shape `[B, T]` int32. Returns logits `[B, T, vocab]`.
pub fn forward_step(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    lm_head(weights, &decoder_trunk(weights, token_ids, cache))
}

/// [`forward_step`]'s logits for the last position alone, `[B, vocab]`.
///
/// The LM head runs over one row instead of `T`: over a 202k-token vocabulary
/// the logits of a long prompt are gigabytes, and all but the last row are
/// discarded by whoever samples.
pub fn forward_step_last(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    let hidden = decoder_trunk(weights, token_ids, cache);
    lm_head(weights, &pmetal_runtime::decode::last_token_hidden(&hidden)).squeeze(1)
}

/// Run prompt prefill and return the first sampled token and the
/// generation's sampler.
///
/// The prompt goes through in [`PREFILL_CHUNK`](pmetal_runtime::decode::PREFILL_CHUNK)
/// passes and only the last position's logits are computed.
pub fn prefill_first_token(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    input_ids: &[u32],
    params: pmetal_runtime::decode::SamplingParams,
) -> (u32, pmetal_runtime::decode::DecodeSampler) {
    let chunk = if cache.turboquant_state.is_some() {
        input_ids.len().max(1)
    } else {
        pmetal_runtime::decode::PREFILL_CHUNK
    };
    pmetal_runtime::decode::prefill_first_token_chunked(
        weights,
        cache,
        input_ids,
        params,
        chunk,
        forward_step_last,
    )
}

fn prepare_generation_cache(cache: &mut NativeCache) {
    clear_after_eval_and_detach(|| cache.eval_and_detach_states());
}

/// Run one benchmark trial on the canonical Llama 4 native path, from
/// `cache`, empty and built as generation builds it (its quantization
/// included), which holds the run afterwards.
pub fn benchmark_trial(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    prompt_ids: &[u32],
    generation_tokens: usize,
) -> pmetal_runtime::decode::BenchmarkTrial {
    run_benchmark_trial(
        "LLAMA4_NATIVE",
        weights.model_dtype,
        weights,
        cache,
        prompt_ids,
        generation_tokens,
        pmetal_runtime::decode::PREFILL_CHUNK,
        prepare_generation_cache,
        forward_step_last,
        forward_step,
    )
}

/// Run the full generation loop with async GPU pipelining.
///
/// `first_token` is the last token from the prompt (already processed into `cache`
/// by a prefill call). Each call to `on_token` receives the sampled token ID and
/// returns `false` to stop early (e.g. on EOS).
///
/// Returns all generated token IDs (not including `first_token`).
pub fn generate(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    first_token: u32,
    max_tokens: usize,
    sampler: pmetal_runtime::decode::DecodeSampler,
    on_token: impl FnMut(u32) -> bool,
) -> (Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>) {
    generate_pipelined(
        "LLAMA4_NATIVE",
        weights.model_dtype,
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        prepare_generation_cache,
        forward_step,
        on_token,
    )
}

/// Checked counterpart to [`generate`]: propagates async eval submission,
/// initial eval, and token readback errors without emitting placeholder tokens.
pub fn try_generate(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    first_token: u32,
    max_tokens: usize,
    sampler: pmetal_runtime::decode::DecodeSampler,
    on_token: impl FnMut(u32) -> bool,
) -> pmetal_runtime::RuntimeResult<(Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>)> {
    try_generate_pipelined(
        "LLAMA4_NATIVE",
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        prepare_generation_cache,
        forward_step,
        on_token,
    )
}

#[cfg(test)]
mod tests {
    use super::local_kv_start;

    #[test]
    fn local_kv_slice_matches_chunked_causality() {
        for chunk in [1, 2, 6, 8] {
            for offset in 0..=3 * chunk {
                for s in 1..=chunk + 1 {
                    let start = local_kv_start(offset, s, chunk, false);
                    assert_eq!(start.is_some(), offset % chunk + s <= chunk);
                    if let Some(start) = start {
                        for query in offset..offset + s {
                            for key in 0..offset + s {
                                assert_eq!(
                                    key >= start && key <= query,
                                    key / chunk == query / chunk && key <= query
                                );
                            }
                        }
                    }
                    assert_eq!(
                        local_kv_start(offset, s, chunk, true),
                        if s == 1 { start } else { None }
                    );
                }
            }
        }
    }
}
