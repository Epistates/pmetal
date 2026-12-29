//! Full-model forward step + prefill/prime/generate wrappers.

use crate::generate::{
    clear_after_eval_and_detach, generate_pipelined, project_lm_head, run_benchmark_trial,
    try_generate_pipelined,
};
use pmetal_runtime::InlineArray;

use super::attention::attn_forward;
use super::cache::NativeCache;
use super::moe::moe_forward;
use super::weights::NativeWeights;

/// The decoder layers over `token_ids` (`[B, T]` int32), advancing `cache`:
/// the final hidden states `[B, T, hidden]`, before the final norm. Works for
/// both T=1 decode and T=N prefill.
///
/// For each layer:
///   1. input_layernorm (RMSNorm)
///   2. Attention (sliding or full causal) + residual
///   3. post_attention_layernorm (RMSNorm)
///   4. MoE (biased top-k router, softmax over the chosen logits, clamped-GLU
///      experts with per-expert bias) + residual
fn decoder_trunk(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    let b = token_ids.dim(0);
    let s = token_ids.dim(1);
    let dtype = weights.model_dtype;

    // Embedding lookup: [B, T, hidden]
    // MLX >= 0.32: indices must be stop_gradient'd inside a grad trace
    let mut hidden = weights.embed_w.lookup(&token_ids.stop_gradient());

    for (li, lw) in weights.layers.iter().enumerate() {
        // Input LayerNorm
        let normed = hidden.rms_norm(Some(&lw.input_ln_w), lw.input_ln_eps);

        // Attention
        let attn_out = attn_forward(
            lw,
            &normed,
            b,
            s,
            &mut cache.kv_caches[li],
            cache.rope_offset,
            dtype,
        );

        // Residual
        let h = hidden.add(&attn_out);

        // Post-attention LayerNorm
        let mlp_in = h.rms_norm(Some(&lw.post_ln_w), lw.post_ln_eps);

        // MoE
        let moe_out = moe_forward(lw, &mlp_in, b, s);

        // Residual
        hidden = h.add(&moe_out);
    }

    // Advance position counter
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
/// `token_ids` must be shape `[B, T]` int32.  Returns logits `[B, T, vocab]`.
pub fn forward_step(
    weights: &NativeWeights,
    token_ids: &InlineArray, // [B, T]
    cache: &mut NativeCache,
) -> InlineArray {
    lm_head(weights, &decoder_trunk(weights, token_ids, cache))
}

/// [`forward_step`]'s logits for the last position alone, `[B, vocab]`.
///
/// The LM head runs over one row instead of `T`: over a 201k-token vocabulary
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
    pmetal_runtime::decode::prefill_first_token_chunked(
        weights,
        cache,
        input_ids,
        params,
        pmetal_runtime::decode::PREFILL_CHUNK,
        forward_step_last,
    )
}

fn prepare_generation_cache(cache: &mut NativeCache) {
    clear_after_eval_and_detach(|| cache.eval_and_detach_states());
}

/// Run one benchmark trial on the canonical GPT-OSS native path, from
/// `cache`, empty and built as generation builds it (its quantization
/// included), which holds the run afterwards.
pub fn benchmark_trial(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    prompt_ids: &[u32],
    generation_tokens: usize,
) -> pmetal_runtime::decode::BenchmarkTrial {
    run_benchmark_trial(
        "GPT-OSS",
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

/// Run the full GPT-OSS generation loop with async GPU pipelining.
///
/// `first_token` is the last token of the already-prefilled prompt.
/// `on_token(token_id)` is called after each decoded token; return `false` to
/// stop early (e.g. on EOS).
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
        "GPT-OSS",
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
        "GPT-OSS",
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
