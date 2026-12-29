//! Full-model forward step + prefill/prime/generate wrappers.

use crate::generate::{
    clear_after_eval_and_detach, generate_pipelined, project_lm_head, run_benchmark_trial,
    try_generate_pipelined,
};
use pmetal_runtime::InlineArray;

use super::attention::mla_forward;
use super::cache::NativeCache;
use super::moe::{mlp_forward, moe_forward};
use super::weights::Ffn;
use super::weights::NativeWeights;

/// The decoder layers over `token_ids` (`[B, T]` int32), advancing `cache`:
/// the final hidden states `[B, T, hidden]`, before the final norm.
fn decoder_trunk(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
) -> InlineArray {
    let b = token_ids.dim(0);
    let s = token_ids.dim(1);

    // Embedding lookup: [B, T, hidden]
    let mut hidden = weights.embed_w.lookup(token_ids);

    for (li, lw) in weights.layers.iter().enumerate() {
        let cache_slot = &mut cache.mla_caches[li];

        // Input LayerNorm
        let normed = hidden.rms_norm(Some(&lw.input_ln_w), lw.norm_eps);

        // MLA Attention
        let attn_out = mla_forward(lw, &normed, b, s, cache_slot, cache.rope_offset);

        // Residual
        let h = hidden.add(&attn_out);

        // Post-attention LayerNorm
        let mlp_in = h.rms_norm(Some(&lw.post_ln_w), lw.norm_eps);

        // MLP / MoE
        let mlp_out = match &lw.ffn {
            Ffn::Moe(moe) => moe_forward(moe, &mlp_in, b, s),
            Ffn::Dense(mlp) => mlp_forward(mlp, &mlp_in),
        };

        // Residual
        hidden = h.add(&mlp_out);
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

/// Run one forward step. `token_ids` is `[B, T]` int32. Returns `[B, T, vocab]`.
pub fn forward_step(
    weights: &NativeWeights,
    token_ids: &InlineArray,
    cache: &mut NativeCache,
) -> InlineArray {
    lm_head(weights, &decoder_trunk(weights, token_ids, cache))
}

/// [`forward_step`]'s logits for the last position alone, `[B, vocab]`.
///
/// The LM head runs over one row instead of `T`: over DeepSeek's 102k-token
/// (V2) to 129k-token (V3) vocabulary the logits of a long prompt are
/// gigabytes, and all but the last row are discarded by whoever samples.
pub fn forward_step_last(
    weights: &NativeWeights,
    token_ids: &InlineArray,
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

/// Run one benchmark trial on the canonical DeepSeek native path, from
/// `cache`, empty and built as generation builds it (its quantization
/// included), which holds the run afterwards.
pub fn benchmark_trial(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    prompt_ids: &[u32],
    generation_tokens: usize,
) -> pmetal_runtime::decode::BenchmarkTrial {
    run_benchmark_trial(
        "DEEPSEEK",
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
/// `first_token` is the last token of the prompt (prefill already committed
/// to `cache`). Each call to `on_token` receives the sampled token ID and
/// returns `false` to stop early (EOS or other condition).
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
        "DEEPSEEK",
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
        "DEEPSEEK",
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
