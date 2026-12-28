//! Prefill / prime / generate loops and benchmark trials.

use pmetal_runtime::decode::{DecodeSampler, SamplingParams};
use pmetal_runtime::inline_array as bridge;
use crate::generate::{
    generate_pipelined, run_benchmark_with_prefill, try_generate_pipelined,
};

use super::cache::NativeCache;
use super::forward::{forward_step, prefill_last_logits};
use super::weights::NativeWeights;

/// Run prompt prefill and return the first sampled token and the
/// generation's sampler, which [`generate`] continues.
///
/// The prompt goes through in [`PREFILL_CHUNK`](pmetal_runtime::decode::PREFILL_CHUNK)
/// passes (see [`prefill_chunk`]) and only the last position's logits are
/// computed.
pub fn prefill_first_token(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    input_ids: &[u32],
    params: SamplingParams,
) -> (u32, DecodeSampler) {
    try_prefill_first_token(weights, cache, input_ids, params).expect("Qwen prefill failed")
}

/// Prefill and read the first token without substituting a token on device failure.
pub fn try_prefill_first_token(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    input_ids: &[u32],
    params: SamplingParams,
) -> pmetal_runtime::RuntimeResult<(u32, DecodeSampler)> {
    let mut sampler = DecodeSampler::new(params, input_ids);
    let logits = prefill_last_logits(weights, cache, input_ids, prefill_chunk(cache));
    let token = sampler.sample(&logits);
    Ok((token.try_item_u32()?, sampler))
}

/// Tokens per prefill pass for `cache`: [`PREFILL_CHUNK`](pmetal_runtime::decode::PREFILL_CHUNK),
/// or the whole prompt when the cache is TurboQuant's. For profiling,
/// `PMETAL_QWEN_PREFILL_CHUNK` accepts powers of two from 128 to 8192.
/// Chunk boundaries can change rounding, so this is opt-in.
///
/// TurboQuant prefills a prompt's attention densely, from the pass's own keys
/// and values, only when the cache is empty; a later pass attends to the
/// dequantized earlier ones instead, which would make a long prompt's output
/// depend on its chunking.
pub fn prefill_chunk(cache: &NativeCache) -> usize {
    if cache.kv_caches.iter().any(|kv| kv.turboquant.is_some()) {
        usize::MAX
    } else {
        std::env::var("PMETAL_QWEN_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| n.is_power_of_two() && (128..=8192).contains(n))
            .unwrap_or(pmetal_runtime::decode::PREFILL_CHUNK)
    }
}

fn prepare_generation_cache(
    cache: &mut NativeCache,
    reserve_decode_inputs: usize,
    model_dtype: i32,
) {
    let reserve_decode_inputs = reserve_decode_inputs.min(i32::MAX as usize) as i32;
    let trace_qwen35 = crate::env_flag::env_flag!("PMETAL_TRACE_QWEN35");
    if trace_qwen35 {
        tracing::debug!("[QWEN35 TRACE] begin_generation_session before_eval_and_detach");
    }
    cache.eval_and_detach_states();
    if trace_qwen35 {
        tracing::debug!("[QWEN35 TRACE] begin_generation_session after_eval_and_detach");
    }
    cache.reserve_decode_inputs(reserve_decode_inputs, model_dtype);
    if trace_qwen35 {
        tracing::debug!(
            "[QWEN35 TRACE] begin_generation_session after_reserve decode_inputs={reserve_decode_inputs}"
        );
    }
    if !crate::env_flag::env_flag!("PMETAL_SKIP_CLEAR_CACHE") {
        bridge::clear_cache();
        if trace_qwen35 {
            tracing::debug!("[QWEN35 TRACE] begin_generation_session after_clear_cache");
        }
    } else if trace_qwen35 {
        tracing::debug!("[QWEN35 TRACE] begin_generation_session skipped_clear_cache");
    }
}

/// Run one benchmark trial on the canonical Qwen native path, from `cache`,
/// empty and built as generation builds it (its TurboQuant or affine
/// quantization included), which holds the run afterwards.
///
/// The timing split: prompt timing includes prefill,
/// first-token sampling, and priming the next decode step; generation timing
/// covers only the remaining decode loop.
pub fn benchmark_trial(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    prompt_ids: &[u32],
    generation_tokens: usize,
) -> pmetal_runtime::decode::BenchmarkTrial {
    run_benchmark_with_prefill(
        "NATIVE",
        weights.model_dtype,
        weights,
        cache,
        prompt_ids,
        generation_tokens,
        |c| prepare_generation_cache(c, generation_tokens.saturating_sub(1), weights.model_dtype),
        prefill_first_token,
        forward_step,
    )
}

/// Run the full generation loop with async GPU pipelining.
///
/// `first_token` is the token [`prefill_first_token`] sampled (the prompt is
/// already prefilled into `cache`) and `sampler` the one it returned. Each
/// call to `on_token` receives the sampled token ID and returns `false` to
/// stop early (e.g. on EOS).
///
/// Returns all generated token IDs (not including `first_token`).
pub fn generate(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    first_token: u32,
    max_tokens: usize,
    sampler: DecodeSampler,
    on_token: impl FnMut(u32) -> bool,
) -> (Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>) {
    generate_pipelined(
        "NATIVE",
        weights.model_dtype,
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        |c| prepare_generation_cache(c, max_tokens, weights.model_dtype),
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
    sampler: DecodeSampler,
    on_token: impl FnMut(u32) -> bool,
) -> pmetal_runtime::RuntimeResult<(Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>)> {
    try_generate_pipelined(
        "NATIVE",
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        |c| prepare_generation_cache(c, max_tokens, weights.model_dtype),
        forward_step,
        on_token,
    )
}
