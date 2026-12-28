//! Shared prefill, pipelined generation, benchmark trial, and LM-head helpers
//! for the compiled native LLM engines (`qwen3_native`, `gemma4_native`,
//! `deepseek_native`, `gpt_oss_native`, `llama4_native`).
//!
//! All functions use static generics (zero runtime dispatch overhead) while
//! giving every native engine identical `max_tokens == 0` handling, async GPU
//! pipelining, benchmark timing splits, and memory hygiene.

use pmetal_runtime::InlineArray;
use pmetal_runtime::decode::{BenchmarkTrial, DecodeMetrics, DecodeSampler, SamplingParams};
use pmetal_runtime::native_weight::{EmbeddingWeight, LayerWeight};

/// Apply final RMSNorm and project hidden states `[B, T, hidden]` to logits
/// `[B, T, vocab]` using either an untied LM head or the tied embedding table.
#[inline]
pub fn project_lm_head(
    hidden: &InlineArray,
    final_norm_w: &InlineArray,
    final_norm_eps: f32,
    lm_head_w: Option<&LayerWeight>,
    embed_w: &EmbeddingWeight,
) -> InlineArray {
    let normed = hidden.rms_norm(Some(final_norm_w), final_norm_eps);
    match lm_head_w {
        Some(head) => head.matmul_from(&normed),
        None => embed_w.as_linear(&normed),
    }
}

/// Default post-prefill cache preparation: evaluate/detach cache tensors and
/// release temporary prefill buffers from the MLX allocator cache once cleanly.
#[inline]
pub fn clear_after_eval_and_detach(eval_and_detach: impl FnOnce()) {
    eval_and_detach();
    if !crate::env_flag::env_flag!("PMETAL_SKIP_CLEAR_CACHE") {
        pmetal_runtime::inline_array::clear_cache();
    }
}

/// Run the full pipelined generation loop (`prime_generation` followed by
/// `generate_from_primed_sample`), short-circuiting cleanly on `max_tokens == 0`.
///
/// Unlike older versions, this checks for C++ runtime errors via
/// [`try_generate_pipelined`] and [`pmetal_runtime::check_unobserved_error`] and stops
/// early (logging the error) instead of streaming placeholder token `0`.
/// Callers that need explicit `Result` propagation should call
/// [`try_generate_pipelined`].
#[allow(clippy::too_many_arguments)]
pub fn generate_pipelined<W, C>(
    tag: &str,
    model_dtype: i32,
    weights: &W,
    cache: &mut C,
    first_token: u32,
    max_tokens: usize,
    sampler: DecodeSampler,
    prepare_cache: impl FnMut(&mut C),
    mut forward_step: impl FnMut(&W, &InlineArray, &mut C) -> InlineArray,
    on_token: impl FnMut(u32) -> bool,
) -> (Vec<u32>, Option<DecodeMetrics>) {
    let _ = model_dtype;
    if max_tokens == 0 {
        return (Vec::new(), None);
    }
    let mut collected = Vec::new();
    let mut on_token = on_token;
    let res = try_generate_pipelined(
        tag,
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        prepare_cache,
        &mut forward_step,
        |tok| {
            collected.push(tok);
            on_token(tok)
        },
    );
    match res {
        Ok(out) => {
            if let Err(err) = pmetal_runtime::check_unobserved_error() {
                tracing::error!(tag, error = %err, "unobserved runtime error during pipelined generation");
            }
            out
        }
        Err(err) => {
            tracing::error!(tag, error = %err, "aborting pipelined generation on runtime error (refusing to emit placeholder token 0)");
            (collected, None)
        }
    }
}

/// Checked counterpart to [`generate_pipelined`]: propagates async evaluation
/// submission, initial eval, and scalar token readback errors without emitting
/// placeholder tokens.
#[allow(clippy::too_many_arguments)]
pub fn try_generate_pipelined<W, C>(
    tag: &str,

    weights: &W,
    cache: &mut C,
    first_token: u32,
    max_tokens: usize,
    mut sampler: DecodeSampler,
    prepare_cache: impl FnMut(&mut C),
    mut forward_step: impl FnMut(&W, &InlineArray, &mut C) -> InlineArray,
    on_token: impl FnMut(u32) -> bool,
) -> pmetal_runtime::RuntimeResult<(Vec<u32>, Option<DecodeMetrics>)> {
    if max_tokens == 0 {
        return Ok((Vec::new(), None));
    }
    let primed = pmetal_runtime::decode::prepare_generation_sample(
        weights,
        cache,
        first_token,
        &mut sampler,
        true,
        prepare_cache,
        &mut forward_step,
    );
    primed.current_y.try_async_eval_ref()?;
    pmetal_runtime::decode::try_generate_from_primed_sample(
        tag,
        weights,
        cache,
        primed,
        max_tokens,
        sampler,
        true,
        on_token,
        forward_step,
    )
}

/// Run one timed benchmark trial splitting prompt prefill (+ first-token prime)
/// from steady-state decode generation, capturing peak GPU memory.
#[allow(clippy::too_many_arguments)]
pub fn run_benchmark_trial<W, C>(
    tag: &str,
    model_dtype: i32,
    weights: &W,
    cache: &mut C,
    prompt_ids: &[u32],
    generation_tokens: usize,
    prefill_chunk: usize,
    prepare_cache: impl FnMut(&mut C),
    forward_step_last: impl FnMut(&W, &InlineArray, &mut C) -> InlineArray,
    forward_step: impl FnMut(&W, &InlineArray, &mut C) -> InlineArray,
) -> BenchmarkTrial {
    run_benchmark_with_prefill(
        tag,
        model_dtype,
        weights,
        cache,
        prompt_ids,
        generation_tokens,
        prepare_cache,
        |w, c, ids, params| {
            pmetal_runtime::decode::prefill_first_token_chunked(
                w,
                c,
                ids,
                params,
                prefill_chunk,
                forward_step_last,
            )
        },
        forward_step,
    )
}

/// Time the same prefill entry point as inference, including engine-specific
/// cache materialization and first-token sampling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_benchmark_with_prefill<W, C>(
    tag: &str,
    model_dtype: i32,
    weights: &W,
    cache: &mut C,
    prompt_ids: &[u32],
    generation_tokens: usize,
    prepare_cache: impl FnMut(&mut C),
    prefill: impl FnOnce(&W, &mut C, &[u32], SamplingParams) -> (u32, DecodeSampler),
    mut forward_step: impl FnMut(&W, &InlineArray, &mut C) -> InlineArray,
) -> BenchmarkTrial {
    pmetal_runtime::inline_array::reset_peak_memory();
    let prompt_tic = std::time::Instant::now();
    let (first_tok, mut sampler) = prefill(weights, cache, prompt_ids, SamplingParams::new(0.0));
    let primed = pmetal_runtime::decode::prime_generation(
        tag,
        model_dtype,
        weights,
        cache,
        first_tok,
        &mut sampler,
        false,
        false,
        prepare_cache,
        &mut forward_step,
    );
    let prompt_secs = prompt_tic.elapsed().as_secs_f64();

    let generation_secs = if generation_tokens > 1 {
        let generation_tic = std::time::Instant::now();
        let (generated_tail, _) = pmetal_runtime::decode::generate_from_primed_sample(
            tag,
            weights,
            cache,
            primed,
            generation_tokens - 1,
            sampler,
            false,
            |_| true,
            forward_step,
        );
        debug_assert_eq!(generated_tail.len(), generation_tokens - 1);
        generation_tic.elapsed().as_secs_f64()
    } else {
        // Dropping `primed` synchronizes the generation stream and restores
        // defaults before peak memory is sampled.
        drop(primed);
        f64::MIN_POSITIVE
    };

    let trial = BenchmarkTrial {
        prompt_secs,
        generation_secs,
        peak_memory_bytes: pmetal_runtime::inline_array::get_peak_memory(),
    };

    pmetal_runtime::inline_array::synchronize();
    pmetal_runtime::inline_array::clear_cache();
    trial
}
