//! Prefill / prime / generate loops and benchmark trials.

use crate::generate::{generate_pipelined, run_benchmark_with_prefill, try_generate_pipelined};
use pmetal_runtime::InlineArray;
use pmetal_runtime::decode::{DecodeMetrics, DecodeSampler, GenerationSession, SamplingParams};
use pmetal_runtime::inline_array as bridge;

use super::cache::NativeCache;
use super::forward::{forward_step, forward_step_hidden, prefill_last_logits};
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

/// Checked generation loop that also captures the final normalized decoder
/// hidden state `[1, hidden_size]` produced when feeding each spoken token.
///
/// The returned hidden tensor has shape `[N, hidden_size]` aligned 1-to-1 with
/// `[first_token, tok_1, ..., tok_{N-1}]`:
/// - When `max_tokens == 0` (outer `max_tokens == 1` and `first_token` was
///   accepted), runs one `forward_step_hidden` on `first_token` and returns
///   `[1, hidden_size]`.
/// - When `on_token` stops early on a stop token `tok_k`, `N = k` (matching the
///   spoken tokens before `tok_k`).
/// - When `max_tokens` steps complete without early stop, one extra
///   `forward_step_hidden` runs on the final generated token so `N = max_tokens + 1`
///   matches `[first_token, tok_1, ..., tok_{max_tokens}]`.
///
/// Leaves [`generate`] and [`try_generate`] untouched on the fast decode path.
pub fn try_generate_with_hidden(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    first_token: u32,
    max_tokens: usize,
    mut sampler: DecodeSampler,
    mut on_token: impl FnMut(u32) -> bool,
) -> pmetal_runtime::RuntimeResult<(Vec<u32>, Option<DecodeMetrics>, Option<InlineArray>)> {
    if max_tokens == 0 {
        let _session = GenerationSession::enter();
        prepare_generation_cache(cache, 1, weights.model_dtype);
        if !crate::env_flag::env_flag!("PMETAL_SKIP_CLEAR_CACHE") && bridge::get_cache_memory() > 0
        {
            bridge::clear_cache();
        }
        let input_token = InlineArray::from_i32(first_token as i32).reshape(&[1, 1]);
        let (step_hidden, _logits) = forward_step_hidden(weights, &input_token, cache);
        let row = step_hidden.squeeze(1).as_dtype(weights.model_dtype);
        row.try_eval()?;
        pmetal_runtime::check_unobserved_error()?;
        return Ok((Vec::new(), None, Some(row)));
    }

    let _session = GenerationSession::enter();
    prepare_generation_cache(cache, max_tokens, weights.model_dtype);
    if !crate::env_flag::env_flag!("PMETAL_SKIP_CLEAR_CACHE") && bridge::get_cache_memory() > 0 {
        bridge::clear_cache();
    }

    let mut tokens = Vec::with_capacity(max_tokens);
    let mut hidden_rows = Vec::with_capacity(max_tokens.saturating_add(1));
    let mut step_times = Vec::with_capacity(max_tokens);
    let mut current_tok = first_token;
    let mut stopped = false;

    for step in 0..max_tokens {
        let t_step = std::time::Instant::now();
        let input_token = InlineArray::from_i32(current_tok as i32).reshape(&[1, 1]);
        let (step_hidden, logits) = forward_step_hidden(weights, &input_token, cache);
        let row = step_hidden.squeeze(1).as_dtype(weights.model_dtype);
        let logits_2d = logits.squeeze(1);
        let next_y = sampler.sample(&logits_2d);
        InlineArray::try_eval_many([&row, &next_y])?;
        let token_val = next_y.try_item_u32()?;
        pmetal_runtime::check_unobserved_error()?;
        step_times.push(t_step.elapsed());

        hidden_rows.push(row);
        tokens.push(token_val);
        if !on_token(token_val) {
            stopped = true;
            break;
        }
        current_tok = token_val;

        if step % 256 == 255 {
            bridge::clear_cache();
        }
    }

    if !stopped {
        let input_token = InlineArray::from_i32(current_tok as i32).reshape(&[1, 1]);
        let (step_hidden, _logits) = forward_step_hidden(weights, &input_token, cache);
        let row = step_hidden.squeeze(1).as_dtype(weights.model_dtype);
        row.try_eval()?;
        pmetal_runtime::check_unobserved_error()?;
        hidden_rows.push(row);
    }

    let captured = if hidden_rows.is_empty() {
        None
    } else {
        let mut iter = hidden_rows.into_iter();
        let mut acc = iter.next().expect("non-empty hidden_rows");
        for row in iter {
            acc = acc.concatenate_2(&row, 0);
        }
        acc.try_eval()?;
        Some(acc)
    };

    let metrics = DecodeMetrics::from_step_times(&step_times);
    Ok((tokens, metrics, captured))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_native::weights::LayerWeights;
    use crate::qwen3_native::{EmbeddingWeight, LayerWeight, NativeCache, NativeWeights};
    use pmetal_runtime::compat::Dtype;
    use pmetal_runtime::inline_array::InlineArray;

    fn make_tiny_dense_qwen3_weights() -> NativeWeights {
        let hidden = 8i32;
        let inter = 16i32;
        let vocab = 12i32;
        let heads = 2i32;
        let kv_heads = 2i32;
        let head_dim = 4i32;
        let eps = 1e-6f32;
        let dtype = Dtype::Float32.as_i32();

        let make_w = |rows: i32, cols: i32, scale: f32, seed: i32| -> LayerWeight {
            let mut vals = Vec::with_capacity((rows * cols) as usize);
            for i in 0..(rows * cols) {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 13)) % 29 - 14) as f32 / 14.0;
                vals.push(x * scale);
            }
            LayerWeight::Dense(InlineArray::from_f32_slice(&vals, &[rows, cols]))
        };
        let make_v = |len: i32, val: f32| -> InlineArray {
            InlineArray::from_f32_slice(&vec![val; len as usize], &[len])
        };

        let embed_vals: Vec<f32> = (0..(vocab * hidden))
            .map(|i| (((i * 19 + 3) % 23) - 11) as f32 * 0.05)
            .collect();
        let embed_w =
            EmbeddingWeight::Dense(InlineArray::from_f32_slice(&embed_vals, &[vocab, hidden]));
        let lm_head_w = Some(make_w(hidden, vocab, 0.2, 7));

        let layer = LayerWeights {
            is_linear: false,
            input_ln_w: make_v(hidden, 1.0),
            input_ln_eps: eps,
            post_ln_w: make_v(hidden, 1.0),
            post_ln_eps: eps,
            mlp_gate_w: Some(make_w(hidden, inter, 0.2, 5)),
            mlp_up_w: Some(make_w(hidden, inter, 0.2, 6)),
            mlp_down_w: Some(make_w(inter, hidden, 0.2, 8)),
            moe_router_w: None,
            moe_gate_w: None,
            moe_up_w: None,
            moe_down_w: None,
            shared_gate_w: None,
            shared_up_w: None,
            shared_down_w: None,
            shared_expert_gate_w: None,
            moe_top_k: 0,
            moe_train_top_k: 0,
            moe_norm_topk_prob: false,
            moe_norm_rescale: false,
            is_moe_layer: false,
            attn_q_w: Some(make_w(hidden, heads * head_dim, 0.2, 1)),
            attn_k_w: Some(make_w(hidden, kv_heads * head_dim, 0.2, 2)),
            attn_v_w: Some(make_w(hidden, kv_heads * head_dim, 0.2, 3)),
            attn_o_w: Some(make_w(heads * head_dim, hidden, 0.2, 4)),
            attn_q_norm_w: Some(make_v(head_dim, 1.0)),
            attn_q_norm_eps: eps,
            attn_k_norm_w: Some(make_v(head_dim, 1.0)),
            attn_k_norm_eps: eps,
            attn_n_heads: heads,
            attn_n_kv_heads: kv_heads,
            attn_head_dim: head_dim,
            attn_scale: (head_dim as f32).sqrt().recip(),
            attn_rope_dims: head_dim,
            attn_rope_base: 10_000.0,
            attn_rope_scale: 1.0,
            attn_scaled_rope: None,
            attn_gated: false,
            gdn_qkv_w: None,
            gdn_z_w: None,
            gdn_b_w: None,
            gdn_a_w: None,
            gdn_conv_w: None,
            gdn_q_nw: None,
            gdn_k_nw: None,
            gdn_a_log: None,
            gdn_dt_bias: None,
            gdn_norm_w: None,
            gdn_norm_eps: eps,
            gdn_out_w: None,
            gdn_nv: 0,
            gdn_nk: 0,
            gdn_dk: 0,
            gdn_dv: 0,
            gdn_kd: 0,
            gdn_cd: 0,
            gdn_ck: 0,
            gdn_gate: crate::qwen3_native::family::GdnGateActivation::Silu,
        };

        NativeWeights {
            embed_w,
            final_norm_w: make_v(hidden, 1.0),
            final_norm_eps: eps,
            lm_head_w,
            tie_word_embeddings: false,
            layers: vec![layer],
            model_dtype: dtype,
            qjl_matrix: None,
        }
    }

    #[test]
    fn try_generate_with_hidden_matches_try_generate_and_forward_step_hidden() {
        let weights = make_tiny_dense_qwen3_weights();
        let prompt = [1u32, 2, 3];
        let max_tokens = 4usize;
        let params = SamplingParams::new(0.0);

        // Reference: try_generate
        let mut cache_ref = NativeCache::new_empty(&weights);
        let (first_ref, sampler_ref) =
            try_prefill_first_token(&weights, &mut cache_ref, &prompt, params.clone()).unwrap();
        let (toks_ref, _) = try_generate(
            &weights,
            &mut cache_ref,
            first_ref,
            max_tokens,
            sampler_ref,
            |_| true,
        )
        .unwrap();

        // Candidate: try_generate_with_hidden (full length, no early stop)
        let mut cache_hid = NativeCache::new_empty(&weights);
        let (first_hid, sampler_hid) =
            try_prefill_first_token(&weights, &mut cache_hid, &prompt, params.clone()).unwrap();
        let (toks_hid, _, hidden_opt) = try_generate_with_hidden(
            &weights,
            &mut cache_hid,
            first_hid,
            max_tokens,
            sampler_hid,
            |_| true,
        )
        .unwrap();

        assert_eq!(first_hid, first_ref);
        assert_eq!(toks_hid, toks_ref);
        let hidden = hidden_opt.expect("hidden states captured");
        assert_eq!(hidden.shape(), &[max_tokens as i32 + 1, 8]);

        // Compare row-by-row against direct forward_step_hidden calls
        let mut cache_chk = NativeCache::new_empty(&weights);
        let _ = try_prefill_first_token(&weights, &mut cache_chk, &prompt, params.clone()).unwrap();
        let mut fed = vec![first_hid];
        fed.extend_from_slice(&toks_hid);
        let hidden_f32 = hidden.as_dtype(Dtype::Float32);
        hidden_f32.eval();
        let got_vals = hidden_f32.as_slice::<f32>();

        for (idx, &tok) in fed.iter().enumerate() {
            let inp = InlineArray::from_i32(tok as i32).reshape(&[1, 1]);
            let (h, _) = forward_step_hidden(&weights, &inp, &mut cache_chk);
            let h_f32 = h.squeeze(1).as_dtype(Dtype::Float32);
            h_f32.eval();
            let want_vals = h_f32.as_slice::<f32>();
            for c in 0..8 {
                let diff = (got_vals[idx * 8 + c] - want_vals[c]).abs();
                assert!(diff < 1e-5, "row {idx} col {c}: diff={diff}");
            }
        }

        // Early stop case: stopping on the 2nd sampled token yields 2 hidden rows
        let mut cache_stop = NativeCache::new_empty(&weights);
        let (first_stop, sampler_stop) =
            try_prefill_first_token(&weights, &mut cache_stop, &prompt, params.clone()).unwrap();
        let mut seen = 0usize;
        let (toks_stop, _, hidden_stop) = try_generate_with_hidden(
            &weights,
            &mut cache_stop,
            first_stop,
            max_tokens,
            sampler_stop,
            |_| {
                seen += 1;
                seen < 2
            },
        )
        .unwrap();
        assert_eq!(toks_stop.len(), 2);
        assert_eq!(hidden_stop.expect("hidden on early stop").shape(), &[2, 8]);

        // max_tokens == 0 case (outer max_tokens == 1): captures single row for first_token
        let mut cache_zero = NativeCache::new_empty(&weights);
        let (first_zero, sampler_zero) =
            try_prefill_first_token(&weights, &mut cache_zero, &prompt, params.clone()).unwrap();
        let (toks_zero, _, hidden_zero) = try_generate_with_hidden(
            &weights,
            &mut cache_zero,
            first_zero,
            0,
            sampler_zero,
            |_| true,
        )
        .unwrap();
        assert!(toks_zero.is_empty());
        assert_eq!(
            hidden_zero.expect("hidden for max_tokens=0").shape(),
            &[1, 8]
        );
    }
}
