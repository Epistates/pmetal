use super::attention::{
    PrefillAttention, apply_per_layer_input_block, compute_per_layer_inputs, layer_per_input,
    projected_attention_multi, shared_kv_attention_forward,
};
use super::cache::NativeCache;
use super::config::Gemma4Config;
use super::weights::{AttentionKv, MoeWeights, NativeWeights};
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::native_weight::LayerWeight;

/// Hugging Face's fused expert layout as `(gate, up, down)`, each `[E, in, out]`.
///
/// `gate_up` is `[E, 2I, H]` with gate first (`Gemma4TextExperts` chunks it in
/// that order) and `down` is `[E, H, I]`.
///
/// ⚠️ Swapping gate and up passes the synthetic oracle: its weights are small
/// enough that GELU is linear there and `gelu(g)·u ≈ gelu(u)·g`. The order is
/// pinned by its own test instead.
pub(super) fn experts_from_fused(
    gate_up: &InlineArray,
    down: InlineArray,
    intermediate: i32,
) -> (LayerWeight, LayerWeight, LayerWeight) {
    let dense = |w: InlineArray| LayerWeight::Dense(w.transpose_axes(&[0, 2, 1]));
    (
        dense(gate_up.index((.., 0..intermediate, ..))),
        dense(gate_up.index((.., intermediate..2 * intermediate, ..))),
        dense(down),
    )
}

/// `Gemma4TextRouter`: each row's `top_k` experts and their weights, both
/// `[S, top_k]`, weights in fp32.
///
/// A weight-less RMSNorm, the folded `scale · hidden^-0.5`, the projection,
/// then a softmax in fp32. The top-k probabilities are renormalised to sum to
/// one and multiplied by each chosen expert's `per_expert_scale`.
pub(super) fn route_experts(
    moe: &MoeWeights,
    h_flat: &InlineArray,
    eps: f32,
) -> (InlineArray, InlineArray) {
    let scaled = h_flat.rms_norm(None, eps).multiply(&moe.router_scale);
    let probs = moe
        .router_proj_w
        .matmul_from(&scaled)
        .as_dtype(Dtype::Float32.as_i32())
        .softmax(-1);
    let (s, num_experts, k) = (probs.dim(0), probs.dim(1), moe.top_k);

    // ⚠️ `argpartition(-k)` puts the k largest in the last k slots. Taking the
    // first k instead routes every token to its least likely experts.
    let inds = probs
        .argpartition(-k, -1)
        .slice(&[0, num_experts - k], &[s, num_experts]);
    let top = probs.take_along_axis(&inds, -1);
    let top = top.divide(&top.sum_axis(-1, true));
    let per_expert = moe
        .per_expert_scale
        .take_axis(&inds.reshape(&[s * k]), 0)
        .reshape(&[s, k]);
    (inds, top.multiply(&per_expert))
}

/// A MoE layer's feed-forward output: the dense branch and the routed experts,
/// each post-normed, summed, then through the shared post-norm.
///
/// `h` is the post-attention residual, which the router and the experts read
/// directly. `dense` is the dense MLP's output before any post-norm.
pub(super) fn moe_feed_forward(
    moe: &MoeWeights,
    h: &InlineArray,
    dense: &InlineArray,
    post_ffn_norm_w: &InlineArray,
    eps: f32,
) -> InlineArray {
    let shape = h.shape();
    let hidden = shape[shape.len() - 1];
    let h_flat = h.reshape(&[-1, hidden]);

    let (inds, weights) = route_experts(moe, &h_flat, eps);
    let experts = pmetal_runtime::native_moe::switch_glu(
        &h_flat.rms_norm(Some(&moe.pre_ffn_norm_2_w), eps),
        &moe.gate_w,
        &moe.up_w,
        &moe.down_w,
        &inds,
        &weights.as_dtype(h.dtype_raw()),
        InlineArray::fused_geglu_tanh,
    )
    .reshape(shape);

    let dense = dense.rms_norm(Some(&moe.post_ffn_norm_1_w), eps);
    let experts = experts.rms_norm(Some(&moe.post_ffn_norm_2_w), eps);
    dense.add(&experts).rms_norm(Some(post_ffn_norm_w), eps)
}

// ----------------------------------------------------------------------------
// Forward step
// ----------------------------------------------------------------------------

// Tanh-approx GEGLU runs through the shapeless-compiled
// `InlineArray::fused_geglu_tanh` helper (see bridge_compiled.cpp).
// Its scalar constants are cast to `gate.dtype()` inside the compiled
// lambda, so bf16 inputs stay bf16 and we avoid the hidden-state
// promotion that would otherwise force every matmul's weights to be
// cast from bf16→f32 on the fly.

/// One full Gemma 4 forward pass: embedding scale → N decoder layers →
/// final norm → tied LM head → logit softcap. Signature matches the
/// `forward_step` contract `pmetal_runtime::decode::*` expects: takes `weights`,
/// `input_ids` as an `[B, T]` int array, and a mutable `cache`.
///
/// Returns the logits of every position, `[B, T, vocab]`; a prefill that only
/// wants the last one calls [`forward_step_last`].
pub fn forward_step(
    weights: &NativeWeights,
    input_ids: &InlineArray,
    cache: &mut NativeCache,
) -> InlineArray {
    logits_from_hidden(weights, &forward_hidden(weights, input_ids, cache))
}

/// [`forward_step`]'s logits for the last position alone, `[B, vocab]`.
///
/// The LM head and its softcap run over one row instead of `T`: over Gemma 4's
/// 262144-token vocabulary the logits of a long prompt are gigabytes, and all
/// but the last row are discarded by whoever samples.
pub fn forward_step_last(
    weights: &NativeWeights,
    input_ids: &InlineArray,
    cache: &mut NativeCache,
) -> InlineArray {
    let hidden = forward_hidden(weights, input_ids, cache);
    logits_from_hidden(weights, &pmetal_runtime::decode::last_token_hidden(&hidden)).squeeze(1)
}

/// The final norm's output for every position, `[B, T, hidden]`: everything
/// [`forward_step`] does before the LM head.
///
/// Structured after `qwen3_native::forward_step`: norms and residuals run
/// as plain per-op calls in Rust, attention goes through
/// `compiled_gemma4_attn_block` (the narrow qkv → sdpa → o_proj fusion),
/// and the MLP is per-op matmuls + a tanh-approx GELU helper. Wrapping
/// the norms and MLP inside bigger compiled lambdas made the graph
/// harder to fuse efficiently; matching Qwen3's layout recovers the
/// single-compile-per-layer pattern.
pub(super) fn forward_hidden(
    weights: &NativeWeights,
    input_ids: &InlineArray,
    cache: &mut NativeCache,
) -> InlineArray {
    let seq_len = input_ids.dim(1);
    let profile = crate::env_flag::env_flag!("PMETAL_GEMMA4_TIMING");
    let t_start = if profile {
        Some(std::time::Instant::now())
    } else {
        None
    };

    // 1. Embedding + scale. Scale is pre-cast to model dtype at load
    // time so broadcasting doesn't promote the bf16 residual stream.
    let mut hidden = weights
        .embed_w
        .lookup(input_ids)
        .multiply(&weights.embed_scale_scalar);
    let per_layer_inputs = compute_per_layer_inputs(weights, input_ids, &hidden);

    let rope_offset = cache.rope_offset;
    let pass = PrefillAttention::new(rope_offset);
    let eps = weights.config.rms_norm_eps;

    let t_embed = if profile {
        // Force sync so timing reflects actual GPU work, not queue-only
        // dispatch. `eval()` returns an `EvalToken` that blocks until
        // the array is materialized.
        let _ = hidden.eval();
        Some(std::time::Instant::now())
    } else {
        None
    };
    let mut attn_elapsed_ns: u128 = 0;
    let mut mlp_elapsed_ns: u128 = 0;

    // 2. Decoder layer stack. Structured exactly like
    // `qwen3_native::forward_step`: per-op norms on the Rust side,
    // narrow compiled attention kernel, per-op MLP.
    for (i, layer) in weights.layers.iter().enumerate() {
        let t_attn_start = if profile {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let attn_out = match &layer.kv {
            AttentionKv::Shared { source_layer } => {
                let source_layer = *source_layer;
                let attn = {
                    let source_cache = &cache.layers[source_layer];
                    shared_kv_attention_forward(&hidden, layer, source_cache, &pass, eps)
                };
                let source_offset = cache.layers[source_layer].offset;
                cache.layers[i].offset = source_offset;
                attn
            }
            AttentionKv::Projected { k_w, k_norm_w, v_w } if seq_len > 1 => {
                projected_attention_multi(
                    &hidden,
                    layer,
                    k_w,
                    k_norm_w,
                    v_w.as_ref(),
                    &mut cache.layers[i],
                    &pass,
                    weights.model_dtype,
                    eps,
                )
            }
            AttentionKv::Projected { k_w, k_norm_w, v_w } => {
                let layer_cache = &mut cache.layers[i];
                // Room for the token: a full layer grows its buffer, a sliding
                // one moves its base forward once its slack is used up.
                layer_cache.make_room(
                    hidden.dim(0),
                    layer.n_kv_heads,
                    layer.head_dim,
                    seq_len,
                    weights.model_dtype,
                );

                let cache_k = layer_cache
                    .keys
                    .take()
                    .expect("invariant: layer_cache.keys allocated by make_room");
                let cache_v = layer_cache
                    .values
                    .take()
                    .expect("invariant: layer_cache.values allocated by make_room");

                // Wide compiled attention block: includes input_layernorm at
                // the top and post_attention_layernorm at the bottom. Measured
                // to be ~15-20% faster on 31B than the narrower "norms-outside"
                // variant — probably because the extra per-op RMS-norm kernels
                // become their own dispatch-cost floor for large hidden sizes.
                let (attn_out, new_k, new_v) = InlineArray::compiled_gemma4_attn_block(
                    &hidden,
                    &layer.input_norm_w,
                    &layer.q_w,
                    k_w,
                    v_w.as_ref(),
                    &layer.o_w,
                    &layer.q_norm_w,
                    k_norm_w,
                    &layer.post_attn_norm_w,
                    layer.rope_freqs.as_ref(),
                    &cache_k,
                    &cache_v,
                    rope_offset,
                    layer_cache.base as i32,
                    layer.n_heads,
                    layer.n_kv_heads,
                    layer.head_dim,
                    eps,
                    eps,
                    eps,
                    layer.sliding_window.unwrap_or(0),
                    layer.rope_base,
                    layer.rope_dims,
                );
                layer_cache.keys = Some(new_k);
                layer_cache.values = Some(new_v);
                layer_cache.offset = (rope_offset + seq_len) as usize;
                attn_out
            }
        };

        if let Some(t_attn) = t_attn_start {
            let _ = attn_out.eval();
            attn_elapsed_ns += t_attn.elapsed().as_nanos();
        }

        // attn_out is already post-attention-layernormed.
        let h = hidden.add(&attn_out);

        let t_mlp_start = if profile {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // ── MLP block ──────────────────────────────────────────────
        // Plain per-op path, following Qwen3's `dense_mlp_forward`:
        // pre_ffn_norm → gate / up matmuls → GELU·multiply → down
        // matmul → post_ffn_norm. mlx's per-op matmul is already highly
        // tuned for `[in, out]` pre-transposed weights.
        let mlp_out = if let Some(moe) = &layer.moe {
            // The compiled block ends in the post-FFN norm, and a MoE layer
            // needs the dense output before it.
            let mlp_in = h.rms_norm(Some(&layer.pre_ffn_norm_w), eps);
            let gate = layer.gate_w.matmul_from(&mlp_in);
            let up = layer.up_w.matmul_from(&mlp_in);
            let dense = layer
                .down_w
                .matmul_from(&InlineArray::fused_geglu_tanh(&gate, &up));
            moe_feed_forward(moe, &h, &dense, &layer.post_ffn_norm_w, eps)
        } else if seq_len == 1 {
            InlineArray::compiled_gemma4_mlp_block(
                &h,
                &layer.pre_ffn_norm_w,
                &layer.gate_w,
                &layer.up_w,
                &layer.down_w,
                &layer.post_ffn_norm_w,
                eps,
                eps,
            )
        } else {
            let mlp_in = h.rms_norm(Some(&layer.pre_ffn_norm_w), eps);
            let gate = layer.gate_w.matmul_from(&mlp_in);
            let up = layer.up_w.matmul_from(&mlp_in);
            let activated = InlineArray::fused_geglu_tanh(&gate, &up);
            let down = layer.down_w.matmul_from(&activated);
            down.rms_norm(Some(&layer.post_ffn_norm_w), eps)
        };

        hidden = h.add(&mlp_out);
        if let Some(ref per_layer_inputs) = per_layer_inputs
            && layer.per_layer_gate.is_some()
        {
            let layer_input = layer_per_input(per_layer_inputs, i);
            hidden = apply_per_layer_input_block(&hidden, layer, &layer_input, eps);
        }
        hidden = hidden.multiply(&layer.layer_scalar);

        if let Some(t_mlp) = t_mlp_start {
            let _ = hidden.eval();
            mlp_elapsed_ns += t_mlp.elapsed().as_nanos();
        }
    }

    cache.rope_offset += seq_len;

    if let (Some(t_s), Some(t_e)) = (t_start, t_embed) {
        let _ = hidden.eval();
        let t_layers_end = std::time::Instant::now();
        let layers_elapsed = t_layers_end.duration_since(t_e).as_secs_f64() * 1000.0;
        let embed_elapsed = t_e.duration_since(t_s).as_secs_f64() * 1000.0;
        let attn_ms = (attn_elapsed_ns as f64) / 1_000_000.0;
        let mlp_ms = (mlp_elapsed_ns as f64) / 1_000_000.0;
        tracing::debug!(
            "[gemma4_native profile] total_layers={layers_elapsed:.2}ms embed={embed_elapsed:.2}ms attn={attn_ms:.2}ms mlp={mlp_ms:.2}ms (seq_len={seq_len} rope_offset={})",
            cache.rope_offset
        );
    }

    hidden.rms_norm(Some(&weights.final_norm_w), eps)
}

/// The LM head and the final logit softcap over normalized hidden states.
pub(super) fn logits_from_hidden(weights: &NativeWeights, normed: &InlineArray) -> InlineArray {
    let raw_logits = match weights.lm_head_w.as_ref() {
        Some(w) => w.matmul_from(normed),
        // Tied embedding: `as_linear` is `mlx.nn.Embedding.as_linear`, which
        // takes the `[vocab, hidden]` table's transpose for a dense model and
        // runs a quantized matmul against the packed rows otherwise.
        None => weights.embed_w.as_linear(normed),
    };
    match weights.config.final_logit_softcapping {
        Some(cap) => pmetal_runtime::nn::softcap(&raw_logits, cap),
        None => raw_logits,
    }
}

// ----------------------------------------------------------------------------
// Public prefill / generate wrappers
// ----------------------------------------------------------------------------

/// Prefill `input_ids` in [`PREFILL_CHUNK`](pmetal_runtime::decode::PREFILL_CHUNK)
/// passes and sample the first token from the last position's logits.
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

/// Run one Gemma 4 native benchmark trial (prefill + fixed-length decode, EOS disabled).
pub fn benchmark_trial(
    weights: &NativeWeights,
    cache: &mut NativeCache,
    prompt_ids: &[u32],
    generation_tokens: usize,
) -> pmetal_runtime::decode::BenchmarkTrial {
    let model_dtype = weights.model_dtype;
    let reserve = generation_tokens.min(i32::MAX as usize) as i32;
    crate::generate::run_benchmark_trial(
        "GEMMA4",
        model_dtype,
        weights,
        cache,
        prompt_ids,
        generation_tokens,
        pmetal_runtime::decode::PREFILL_CHUNK,
        move |cache| {
            cache.eval_and_detach_states();
            cache.reserve_decode_inputs(reserve, model_dtype);
        },
        forward_step_last,
        forward_step,
    )
}

pub fn generate(
    weights: &NativeWeights,
    _config: &Gemma4Config,
    cache: &mut NativeCache,
    first_token: u32,
    max_tokens: usize,
    sampler: pmetal_runtime::decode::DecodeSampler,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> (Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>) {
    let model_dtype = weights.model_dtype;
    let reserve = max_tokens.min(i32::MAX as usize) as i32;
    crate::generate::generate_pipelined(
        "NATIVE-GEMMA4",
        model_dtype,
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        move |cache| {
            // Trim the prefill-allocated KV slack then grow to exactly
            // `prompt_len + max_tokens` so decode-time SDPA walks the
            // real cache length instead of the chunk-rounded allocation.
            cache.eval_and_detach_states();
            cache.reserve_decode_inputs(reserve, model_dtype);
        },
        forward_step,
        on_token,
    )
}

/// Checked counterpart to [`generate`]: propagates async eval submission,
/// initial eval, and token readback errors without emitting placeholder tokens.
pub fn try_generate(
    weights: &NativeWeights,
    _config: &Gemma4Config,
    cache: &mut NativeCache,
    first_token: u32,
    max_tokens: usize,
    sampler: pmetal_runtime::decode::DecodeSampler,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> pmetal_runtime::RuntimeResult<(Vec<u32>, Option<pmetal_runtime::decode::DecodeMetrics>)> {
    let model_dtype = weights.model_dtype;
    let reserve = max_tokens.min(i32::MAX as usize) as i32;
    crate::generate::try_generate_pipelined(
        "NATIVE-GEMMA4",
        weights,
        cache,
        first_token,
        max_tokens,
        sampler,
        move |cache| {
            cache.eval_and_detach_states();
            cache.reserve_decode_inputs(reserve, model_dtype);
        },
        forward_step,
        on_token,
    )
}
